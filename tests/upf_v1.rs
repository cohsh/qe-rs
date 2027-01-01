use qe_rs::fortran::FChar;
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::read_upf_v1_module::{ReadUpfV1, V1Error, read_upf_v1_bytes};

fn nc_pseudo() -> Vec<u8> {
    include_bytes!("fixtures/upf/synthetic-v1-nc.txt").to_vec()
}

#[test]
fn a_failed_read_of_the_projector_radii_keeps_the_items_that_were_transferred() {
    let input = String::from_utf8(nc_pseudo()).unwrap().replacen(
        "1.0 2.0\n1S\n</PP_BETA>",
        "1.0 bad\n1S\n</PP_BETA>",
        1,
    );
    let mut upf = pseudo_upf::default();
    let result = read_upf_v1_bytes(input.as_bytes(), &mut upf).unwrap();
    // PP_INFO is searched for the radii and has no table here.
    assert_eq!(result.ierr, Some(0));
    assert_eq!(upf.rcut.unwrap().as_defined_slice().unwrap(), &[1.0]);
    assert_eq!(upf.rcutus.unwrap().as_defined_slice().unwrap(), &[0.0]);
    assert_eq!(upf.els_beta.unwrap().get([1]).unwrap(), &FChar::blank());
}

#[test]
fn projectors_without_radii_take_them_from_the_information_section() {
    const C: &[u8] = include_bytes!("fixtures/upf/C.UPF");
    const RH: &[u8] = include_bytes!("fixtures/upf/Rh.pbe-rrkjus_lb.UPF");
    for (input, labels, rcut, rcutus, ultrasoft) in [
        (
            C,
            vec![b"2s", b"2p"],
            vec![1.498153; 2],
            vec![0.0; 2],
            false,
        ),
        (
            RH,
            vec![b"5P", b"4D", b"4D"],
            vec![2.5, 1.8, 1.8],
            vec![2.5, 2.2, 2.2],
            true,
        ),
    ] {
        let mut upf = pseudo_upf::default();
        let result = read_upf_v1_bytes(input, &mut upf).unwrap();
        assert_eq!(result.ierr, Some(0));
        assert!(result.events.is_empty());
        assert_eq!(upf.tvanp, Some(ultrasoft));
        assert_eq!(upf.rcut.unwrap().as_defined_slice().unwrap(), rcut);
        assert_eq!(upf.rcutus.unwrap().as_defined_slice().unwrap(), rcutus);
        assert_eq!(
            upf.els_beta.unwrap().as_defined_slice().unwrap(),
            labels
                .into_iter()
                .map(|label| FChar::from_bytes(label))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn complete_nc_reader_connects_header_mesh_projectors_and_density() {
    let mut upf = pseudo_upf::default();
    let result = read_upf_v1_bytes(&nc_pseudo(), &mut upf).unwrap();
    assert_eq!(result.ierr, Some(0));
    assert!(result.events.is_empty());
    assert_eq!(upf.psd.unwrap(), FChar::from_bytes(b"H"));
    assert_eq!(upf.mesh, Some(3));
    assert_eq!(upf.kkbeta, Some(2));
    assert_eq!(
        upf.beta.as_ref().unwrap().as_defined_slice().unwrap(),
        &[1.25, 2.5, 0.0]
    );
    assert_eq!(upf.dion.as_ref().unwrap().get([1, 1]).unwrap(), &3.5);
    assert_eq!(
        upf.rho_at.as_ref().unwrap().as_defined_slice().unwrap(),
        &[4.0, 5.0, 6.0]
    );
    assert_eq!(
        upf.rho_atc.as_ref().unwrap().as_defined_slice().unwrap(),
        &[0.0; 3]
    );
    assert_eq!(upf.nchi.as_ref().unwrap().get([1]).unwrap(), &1);
}

#[test]
fn scans_preserve_original_non_validation_and_undefined_eof_status() {
    let mut reader = ReadUpfV1::from_bytes(b"garbage\n<PP_TEST>\nincorrect close\n");
    assert_eq!(reader.scan_begin(b"TEST", false), Some(0));
    assert_eq!(reader.scan_end(b"TEST"), 0);
    assert_eq!(reader.scan_begin(b"MISSING", false), None);
    assert!(reader.messages.is_empty());
    assert_eq!(reader.scan_end(b"MISSING"), 1);
    assert_eq!(
        reader.messages,
        [b"scan_end: No MISSING end statement, corrupted file?".to_vec()]
    );
    assert_eq!(
        read_upf_v1_bytes(b"", &mut pseudo_upf::default())
            .unwrap()
            .ierr,
        None
    );
}

#[test]
fn failed_trapped_read_marks_the_whole_input_list_undefined() {
    let mut reader = ReadUpfV1::from_bytes(b"1.0 bad 3.0\n");
    let mut upf = pseudo_upf {
        mesh: Some(3),
        ..pseudo_upf::default()
    };
    assert_eq!(reader.read_pseudo_local(&mut upf).unwrap(), 1);
    assert_eq!(upf.vloc.as_ref().unwrap().defined(), &[false; 3]);
    assert_eq!(
        reader.messages,
        [b"read_pseudo_local: error reading pseudo file".to_vec()]
    );
}

#[test]
fn zero_projector_and_coulomb_allocations_retain_undefined_elements() {
    let mut upf = pseudo_upf {
        mesh: Some(3),
        nbeta: Some(0),
        ..pseudo_upf::default()
    };
    let mut reader = ReadUpfV1::from_bytes(b"");
    assert_eq!(reader.read_pseudo_nl(&mut upf).unwrap(), 0);
    assert_eq!(upf.nqf, Some(0));
    assert_eq!(upf.beta.as_ref().unwrap().shape(), [3, 1]);
    assert_eq!(upf.beta.as_ref().unwrap().defined(), &[false; 3]);
    assert_eq!(upf.els_beta.as_ref().unwrap().defined(), &[false]);
    assert!(matches!(
        reader.set_coulomb_nonlocal(&mut upf),
        Err(V1Error::AlreadyAllocated("kbeta"))
    ));
}

#[test]
fn obsolete_addinfo_leaves_later_projector_array_undefined() {
    let mut data = nc_pseudo();
    data.extend_from_slice(b"<PP_ADDINFO>\n1S 1 0 0.0 1.0\n0 0.5\n0 1 1 0.1\n</PP_ADDINFO>\n");
    let mut upf = pseudo_upf::default();
    let result = read_upf_v1_bytes(&data, &mut upf).unwrap();
    assert_eq!(result.ierr, Some(1));
    assert_eq!(upf.has_so, Some(false));
    assert_eq!(upf.jchi.as_ref().unwrap().get([1]).unwrap(), &0.0);
    assert_eq!(upf.jjj.as_ref().unwrap().defined(), &[false]);
    assert_eq!(
        result.events,
        [b"     read_pseudo_upf: obsolete ADDINFO section ignored".to_vec()]
    );
}

#[test]
fn gipaw_reads_both_radii_before_pseudo_orbitals() {
    let mut data = nc_pseudo();
    data.extend_from_slice(b"<PP_GIPAW_RECONSTRUCTION_DATA>\n<PP_GIPAW_FORMAT_VERSION>\n1.9\n</PP_GIPAW_FORMAT_VERSION>\n<PP_GIPAW_CORE_ORBITALS>\n0\n</PP_GIPAW_CORE_ORBITALS>\n<PP_GIPAW_LOCAL_DATA>\n<PP_GIPAW_VLOCAL_AE>\n1 2 3\n</PP_GIPAW_VLOCAL_AE>\n<PP_GIPAW_VLOCAL_PS>\n4 5 6\n</PP_GIPAW_VLOCAL_PS>\n</PP_GIPAW_LOCAL_DATA>\n<PP_GIPAW_ORBITALS>\n1\n<PP_GIPAW_AE_ORBITAL>\n1S 0\n7 8 9\n</PP_GIPAW_AE_ORBITAL>\n<PP_GIPAW_PS_ORBITAL>\n1.25 2.5\n10 11 12\n</PP_GIPAW_PS_ORBITAL>\n</PP_GIPAW_ORBITALS>\n</PP_GIPAW_RECONSTRUCTION_DATA>\n");
    let mut upf = pseudo_upf::default();
    let result = read_upf_v1_bytes(&data, &mut upf).unwrap();
    assert_eq!(result.ierr, Some(0));
    assert!(result.events.is_empty());
    assert_eq!(upf.gipaw_data_format, Some(1));
    assert_eq!(
        upf.gipaw_wfs_rcut.as_ref().unwrap().get([1]).unwrap(),
        &1.25
    );
    assert_eq!(
        upf.gipaw_wfs_rcutus.as_ref().unwrap().get([1]).unwrap(),
        &2.5
    );
    assert_eq!(
        upf.gipaw_wfs_ps
            .as_ref()
            .unwrap()
            .as_defined_slice()
            .unwrap(),
        &[10.0, 11.0, 12.0]
    );
}

#[test]
fn uncaught_header_read_failure_is_a_runtime_error_and_retains_undefined_target() {
    let input = nc_pseudo();
    let text = String::from_utf8(input).unwrap().replace("1.0 z", "bad z");
    let mut upf = pseudo_upf::default();
    assert!(matches!(
        read_upf_v1_bytes(text.as_bytes(), &mut upf),
        Err(V1Error::UntrappedRead {
            routine: "read_pseudo_header",
            ..
        })
    ));
    assert_eq!(upf.zp, None);
}

#[test]
fn a_projector_beyond_the_table_of_radii_is_marked_as_unknown() {
    use qe_rs::fortran::FArray;
    let text = |value: &[u8]| FChar::from_bytes(value);
    let mut upf = pseudo_upf {
        nbeta: Some(3),
        els_beta: Some(FArray::from_vec([3], [1], vec![text(b"  "); 3]).unwrap()),
        rcut: Some(FArray::from_vec([3], [1], vec![0.0; 3]).unwrap()),
        rcutus: Some(FArray::from_vec([3], [1], vec![0.0; 3]).unwrap()),
        ..pseudo_upf::default()
    };
    let mut reader = ReadUpfV1::from_bytes(
        b"nl pn  l   occ               Rcut            Rcut US             E pseu\n\
          2S  1  0  2.00      1.40000000000      1.60000000000      0.00000000000\n\
          </PP_INFO>\n",
    );
    assert_eq!(reader.read_pseudo_ppinfo(&mut upf).unwrap(), 0);
    assert_eq!(
        upf.els_beta.unwrap().as_defined_slice().unwrap(),
        &[text(b"2S"), text(b"__"), text(b"__")]
    );
    assert_eq!(
        upf.rcut.unwrap().as_defined_slice().unwrap(),
        &[1.4, -1.0, -1.0]
    );
    assert_eq!(
        upf.rcutus.unwrap().as_defined_slice().unwrap(),
        &[1.6, -1.0, -1.0]
    );
}
