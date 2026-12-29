use qe_rs::fortran::{FArray, FChar};
use qe_rs::upf::pseudo_types::{pseudo_upf, reset_upf};
use qe_rs::upf::read_psml_module::{PsmlError, ReadPsml, libxc_to_qe};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Input(PathBuf);
impl Input {
    fn new(bytes: &[u8]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "qe-rs-psml-{}-{}.xml",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }
}
impl Drop for Input {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn libxc_mapping_uses_only_the_first_two_and_preserves_unknown() {
    for (ids, expected) in [
        ([1, 9], "SLA-PZ"),
        ([1, 12], "SLA-PW"),
        ([101, 130], "SLA-PW-PBX-PBC"),
        ([116, 133], "SLA-PW-PSX-PSC"),
        ([9, 1], "Not Recognized"),
    ] {
        assert_eq!(
            libxc_to_qe(2, &ids).unwrap().trimmed_bytes(),
            expected.as_bytes()
        );
    }
    assert_eq!(
        libxc_to_qe(0, &[]).unwrap().trimmed_bytes(),
        b"Not Recognized"
    );
    assert_eq!(
        libxc_to_qe(1, &[1]).unwrap().trimmed_bytes(),
        b"Not Recognized"
    );
    assert_eq!(
        libxc_to_qe(6, &[1, 9, 0, 0, 0, 0]).unwrap().trimmed_bytes(),
        b"SLA-PZ"
    );
    assert!(libxc_to_qe(2, &[1]).is_err());
}

#[test]
fn grid_keeps_original_knots_and_builds_uniform_501_points() {
    let input=Input::new(b"<grid npts=\"3\">\n<annotation step=\"1\" scale=\"1\" delta=\"0\"/>\n<grid-data>\n0 1 5\n</grid-data>\n</grid>\n");
    let mut reader = ReadPsml::default();
    reader.xml.xml_open_file(&input.0);
    let mut upf = pseudo_upf::default();
    reset_upf(&mut upf);
    assert_eq!(reader.read_psml_grid(&mut upf).unwrap(), 0);
    assert_eq!(
        upf.r.as_ref().unwrap().as_defined_slice().unwrap(),
        [0., 1., 5.]
    );
    assert_eq!(upf.mesh, Some(501));
    assert_eq!(upf.dx, Some(0.01));
    assert_eq!(upf.rmax, Some(5.));
    for n in 1..=501 {
        assert_eq!(
            upf.rab.as_ref().unwrap().get([n]).unwrap().to_bits(),
            (f64::from(n - 1) * 0.01).to_bits()
        );
    }
}

#[test]
fn radial_interpolation_extrapolates_without_padding_with_zeros() {
    let input=Input::new(b"<valence-charge>\n<radfunc>\n<data npts=\"3\">\n1 1 1\n</data>\n</radfunc>\n</valence-charge>\n");
    let mut reader = ReadPsml::default();
    reader.xml.xml_open_file(&input.0);
    let upf = pseudo_upf {
        mesh: Some(4),
        r: Some(FArray::from_vec([4], [1], vec![0., 0.5, 1., 5.]).unwrap()),
        rab: Some(FArray::from_vec([4], [1], vec![-1., 0., 1., 5.]).unwrap()),
        ..pseudo_upf::default()
    };
    let mut rho = None;
    assert_eq!(
        reader
            .read_psml_radialfunc(&upf, b"valence-charge", &mut rho)
            .unwrap(),
        0
    );
    assert_eq!(rho.unwrap().as_defined_slice().unwrap(), [1.; 4]);
}

#[test]
fn missing_root_preserves_print_and_original_bare_stop() {
    let input = Input::new(b"<wrong/>\n");
    let mut reader = ReadPsml::default();
    let mut upf = pseudo_upf::default();
    assert!(
        matches!(reader.read_psml(&input.0,&mut upf),Err(PsmlError::OriginalStop {tag,..}) if tag==FChar::from_bytes(b"psml"))
    );
    assert!(
        reader
            .messages
            .iter()
            .any(|m| m == b" read_psml: error reading tag psml")
    );
}

#[test]
fn wavefunction_reader_defines_only_the_last_occupancy() {
    let input=Input::new(b"<pseudo-wave-functions>\n<pswf l=\"s\" n=\"1\" energy_level=\"-0.25\">\n<radfunc>\n<data npts=\"3\">\n1 1 1\n</data>\n</radfunc>\n</pswf>\n<pswf l=\"p\" n=\"2\" energy_level=\"-0.125\">\n<radfunc>\n<data npts=\"3\">\n2 2 2\n</data>\n</radfunc>\n</pswf>\n</pseudo-wave-functions>\n");
    let mut reader = ReadPsml::default();
    reader.xml.xml_open_file(&input.0);
    let mut upf = pseudo_upf {
        mesh: Some(3),
        nwfc: Some(2),
        has_so: Some(false),
        r: Some(FArray::from_vec([3], [1], vec![0., 1., 2.]).unwrap()),
        rab: Some(FArray::from_vec([3], [1], vec![0., 1., 3.]).unwrap()),
        ..pseudo_upf::default()
    };
    assert_eq!(reader.read_psml_pseudo_wave_functions(&mut upf).unwrap(), 0);
    let oc = upf.oc.unwrap();
    assert_eq!(oc.defined(), [false, true]);
    assert_eq!(*oc.get([2]).unwrap(), 0.0);
    assert_eq!(
        upf.chi.unwrap().as_defined_slice().unwrap(),
        [1., 1., 1., 2., 2., 2.]
    );
    assert_eq!(upf.lchi.unwrap().as_defined_slice().unwrap(), [0, 1]);
    assert_eq!(
        upf.els.unwrap().as_defined_slice().unwrap(),
        [FChar::from_bytes(b"1s"), FChar::from_bytes(b"2p")]
    );
}
