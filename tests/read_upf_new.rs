use qe_rs::fortran::FArray;
use qe_rs::upf::pseudo_types::{pseudo_upf, reset_upf};
use qe_rs::upf::read_upf_new_module::{ReadUpfNew, UpfReadError, capitalize_if_v2};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

struct Input(PathBuf);
impl Input {
    fn new(contents: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "qe-rs-read-upf-{}-{}.upf",
            std::process::id(),
            NEXT_FILE.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, contents).unwrap();
        Self(path)
    }
}
impl Drop for Input {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn vector(name: &str, values: &str) -> String {
    format!("<{name}>\n{values}\n</{name}>\n")
}
fn minimal(attributes: &str, mesh_attributes: &str, extra: &str, local: bool) -> String {
    let mut content = format!(
        "<UPF version=\"2.0.1\">\n<PP_HEADER element=\"He\" pseudo_type=\"NC\" z_valence=\"2.0D0\" mesh_size=\"4\" number_of_wfc=\"0\" number_of_proj=\"0\" {attributes}/>\n<PP_MESH {mesh_attributes}>\n"
    );
    content += &vector("PP_R", "0.0 0.1 0.2 0.3");
    content += &vector("PP_RAB", "4*0.1");
    content += "</PP_MESH>\n";
    if local {
        content += &vector("PP_LOCAL", "-4.0 -3.0 -2.0 -1.0");
    }
    content += "<PP_PSWFC>\n</PP_PSWFC>\n";
    content += &vector("PP_RHOATOM", "0.0 1.0 2.0 3.0");
    content += extra;
    content += "</UPF>\n";
    content
}
fn parse(input: &str) -> (ReadUpfNew, pseudo_upf, Result<i32, UpfReadError>) {
    let file = Input::new(input);
    let mut upf = pseudo_upf::default();
    reset_upf(&mut upf);
    let mut reader = ReadUpfNew::default();
    let result = reader.read_upf_new(&file.0, &mut upf);
    (reader, upf, result)
}

#[test]
fn minimal_v2_keeps_dummy_allocations_and_undefined_masks() {
    let (_, upf, status) = parse(&minimal("", "mesh=\"4\"", "", true));
    assert_eq!(status.unwrap(), -2);
    assert_eq!(upf.psd.unwrap().trimmed_bytes(), b"He");
    assert_eq!(upf.zp, Some(2.0));
    assert_eq!(
        upf.r.unwrap().as_defined_slice().unwrap(),
        &[0.0, 0.1, 0.2, 0.3]
    );
    assert_eq!(upf.rho_atc.unwrap().as_defined_slice().unwrap(), &[0.0; 4]);
    assert_eq!(upf.kkbeta, Some(0));
    assert_eq!(upf.qqq_eps, Some(-1.0));
    let beta = upf.beta.unwrap();
    assert_eq!(beta.shape(), [4, 1]);
    assert_eq!(beta.defined(), &[false; 4]);
    assert_eq!(upf.qqq.unwrap().defined(), &[false]);
    assert_eq!(upf.chi.unwrap().shape(), [4, 0]);
}

#[test]
fn absent_mesh_attribute_retains_the_header_and_missing_defaults_are_defined() {
    let (_, upf, status) = parse(&minimal("", "", "", true));
    assert_eq!(status.unwrap(), -2);
    assert_eq!(upf.mesh, Some(4));
    assert_eq!(upf.dx, Some(0.0));
    assert_eq!(upf.has_so, Some(false));
    assert_eq!(upf.is_gth, Some(false));
    assert_eq!(upf.is_multiproj, Some(true));
}

#[test]
fn missing_local_returns_original_status_after_partial_updates() {
    let (_, upf, status) = parse(&minimal("", "mesh=\"4\"", "", false));
    assert_eq!(status.unwrap(), 1);
    assert!(upf.r.is_some());
    assert_eq!(upf.vloc.unwrap().as_defined_slice().unwrap(), &[0.0; 4]);
    assert!(upf.beta.is_none());
    assert!(upf.rho_at.is_none());
}

#[test]
fn coulomb_skips_local_allocation() {
    let (_, upf, status) = parse(&minimal("is_coulomb=\"T\"", "mesh=\"4\"", "", false));
    assert_eq!(status.unwrap(), -2);
    assert!(upf.vloc.is_none());
    assert!(upf.rho_at.is_some());
}

#[test]
fn open_failure_returns_81_without_changing_upf_fields() {
    let path = std::env::temp_dir()
        .join(format!(
            "qe-rs-upf-absent-parent-{}-{}",
            std::process::id(),
            NEXT_FILE.fetch_add(1, Ordering::Relaxed)
        ))
        .join("missing.upf");
    let mut upf = pseudo_upf::default();
    let generated = upf.generated;
    let mut reader = ReadUpfNew::default();
    assert_eq!(reader.read_upf_new(&path, &mut upf).unwrap(), 81);
    assert_eq!(upf.generated, generated);
    assert!(upf.r.is_none());
    assert!(upf.nv.is_none());
}

#[test]
fn metagga_reads_both_distinct_kinetic_densities() {
    let extra = vector("PP_TAUMOD", "1.0 2.0 3.0 4.0") + &vector("PP_TAUATOM", "4.0 3.0 2.0 1.0");
    let (_, upf, status) = parse(&minimal(
        "with_metagga_info=\"T\"",
        "mesh=\"4\"",
        &extra,
        true,
    ));
    assert_eq!(status.unwrap(), -2);
    assert_eq!(
        upf.tau_core.unwrap().as_defined_slice().unwrap(),
        &[1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        upf.tau_atom.unwrap().as_defined_slice().unwrap(),
        &[4.0, 3.0, 2.0, 1.0]
    );
}

#[test]
fn zero_projector_spin_orbit_arrays_are_allocated_with_zero_extent() {
    let (_, upf, status) = parse(&minimal(
        "has_so=\"T\"",
        "mesh=\"4\"",
        "<PP_SPIN_ORB>\n</PP_SPIN_ORB>\n",
        true,
    ));
    assert_eq!(status.unwrap(), -2);
    assert_eq!(upf.jjj.unwrap().shape(), [0]);
    assert_eq!(upf.jchi.unwrap().shape(), [0]);
}

#[test]
fn allocate_twice_is_safe_error_with_existing_fields_preserved() {
    let file = Input::new(&minimal("", "mesh=\"4\"", "", true));
    let mut reader = ReadUpfNew::default();
    let mut upf = pseudo_upf::default();
    reset_upf(&mut upf);
    assert_eq!(reader.read_upf_new(&file.0, &mut upf).unwrap(), -2);
    assert!(matches!(
        reader.read_upf_new(&file.0, &mut upf),
        Err(UpfReadError::AlreadyAllocated("r"))
    ));
    assert_eq!(
        upf.r.unwrap().as_defined_slice().unwrap(),
        &[0.0, 0.1, 0.2, 0.3]
    );
}

#[test]
fn capitalization_preserves_prefix_and_only_trims_fortran_spaces() {
    assert_eq!(capitalize_if_v2(true, b" pp_beta \t "), b" PP_BETA \t");
    assert_eq!(capitalize_if_v2(false, b"pp_beta   "), b"pp_beta");
    for v2 in [true, false] {
        let text = b" pp_beta \t ";
        assert_eq!(
            ReadUpfNew::new(v2).capitalize_if_v2(text),
            capitalize_if_v2(v2, text)
        );
    }
}

#[test]
fn list_directed_slash_keeps_unassigned_elements_undefined() {
    let input = minimal("", "mesh=\"4\"", "", true).replace("-4.0 -3.0 -2.0 -1.0", "1.0 /");
    let (_, upf, status) = parse(&input);
    assert_eq!(status.unwrap(), -2);
    let local = upf.vloc.unwrap();
    assert_eq!(local.defined(), &[true, false, false, false]);
    assert_eq!(*local.get([1]).unwrap(), 1.0);
    assert!(local.get([2]).is_err());
}

#[test]
fn raw_diagnostics_preserve_non_utf8_attribute_bytes() {
    let input = minimal("", "mesh=\"4\"", "", true).replace("2.0D0", "badX");
    let file = Input::new(&input);
    let mut bytes = input.into_bytes();
    let last = bytes.windows(4).position(|part| part == b"badX").unwrap() + 3;
    bytes[last] = 0xff;
    std::fs::write(&file.0, bytes).unwrap();
    let mut upf = pseudo_upf::default();
    reset_upf(&mut upf);
    let mut reader = ReadUpfNew::default();
    assert_eq!(reader.read_upf_new(&file.0, &mut upf).unwrap(), -2);
    assert_eq!(upf.zp, Some(0.0));
    assert!(
        reader
            .message_bytes
            .iter()
            .any(|message| message.ends_with(b"bad\xff"))
    );
    assert_eq!(reader.message_bytes.len(), reader.messages.len());
    assert!(
        reader
            .messages
            .iter()
            .any(|message| message.contains('\u{fffd}'))
    );
}

#[test]
fn disabled_subreaders_preserve_incoming_status_except_metagga() {
    let mut upf = pseudo_upf::default();
    reset_upf(&mut upf);
    upf.typ = Some(qe_rs::fortran::FChar::from_bytes(b"NC"));
    upf.has_wfc = Some(false);
    upf.has_so = Some(false);
    upf.tpawp = Some(false);
    upf.has_gipaw = Some(false);
    let mut reader = ReadUpfNew::new(true);
    let mut status = -10;
    reader.read_pp_semilocal(&mut upf, &mut status).unwrap();
    reader.read_pp_full_wfc(&mut upf, &mut status).unwrap();
    reader.read_pp_spinorb(&mut upf, &mut status).unwrap();
    reader.read_pp_paw(&mut upf, &mut status).unwrap();
    reader.read_pp_gipaw(&mut upf, &mut status).unwrap();
    assert_eq!(status, -10);
    reader.read_pp_metagga(&mut upf, &mut status).unwrap();
    assert_eq!(status, 0);
}

#[test]
fn paw_products_add_small_components_mirror_channels_and_zero_tails() {
    let input = Input::new(
        "<PP_PAW paw_data_format=\"2\" core_energy=\"-1\">\n\
         <PP_OCCUPATIONS>\n2 0\n</PP_OCCUPATIONS>\n\
         <PP_AE_NLCC>\n0 0 0 0\n</PP_AE_NLCC>\n\
         <PP_AE_VLOC>\n-1 -2 -3 -4\n</PP_AE_VLOC>\n</PP_PAW>\n",
    );
    let mut upf = pseudo_upf {
        tpawp: Some(true),
        has_so: Some(true),
        mesh: Some(4),
        nbeta: Some(2),
        ..pseudo_upf::default()
    };
    upf.paw.iraug = Some(2);
    let ae = [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0];
    let small = [0.5, 0.25, 0.125, 0.0, 1.0, 0.5, 0.25, 0.0];
    let ps = [0.5, 1.0, 2.0, 4.0, 1.0, 2.0, 4.0, 8.0];
    upf.aewfc = Some(FArray::from_vec([4, 2], [1, 1], ae.to_vec()).unwrap());
    upf.paw.aewfc_rel = Some(FArray::from_vec([4, 2], [1, 1], small.to_vec()).unwrap());
    upf.pswfc = Some(FArray::from_vec([4, 2], [1, 1], ps.to_vec()).unwrap());
    let mut reader = ReadUpfNew::new(true);
    assert_ne!(reader.xml.xml_open_file(&input.0), -1);
    let mut status = 7;
    reader.read_pp_paw(&mut upf, &mut status).unwrap();
    reader.xml.xml_closefile().unwrap();
    assert_eq!(status, 7);
    assert_eq!(upf.paw.core_energy, Some(-1.0));
    let p = upf.paw.pfunc.unwrap();
    let psmall = upf.paw.pfunc_rel.unwrap();
    let pt = upf.paw.ptfunc.unwrap();
    for n in 1..=2 {
        for m in 1..=2 {
            for grid in 1..=4 {
                let i = (grid - 1 + 4 * (n - 1)) as usize;
                let j = (grid - 1 + 4 * (m - 1)) as usize;
                let index = [grid, n, m];
                let (expected, expected_small, expected_ps) = if grid <= 2 {
                    (
                        ae[i] * ae[j] + small[i] * small[j],
                        small[i] * small[j],
                        ps[i] * ps[j],
                    )
                } else {
                    (0.0, 0.0, 0.0)
                };
                assert_eq!(*p.get(index).unwrap(), expected);
                assert_eq!(*psmall.get(index).unwrap(), expected_small);
                assert_eq!(*pt.get(index).unwrap(), expected_ps);
                assert_eq!(p.get(index), p.get([grid, m, n]));
            }
        }
    }
}
