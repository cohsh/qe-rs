use qe_rs::fortran::{FArray, FChar};
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::upf_auxtools::{NormMessage, upf_check_atwfc_norm};
fn pseudo() -> pseudo_upf {
    pseudo_upf {
        mesh: Some(3),
        nbeta: Some(1),
        nwfc: Some(1),
        kkbeta: Some(3),
        has_so: Some(false),
        tvanp: Some(false),
        psd: Some(FChar::from_bytes(b"He")),
        lchi: Some(FArray::from_vec([1], [1], vec![0]).unwrap()),
        oc: Some(FArray::from_vec([1], [1], vec![1.]).unwrap()),
        els: Some(FArray::from_vec([1], [1], vec![FChar::from_bytes(b"1S")]).unwrap()),
        chi: Some(FArray::from_vec([3, 1], [1; 2], vec![1.; 3]).unwrap()),
        rab: Some(FArray::from_vec([3], [1], vec![0.5; 3]).unwrap()),
        ..pseudo_upf::default()
    }
}
#[test]
fn unit_norm_is_unchanged() {
    let mut p = pseudo();
    let r = upf_check_atwfc_norm(&mut p, None).unwrap();
    assert!(r.messages.is_empty());
    assert_eq!(p.chi.unwrap().data(), [1.; 3]);
}
#[test]
fn zero_norm_overwrites_even_preexisting_negative_occupation() {
    let mut p = pseudo();
    p.chi.as_mut().unwrap().fill(0.);
    p.oc.as_mut().unwrap().fill(-2.);
    let r = upf_check_atwfc_norm(&mut p, None).unwrap();
    assert_eq!(p.oc.unwrap().data(), [-1e-8]);
    assert_eq!(
        r.stdout_bytes(),
        b"     WARNING: atomic wfc #  1 for atom typeHe has zero norm\n"
    );
}
#[test]
fn nonzero_negative_occupation_skips_normalization() {
    let mut p = pseudo();
    p.chi.as_mut().unwrap().fill(2.);
    p.oc.as_mut().unwrap().fill(-1.);
    p.tvanp = None;
    let r = upf_check_atwfc_norm(&mut p, None).unwrap();
    assert!(r.messages.is_empty());
    assert_eq!(p.chi.unwrap().data(), [2.; 3]);
}
#[test]
fn norm_renormalizes_and_preserves_message_bytes() {
    let mut p = pseudo();
    p.chi.as_mut().unwrap().fill(2.);
    let r = upf_check_atwfc_norm(&mut p, Some(b"pseudo.UPF  ")).unwrap();
    assert_eq!(p.chi.unwrap().data(), [1.; 3]);
    assert_eq!(
        r.stdout_bytes(),
        b"     file pseudo.UPF: wavefunction(s)  1S renormalized\n"
    );
    assert!(matches!(
        r.messages.as_slice(),
        [NormMessage::Renormalized { .. }]
    ));
}
#[test]
fn ultrasoft_matching_and_norm_accumulation() {
    let mut p = pseudo();
    p.tvanp = Some(true);
    p.lll = Some(FArray::from_vec([1], [1], vec![0]).unwrap());
    p.beta = Some(FArray::from_vec([3, 1], [1; 2], vec![1.; 3]).unwrap());
    p.qqq = Some(FArray::from_vec([1, 1], [1; 2], vec![3.]).unwrap());
    let r = upf_check_atwfc_norm(&mut p, None).unwrap();
    assert_eq!(p.chi.unwrap().data(), [0.5; 3]);
    assert_eq!(
        r.stdout_bytes(),
        b"     specie He: wavefunction(s)  1S renormalized\n"
    );
}
#[test]
fn error_retains_prior_warning_and_mutation() {
    let mut p = pseudo();
    p.nwfc = Some(2);
    p.chi.as_mut().unwrap().fill(0.);
    let e = upf_check_atwfc_norm(&mut p, None).unwrap_err();
    assert_eq!(e.messages.len(), 1);
    assert_eq!(p.oc.unwrap().data(), [-1e-8]);
}
#[test]
fn supplied_filename_does_not_require_unread_atom_label() {
    let mut p = pseudo();
    p.psd = None;
    p.chi.as_mut().unwrap().fill(2.);
    assert!(upf_check_atwfc_norm(&mut p, Some(b"x")).is_ok());
}
