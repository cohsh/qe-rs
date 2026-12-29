use qe_rs::fortran::{FArray, FChar};
use qe_rs::upf::pseudo_types::*;

#[test]
fn defaults_preserve_undefined_scalars_and_declared_character_initializers() {
    let upf = pseudo_upf::default();
    assert_eq!(upf.MD5_cksum.unwrap().trimmed_bytes(), b"NOT SET");
    assert_eq!(upf.generated.unwrap(), FChar::blank());
    assert_eq!(upf.author.unwrap(), FChar::blank());
    assert_eq!(upf.date.unwrap(), FChar::blank());
    assert_eq!(upf.comment.unwrap(), FChar::blank());
    assert_eq!(upf.psd.unwrap(), FChar::blank());
    assert_eq!(upf.typ.unwrap(), FChar::blank());
    assert_eq!(upf.rel.unwrap(), FChar::blank());
    assert_eq!(upf.mesh, None);
    assert_eq!(upf.tvanp, None);
    assert_eq!(upf.dft, None);
    assert_eq!(upf.zp, None);
    assert_eq!(upf.paw.raug, None);
    assert_eq!(upf.paw.augshape, None);
    assert!(upf.r.is_none());
    assert_eq!(pseudo_config::default().nwfs, None);
}

#[test]
fn reset_defines_selected_scalars_without_deallocating_or_resetting_metadata() {
    let mut upf = pseudo_upf {
        psd: Some(FChar::from_bytes(b"Xe")),
        generated: Some(FChar::from_bytes(b"generator")),
        MD5_cksum: Some(FChar::from_bytes(b"0123456789abcdef")),
        paw: paw_in_upf {
            raug: Some(7.0),
            ..paw_in_upf::default()
        },
        r: Some(FArray::from_vec([2], [-1], vec![1.0, 2.0]).unwrap()),
        ..pseudo_upf::default()
    };
    reset_upf(&mut upf);
    assert_eq!(upf.mesh, Some(0));
    assert_eq!(upf.zp, Some(0.0));
    assert_eq!(upf.tvanp, Some(false));
    assert_eq!(upf.dft, Some(FChar::blank()));
    assert_eq!(upf.psd.unwrap().trimmed_bytes(), b"Xe");
    assert_eq!(upf.generated.unwrap().trimmed_bytes(), b"generator");
    assert_eq!(upf.MD5_cksum.unwrap().trimmed_bytes(), b"0123456789abcdef");
    assert_eq!(upf.paw.raug, Some(7.0));
    assert_eq!(upf.r.as_ref().unwrap().lower_bounds(), [-1]);
    assert_eq!(
        upf.r.as_ref().unwrap().as_defined_slice().unwrap(),
        &[1.0, 2.0]
    );
}

#[test]
fn allocation_and_element_definition_are_independent() {
    let mut upf = pseudo_upf {
        qfuncl: Some(FArray::uninitialized([2, 1, 3], [1, 1, 0]).unwrap()),
        ..pseudo_upf::default()
    };
    let q = upf.qfuncl.as_mut().unwrap();
    q.set([1, 1, 0], 4.0).unwrap();
    assert_eq!(q.defined(), &[true, false, false, false, false, false]);
    reset_upf(&mut upf);
    assert_eq!(
        upf.qfuncl.as_ref().unwrap().defined(),
        &[true, false, false, false, false, false]
    );
    deallocate_pseudo_upf(&mut upf);
    assert!(upf.qfuncl.is_none());
    assert_eq!(upf.paw.raug, Some(0.0));
    assert_eq!(upf.paw.augshape, Some(FChar::blank()));
}

#[test]
fn config_deallocation_retains_scalar_values_and_handles_empty_allocations() {
    let mut conf = pseudo_config {
        nwfs: Some(42),
        pseud: Some(FChar::from_bytes(b"example")),
        els: Some(FArray::from_vec([0], [1], vec![]).unwrap()),
        enls: Some(FArray::from_vec([1], [1], vec![f64::NAN]).unwrap()),
        ..pseudo_config::default()
    };
    assert!(conf.els.is_some());
    deallocate_pseudo_config(&mut conf);
    deallocate_pseudo_config(&mut conf);
    assert_eq!(conf.nwfs, Some(42));
    assert_eq!(conf.pseud.unwrap().trimmed_bytes(), b"example");
    assert!(conf.els.is_none());
    assert!(conf.enls.is_none());
}

#[test]
fn gipaw_and_paw_deallocators_only_change_their_original_components() {
    let mut upf = pseudo_upf {
        has_gipaw: Some(true),
        gipaw_data_format: Some(3),
        gipaw_core_orbital: Some(FArray::from_vec([1, 1], [1, 1], vec![2.0]).unwrap()),
        beta: Some(FArray::from_vec([1, 1], [1, 1], vec![3.0]).unwrap()),
        ..pseudo_upf::default()
    };
    deallocate_gipaw_in_upf(&mut upf);
    assert!(upf.gipaw_core_orbital.is_none());
    assert!(upf.beta.is_some());
    assert_eq!(upf.has_gipaw, Some(true));
    assert_eq!(upf.gipaw_data_format, Some(3));
    deallocate_paw_in_upf(&mut upf.paw);
    assert_eq!(upf.paw.iraug, Some(0));
    assert!(upf.beta.is_some());
}
