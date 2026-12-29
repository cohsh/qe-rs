use qe_rs::fortran::PointerError;
use qe_rs::upf::radial_grids::*;
fn grid() -> radial_grid_type {
    let mut g = radial_grid_type::default();
    nullify_radial_grid(&mut g);
    let mut xmin = 0.;
    assert_eq!(
        do_mesh_gnu_reference(2., 1., &mut xmin, 2_f64.ln(), 0, &mut g).unwrap(),
        GridProvenance::UsedGnuPointerRetention
    );
    g
}
#[test]
fn strict_intent_out_rejects_original_undefined_inquiry() {
    let mut g = grid();
    let alias = g.r.clone();
    let old = alias.get([1]).unwrap();
    let mut x = 0.;
    assert_eq!(
        do_mesh(2., 1., &mut x, 2_f64.ln(), 0, &mut g),
        Err(RadialError::Pointer(PointerError::UndefinedAssociation))
    );
    assert_eq!(g.mesh, None);
    assert_eq!(g.r.associated(), Err(PointerError::UndefinedAssociation));
    assert_eq!(alias.get([1]).unwrap(), old);
}
#[test]
fn gnu_mode_requires_known_incoming_associations() {
    let mut g = radial_grid_type::default();
    let mut x = 0.;
    assert!(matches!(
        do_mesh_gnu_reference(2., 1., &mut x, 0.1, 0, &mut g),
        Err(RadialError::Pointer(PointerError::UndefinedAssociation))
    ));
}
#[test]
fn odd_mesh_can_extend_past_requested_rmax() {
    let g = grid();
    assert_eq!(g.mesh, Some(3));
    assert_eq!(g.rmax, Some(2.));
    assert!((g.r.get([3]).unwrap() - 4.).abs() < 1e-14);
    check_mesh(&g).unwrap();
}
#[test]
fn scalar_and_vector_deallocation_finish_at_minus_one() {
    let mut gs = [grid(), grid()];
    deallocate_radial_grid_v(&mut gs).unwrap();
    for g in &gs {
        assert_eq!(g.mesh, Some(-1));
        assert_eq!(g.r.associated(), Ok(false));
    }
    deallocate_radial_grid_s(&mut gs[0]).unwrap();
}
#[test]
fn copy_is_deep_but_derived_clone_shares_pointers() {
    let source = grid();
    let shared = source.clone();
    shared.r.set([1], 7.).unwrap();
    assert_eq!(source.r.get([1]).unwrap(), 7.);
    let mut copy = radial_grid_type::default();
    nullify_radial_grid(&mut copy);
    radial_grid_COPY(&source, &mut copy).unwrap();
    copy.r.set([1], 9.).unwrap();
    assert_eq!(source.r.get([1]).unwrap(), 7.);
    assert_eq!(copy.rmax, source.rmax);
}
#[test]
fn check_reports_first_failed_invariant() {
    let g = grid();
    g.r2.set([1], 2.).unwrap();
    assert!(
        matches!(check_mesh(&g),Err(RadialError::Qe(e))if e.routine=="check_mesh"&&e.message==" r2(i) is different "&&e.code==1)
    );
}
#[test]
fn check_empty_does_not_read_undefined_arrays() {
    let g = radial_grid_type {
        mesh: Some(0),
        ..radial_grid_type::default()
    };
    check_mesh(&g).unwrap();
}
#[test]
fn cubic_series_coefficients_and_suffix() {
    let mut b = [0., 0., 0., 0., 17.];
    series(
        &[6., 41., 130., 297.],
        &[1., 2., 3., 4.],
        &[1., 4., 9., 16.],
        &mut b,
    )
    .unwrap();
    assert_eq!(b, [1., -2., 3., 4., 17.]);
}
#[test]
fn hartree_zero_charge_and_stop_are_distinct() {
    let mut g = radial_grid_type::default();
    nullify_radial_grid(&mut g);
    let mut x = -2.;
    do_mesh_gnu_reference(2., 1., &mut x, 0.1, 0, &mut g).unwrap();
    let m = g.mesh.unwrap();
    let mut vh = vec![17.; m as usize + 2];
    hartree(0, 4, m, &g, &vec![0.; m as usize], &mut vh).unwrap();
    assert!(vh[..m as usize].iter().all(|&x| x == 0.));
    assert_eq!(&vh[m as usize..], &[17.; 2]);
    assert!(matches!(
        hartree(0, 1, m, &g, &vec![0.; m as usize], &mut vh),
        Err(RadialError::OriginalStop { .. })
    ));
}
#[test]
fn allocate_can_replace_live_pointer_target() {
    let mut g = grid();
    let alias = g.r.clone();
    allocate_radial_grid(&mut g, 5).unwrap();
    assert_eq!(alias.get([1]).unwrap(), 1.);
    assert_eq!(g.r.borrow().unwrap().shape(), [5]);
    assert!(g.r.get([1]).is_err());
}

#[test]
fn hartree_does_not_invent_a_dimension_error_for_undefined_mesh() {
    let g = radial_grid_type::default();
    let mut output = [0.; 5];
    assert_eq!(
        hartree(0, 2, 5, &g, &[0.; 5], &mut output),
        Err(RadialError::UndefinedScalar("mesh"))
    );
}
#[test]
fn zero_mesh_copy_still_requires_associated_source_arrays() {
    let source = radial_grid_type {
        mesh: Some(0),
        xmin: Some(0.),
        rmax: Some(0.),
        zmesh: Some(0.),
        dx: Some(0.),
        ..radial_grid_type::default()
    };
    let mut destination = radial_grid_type::default();
    nullify_radial_grid(&mut destination);
    assert!(matches!(
        radial_grid_COPY(&source, &mut destination),
        Err(RadialError::Pointer(PointerError::UndefinedAssociation))
    ));
}
