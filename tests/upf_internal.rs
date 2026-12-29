use qe_rs::fortran::FArray;
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::radial_grids::radial_grid_type;
use qe_rs::upf::upf_to_internal::{InternalError, add_upf_grid, set_upf_q, setqfnew};

fn augmentation() -> pseudo_upf {
    pseudo_upf {
        tvanp: Some(true),
        q_with_l: Some(false),
        mesh: Some(4),
        nbeta: Some(2),
        nqlc: Some(3),
        nqf: Some(0),
        kkbeta: Some(4),
        lll: Some(FArray::from_vec([2], [1], vec![0, 1]).unwrap()),
        r: Some(FArray::from_vec([4], [1], vec![0.0, 0.5, 1.0, 2.0]).unwrap()),
        qfunc: Some(
            FArray::from_vec(
                [4, 3],
                [1, 1],
                vec![1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
            )
            .unwrap(),
        ),
        ..pseudo_upf::default()
    }
}
#[test]
fn packed_pairs_and_angular_parity_match_the_original() {
    let mut upf = augmentation();
    set_upf_q(&mut upf).unwrap();
    let q = upf.qfuncl.unwrap();
    assert_eq!(q.shape(), [4, 3, 3]);
    assert_eq!(q.lower_bounds(), [1, 1, 0]);
    for ir in 1..=4 {
        assert_eq!(*q.get([ir, 1, 0]).unwrap(), f64::from(ir));
        assert_eq!(*q.get([ir, 2, 1]).unwrap(), 4.0 + f64::from(ir));
        assert_eq!(*q.get([ir, 3, 0]).unwrap(), 8.0 + f64::from(ir));
        assert_eq!(*q.get([ir, 3, 2]).unwrap(), 8.0 + f64::from(ir));
        for idx in [[ir, 1, 1], [ir, 1, 2], [ir, 2, 0], [ir, 2, 2], [ir, 3, 1]] {
            assert_eq!(*q.get(idx).unwrap(), 0.0);
        }
    }
}
#[test]
fn no_op_flags_do_not_require_other_fields_or_touch_existing_data() {
    let mut nc = pseudo_upf {
        tvanp: Some(false),
        ..pseudo_upf::default()
    };
    set_upf_q(&mut nc).unwrap();
    assert!(nc.qfuncl.is_none());
    let mut upf = pseudo_upf {
        tvanp: Some(true),
        q_with_l: Some(true),
        qfuncl: Some(FArray::from_vec([1, 1, 1], [1, 1, 0], vec![17.]).unwrap()),
        ..pseudo_upf::default()
    };
    set_upf_q(&mut upf).unwrap();
    assert_eq!(*upf.qfuncl.unwrap().get([1, 1, 0]).unwrap(), 17.);
}
#[test]
fn polynomial_out_association_undefines_suffix_and_rebases_array_bounds() {
    let coefficients = FArray::from_vec([3], [-7], vec![2.0, 3.0, 4.0]).unwrap();
    let r = FArray::from_vec([4], [0], vec![0.0, 0.5, 1.0, 2.0]).unwrap();
    let mut rho = FArray::from_vec([4], [-4], vec![99.; 4]).unwrap();
    setqfnew(3, &coefficients, 2, &r, 0, 2, &mut rho).unwrap();
    assert_eq!(rho.defined(), &[true, true, false, false]);
    assert_eq!(rho.data()[0], 0.0);
    assert_eq!(rho.data()[1], 0.75);
}
#[test]
fn setq_rebases_the_whole_coefficient_first_axis_section() {
    let mut original = augmentation();
    original.nqf = Some(3);
    original.rinner = Some(FArray::from_vec([3], [1], vec![1.5; 3]).unwrap());
    let data = (0..12).flat_map(|_| [2., 3., 4.]).collect::<Vec<_>>();
    original.qfcoef = Some(FArray::from_vec([3, 3, 2, 2], [1; 4], data.clone()).unwrap());
    let mut expected = original.clone();
    set_upf_q(&mut expected).unwrap();
    let expected = expected.qfuncl.unwrap();
    for lower in [0, -2] {
        let mut actual = original.clone();
        actual.qfcoef =
            Some(FArray::from_vec([3, 3, 2, 2], [lower, 1, 1, 1], data.clone()).unwrap());
        set_upf_q(&mut actual).unwrap();
        let actual = actual.qfuncl.unwrap();
        assert_eq!(actual.defined(), expected.defined());
        for i in 0..expected.len() {
            if expected.defined()[i] {
                assert_eq!(actual.data()[i].to_bits(), expected.data()[i].to_bits());
            }
        }
    }
}
#[test]
fn zero_mesh_does_not_evaluate_unused_integer_exponent() {
    let empty = FArray::from_vec([0], [1], vec![]).unwrap();
    let mut rho = FArray::from_vec([2], [1], vec![1., 2.]).unwrap();
    setqfnew(0, &empty, 0, &empty, i32::MAX, 1, &mut rho).unwrap();
    assert_eq!(rho.defined(), &[false, false]);
}
#[test]
fn unassigned_ilast_is_an_error_and_previous_l_and_pair_values_are_retained() {
    let mut upf = augmentation();
    upf.nqf = Some(1);
    upf.rinner = Some(FArray::from_vec([3], [1], vec![0.1, 0.01, 0.01]).unwrap());
    upf.r = Some(FArray::from_vec([4], [1], vec![0.25, 0.5, 1.0, 2.0]).unwrap());
    upf.qfcoef = Some(FArray::from_vec([1, 3, 2, 2], [1; 4], vec![2.; 12]).unwrap());
    assert!(matches!(
        set_upf_q(&mut upf),
        Err(InternalError::UndefinedIlLast { nb: 1, mb: 1, l: 0 })
    ));
    upf.qfuncl = None;
    upf.rinner = Some(FArray::from_vec([3], [1], vec![0.75, 0.01, 0.01]).unwrap());
    set_upf_q(&mut upf).unwrap();
    let q = upf.qfuncl.unwrap();
    // l=1 has no r<rinner; it uses the ilast=2 written by the previous pair.
    assert_eq!(*q.get([2, 2, 1]).unwrap(), 0.25);
    assert!(q.get([3, 2, 1]).is_err());
}
#[test]
fn cutoff_uses_strict_less_than_and_nonpositive_rinner_does_not_call_polynomial() {
    let mut upf = augmentation();
    upf.nqf = Some(1);
    upf.rinner = Some(FArray::from_vec([3], [1], vec![0.5, 0., f64::NAN]).unwrap());
    upf.qfcoef = Some(FArray::from_vec([1, 3, 2, 2], [1; 4], vec![2.; 12]).unwrap());
    set_upf_q(&mut upf).unwrap();
    let q = upf.qfuncl.unwrap();
    assert!(q.get([1, 1, 0]).is_ok());
    assert!(q.get([2, 1, 0]).is_err());
    assert_eq!(*q.get([4, 2, 1]).unwrap(), 8.0);
}
#[test]
fn grid_leaves_rmax_undefined_and_preserves_old_alias_target() {
    let upf = pseudo_upf {
        mesh: Some(3),
        dx: Some(0.1),
        xmin: Some(-5.),
        zmesh: Some(2.),
        rmax: Some(99.),
        r: Some(FArray::from_vec([3], [1], vec![0., 0.5, 2.]).unwrap()),
        rab: Some(FArray::from_vec([3], [1], vec![0.1, 0.2, 0.3]).unwrap()),
        ..pseudo_upf::default()
    };
    let mut grid = radial_grid_type::default();
    grid.r.allocate([1], [1]).unwrap();
    grid.r.set([1], 17.).unwrap();
    let alias = grid.r.clone();
    grid.rmax = Some(44.);
    add_upf_grid(&upf, &mut grid).unwrap();
    assert_eq!(grid.rmax, None);
    assert_eq!(grid.mesh, Some(3));
    assert_eq!(alias.get([1]).unwrap(), 17.);
    assert_eq!(grid.rm1.get([1]).unwrap(), 0.);
    assert_eq!(grid.rm1.get([2]).unwrap(), 2.);
    assert_eq!(grid.rm2.get([2]).unwrap(), 4.);
    assert_eq!(grid.rm3.get([2]).unwrap(), 8.);
}

#[test]
fn gnu_observation_uses_defined_pre_call_copy_and_returns_provenance() {
    use qe_rs::upf::upf_to_internal::set_upf_q_gnu_reference;
    let mut original = augmentation();
    original.nqf = Some(1);
    original.rinner = Some(FArray::from_vec([3], [1], vec![0.5, 0., 0.]).unwrap());
    original.qfcoef = Some(FArray::from_vec([1, 3, 2, 2], [1; 4], vec![2.; 12]).unwrap());
    let mut strict = original.clone();
    set_upf_q(&mut strict).unwrap();
    let report = set_upf_q_gnu_reference(&mut original).unwrap();
    assert_eq!(report.observations.len(), 2);
    let event = &report.observations[0];
    assert_eq!(
        (
            event.nb,
            event.mb,
            event.packed_pair,
            event.l,
            event.first,
            event.last
        ),
        (1, 1, 1, 0, 2, 4)
    );
    assert_eq!(
        *original.qfuncl.as_ref().unwrap().get([2, 1, 0]).unwrap(),
        2.0
    );
    assert!(strict.qfuncl.as_ref().unwrap().get([2, 1, 0]).is_err());
    let strict_q = strict.qfuncl.as_ref().unwrap();
    let observed_q = original.qfuncl.as_ref().unwrap();
    assert!(observed_q.defined().iter().all(|value| *value));
    for i in 0..strict_q.len() {
        if strict_q.defined()[i] {
            assert_eq!(strict_q.data()[i].to_bits(), observed_q.data()[i].to_bits());
        }
    }
}
#[test]
fn gnu_observation_never_initializes_an_unassigned_ilast() {
    use qe_rs::upf::upf_to_internal::set_upf_q_gnu_reference;
    let mut upf = augmentation();
    upf.nqf = Some(1);
    upf.r = Some(FArray::from_vec([4], [1], vec![1., 2., 3., 4.]).unwrap());
    upf.rinner = Some(FArray::from_vec([3], [1], vec![0.5; 3]).unwrap());
    upf.qfcoef = Some(FArray::from_vec([1, 3, 2, 2], [1; 4], vec![2.; 12]).unwrap());
    let error = set_upf_q_gnu_reference(&mut upf).unwrap_err();
    assert!(matches!(
        error.source,
        InternalError::UndefinedIlLast { .. }
    ));
    assert!(error.observations.is_empty());
}
