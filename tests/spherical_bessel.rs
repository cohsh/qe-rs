use qe_rs::constants::{eps8, eps14, pi};
use qe_rs::upf::spherical_bessel::{BesselError, BesselStop, semifact, sph_bes, sph_dbes};

fn values(l: i32, r: &[f64], q: f64) -> Vec<f64> {
    let mut out = vec![91.0; r.len()];
    sph_bes(r.len() as i32, r, q, l, &mut out).unwrap();
    out
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 2.0e-13 + 2.0e-13 * b.abs(), "{a} != {b}");
}

#[test]
fn double_factorial_has_the_reference_empty_product_and_exact_values() {
    for n in [-7, -2, -1, 0, 1] {
        assert_eq!(semifact(n), 1);
    }
    assert_eq!(semifact(7), 105);
    assert_eq!(semifact(18), 185_794_560);
    assert_eq!(semifact(19), 654_729_075);
}

#[test]
fn zero_argument_limits_and_zero_q_early_return() {
    for l in 0..=6 {
        close(values(l, &[0.0], 1.0)[0], if l == 0 { 1.0 } else { 0.0 });
    }
    for l in [-9, 0, 7, 100] {
        let expected = if l == 0 { 1.0 } else { 0.0 };
        assert_eq!(values(l, &[f64::NAN, 1.0], 0.0), [expected; 2]);
    }
}

#[test]
fn all_three_original_stop_branches_are_distinct() {
    let mut out = [91.0];
    assert_eq!(
        sph_bes(1, &[1.0], 0.0, -1, &mut out),
        Err(BesselError::Stop(BesselStop::ZeroMomentumMinusOne))
    );
    assert_eq!(
        sph_bes(1, &[0.0], 1.0, -1, &mut out),
        Err(BesselError::Stop(BesselStop::ZeroFirstArgumentMinusOne))
    );
    assert_eq!(
        sph_bes(1, &[1.0], 1.0, 7, &mut out),
        Err(BesselError::Stop(BesselStop::UnsupportedAngularMomentum))
    );
    assert_eq!(out, [91.0]);
}

#[test]
fn inverse_order_stop_threshold_is_strict() {
    let mut out = [91.0];
    let below = f64::from_bits(eps14.to_bits() - 1);
    assert!(matches!(
        sph_bes(1, &[1.0], below, -1, &mut out),
        Err(BesselError::Stop(BesselStop::ZeroMomentumMinusOne))
    ));
    sph_bes(1, &[1.0], eps14, -1, &mut out).unwrap();
    assert!(out[0].is_finite());
}

#[test]
fn unsupported_l_can_return_its_series_before_the_stop() {
    let mut out = [91.0; 2];
    sph_bes(2, &[0.0, 0.02], 1.0, 7, &mut out).unwrap();
    assert_eq!(out[0], 0.0);
    assert!(out[1] > 0.0);
    out = [91.0; 2];
    assert!(matches!(
        sph_bes(2, &[0.02, 1.0], 1.0, 7, &mut out),
        Err(BesselError::Stop(BesselStop::UnsupportedAngularMomentum))
    ));
    assert!(out[0] > 0.0 && out[0] < 1.0e-10);
    assert_eq!(out[1], 91.0);
}

#[test]
fn the_mesh_switch_is_not_repaired_for_later_zero_arguments() {
    let unsorted = values(0, &[0.1, 0.0], 1.0);
    assert!(unsorted[1].is_nan());
    assert_eq!(values(0, &[0.0, 0.1], 1.0)[0], 1.0);
}

#[test]
fn exact_series_boundary_remains_distinct_from_the_next_float() {
    let above = f64::from_bits(0.05_f64.to_bits() + 1);
    let a = values(6, &[0.05], 1.0)[0];
    let b = values(6, &[above], 1.0)[0];
    assert_ne!(a.to_bits(), b.to_bits());
}

#[test]
fn known_values_at_pi_fix_normalization_and_phase() {
    close(values(-1, &[pi], 1.0)[0], -1.0 / pi);
    close(values(0, &[pi], 1.0)[0], 0.0);
    close(values(1, &[pi], 1.0)[0], 1.0 / pi);
    close(values(2, &[pi], 1.0)[0], 3.0 / (pi * pi));
}

#[test]
fn parity_and_three_term_recurrence_hold_away_from_cancellation() {
    for l in -1..=6 {
        for x in [0.01, 7.0, 10.0] {
            let positive = values(l, &[x], 1.0)[0];
            let negative = values(l, &[-x], 1.0)[0];
            close(negative, if l % 2 == 0 { positive } else { -positive });
        }
    }
    for l in 1..=5 {
        for x in [7.0, 10.0] {
            let low = values(l - 1, &[x], 1.0)[0];
            let mid = values(l, &[x], 1.0)[0];
            let high = values(l + 1, &[x], 1.0)[0];
            close(high, f64::from(2 * l + 1) / x * mid - low);
        }
    }
}

#[test]
fn derivative_negative_q_branch_precedes_l_validation() {
    let mut out = [91.0; 2];
    sph_dbes(2, &[f64::NAN; 2], -1.0, -7, &[f64::NAN; 2], &mut out).unwrap();
    assert_eq!(out, [0.0; 2]);
    let error = sph_dbes(2, &[], eps8, -7, &[], &mut out).unwrap_err();
    let BesselError::Upf(error) = error else {
        panic!("expected UPF diagnostic")
    };
    assert_eq!(error.routine, "sph_dbes");
    assert_eq!(error.message, "l < 0 not implemented");
    assert_eq!(error.code, 7);
}

#[test]
fn derivative_is_x_times_derivative_and_uses_supplied_jl() {
    let mut out = [91.0];
    sph_dbes(1, &[pi], 1.0, 0, &[123.0], &mut out).unwrap();
    close(out[0], -1.0);
    sph_dbes(1, &[pi], 1.0, 1, &[1.0 / pi], &mut out).unwrap();
    close(out[0], -2.0 / pi);
    let original = out[0];
    sph_dbes(1, &[pi], 1.0, 1, &[1.0 / pi + 2.0], &mut out).unwrap();
    close(out[0], original - 4.0);
}

#[test]
fn rust_bounds_and_prefixes_are_explicit() {
    let mut out = [91.0; 3];
    assert!(matches!(
        sph_bes(3, &[1.0], 1.0, 0, &mut out),
        Err(BesselError::Bounds { .. })
    ));
    assert_eq!(out, [91.0; 3]);
    assert!(matches!(
        sph_dbes(3, &[1.0; 3], 1.0, 0, &[], &mut out),
        Err(BesselError::Bounds { .. })
    ));
    assert_eq!(out, [91.0; 3]);
    sph_bes(1, &[pi, f64::NAN], 1.0, 0, &mut out).unwrap();
    close(out[0], 0.0);
    assert_eq!(out[1..], [91.0; 2]);
    sph_bes(0, &[], 1.0, 7, &mut out).unwrap();
    assert!(matches!(
        sph_bes(0, &[], 1.0, -1, &mut out),
        Err(BesselError::Bounds { .. })
    ));
}
