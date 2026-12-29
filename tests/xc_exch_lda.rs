use qe_rs::constants::pi;
use qe_rs::xc::exch_lda::{
    slater, slater_rxc, slater_rxc_spin, slater_spin, slater1, slater1_spin, slaterKZK,
};

fn close(actual: f64, expected: f64) {
    assert!(actual.is_finite() && expected.is_finite());
    assert!(
        (actual - expected).abs() <= 2.0e-13 + 2.0e-13 * expected.abs(),
        "actual={actual:.17e} expected={expected:.17e}"
    );
}

#[test]
fn slater_radius_scaling_and_historical_alpha() {
    for rs in [0.125, 1.0, 12.0] {
        let (ex, vx) = slater(rs);
        let (scaled_ex, scaled_vx) = slater(2.0 * rs);
        assert_eq!(scaled_ex, ex / 2.0);
        assert_eq!(scaled_vx, vx / 2.0);
        close(vx, 4.0 / 3.0 * ex);
        let (old_ex, old_vx) = slater1(rs);
        close(old_ex, 1.5 * ex);
        close(old_vx, 1.5 * vx);
    }
}

#[test]
fn slater_keeps_unguarded_ieee_division() {
    assert_eq!(slater(0.0), (f64::NEG_INFINITY, f64::NEG_INFINITY));
    assert_eq!(slater(-0.0), (f64::INFINITY, f64::INFINITY));
    let result = slater(f64::INFINITY);
    assert_eq!(result.0.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(result.1.to_bits(), (-0.0_f64).to_bits());
    assert!(slater(f64::NAN).0.is_nan());
    assert!(slater1(f64::NAN).1.is_nan());
}

#[test]
fn spin_unpolarized_matches_radius_description() {
    for rho in [0.001, 0.1, 1.0, 50.0] {
        let rs = (3.0 / (4.0 * pi * rho)).powf(1.0 / 3.0);
        let (ex, vx_up, vx_dw) = slater_spin(rho, 0.0);
        let radial = slater(rs);
        close(ex, radial.0);
        close(vx_up, radial.1);
        assert_eq!(vx_up, vx_dw);
        let (old_ex, old_vx_up, old_vx_dw) = slater1_spin(rho, 0.0);
        let old_radial = slater1(rs);
        close(old_ex, old_radial.0);
        close(old_vx_up, old_radial.1);
        assert_eq!(old_vx_up, old_vx_dw);
    }
}

#[test]
fn spin_reversal_swaps_potentials_and_preserves_energy() {
    for kernel in [slater_spin, slater1_spin, slater_rxc_spin] {
        for zeta in [0.0, 0.25, 0.8, 1.0] {
            let forward = kernel(0.5, zeta);
            let reversed = kernel(0.5, -zeta);
            close(forward.0, reversed.0);
            close(forward.1, reversed.2);
            close(forward.2, reversed.1);
        }
    }
}

#[test]
fn spin_historical_alpha_scales_all_outputs() {
    for zeta in [-1.0, -0.3, 0.0, 0.7, 1.0] {
        let new = slater_spin(0.25, zeta);
        let old = slater1_spin(0.25, zeta);
        close(old.0, 1.5 * new.0);
        close(old.1, 1.5 * new.1);
        close(old.2, 1.5 * new.2);
    }
}

#[test]
fn empty_nonrelativistic_spin_channel_retains_negative_zero() {
    for kernel in [slater_spin, slater1_spin] {
        let up = kernel(0.5, 1.0);
        let down = kernel(0.5, -1.0);
        assert_eq!(up.2.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(down.1.to_bits(), (-0.0_f64).to_bits());
        assert!(up.1 < 0.0 && down.2 < 0.0);
    }
}

#[test]
fn nonrelativistic_spin_does_not_guard_invalid_real_powers() {
    for kernel in [slater_spin, slater1_spin] {
        let negative_rho = kernel(-1.0, 0.0);
        assert!(negative_rho.0.is_nan());
        assert!(negative_rho.1.is_nan());
        assert!(negative_rho.2.is_nan());
        let invalid_zeta = kernel(1.0, 2.0);
        assert!(invalid_zeta.0.is_nan());
        assert!(invalid_zeta.1.is_finite());
        assert!(invalid_zeta.2.is_nan());
        assert!(kernel(0.0, f64::NAN).0.is_nan());
    }
}

#[test]
fn relativistic_spin_zero_branch_ignores_even_nonfinite_polarization() {
    for rho in [f64::NEG_INFINITY, -1.0, -f64::MIN_POSITIVE, -0.0, 0.0] {
        for z in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY, -2.0, 0.0, 2.0] {
            let result = slater_rxc_spin(rho, z);
            assert_eq!(result.0.to_bits(), 0);
            assert_eq!(result.1.to_bits(), 0);
            assert_eq!(result.2.to_bits(), 0);
        }
    }
}

#[test]
fn relativistic_spin_nan_density_does_not_take_zero_branch() {
    let result = slater_rxc_spin(f64::NAN, 0.0);
    assert!(result.0.is_nan());
    assert!(result.1.is_nan());
    assert!(result.2.is_nan());
}

#[test]
fn relativistic_c014_definitions_remain_distinct() {
    let rs = 0.1;
    let rho = 3.0 / (4.0 * pi * rs * rs * rs);
    let radial = slater_rxc(rs);
    let spin = slater_rxc_spin(rho, 0.0);
    assert!(radial.0.is_finite() && spin.0.is_finite());
    assert!((radial.0 - spin.0).abs() > 1.0e-8);
    assert_eq!(spin.1, spin.2);
}

#[test]
fn relativistic_zero_beta_is_not_replaced_by_a_limit() {
    let result = slater_rxc(f64::INFINITY);
    assert!(result.0.is_nan());
    assert!(result.1.is_nan());
}

#[test]
fn kzk_saturated_branch_is_independent_of_radius_and_has_equal_outputs() {
    let mut vol = 8.0;
    let high = slaterKZK(100.0, &mut vol);
    let higher = slaterKZK(1000.0, &mut vol);
    assert_eq!(high, higher);
    assert!(high.0.is_finite() && high.0 < 0.0);
    assert_eq!(high.0, high.1);
    let low = slaterKZK(0.1, &mut vol);
    assert!(low.0.is_finite() && low.1.is_finite());
    assert_ne!(low.0, low.1);
    assert_ne!(low.0, high.0);
}

#[test]
fn kzk_volume_retains_caller_bits_even_for_special_inputs() {
    for bits in [
        8.0_f64.to_bits(),
        (-8.0_f64).to_bits(),
        0.0_f64.to_bits(),
        (-0.0_f64).to_bits(),
        f64::INFINITY.to_bits(),
        0x7ff8_0000_0000_1357,
        0xfff8_0000_0000_2468,
    ] {
        let mut volume = f64::from_bits(bits);
        let _ = slaterKZK(1.0, &mut volume);
        assert_eq!(volume.to_bits(), bits);
    }
}

#[test]
fn kzk_negative_volume_keeps_the_real_fractional_power() {
    let mut volume = -8.0;
    let result = slaterKZK(1.0, &mut volume);
    assert!(result.0.is_nan());
    assert!(result.1.is_nan());
    assert_eq!(volume, -8.0);
}
