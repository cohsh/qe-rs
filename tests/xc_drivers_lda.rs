use qe_rs::fortran::FChar;
use qe_rs::xc::corr_lda::CorrLdaIndexError;
use qe_rs::xc::dft_setting_params::DftSettingParams;
use qe_rs::xc::qe_drivers_lda_lsda::{XcDriverError, xc_lda, xc_lsda};
use std::error::Error;

fn words(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn all_words<const N: usize>(arrays: &[Vec<f64>; N]) -> Vec<Vec<u64>> {
    arrays.iter().map(|a| words(a)).collect()
}

fn seeded(n: usize) -> Vec<f64> {
    const BITS: [u64; 4] = [
        0x8000_0000_0000_0000,
        0x7ff8_0000_1234_5678,
        0x40a3_5700_0000_0001,
        0x7ff0_0000_0000_4321,
    ];
    (0..n).map(|i| f64::from_bits(BITS[i % 4])).collect()
}

fn close(actual: f64, expected: f64) {
    assert!(actual.is_finite() && expected.is_finite());
    assert!(
        (actual - expected).abs() <= 2e-13 + 2e-13 * expected.abs(),
        "actual={actual:.17e} expected={expected:.17e}"
    );
}

fn assert_positive_zero(values: &[f64]) {
    for value in values {
        assert_eq!(value.to_bits(), 0);
    }
}

fn settings(iexch: i32, icorr: i32) -> DftSettingParams {
    DftSettingParams {
        iexch,
        icorr,
        finite_size_cell_volume: 1000.0,
        ..DftSettingParams::default()
    }
}

fn lda(params: &mut DftSettingParams, rho: &[f64]) -> [Vec<f64>; 4] {
    let n = rho.len();
    let mut output = std::array::from_fn(|_| seeded(n));
    let [ex, ec, vx, vc] = &mut output;
    xc_lda(params, n as i32, rho, ex, ec, vx, vc).unwrap();
    output
}

fn lsda(params: &mut DftSettingParams, rho: &[f64], zeta: &[f64]) -> [Vec<f64>; 4] {
    let n = rho.len();
    let mut output = [seeded(n), seeded(n), seeded(2 * n), seeded(2 * n)];
    let [ex, ec, vx, vc] = &mut output;
    xc_lsda(params, n as i32, rho, zeta, ex, ec, vx, vc).unwrap();
    output
}

// Compare raw state rather than PartialEq, which cannot detect NaN payload
// changes and treats opposite signed zero words as equal.
fn state_bytes(p: &DftSettingParams) -> Vec<u8> {
    let mut result = p.dft.as_bytes().to_vec();
    result.extend(p.is_libxc.map(u8::from));
    result.extend(p.libxc_initialized.map(u8::from));
    result.push(u8::from(p.exx_started));
    result.extend(p.exx_fraction.to_bits().to_le_bytes());
    for value in [p.iexch, p.icorr] {
        result.extend(value.to_le_bytes());
    }
    for value in [p.finite_size_cell_volume, p.rho_threshold_lda] {
        result.extend(value.to_bits().to_le_bytes());
    }
    for value in [p.igcx, p.igcc] {
        result.extend(value.to_le_bytes());
    }
    for value in [p.rho_threshold_gga, p.grho_threshold_gga] {
        result.extend(value.to_bits().to_le_bytes());
    }
    for value in [p.screening_parameter, p.gau_parameter] {
        result.push(u8::from(value.is_some()));
        if let Some(value) = value {
            result.extend(value.to_bits().to_le_bytes());
        }
    }
    for value in [p.imeta, p.imetac] {
        result.extend(value.to_le_bytes());
    }
    for value in [
        p.rho_threshold_mgga,
        p.grho2_threshold_mgga,
        p.tau_threshold_mgga,
    ] {
        result.extend(value.to_bits().to_le_bytes());
    }
    result.extend(
        [
            p.islda,
            p.isgradient,
            p.has_finite_size_correction,
            p.finite_size_cell_volume_set,
            p.ismeta,
            p.ishybrid,
        ]
        .map(u8::from),
    );
    result.extend(p.exx_term.to_le_bytes());
    result.push(u8::from(p.discard_input_dft));
    for value in [p.beeftype, p.beefvdw] {
        result.extend(value.to_le_bytes());
    }
    result
}

fn exotic_settings() -> DftSettingParams {
    DftSettingParams {
        dft: FChar::from_bytes(&[0xff, 0, b'X', b' ', 0x80]),
        is_libxc: [true, false, true, false, true, false],
        libxc_initialized: [false, true, false, true, false, true],
        exx_started: false,
        exx_fraction: f64::from_bits(0x7ff8_0000_0000_1357),
        iexch: 1,
        icorr: 1,
        finite_size_cell_volume: -0.0,
        rho_threshold_lda: 1e-10,
        igcx: i32::MIN,
        igcc: i32::MAX,
        rho_threshold_gga: f64::INFINITY,
        grho_threshold_gga: f64::NEG_INFINITY,
        screening_parameter: None,
        gau_parameter: None,
        imeta: -200,
        imetac: 501,
        rho_threshold_mgga: f64::from_bits(0xfff8_0000_0000_2468),
        grho2_threshold_mgga: -0.0,
        tau_threshold_mgga: f64::from_bits(1),
        islda: true,
        isgradient: true,
        has_finite_size_correction: true,
        finite_size_cell_volume_set: true,
        ismeta: true,
        ishybrid: true,
        exx_term: i32::MIN,
        discard_input_dft: true,
        beeftype: i32::MAX,
        beefvdw: i32::MIN,
    }
}

#[test]
fn all_native_dispatches_complete_at_physical_density() {
    for iexch in 1..=9 {
        for icorr in 1..=14 {
            let mut p = settings(iexch, icorr);
            for output in lda(&mut p, &[0.01, 0.2, 4.0]) {
                assert!(output.iter().all(|v| v.is_finite() && *v <= 0.0));
            }
            for output in lsda(&mut p, &[0.01, 0.2, 4.0], &[-0.3, 0.0, 0.7]) {
                assert!(output.iter().all(|v| v.is_finite() && *v <= 0.0));
            }
        }
    }
}

#[test]
fn exchange_has_energy_per_electron_and_hartree_potential_scaling() {
    let mut p = settings(1, 0);
    let result = lda(&mut p, &[0.125, 1.0, 8.0]);
    close(result[0][1], 2.0 * result[0][0]);
    close(result[0][2], 2.0 * result[0][1]);
    for (&vx, &ex) in result[2].iter().zip(&result[0]) {
        close(vx, 4.0 / 3.0 * ex);
    }
    p.iexch = 2;
    let historical = lda(&mut p, &[0.125, 1.0, 8.0]);
    for field in [0, 2] {
        for ir in 0..3 {
            close(historical[field][ir], 1.5 * result[field][ir]);
        }
    }
}

#[test]
fn absolute_density_is_used_in_both_drivers() {
    let mut p = settings(3, 4);
    let positive = [0.01, 0.5, 5.0];
    let negative = positive.map(|r| -r);
    assert_eq!(
        all_words(&lda(&mut p, &positive)),
        all_words(&lda(&mut p, &negative))
    );
    let zeta = [0.1, -0.4, 0.8];
    assert_eq!(
        all_words(&lsda(&mut p, &positive, &zeta)),
        all_words(&lsda(&mut p, &negative, &zeta))
    );
}

#[test]
fn strict_threshold_overwrites_every_active_field_and_keeps_tail_guards() {
    let threshold: f64 = 0.25;
    let mut p = settings(1, 1);
    p.rho_threshold_lda = threshold;
    let rho = [
        threshold,
        f64::from_bits(threshold.to_bits() + 1),
        -threshold,
        0.0,
        2.0,
    ];
    let mut output: [Vec<f64>; 4] = std::array::from_fn(|_| seeded(8));
    let before = all_words(&output);
    let [ex, ec, vx, vc] = &mut output;
    xc_lda(&mut p, 5, &rho, ex, ec, vx, vc).unwrap();
    for (field, values) in output.iter().enumerate() {
        for ir in [0, 2, 3] {
            assert_eq!(values[ir].to_bits(), 0);
        }
        for ir in [1, 4] {
            assert!(values[ir].is_finite() && values[ir] < 0.0);
        }
        assert_eq!(words(&values[5..]), before[field][5..]);
    }
}

#[test]
fn nan_density_or_nan_threshold_selects_explicit_positive_zero() {
    let mut p = settings(3, 12);
    let rho = [f64::from_bits(0xfff8_0000_0000_1357), 0.0];
    let zeta = [f64::INFINITY, f64::from_bits(0x7ff0_0000_0000_1234)];
    for output in lda(&mut p, &rho) {
        assert_positive_zero(&output);
    }
    for output in lsda(&mut p, &rho, &zeta) {
        assert_positive_zero(&output);
    }
    p.rho_threshold_lda = f64::NAN;
    for output in lsda(&mut p, &[1.0, f64::INFINITY], &zeta) {
        assert_positive_zero(&output);
    }
}

#[test]
fn unsupported_ids_are_source_default_zero_even_at_nonfinite_density() {
    for index in [i32::MIN, -1, 0, 15, i32::MAX] {
        let mut p = settings(index, index);
        p.rho_threshold_lda = -1.0;
        for output in lda(&mut p, &[0.0, f64::INFINITY]) {
            assert_positive_zero(&output);
        }
        for output in lsda(&mut p, &[0.0, f64::INFINITY], &[f64::NAN, 0.5]) {
            assert_positive_zero(&output);
        }
    }
}

#[test]
fn spin_driver_does_not_invent_missing_kzk_or_correlation_branches() {
    for icorr in 5..=11 {
        let mut p = settings(8, icorr);
        p.finite_size_cell_volume = f64::NAN;
        for output in lsda(&mut p, &[0.1, 1.0], &[-0.5, 0.9]) {
            assert_positive_zero(&output);
        }
    }
}

#[test]
fn polarization_clamp_is_local_and_handles_infinities() {
    let mut p = settings(1, 1);
    let zeta = [2.0, -2.0, f64::INFINITY, f64::NEG_INFINITY];
    let before = words(&zeta);
    let result = lsda(&mut p, &[0.2; 4], &zeta);
    let clamped = lsda(&mut p, &[0.2; 4], &[1.0, -1.0, 1.0, -1.0]);
    assert_eq!(all_words(&result), all_words(&clamped));
    assert_eq!(words(&zeta), before);
}

#[test]
fn spin_reversal_swaps_entire_columns_without_interleaving() {
    let mut p = settings(3, 4);
    let rho = [0.02, 0.5, 4.0];
    let zeta = [0.1, -0.3, 0.8];
    let forward = lsda(&mut p, &rho, &zeta);
    let reverse = lsda(&mut p, &rho, &zeta.map(|z| -z));
    for field in [0, 1] {
        for ir in 0..3 {
            close(forward[field][ir], reverse[field][ir]);
        }
    }
    for field in [2, 3] {
        for ir in 0..3 {
            close(forward[field][ir], reverse[field][3 + ir]);
            close(forward[field][3 + ir], reverse[field][ir]);
        }
    }
}

#[test]
fn unpolarized_pz_and_slater_are_consistent_between_drivers() {
    let rho = [0.01, 0.4, 8.0];
    for exchange in [1, 2] {
        let mut p = settings(exchange, 1);
        let plain = lda(&mut p, &rho);
        let spin = lsda(&mut p, &rho, &[0.0; 3]);
        for field in 0..4 {
            for ir in 0..3 {
                close(spin[field][ir], plain[field][ir]);
                if field >= 2 {
                    close(spin[field][3 + ir], plain[field][ir]);
                }
            }
        }
    }
}

#[test]
fn spin_inputs_and_all_output_tails_keep_raw_words() {
    let mut p = settings(1, 1);
    let rho = [0.5, -0.25, 0.0, f64::from_bits(0x7ff8_0000_1357_2468)];
    let zeta = [0.4, -2.0, f64::NAN, f64::from_bits(0x7ff0_0000_0000_4321)];
    let before_rho = words(&rho);
    let before_zeta = words(&zeta);
    let mut output = [seeded(5), seeded(6), seeded(8), seeded(9)];
    let before = all_words(&output);
    let [ex, ec, vx, vc] = &mut output;
    xc_lsda(&mut p, 3, &rho, &zeta, ex, ec, vx, vc).unwrap();
    for (field, values) in output.iter().enumerate() {
        let active = if field < 2 { 3 } else { 6 };
        assert_eq!(words(&values[active..]), before[field][active..]);
    }
    assert_eq!(words(&rho), before_rho);
    assert_eq!(words(&zeta), before_zeta);
}

#[test]
fn all_thirty_state_fields_are_retained_and_unused_state_is_not_evaluated() {
    let mut exotic = exotic_settings();
    let before = state_bytes(&exotic);
    let mut ordinary = settings(1, 1);
    let rho = [0.2, 1.0];
    assert_eq!(
        all_words(&lda(&mut exotic, &rho)),
        all_words(&lda(&mut ordinary, &rho))
    );
    assert_eq!(
        all_words(&lsda(&mut exotic, &rho, &[0.3, -0.8])),
        all_words(&lsda(&mut ordinary, &rho, &[0.3, -0.8]))
    );
    assert_eq!(state_bytes(&exotic), before);
    assert!(exotic.screening_parameter.is_none() && exotic.gau_parameter.is_none());
}

#[test]
fn hybrid_fraction_is_ignored_until_exact_exchange_has_started() {
    for iexch in [4, 5, 6, 7, 9] {
        let mut p = settings(iexch, 1);
        p.exx_fraction = f64::from_bits(0xfff8_0000_0000_2468);
        let mut slater = settings(1, 1);
        assert_eq!(
            all_words(&lda(&mut p, &[0.3])),
            all_words(&lda(&mut slater, &[0.3]))
        );
        assert_eq!(
            all_words(&lsda(&mut p, &[0.3], &[-0.7])),
            all_words(&lsda(&mut slater, &[0.3], &[-0.7]))
        );
    }
}

#[test]
fn active_hybrid_scaling_keeps_computed_signed_zero() {
    for iexch in [6, 7, 9] {
        let mut p = settings(iexch, 0);
        p.exx_started = true;
        p.exx_fraction = 1.0;
        for result in [lda(&mut p, &[0.3]), lsda(&mut p, &[0.3], &[0.2])] {
            for field in [0, 2] {
                for value in &result[field] {
                    assert_eq!(value.to_bits(), (-0.0_f64).to_bits());
                }
            }
            assert_positive_zero(&result[1]);
            assert_positive_zero(&result[3]);
        }
        p.exx_fraction = 0.25;
        let scaled = lda(&mut p, &[0.3]);
        p.exx_started = false;
        let base = lda(&mut p, &[0.3]);
        close(scaled[0][0], 0.75 * base[0][0]);
        close(scaled[2][0], 0.75 * base[2][0]);
    }
}

#[test]
fn hf_assigned_zero_and_hybrid_infinity_times_zero_remain_distinct() {
    for iexch in [4, 5] {
        let mut p = settings(iexch, 0);
        p.exx_started = true;
        for output in lda(&mut p, &[f64::INFINITY]) {
            assert_positive_zero(&output);
        }
        for output in lsda(&mut p, &[f64::INFINITY], &[0.5]) {
            assert_positive_zero(&output);
        }
    }
    let mut p = settings(6, 0);
    p.exx_started = true;
    p.exx_fraction = 1.0;
    let result = lda(&mut p, &[f64::INFINITY]);
    assert!(result[0][0].is_nan() && result[2][0].is_nan());
}

#[test]
fn correlation_blends_stay_between_their_finite_components() {
    let rho = [0.01, 0.5, 10.0];
    let zeta = [-0.3, 0.0, 0.7];
    for (mixed, first) in [(12, 2), (13, 11), (14, 11)] {
        let mut p = settings(0, first);
        let a = lda(&mut p, &rho);
        p.icorr = 3;
        let b = lda(&mut p, &rho);
        p.icorr = mixed;
        let blend = lda(&mut p, &rho);
        for field in [1, 3] {
            for ir in 0..3 {
                assert!(blend[field][ir] > a[field][ir].min(b[field][ir]));
                assert!(blend[field][ir] < a[field][ir].max(b[field][ir]));
            }
        }
    }
    let mut p = settings(0, 2);
    let a = lsda(&mut p, &rho, &zeta);
    p.icorr = 3;
    let b = lsda(&mut p, &rho, &zeta);
    p.icorr = 12;
    let blend = lsda(&mut p, &rho, &zeta);
    for field in [1, 3] {
        for ir in 0..blend[field].len() {
            assert!(blend[field][ir] > a[field][ir].min(b[field][ir]));
            assert!(blend[field][ir] < a[field][ir].max(b[field][ir]));
        }
    }
}

#[test]
fn negative_threshold_does_not_add_a_positive_density_guard() {
    let mut p = settings(1, 0);
    p.rho_threshold_lda = -1.0;
    let result = lda(&mut p, &[0.0, -0.0]);
    for field in [0, 2] {
        assert_eq!(words(&result[field]), vec![(-0.0_f64).to_bits(); 2]);
    }
}

#[test]
fn zero_and_negative_lengths_are_empty_without_output_or_state_changes() {
    for length in [i32::MIN, -2, -1, 0] {
        let mut p = exotic_settings();
        p.rho_threshold_lda = f64::NAN;
        let before_state = state_bytes(&p);
        let mut output: [Vec<f64>; 4] = std::array::from_fn(|_| seeded(5));
        let before = all_words(&output);
        let [ex, ec, vx, vc] = &mut output;
        xc_lda(&mut p, length, &[], ex, ec, vx, vc).unwrap();
        let [ex, ec, vx, vc] = &mut output;
        xc_lsda(&mut p, length, &[], &[], ex, ec, vx, vc).unwrap();
        assert_eq!(all_words(&output), before);
        assert_eq!(state_bytes(&p), before_state);
    }
}

#[test]
fn lda_checks_each_shape_before_any_output_or_state_change() {
    let names = ["rho_in", "ex_out", "ec_out", "vx_out", "vc_out"];
    for (short, argument) in names.into_iter().enumerate() {
        let mut p = exotic_settings();
        let before_state = state_bytes(&p);
        let mut arrays: [Vec<f64>; 5] = std::array::from_fn(|_| seeded(3));
        arrays[short].truncate(2);
        let before = all_words(&arrays);
        let [rho, ex, ec, vx, vc] = &mut arrays;
        assert_eq!(
            xc_lda(&mut p, 3, rho, ex, ec, vx, vc),
            Err(XcDriverError::TooShort {
                routine: "xc_lda",
                argument,
                required: 3,
                actual: 2,
            })
        );
        assert_eq!(all_words(&arrays), before);
        assert_eq!(state_bytes(&p), before_state);
    }
}

#[test]
fn lsda_checks_spin_extents_before_any_output_or_state_change() {
    let names = ["rho_in", "zeta_in", "ex_out", "ec_out", "vx_out", "vc_out"];
    for (short, argument) in names.into_iter().enumerate() {
        let mut p = exotic_settings();
        let before_state = state_bytes(&p);
        let mut arrays = [
            seeded(3),
            seeded(3),
            seeded(3),
            seeded(3),
            seeded(6),
            seeded(6),
        ];
        let required = if short < 4 { 3 } else { 6 };
        arrays[short].truncate(required - 1);
        let before = all_words(&arrays);
        let [rho, zeta, ex, ec, vx, vc] = &mut arrays;
        assert_eq!(
            xc_lsda(&mut p, 3, rho, zeta, ex, ec, vx, vc),
            Err(XcDriverError::TooShort {
                routine: "xc_lsda",
                argument,
                required,
                actual: required - 1,
            })
        );
        assert_eq!(all_words(&arrays), before);
        assert_eq!(state_bytes(&p), before_state);
    }
}

#[test]
fn multiple_short_outputs_follow_dummy_order_not_declaration_order() {
    let mut p = exotic_settings();
    let before_state = state_bytes(&p);
    let rho = seeded(3);
    let zeta = seeded(3);
    let mut output = [seeded(3), seeded(2), seeded(1), seeded(0)];
    let before = all_words(&output);
    let [ex, ec, vx, vc] = &mut output;
    let result = xc_lda(&mut p, 3, &rho, ex, ec, vx, vc);
    assert!(matches!(
        result,
        Err(XcDriverError::TooShort {
            argument: "ec_out",
            ..
        })
    ));
    let [ex, ec, vx, vc] = &mut output;
    let result = xc_lsda(&mut p, 3, &rho, &zeta, ex, ec, vx, vc);
    assert!(matches!(
        result,
        Err(XcDriverError::TooShort {
            argument: "ec_out",
            ..
        })
    ));
    assert_eq!(all_words(&output), before);
    assert_eq!(state_bytes(&p), before_state);
}

#[test]
fn maximum_length_reports_first_short_shape_without_extent_overflow() {
    let mut p = exotic_settings();
    let before_state = state_bytes(&p);
    let error = xc_lsda(
        &mut p,
        i32::MAX,
        &[],
        &[],
        &mut [],
        &mut [],
        &mut [],
        &mut [],
    );
    assert_eq!(
        error,
        Err(XcDriverError::TooShort {
            routine: "xc_lsda",
            argument: "rho_in",
            required: i32::MAX as usize,
            actual: 0,
        })
    );
    assert_eq!(state_bytes(&p), before_state);
}

#[test]
fn kzk_preserves_volume_bits_and_does_not_set_configuration_flags() {
    for bits in [
        1000.0_f64.to_bits(),
        0,
        (-0.0_f64).to_bits(),
        (-1.0_f64).to_bits(),
        f64::INFINITY.to_bits(),
        0x7ff8_0000_0000_1357,
    ] {
        let mut p = exotic_settings();
        p.iexch = 8;
        p.icorr = 10;
        p.finite_size_cell_volume = f64::from_bits(bits);
        p.finite_size_cell_volume_set = false;
        p.has_finite_size_correction = false;
        let before = state_bytes(&p);
        let _ = lda(&mut p, &[0.2, 2.0]);
        assert_eq!(state_bytes(&p), before);
    }
}

#[test]
fn safety_errors_keep_structured_shape_and_nested_index_information() {
    let shape = XcDriverError::TooShort {
        routine: "xc_lsda",
        argument: "vc_out",
        required: 6,
        actual: 5,
    };
    assert_eq!(
        shape.to_string(),
        "Rust shape error in xc_lsda: vc_out requires 6 elements, got 5"
    );
    assert!(shape.source().is_none());
    let index = CorrLdaIndexError {
        routine: "pz",
        argument: "iflag",
        value: i32::MIN,
        lower: 1,
        upper: 2,
    };
    let nested = XcDriverError::from(index.clone());
    assert_eq!(nested, XcDriverError::Correlation(index.clone()));
    assert_eq!(nested.to_string(), index.to_string());
    assert_eq!(nested.source().unwrap().to_string(), index.to_string());
}
