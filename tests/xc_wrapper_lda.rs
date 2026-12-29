use qe_rs::fortran::FChar;
use qe_rs::xc::dft_setting_params::DftSettingParams;
use qe_rs::xc::qe_drivers_lda_lsda::{XcDriverError, xc_lda, xc_lsda};
use qe_rs::xc::wrapper_lda::{XcOutputDefinition, XcWrapperError, xc, xc_};
use std::error::Error;

fn seeded(n: usize) -> Vec<f64> {
    const WORDS: [u64; 4] = [
        0x40a3_5700_0000_0001,
        0x8000_0000_0000_0000,
        0x7ff8_0000_1234_5678,
        0x7ff0_0000_0000_4321,
    ];
    (0..n).map(|i| f64::from_bits(WORDS[i % 4])).collect()
}

fn words(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

fn output_words(output: &[Vec<f64>; 4]) -> [Vec<u64>; 4] {
    std::array::from_fn(|i| words(&output[i]))
}

fn output(n: usize, svd: usize, tail: usize) -> [Vec<f64>; 4] {
    [
        seeded(n + tail),
        seeded(n + tail),
        seeded(n * svd + tail),
        seeded(n * svd + tail),
    ]
}

fn settings() -> DftSettingParams {
    DftSettingParams {
        iexch: 1,
        icorr: 4,
        finite_size_cell_volume: 1000.0,
        finite_size_cell_volume_set: true,
        ..DftSettingParams::default()
    }
}

fn run(
    p: &mut DftSettingParams,
    length: i32,
    srd: i32,
    svd: i32,
    rho: &[f64],
    out: &mut [Vec<f64>; 4],
) -> Result<XcOutputDefinition, XcWrapperError> {
    let [ex, ec, vx, vc] = out;
    xc_(p, length, srd, svd, rho, ex, ec, vx, vc)
}

fn native_lda(p: &mut DftSettingParams, rho: &[f64]) -> [Vec<f64>; 4] {
    let mut out = output(rho.len(), 1, 0);
    let [ex, ec, vx, vc] = &mut out;
    xc_lda(p, rho.len() as i32, rho, ex, ec, vx, vc).unwrap();
    out
}

fn native_spin(p: &mut DftSettingParams, rho: &[f64], zeta: &[f64]) -> [Vec<f64>; 4] {
    let mut out = output(rho.len(), 2, 0);
    let [ex, ec, vx, vc] = &mut out;
    xc_lsda(p, rho.len() as i32, rho, zeta, ex, ec, vx, vc).unwrap();
    out
}

// Serialize all source mutable fields explicitly: PartialEq hides signed-zero
// changes and cannot compare retained NaN payloads or optional NaN values.
fn state_bytes(p: &DftSettingParams) -> Vec<u8> {
    let mut bytes = p.dft.as_bytes().to_vec();
    bytes.extend(p.is_libxc.map(u8::from));
    bytes.extend(p.libxc_initialized.map(u8::from));
    bytes.push(u8::from(p.exx_started));
    bytes.extend(p.exx_fraction.to_bits().to_le_bytes());
    for x in [p.iexch, p.icorr] {
        bytes.extend(x.to_le_bytes());
    }
    for x in [p.finite_size_cell_volume, p.rho_threshold_lda] {
        bytes.extend(x.to_bits().to_le_bytes());
    }
    for x in [p.igcx, p.igcc] {
        bytes.extend(x.to_le_bytes());
    }
    for x in [p.rho_threshold_gga, p.grho_threshold_gga] {
        bytes.extend(x.to_bits().to_le_bytes());
    }
    for x in [p.screening_parameter, p.gau_parameter] {
        bytes.push(u8::from(x.is_some()));
        if let Some(x) = x {
            bytes.extend(x.to_bits().to_le_bytes());
        }
    }
    for x in [p.imeta, p.imetac] {
        bytes.extend(x.to_le_bytes());
    }
    for x in [
        p.rho_threshold_mgga,
        p.grho2_threshold_mgga,
        p.tau_threshold_mgga,
    ] {
        bytes.extend(x.to_bits().to_le_bytes());
    }
    bytes.extend(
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
    bytes.extend(p.exx_term.to_le_bytes());
    bytes.push(u8::from(p.discard_input_dft));
    for x in [p.beeftype, p.beefvdw] {
        bytes.extend(x.to_le_bytes());
    }
    bytes
}

#[test]
fn lda_forwards_density_without_unit_or_energy_density_conversion() {
    let rho = [0.125, -1.0, 8.0];
    let mut p = settings();
    let expected = native_lda(&mut p.clone(), &rho);
    let mut actual = output(3, 1, 0);
    let definition = run(&mut p, 3, 1, 1, &rho, &mut actual).unwrap();
    assert_eq!(output_words(&actual), output_words(&expected));
    assert!(definition.native_evaluated && definition.source_execution_is_defined());
    assert_eq!(definition.assigned_potential_columns, 1);
}

#[test]
fn srd_two_is_total_and_signed_magnetization_in_column_major_order() {
    let rho = [1.0, 2.0, -0.25, 1.0];
    let mut p = settings();
    let expected = native_spin(&mut p.clone(), &[1.0, 2.0], &[-0.25, 0.5]);
    let mut actual = output(2, 2, 0);
    run(&mut p, 2, 2, 2, &rho, &mut actual).unwrap();
    assert_eq!(output_words(&actual), output_words(&expected));
    assert_ne!(actual[2][0].to_bits(), actual[2][2].to_bits());
}

#[test]
fn negative_total_uses_absolute_denominator_without_absolutizing_magnetization() {
    let rho = [-1.0, 1.0, 0.25, -0.25];
    let mut p = settings();
    let expected = native_spin(&mut p.clone(), &[-1.0, 1.0], &[0.25, -0.25]);
    let mut actual = output(2, 2, 0);
    run(&mut p, 2, 2, 2, &rho, &mut actual).unwrap();
    assert_eq!(output_words(&actual), output_words(&expected));
}

#[test]
fn srd_four_norm_produces_two_up_down_potentials_without_vector_rotation() {
    let rho = [10.0, 10.0, 3.0, -3.0, 4.0, -4.0, 0.0, -0.0];
    let mut p = settings();
    let expected = native_spin(&mut p.clone(), &[10.0, 10.0], &[0.5, 0.5]);
    let mut actual = output(2, 2, 0);
    let definition = run(&mut p, 2, 4, 2, &rho, &mut actual).unwrap();
    assert_eq!(output_words(&actual), output_words(&expected));
    assert_eq!(definition.assigned_potential_columns, 2);
}

#[test]
fn source_norm_square_overflow_is_not_replaced_by_a_scaled_norm() {
    let rho = [1e300, 1e200, 0.0, 0.0];
    let mut p = settings();
    let expected = native_spin(&mut p.clone(), &[1e300], &[1.0]);
    let alternative = native_spin(&mut p.clone(), &[1e300], &[0.0]);
    let mut actual = output(1, 2, 0);
    run(&mut p, 1, 4, 2, &rho, &mut actual).unwrap();
    assert_eq!(output_words(&actual), output_words(&expected));
    assert_ne!(actual[0][0].to_bits(), alternative[0][0].to_bits());
}

#[test]
fn source_norm_square_underflow_is_not_stabilized() {
    let rho = [1e-200, 1e-200, 0.0, 0.0];
    let mut p = settings();
    p.rho_threshold_lda = 0.0;
    let expected = native_spin(&mut p.clone(), &[1e-200], &[0.0]);
    let alternative = native_spin(&mut p.clone(), &[1e-200], &[1.0]);
    let mut actual = output(1, 2, 0);
    run(&mut p, 1, 4, 2, &rho, &mut actual).unwrap();
    assert_eq!(output_words(&actual), output_words(&expected));
    assert_ne!(actual[0][0].to_bits(), alternative[0][0].to_bits());
}

#[test]
fn strict_threshold_and_nan_density_record_every_unassigned_zeta_extension() {
    let mut p = settings();
    let threshold = p.rho_threshold_lda;
    let above = f64::from_bits(threshold.to_bits() + 1);
    let rho = [
        0.0,
        threshold,
        above,
        f64::from_bits(0x7ff8_0000_1234_5678),
        0.1,
        0.1,
        0.0,
        0.1,
    ];
    let initial = words(&rho);
    let mut out = output(4, 2, 0);
    let definition = run(&mut p, 4, 2, 2, &rho, &mut out).unwrap();
    assert_eq!(definition.source_unassigned_zeta_indices, [0, 1, 3]);
    assert!(definition.safe_zeta_zero_extension);
    assert!(!definition.source_execution_is_defined());
    assert_eq!(words(&rho), initial);
    for point in [0, 1, 3] {
        for energy in &out[..2] {
            assert_eq!(energy[point].to_bits(), 0);
        }
        for potential in &out[2..] {
            assert_eq!(potential[point].to_bits(), 0);
            assert_eq!(potential[4 + point].to_bits(), 0);
        }
    }
    assert!(definition.energy_is_defined(2));
}

#[test]
fn nan_threshold_extends_every_spin_point_without_clamping_the_input() {
    let mut p = settings();
    p.rho_threshold_lda = f64::from_bits(0x7ff8_0000_1357_2468);
    let mut out = output(2, 2, 0);
    let definition = run(&mut p, 2, 4, 2, &[1.0; 8], &mut out).unwrap();
    assert_eq!(definition.source_unassigned_zeta_indices, [0, 1]);
    assert!(output_words(&out).iter().flatten().all(|word| *word == 0));
    assert_eq!(p.rho_threshold_lda.to_bits(), 0x7ff8_0000_1357_2468);
}

#[test]
fn negative_threshold_assigns_zero_density_zeta_arithmetic_without_a_hole() {
    let mut p = settings();
    p.rho_threshold_lda = -1.0;
    p.iexch = 0;
    p.icorr = 0;
    let mut out = output(1, 2, 0);
    let definition = run(&mut p, 1, 2, 2, &[0.0, 0.0], &mut out).unwrap();
    assert!(definition.source_unassigned_zeta_indices.is_empty());
    assert!(definition.source_execution_is_defined());
    assert!(output_words(&out).iter().flatten().all(|word| *word == 0));
}

#[test]
fn source_unassigned_declared_columns_and_true_tails_keep_distinct_masks() {
    for (srd, svd, rho, columns) in [
        (1, 4, vec![1.0, 2.0], 1),
        (2, 3, vec![1.0, 2.0, 0.25, -0.5], 2),
        (4, 4, vec![1.0, 2.0, 0.25, 0.5, 0.0, 0.0, 0.0, 0.0], 2),
    ] {
        let mut p = settings();
        let mut out = output(2, svd as usize, 3);
        let before = output_words(&out);
        let definition = run(&mut p, 2, srd, svd, &rho, &mut out).unwrap();
        assert_eq!(definition.energy_extent(), 2);
        assert_eq!(definition.potential_extent(), 2 * svd as usize);
        assert_eq!(definition.assigned_potential_columns, columns);
        for i in 0..(2 * svd as usize + 3) {
            assert_eq!(definition.potential_is_defined(i), i < 2 * columns);
        }
        for (actual, old) in out[..2].iter().zip(&before[..2]) {
            assert_eq!(words(&actual[2..]), old[2..]);
        }
        for (actual, old) in out[2..].iter().zip(&before[2..]) {
            assert_eq!(words(&actual[2 * columns..]), old[2 * columns..]);
        }
        assert!(definition.energy_is_defined(1));
        assert!(!definition.energy_is_defined(2));
        assert!(!definition.energy_is_defined(usize::MAX));
        assert!(!definition.potential_is_defined(usize::MAX));
    }
}

#[test]
fn both_libxc_flags_skip_native_select_kzk_and_all_output_assignments() {
    for srd in [-1, 0, 1, 2, 3, 4] {
        let mut p = settings();
        p.is_libxc[..2].fill(true);
        p.iexch = 8;
        p.icorr = 10;
        p.finite_size_cell_volume_set = false;
        let rho = seeded(2 * srd.max(0) as usize);
        let mut out = output(2, 0, 3);
        let before = output_words(&out);
        let definition = run(&mut p, 2, srd, 0, &rho, &mut out).unwrap();
        assert_eq!(output_words(&out), before);
        assert!(!definition.native_evaluated);
        assert_eq!(definition.assigned_potential_columns, 0);
        assert!(!definition.energy_is_defined(0));
        assert!(!definition.potential_is_defined(0));
        assert!(definition.source_execution_is_defined());
    }
}

#[test]
fn mixed_flags_still_evaluate_both_native_terms() {
    for flags in [[true, false], [false, true]] {
        let mut p = settings();
        p.is_libxc[..2].copy_from_slice(&flags);
        let expected = native_lda(&mut p.clone(), &[1.0]);
        let mut out = output(1, 1, 0);
        let definition = run(&mut p, 1, 1, 1, &[1.0], &mut out).unwrap();
        assert_eq!(output_words(&out), output_words(&expected));
        assert!(out[0][0] < 0.0 && out[1][0] < 0.0);
        assert!(definition.native_evaluated);
    }
}

#[test]
fn a_flagged_kzk_term_suppresses_its_guard_but_is_evaluated_natively() {
    for (iexch, icorr, flags) in [(8, 4, [true, false]), (1, 10, [false, true])] {
        let mut p = settings();
        p.iexch = iexch;
        p.icorr = icorr;
        p.is_libxc[..2].copy_from_slice(&flags);
        p.finite_size_cell_volume_set = false;
        let expected = native_lda(&mut p.clone(), &[1.0]);
        let mut out = output(1, 1, 0);
        run(&mut p, 1, 1, 1, &[1.0], &mut out).unwrap();
        assert_eq!(output_words(&out), output_words(&expected));
    }
}

#[test]
fn kzk_guard_checks_set_boolean_without_repairing_the_volume() {
    let mut p = settings();
    p.iexch = 8;
    p.finite_size_cell_volume = -1.0;
    let expected = native_lda(&mut p.clone(), &[1.0]);
    let mut out = output(1, 1, 0);
    run(&mut p, 1, 1, 1, &[1.0], &mut out).unwrap();
    assert_eq!(output_words(&out), output_words(&expected));
    assert_eq!(p.finite_size_cell_volume.to_bits(), (-1.0_f64).to_bits());
}

#[test]
fn kzk_guard_is_srd_one_only() {
    for (srd, rho) in [(2, vec![1.0, 0.5]), (4, vec![1.0, 0.5, 0.0, 0.0])] {
        let mut p = settings();
        p.iexch = 8;
        p.icorr = 10;
        p.finite_size_cell_volume_set = false;
        let mut out = output(1, 2, 0);
        run(&mut p, 1, srd, 2, &rho, &mut out).unwrap();
        assert!(output_words(&out).iter().flatten().all(|word| *word == 0));
    }
}

#[test]
fn kzk_stop_precedes_insufficient_svd_even_for_empty_length() {
    for length in [0, -1, i32::MIN] {
        let mut p = settings();
        p.iexch = 8;
        p.finite_size_cell_volume_set = false;
        let mut out = output(0, 0, 3);
        let before = output_words(&out);
        let old_state = state_bytes(&p);
        let error = run(&mut p, length, 1, 0, &[], &mut out).unwrap_err();
        let XcWrapperError::Stop(stop) = error else {
            panic!("expected original STOP");
        };
        assert_eq!(stop.routine, b"XC");
        assert_eq!(
            stop.message,
            b"finite size corrected exchange used w/o initialization"
        );
        assert_eq!(stop.code, 1);
        assert_eq!(output_words(&out), before);
        assert_eq!(state_bytes(&p), old_state);
    }
}

#[test]
fn invalid_srd_has_source_code_two_stop_at_nonpositive_length() {
    for srd in [i32::MIN, -1, 0, 3, i32::MAX] {
        let mut p = settings();
        let mut out = output(0, 0, 3);
        let before = output_words(&out);
        let error = run(&mut p, 0, srd, 0, &[], &mut out).unwrap_err();
        let XcWrapperError::Stop(stop) = error else {
            panic!("expected original STOP");
        };
        assert_eq!(stop.routine, b"xc_LDA");
        assert_eq!(stop.message, b"Wrong ns input");
        assert_eq!(stop.code, 2);
        assert_eq!(output_words(&out), before);
    }
}

#[test]
fn empty_lsda_whole_arrays_accept_zero_negative_and_single_potential_columns() {
    for length in [0, -1, i32::MIN] {
        for srd in [2, 4] {
            for svd in [i32::MIN, -1, 0, 1, 2, 3] {
                let mut p = settings();
                let mut out = output(0, 0, 3);
                let before = output_words(&out);
                let definition = run(&mut p, length, srd, svd, &[], &mut out).unwrap();
                assert!(definition.native_evaluated);
                assert_eq!(definition.assigned_potential_columns, 2);
                assert_eq!(definition.energy_extent(), 0);
                assert_eq!(definition.potential_extent(), 0);
                assert!(!definition.energy_is_defined(0));
                assert!(!definition.potential_is_defined(0));
                assert!(definition.source_unassigned_zeta_indices.is_empty());
                assert_eq!(output_words(&out), before);
            }
        }
    }
}

#[test]
fn empty_lda_column_selection_retains_the_documented_rust_safety_boundary() {
    for length in [0, -1, i32::MIN] {
        for svd in [0, -1] {
            let mut p = settings();
            let mut out = output(0, 0, 3);
            let before = output_words(&out);
            assert_eq!(
                run(&mut p, length, 1, svd, &[], &mut out),
                Err(XcWrapperError::NativePotentialDimension {
                    minimum: 1,
                    actual: svd,
                })
            );
            assert_eq!(output_words(&out), before);
        }
    }
}

#[test]
fn positive_spin_length_requires_two_native_potential_columns() {
    let mut p = settings();
    let mut out = output(1, 1, 0);
    let before = output_words(&out);
    assert_eq!(
        run(&mut p, 1, 2, 1, &[1.0, 0.5], &mut out),
        Err(XcWrapperError::NativePotentialDimension {
            minimum: 2,
            actual: 1,
        })
    );
    assert_eq!(output_words(&out), before);
}

#[test]
fn all_full_dummy_sizes_are_checked_in_order_before_source_stop_or_writes() {
    for first_short in 0..5 {
        let mut p = settings();
        p.iexch = 8;
        p.finite_size_cell_volume_set = false;
        let old_state = state_bytes(&p);
        let required = [2, 2, 2, 8, 8];
        let mut actual = required;
        for size in &mut actual[first_short..] {
            *size -= 1;
        }
        let rho = seeded(actual[0]);
        let initial_rho = words(&rho);
        let mut out = std::array::from_fn(|i| seeded(actual[i + 1]));
        let before = output_words(&out);
        assert_eq!(
            run(&mut p, 2, 1, 4, &rho, &mut out),
            Err(XcWrapperError::TooShort {
                argument: ["rho_in", "ex_out", "ec_out", "vx_out", "vc_out"][first_short],
                required: required[first_short],
                actual: actual[first_short],
            })
        );
        assert_eq!(output_words(&out), before);
        assert_eq!(state_bytes(&p), old_state);
        assert_eq!(words(&rho), initial_rho);
    }
}

#[test]
fn checked_extents_fail_before_allocation_for_impossible_backing() {
    let mut p = settings();
    let mut out = output(0, 0, 0);
    let error = run(&mut p, i32::MAX, 4, 2, &[], &mut out).unwrap_err();
    if usize::BITS == 32 {
        assert_eq!(
            error,
            XcWrapperError::ExtentOverflow {
                argument: "rho_in",
                rows: i32::MAX as usize,
                columns: 4,
            }
        );
    } else {
        assert_eq!(
            error,
            XcWrapperError::TooShort {
                argument: "rho_in",
                required: (i32::MAX as usize).checked_mul(4).unwrap(),
                actual: 0,
            }
        );
    }
}

#[test]
fn optional_absent_false_true_and_direct_have_identical_cpu_results() {
    let rho = [1.0, 2.0, 0.25, -0.5];
    let mut expected = output(2, 3, 3);
    let definition = run(&mut settings(), 2, 2, 3, &rho, &mut expected).unwrap();
    for optional in [None, Some(false), Some(true)] {
        let mut actual = output(2, 3, 3);
        let [ex, ec, vx, vc] = &mut actual;
        let observed = xc(&mut settings(), 2, 2, 3, &rho, ex, ec, vx, vc, optional).unwrap();
        assert_eq!(observed, definition);
        assert_eq!(output_words(&actual), output_words(&expected));
    }
}

#[test]
fn all_thirty_fields_retain_raw_bits_including_inactive_poisoned_state() {
    let mut p = DftSettingParams {
        dft: FChar::from_bytes(&std::array::from_fn::<_, 32, _>(|i| i as u8)),
        is_libxc: [true, false, true, false, true, false],
        libxc_initialized: [false, true, false, true, false, true],
        exx_started: false,
        exx_fraction: f64::from_bits(0x7ff8_0000_0000_1357),
        iexch: 1,
        icorr: 4,
        finite_size_cell_volume: -0.0,
        rho_threshold_lda: 1e-10,
        igcx: i32::MIN,
        igcc: i32::MAX,
        rho_threshold_gga: f64::INFINITY,
        grho_threshold_gga: f64::NEG_INFINITY,
        screening_parameter: None,
        gau_parameter: None,
        imeta: -22,
        imetac: 77,
        rho_threshold_mgga: f64::from_bits(0xfff8_0000_0000_2468),
        grho2_threshold_mgga: -0.0,
        tau_threshold_mgga: f64::from_bits(1),
        islda: true,
        isgradient: true,
        has_finite_size_correction: false,
        finite_size_cell_volume_set: false,
        ismeta: true,
        ishybrid: true,
        exx_term: i32::MAX,
        discard_input_dft: true,
        beeftype: i32::MIN,
        beefvdw: i32::MAX,
    };
    let before = state_bytes(&p);
    let rho = [
        1.0,
        -1.0,
        0.25,
        -0.25,
        f64::from_bits(0x7ff8_0000_2468_1357),
    ];
    let old_rho = words(&rho);
    let mut out = output(2, 3, 2);
    run(&mut p, 2, 2, 3, &rho, &mut out).unwrap();
    assert_eq!(state_bytes(&p), before);
    assert_eq!(words(&rho), old_rho);
    // Optional Rust values likewise remain untouched; this adds no original
    // numerical value or original definedness claim for these source fields.
    p.screening_parameter = Some(f64::from_bits(0x7ff8_0000_0000_1234));
    p.gau_parameter = Some(-0.0);
    let before = state_bytes(&p);
    run(&mut p, 2, 2, 3, &rho, &mut out).unwrap();
    assert_eq!(state_bytes(&p), before);
}

#[test]
fn error_display_and_nested_sources_distinguish_safety_from_original_stop() {
    let error = XcWrapperError::TooShort {
        argument: "rho_in",
        required: 3,
        actual: 2,
    };
    assert!(
        error
            .to_string()
            .contains("rho_in requires 3 elements, got 2")
    );
    assert!(error.source().is_none());
    let mut p = settings();
    let mut out = output(0, 0, 0);
    let error = run(&mut p, 0, 3, 0, &[], &mut out).unwrap_err();
    assert!(error.to_string().contains("STOP 1: error code 2"));
    assert!(error.source().is_some());
    let driver = XcWrapperError::from(XcDriverError::TooShort {
        routine: "xc_lsda",
        argument: "zeta_in",
        required: 1,
        actual: 0,
    });
    assert!(driver.to_string().contains("zeta_in"));
    assert!(driver.source().is_some());
}
