// Rust-only test/helper names have no upstream Fortran declarations.
use qe_rs::fortran::FChar;
use qe_rs::xc::dft_setting_params::DftSettingParams;
use qe_rs::xc::qe_drivers_d_lda_lsda::{XcDerivativeError, dmxc_lda, dmxc_lsda, dmxc_nc};
use std::error::Error;

type Derivative =
    fn(&mut DftSettingParams, i32, &[f64], &mut [f64]) -> Result<(), XcDerivativeError>;

const ROUTINES: [(&str, usize, i32, Derivative); 3] = [
    ("dmxc_lda", 1, 2, dmxc_lda),
    ("dmxc_lsda", 2, 4, dmxc_lsda),
    ("dmxc_nc", 4, 5, dmxc_nc),
];

fn seeded(n: usize) -> Vec<f64> {
    const RAW: [u64; 4] = [
        0x40a3_5700_0000_0001,
        0x8000_0000_0000_0000,
        0x7ff8_0000_1234_5678,
        0x7ff0_0000_0000_4321,
    ];
    (0..n).map(|i| f64::from_bits(RAW[i % 4])).collect()
}

fn words(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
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

fn sentinels() -> DftSettingParams {
    let nan = f64::from_bits(0x7ff8_1234_0000_4321);
    DftSettingParams {
        dft: FChar::from("raw state sentinel"),
        is_libxc: [false, false, true, false, true, false],
        libxc_initialized: [true, false, true, true, false, true],
        exx_started: true,
        exx_fraction: nan,
        finite_size_cell_volume: nan,
        igcx: i32::MIN,
        igcc: i32::MAX,
        rho_threshold_gga: -0.0,
        grho_threshold_gga: nan,
        screening_parameter: Some(nan),
        gau_parameter: None,
        imeta: 29,
        imetac: -99,
        rho_threshold_mgga: nan,
        grho2_threshold_mgga: -0.0,
        tau_threshold_mgga: nan,
        islda: true,
        isgradient: true,
        has_finite_size_correction: true,
        ismeta: true,
        ishybrid: true,
        exx_term: -7,
        discard_input_dft: true,
        beeftype: 11,
        beefvdw: -13,
        ..settings()
    }
}

// All30 fields, with f64 bits and Option tags; PartialEq cannot check NaNs
// or distinguish retained positive/negative zeros.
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

fn flat(rows: &[Vec<f64>]) -> Vec<f64> {
    (0..rows[0].len())
        .flat_map(|column| rows.iter().map(move |row| row[column]))
        .collect()
}

fn batch_matches_points(run: Derivative, p: &DftSettingParams, rows: &[Vec<f64>]) {
    let n = rows.len();
    let s = rows[0].len();
    let mut rho = flat(rows);
    rho.extend(seeded(3));
    let before_rho = words(&rho);
    let mut actual = seeded(n * s * s + 3);
    let tail = words(&actual[n * s * s..]);
    let mut params = p.clone();
    let before_state = state_bytes(&params);
    run(&mut params, n as i32, &rho, &mut actual).unwrap();
    assert_eq!(words(&rho), before_rho);
    assert_eq!(state_bytes(&params), before_state);
    assert_eq!(words(&actual[n * s * s..]), tail);
    for (point, row) in rows.iter().enumerate() {
        let mut one = seeded(s * s + 3);
        run(&mut p.clone(), 1, row, &mut one).unwrap();
        for component in 0..s * s {
            assert_eq!(
                actual[point + n * component].to_bits(),
                one[component].to_bits(),
                "point {point}, stored component {component}"
            );
        }
    }
}

#[test]
fn lda_analytic_batch_has_selective_zeros_and_preserves_sign_and_guards() {
    let p = DftSettingParams {
        iexch: 1,
        icorr: 1,
        ..settings()
    };
    batch_matches_points(
        dmxc_lda,
        &p,
        &[vec![0.125], vec![0.0], vec![-1e-30], vec![-2.0]],
    );
}

#[test]
fn lda_numeric_batch_handles_signed_density_and_low_density_independently() {
    batch_matches_points(
        dmxc_lda,
        &settings(),
        &[vec![0.125], vec![0.0], vec![-2.0], vec![1e-31]],
    );
}

#[test]
fn lsda_analytic_point_first_batch_keeps_skip_and_copy_paths_separate() {
    let p = DftSettingParams {
        iexch: 1,
        icorr: 1,
        ..settings()
    };
    batch_matches_points(
        dmxc_lsda,
        &p,
        &[
            vec![0.75, 0.25],
            vec![1e-31, 1e-31],
            vec![1.0, 0.0],
            vec![0.25, 0.75],
        ],
    );
}

#[test]
fn lsda_numeric_batch_keeps_negative_total_and_reset_points_local() {
    batch_matches_points(
        dmxc_lsda,
        &settings(),
        &[
            vec![0.75, 0.25],
            vec![-1.0, 0.5],
            vec![0.0, 0.0],
            vec![0.25, 0.75],
        ],
    );
}

#[test]
fn nc_batch_handles_full_cutoff_null_and_underflow_points_independently() {
    batch_matches_points(
        dmxc_nc,
        &settings(),
        &[
            vec![1.0, 0.3, -0.4, 0.2],
            vec![1.0, 1e-10, 0.0, 0.0],
            vec![0.0, 0.1, 0.0, 0.0],
            vec![1.0, 2.0, 0.0, 0.0],
            vec![1.0, 1e-200, 0.0, 0.0],
            vec![2.0, -0.2, 0.4, 0.3],
        ],
    );
}

#[test]
fn all_returned_calls_preserve_every_setting_bit_without_state_resets() {
    for flags in [[false, false], [true, false], [false, true], [true, true]] {
        let mut p = sentinels();
        p.is_libxc[..2].copy_from_slice(&flags);
        let before = state_bytes(&p);
        for _ in 0..2 {
            for (_, s, _, run) in ROUTINES {
                let row = match s {
                    1 => vec![1.0],
                    2 => vec![0.75, 0.25],
                    _ => vec![1.0, 0.3, -0.4, 0.2],
                };
                let mut out = seeded(s * s + 3);
                let tail = words(&out[s * s..]);
                run(&mut p, 1, &row, &mut out).unwrap();
                assert_eq!(state_bytes(&p), before);
                assert_eq!(words(&out[s * s..]), tail);
            }
        }
    }
}

#[test]
fn lda_lsda_mask_only_local_selectors_and_dispatch_after_masking() {
    for (run, s) in [(dmxc_lda as Derivative, 1), (dmxc_lsda, 2)] {
        let rho = if s == 1 { vec![1.0] } else { vec![0.75, 0.25] };
        for flags in [[false, false], [true, false], [false, true], [true, true]] {
            let mut p = DftSettingParams {
                iexch: 1,
                icorr: 1,
                ..sentinels()
            };
            p.is_libxc[..2].copy_from_slice(&flags);
            let before = state_bytes(&p);
            let mut equivalent = p.clone();
            equivalent.iexch = i32::from(!flags[0]);
            equivalent.icorr = i32::from(!flags[1]);
            equivalent.is_libxc[..2].fill(false);
            let mut actual = seeded(s * s);
            let mut expected = seeded(s * s);
            run(&mut p, 1, &rho, &mut actual).unwrap();
            run(&mut equivalent, 1, &rho, &mut expected).unwrap();
            assert_eq!(words(&actual), words(&expected));
            assert_eq!(state_bytes(&p), before);
        }
    }
}

#[test]
fn nc_does_not_mask_the_first_two_libxc_flags() {
    let rho = [1.0, 0.3, -0.4, 0.2];
    let mut expected = seeded(16);
    dmxc_nc(&mut settings(), 1, &rho, &mut expected).unwrap();
    for flags in [[false, false], [true, false], [false, true], [true, true]] {
        let mut p = settings();
        p.is_libxc[..2].copy_from_slice(&flags);
        let before = state_bytes(&p);
        let mut actual = seeded(16);
        dmxc_nc(&mut p, 1, &rho, &mut actual).unwrap();
        assert_eq!(words(&actual), words(&expected));
        assert_eq!(state_bytes(&p), before);
    }
}

#[test]
fn analytical_paths_ignore_numerical_threshold_and_hybrid_fraction() {
    for (run, rho, s) in [
        (dmxc_lda as Derivative, vec![0.125, 2.0], 1),
        (dmxc_lsda, vec![0.075, 1.5, 0.05, 0.5], 2),
    ] {
        let mut clean = DftSettingParams {
            iexch: 1,
            icorr: 1,
            ..settings()
        };
        let mut exotic = clean.clone();
        exotic.rho_threshold_lda = f64::from_bits(0x7ff8_0000_1234_5678);
        exotic.exx_fraction = f64::from_bits(0xfff8_0000_4321_5678);
        exotic.exx_started = true;
        let before = state_bytes(&exotic);
        let mut expected = seeded(2 * s * s);
        let mut actual = seeded(2 * s * s);
        run(&mut clean, 2, &rho, &mut expected).unwrap();
        run(&mut exotic, 2, &rho, &mut actual).unwrap();
        assert_eq!(words(&actual), words(&expected));
        assert_eq!(state_bytes(&exotic), before);
    }
}

#[test]
fn analytic_lda_strict_small_guard_assigns_positive_zero() {
    let rho = [0.0, -0.0, 1e-30, -1e-30, 1e-31, -1e-31, f64::NAN];
    let mut p = DftSettingParams {
        icorr: 1,
        ..settings()
    };
    let mut out = seeded(rho.len());
    dmxc_lda(&mut p, rho.len() as i32, &rho, &mut out).unwrap();
    assert!(out.iter().all(|v| v.to_bits() == 0));
}

#[test]
fn numerical_lda_exact_small_keeps_the_source_zero_step_division() {
    let rho = [1e-30, -1e-30, 0.0, -0.0, f64::NAN];
    let mut p = DftSettingParams {
        iexch: 0,
        icorr: 0,
        ..settings()
    };
    let mut out = seeded(rho.len());
    dmxc_lda(&mut p, rho.len() as i32, &rho, &mut out).unwrap();
    assert!(out[0].is_nan() && out[1].is_nan());
    assert!(out[2..].iter().all(|v| v.to_bits() == 0));
}

#[test]
fn analytic_lsda_skip_masks_and_offdiagonal_copy_are_exact() {
    let n = 3;
    let rho = [0.75, 1e-31, 1.0, 0.25, 1e-31, 0.0];
    let mut p = DftSettingParams {
        icorr: 1,
        ..settings()
    };
    let mut out = seeded(4 * n);
    dmxc_lsda(&mut p, n as i32, &rho, &mut out).unwrap();
    assert!(out[0].is_finite());
    assert_eq!(out[n].to_bits(), out[2 * n].to_bits());
    for point in [1, 2] {
        for component in 0..4 {
            assert_eq!(out[point + n * component].to_bits(), 0);
        }
    }
}

#[test]
fn nc_null_cutoff_and_literal_magnetic_cross_copies_are_exact() {
    let rows = [
        vec![1.0, 1e-10, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.1, 0.0, 0.0],
        vec![1.0, 2.0, 0.0, 0.0],
        vec![1.0, 0.3, -0.4, 0.2],
    ];
    let n = rows.len();
    let mut out = seeded(16 * n);
    dmxc_nc(&mut settings(), n as i32, &flat(&rows), &mut out).unwrap();
    for point in [0, 1] {
        assert!(out[point].is_finite());
        for component in 1..16 {
            assert_eq!(out[point + n * component].to_bits(), 0);
        }
    }
    for point in [2, 3] {
        for component in 0..16 {
            assert_eq!(out[point + n * component].to_bits(), 0);
        }
    }
    for (a, b) in [(6, 9), (7, 13), (11, 14)] {
        assert_eq!(out[4 + n * a].to_bits(), out[4 + n * b].to_bits());
    }
    assert!((0..16).all(|component| out[4 + n * component].is_finite()));
}

#[test]
fn both_dummy_shapes_are_checked_transactionally_in_argument_order() {
    for (routine, s, _, run) in ROUTINES {
        for short in ["rho_in", "dmuxc", "both"] {
            let n = 3;
            let input_len = n * s - usize::from(short != "dmuxc");
            let output_len = n * s * s - usize::from(short != "rho_in");
            let rho = seeded(input_len);
            let mut out = seeded(output_len);
            let input_before = words(&rho);
            let output_before = words(&out);
            let mut p = sentinels();
            p.is_libxc[0] = true;
            let state_before = state_bytes(&p);
            let argument = if short == "dmuxc" { "dmuxc" } else { "rho_in" };
            assert_eq!(
                run(&mut p, n as i32, &rho, &mut out),
                Err(XcDerivativeError::TooShort {
                    routine,
                    argument,
                    required: if argument == "rho_in" {
                        n * s
                    } else {
                        n * s * s
                    },
                    actual: if argument == "rho_in" {
                        input_len
                    } else {
                        output_len
                    },
                })
            );
            assert_eq!(words(&rho), input_before);
            assert_eq!(words(&out), output_before);
            assert_eq!(state_bytes(&p), state_before);
        }
    }
}

#[test]
fn signed_source_product_overflow_precedes_short_buffers_and_clamping() {
    for (routine, _, factor, run) in ROUTINES {
        let minimum = (i64::from(i32::MIN) / i64::from(factor)) as i32;
        for length in [minimum - 1, i32::MAX] {
            let mut p = sentinels();
            let before = state_bytes(&p);
            let mut out = seeded(3);
            let raw = words(&out);
            assert_eq!(
                run(&mut p, length, &[], &mut out),
                Err(XcDerivativeError::SourceIntegerOverflow {
                    routine,
                    length,
                    factor
                })
            );
            assert_eq!(state_bytes(&p), before);
            assert_eq!(words(&out), raw);
        }
    }
}

#[test]
fn safe_negative_product_endpoints_are_rust_noops_with_all_tails_retained() {
    for (_, _, factor, run) in ROUTINES {
        for length in [-1, -2, (i64::from(i32::MIN) / i64::from(factor)) as i32] {
            let mut p = sentinels();
            let before = state_bytes(&p);
            let rho = seeded(3);
            let mut out = seeded(3);
            let raw = words(&out);
            run(&mut p, length, &rho, &mut out).unwrap();
            assert_eq!(state_bytes(&p), before);
            assert_eq!(words(&out), raw);
        }
    }
}

#[test]
fn analytical_negative_extremes_have_no_invented_numerical_product_limit() {
    for run in [dmxc_lda as Derivative, dmxc_lsda] {
        let mut p = DftSettingParams {
            icorr: 1,
            ..sentinels()
        };
        let before = state_bytes(&p);
        let mut out = seeded(3);
        let raw = words(&out);
        run(&mut p, i32::MIN, &[], &mut out).unwrap();
        assert_eq!(state_bytes(&p), before);
        assert_eq!(words(&out), raw);
        p.is_libxc[0] = true;
        assert!(matches!(
            run(&mut p, i32::MIN, &[], &mut out),
            Err(XcDerivativeError::SourceIntegerOverflow { .. })
        ));
        assert_eq!(words(&out), raw);
    }
}

#[test]
fn zero_length_never_writes_state_or_caller_storage_even_with_unused_ieee_state() {
    for (_, _, _, run) in ROUTINES {
        let mut p = sentinels();
        p.rho_threshold_lda = f64::NAN;
        let before = state_bytes(&p);
        let rho = seeded(3);
        let mut out = seeded(3);
        let raw = words(&out);
        run(&mut p, 0, &rho, &mut out).unwrap();
        assert_eq!(state_bytes(&p), before);
        assert_eq!(words(&out), raw);
    }
}

#[test]
fn error_display_and_source_keep_rust_safety_distinct_from_native_errors() {
    let shape = XcDerivativeError::TooShort {
        routine: "dmxc_nc",
        argument: "dmuxc",
        required: 16,
        actual: 15,
    };
    assert!(shape.to_string().contains("requires 16 elements, got 15"));
    assert!(shape.source().is_none());
    let inner = qe_rs::xc::qe_drivers_lda_lsda::XcDriverError::TooShort {
        routine: "xc_lda",
        argument: "rho_in",
        required: 1,
        actual: 0,
    };
    let error = XcDerivativeError::from(inner);
    assert!(error.source().is_some());
    assert!(error.to_string().contains("xc_lda"));
}
