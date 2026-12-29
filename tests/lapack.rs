use qe_rs::lapack::{self, LapackError};

#[test]
fn solver_recovers_manufactured_solution_and_retains_padding() {
    let mut d = vec![4.0, 5.0, 6.0, 7.0, -99.0];
    let mut e = vec![0.5, -0.25, 1.0, -98.0];
    let exact = [[1.0, 2.0, -1.0, 0.5], [-2.0, 0.0, 1.0, 3.0]];
    let mut b = vec![0.0; 12];
    for (j, x) in exact.iter().enumerate() {
        for i in 0..4 {
            b[j * 6 + i] = d[i] * x[i]
                + if i > 0 { e[i - 1] * x[i - 1] } else { 0.0 }
                + if i < 3 { e[i] * x[i + 1] } else { 0.0 };
        }
        b[j * 6 + 4] = f64::from_bits(0x7ff8_0000_0000_1234);
        b[j * 6 + 5] = -0.0;
    }
    let original = b.clone();
    assert_eq!(lapack::DPTSV(4, 2, &mut d, &mut e, &mut b, 6).unwrap(), 0);
    for (j, x) in exact.iter().enumerate() {
        for i in 0..4 {
            assert!((b[j * 6 + i] - x[i]).abs() < 4.0 * f64::EPSILON);
        }
        for i in 4..6 {
            assert_eq!(b[j * 6 + i].to_bits(), original[j * 6 + i].to_bits());
        }
    }
    assert_eq!(d[4], -99.0);
    assert_eq!(e[3], -98.0);
}

#[test]
fn factorization_reconstructs_tridiagonal_matrix() {
    let before_d = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];
    let before_e = [0.5, -0.5, 0.25, 1.0, 0.5, -1.0, 0.25];
    let mut d = before_d;
    let mut e = before_e;
    assert_eq!(lapack::DPTTRF(8, &mut d, &mut e).unwrap(), 0);
    for i in 0..8 {
        let diagonal = d[i]
            + if i > 0 {
                e[i - 1] * e[i - 1] * d[i - 1]
            } else {
                0.0
            };
        assert!((diagonal - before_d[i]).abs() <= 4.0 * f64::EPSILON * before_d[i]);
        if i < 7 {
            assert!((e[i] * d[i] - before_e[i]).abs() <= f64::EPSILON);
        }
    }
}

#[test]
fn nonpositive_pivot_returns_partial_factors_and_unchanged_rhs() {
    let mut d = [2.0, 0.5, 4.0, 8.0];
    let mut e = [1.0, 2.0, 3.0];
    let mut b = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(lapack::DPTSV(4, 1, &mut d, &mut e, &mut b, 4).unwrap(), 2);
    assert_eq!(d, [2.0, 0.0, 4.0, 8.0]);
    assert_eq!(e, [0.5, 2.0, 3.0]);
    assert_eq!(b, [1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn zero_rhs_still_factors_in_driver_but_not_in_factored_solver() {
    let mut d = [2.0, 2.0];
    let mut e = [1.0];
    assert_eq!(lapack::DPTSV(2, 0, &mut d, &mut e, &mut [], 2).unwrap(), 0);
    assert_eq!(d, [2.0, 1.5]);
    assert_eq!(e, [0.5]);
    assert_eq!(lapack::DPTTRS(2, 0, &[], &[], &mut [], 2).unwrap(), 0);
    assert_eq!(
        lapack::DPTSV(0, 0, &mut [], &mut [], &mut [], 1).unwrap(),
        0
    );
}

#[test]
fn argument_errors_precede_storage_checks_and_capture_bare_stop() {
    let error = lapack::DPTSV(-1, -1, &mut [], &mut [], &mut [], 0).unwrap_err();
    let LapackError::Xerbla { info, event } = error else {
        panic!("expected XERBLA")
    };
    assert_eq!(info, -1);
    assert_eq!(event.argument, 1);
    assert!(event.stop);
    assert_eq!(
        event.stdout,
        b" ** On entry to DPTSV parameter number  1 had an illegal value\n"
    );
    assert!(matches!(
        lapack::DPTTRF(2, &mut [], &mut []),
        Err(LapackError::InsufficientStorage { .. })
    ));
}

#[test]
fn single_row_uses_reciprocal_multiply_and_rhs_stride() {
    let mut b = [3.0, -9.0, 4.0, -8.0, 5.0];
    lapack::DPTTS2(1, 3, &[10.0], &[], &mut b, 2).unwrap();
    assert_eq!(b[0].to_bits(), (0.1_f64 * 3.0).to_bits());
    assert_eq!(b[2].to_bits(), (0.1_f64 * 4.0).to_bits());
    assert_eq!(b[4].to_bits(), (0.1_f64 * 5.0).to_bits());
    assert_eq!(b[1], -9.0);
    assert_eq!(b[3], -8.0);
}

#[test]
fn nan_pivot_is_not_an_invented_nonpositive_pivot_error() {
    let mut d = [f64::NAN, 2.0];
    let mut e = [1.0];
    assert_eq!(lapack::DPTTRF(2, &mut d, &mut e).unwrap(), 0);
    assert!(d[1].is_nan());
    assert!(e[0].is_nan());
}

#[test]
fn environment_preserves_default_real_and_conditional_case_conversion() {
    assert_eq!(
        lapack::ILAENV(1, b"dgeqrf", b"", 100, 100, -1, -1).unwrap(),
        32
    );
    assert_eq!(
        lapack::ILAENV(1, b"Dgeqrf", b"", 100, 100, -1, -1).unwrap(),
        1
    );
    assert_eq!(
        lapack::ILAENV(3, b"DORMQR", b"", 100, 100, -1, -1).unwrap(),
        0
    );
    assert_eq!(
        lapack::ILAENV(3, b"DORGQR", b"", 100, 100, -1, -1).unwrap(),
        128
    );
    let n = 16_777_217;
    assert_eq!(
        lapack::ILAENV(6, b"", b"", n, n, -1, -1).unwrap(),
        ((n as f32) * 1.6_f32) as i32
    );
    assert_eq!(
        lapack::ILAENV(1, b"DSYTRF_XX_2", b"", 1, 2, 3, 4).unwrap(),
        192
    );
    assert!(matches!(
        lapack::ILAENV(6, b"", b"", i32::MAX, i32::MAX, 0, 0),
        Err(LapackError::UndefinedIntegerConversion)
    ));
}

#[test]
fn qr_environment_and_shift_thresholds() {
    assert!(matches!(
        lapack::ILAENV(1, b"DGEQR ", b"", i32::MAX, 2, 1, 0),
        Err(LapackError::IntegerOverflow)
    ));
    assert!(matches!(
        lapack::IPARMQ(15, b"DHSEQR", b"", 1, i32::MIN, i32::MAX, 0),
        Err(LapackError::IntegerOverflow)
    ));
    assert_eq!(
        lapack::ILAENV(1, b"DGEQR ", b"", 8193, 17, 1, 0).unwrap(),
        32768 / 17
    );
    assert_eq!(
        lapack::ILAENV(1, b"DGEQR ", b"", 8192, 17, 1, 0).unwrap(),
        8192
    );
    for (nh, ns) in [
        (29, 2),
        (30, 4),
        (59, 4),
        (60, 10),
        (149, 10),
        (590, 64),
        (2999, 64),
        (3000, 128),
        (5999, 128),
        (6000, 256),
    ] {
        assert_eq!(
            lapack::IPARMQ(15, b"DHSEQR", b"", nh, 1, nh, 0).unwrap(),
            ns
        );
    }
    assert_eq!(lapack::IPARMQ(16, b"DGGHRD", b"", 13, 1, 13, 0).unwrap(), 1);
    assert_eq!(lapack::IPARMQ(16, b"DGGHRD", b"", 14, 1, 14, 0).unwrap(), 2);
}

#[test]
fn ieee_probe_and_xerbla_fixed_width_format() {
    assert_eq!(lapack::IEEECK(0, 0.0, 1.0), 1);
    assert_eq!(lapack::IEEECK(1, 0.0, 1.0), 1);
    assert_eq!(lapack::IEEECK(1, 1.0, 1.0), 0);
    assert!(
        lapack::XERBLA(b"raw\xff  ", 100)
            .stdout
            .windows(4)
            .any(|s| s == b"raw\xff")
    );
    assert!(
        lapack::XERBLA(b"X", 100)
            .stdout
            .windows(2)
            .any(|s| s == b"**")
    );
}
