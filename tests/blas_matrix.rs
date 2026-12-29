use qe_rs::blas::matrix::{DGEMM, DGEMV, DGER, LSAME, MatrixError};

fn argument(error: MatrixError) -> i32 {
    match error {
        MatrixError::Xerbla { event } => {
            assert!(event.stop);
            event.argument
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn gemm_all_transposes_multiply_rectangular_matrices() {
    for &ta in b"NtC" {
        for &tb in b"nTc" {
            let a = if LSAME(ta, b'N') {
                vec![1., 4., 2., 5., 3., 6.]
            } else {
                vec![1., 2., 3., 4., 5., 6.]
            };
            let b = if LSAME(tb, b'N') {
                vec![7., 9., 11., 8., 10., 12.]
            } else {
                vec![7., 8., 9., 10., 11., 12.]
            };
            let mut c = [f64::NAN; 4];
            DGEMM(
                ta,
                tb,
                2,
                2,
                3,
                1.,
                &a,
                if LSAME(ta, b'N') { 2 } else { 3 },
                &b,
                if LSAME(tb, b'N') { 3 } else { 2 },
                0.,
                &mut c,
                2,
            )
            .unwrap();
            assert_eq!(c, [58., 139., 64., 154.]);
        }
    }
}

#[test]
fn gemm_retains_padding_and_applies_beta_once() {
    let sentinel = f64::from_bits(0xfff8_0000_0000_0067);
    let mut c = [2., 4., sentinel, 6., 8., -0., sentinel];
    DGEMM(
        b'N',
        b'N',
        2,
        2,
        1,
        2.,
        &[1., 3.],
        2,
        &[5., 7.],
        1,
        0.5,
        &mut c,
        3,
    )
    .unwrap();
    assert_eq!([c[0], c[1], c[3], c[4]], [11., 32., 17., 46.]);
    assert_eq!(c[2].to_bits(), sentinel.to_bits());
    assert_eq!(c[5].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(c[6].to_bits(), sentinel.to_bits());
}

#[test]
fn gemm_k_zero_preserves_the_transpose_specific_ieee_path() {
    let mut nn = [19.];
    let mut tn = [19.];
    DGEMM(
        b'N',
        b'N',
        1,
        1,
        0,
        f64::NAN,
        &[],
        1,
        &[],
        1,
        0.,
        &mut nn,
        1,
    )
    .unwrap();
    DGEMM(
        b'T',
        b'N',
        1,
        1,
        0,
        f64::NAN,
        &[],
        1,
        &[],
        1,
        0.,
        &mut tn,
        1,
    )
    .unwrap();
    assert_eq!(nn[0].to_bits(), 0.0_f64.to_bits());
    assert!(tn[0].is_nan());
}

#[test]
fn zero_alpha_beta_does_not_read_initial_nan_values() {
    let mut c = [f64::NAN; 4];
    DGEMM(b'N', b'N', 2, 2, 7, -0., &[], 2, &[], 7, -0., &mut c, 2).unwrap();
    assert!(c.iter().all(|x| x.to_bits() == 0));
    let mut y = [f64::NAN; 2];
    DGEMV(b'N', 2, 3, -0., &[], 2, &[], 1, 0., &mut y, 1).unwrap();
    assert!(y.iter().all(|x| x.to_bits() == 0));
}

#[test]
fn gemv_negative_strides_follow_logical_vector_order() {
    let a = [1., 4., 2., 5., 3., 6.];
    let mut y = [f64::NAN, -0., f64::NAN];
    DGEMV(
        b'N',
        2,
        3,
        1.,
        &a,
        2,
        &[4., 99., 3., 99., 2.],
        -2,
        0.,
        &mut y,
        -2,
    )
    .unwrap();
    assert_eq!([y[2], y[0]], [20., 47.]);
    assert_eq!(y[1].to_bits(), (-0.0_f64).to_bits());
    let mut z = [0., -0., 0., -0., 0.];
    DGEMV(b'c', 2, 3, 1., &a, 2, &[2., 99., -1.], -2, 0., &mut z, 2).unwrap();
    assert_eq!([z[0], z[2], z[4]], [7., 8., 9.]);
}

#[test]
fn ger_rank_one_and_zero_column_skip_are_distinct() {
    let sentinel = f64::from_bits(0x7ff8_0000_0000_0042);
    let mut a = [1., 2., -0., sentinel, 4., sentinel];
    DGER(2, 2, 2., &[3., 2.], -1, &[-0., 4.], -1, &mut a, 3).unwrap();
    assert_eq!([a[0], a[1]], [17., 26.]);
    assert_eq!(a[3].to_bits(), sentinel.to_bits());
    assert_eq!(a[2].to_bits(), (-0.0_f64).to_bits());
    // Every y is zero: neither x nor A is referenced, even with NaN alpha.
    DGER(2, 2, f64::NAN, &[], 1, &[0., -0.], 1, &mut [], 2).unwrap();
}

#[test]
fn validation_precedes_quick_returns_in_original_argument_order() {
    assert_eq!(
        argument(DGEMM(b'?', b'?', -1, -1, -1, 0., &[], 0, &[], 0, 1., &mut [], 0).unwrap_err()),
        1
    );
    assert_eq!(
        argument(DGEMM(b'N', b'?', 0, 0, 0, 0., &[], 1, &[], 1, 1., &mut [], 1).unwrap_err()),
        2
    );
    assert_eq!(
        argument(DGEMV(b'N', 0, 0, 0., &[], 1, &[], 0, 1., &mut [], 0).unwrap_err()),
        8
    );
    assert_eq!(
        argument(DGER(0, 0, 0., &[], 0, &[], 0, &mut [], 0).unwrap_err()),
        5
    );
    DGEMM(
        b'N',
        b'N',
        0,
        5,
        7,
        f64::NAN,
        &[],
        1,
        &[],
        7,
        f64::NAN,
        &mut [],
        1,
    )
    .unwrap();
    DGEMV(b'T', 3, 0, f64::NAN, &[], 3, &[], 1, f64::NAN, &mut [], 1).unwrap();
}

#[test]
fn explicit_stride_overflow_is_separate_from_original_xerbla() {
    assert_eq!(
        DGEMV(b'N', 1, 1, 1., &[1.], 1, &[1.], i32::MAX, 0., &mut [0.], 1),
        Err(MatrixError::IntegerOverflow)
    );
    assert_eq!(
        DGER(2, 1, 1., &[1.], i32::MIN, &[0.], 1, &mut [], 2),
        Err(MatrixError::IntegerOverflow)
    );
    DGEMV(
        b'N',
        1,
        1,
        0.,
        &[],
        1,
        &[],
        i32::MAX,
        0.,
        &mut [f64::NAN],
        1,
    )
    .unwrap();
    assert!(matches!(
        DGEMM(b'N', b'N', 1, 1, 1, 1., &[], 1, &[1.], 1, 0., &mut [0.], 1),
        Err(MatrixError::InsufficientStorage { array: "a", .. })
    ));
}

#[test]
fn transpose_inner_product_order_is_observable() {
    let mut c = [7.];
    DGEMM(
        b'T',
        b'N',
        1,
        1,
        3,
        1.,
        &[1e16, 1., -1e16],
        3,
        &[1., 1., 1.],
        3,
        0.,
        &mut c,
        1,
    )
    .unwrap();
    assert_eq!(c, [0.]);
    let mut y = [7.];
    DGEMV(
        b'T',
        3,
        1,
        1.,
        &[1e16, 1., -1e16],
        3,
        &[1., 1., 1.],
        1,
        0.,
        &mut y,
        1,
    )
    .unwrap();
    assert_eq!(y, [0.]);
}

#[test]
fn lsame_has_ascii_letter_equivalence_and_exact_nonletters() {
    for byte in 0_u8..=255 {
        assert!(LSAME(byte, byte));
    }
    for byte in b'A'..=b'Z' {
        assert!(LSAME(byte, byte + 32));
        assert!(LSAME(byte + 32, byte));
    }
    assert!(!LSAME(b'[', b'{'));
    assert!(!LSAME(0xc1, 0xe1));
}
