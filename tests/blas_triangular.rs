use qe_rs::blas::matrix::MatrixError;
use qe_rs::blas::triangular::{DTRMM, DTRMV, DTRSM};

fn triangle(upper: bool, unit: bool, ld: usize) -> Vec<f64> {
    let mut a = vec![f64::from_bits(0x7ff8000000000042); ld * 3 + 2];
    for j in 0..3 {
        for i in 0..3 {
            if (upper && i <= j) || (!upper && i >= j) {
                a[i + j * ld] = if i == j {
                    if unit { f64::NAN } else { 2.0 }
                } else {
                    (1 + i + j) as f64
                };
            }
        }
    }
    a
}
fn entry(a: &[f64], ld: usize, upper: bool, unit: bool, trans: bool, i: usize, j: usize) -> f64 {
    let (i, j) = if trans { (j, i) } else { (i, j) };
    if i == j && unit {
        1.0
    } else if (upper && i <= j) || (!upper && i >= j) {
        a[i + j * ld]
    } else {
        0.0
    }
}

#[test]
fn triangular_vector_matches_full_matrix_with_all_traversals() {
    for upper in [false, true] {
        for unit in [false, true] {
            for trans in *b"NTc" {
                for inc in [-3_i32, -1, 1, 2] {
                    let a = triangle(upper, unit, 5);
                    let initial = [1.0, -2.0, 4.0];
                    let gap = f64::from_bits(0xfff8000000000067);
                    let mut x = vec![gap; 2 * inc.unsigned_abs() as usize + 3];
                    let first = if inc < 0 { 2 * (-inc) } else { 0 };
                    let at = |i| (first + i * inc) as usize;
                    for i in 0..3 {
                        x[at(i)] = initial[i as usize];
                    }
                    DTRMV(
                        if upper { b'U' } else { b'l' },
                        trans,
                        if unit { b'U' } else { b'n' },
                        3,
                        &a,
                        5,
                        &mut x,
                        inc,
                    )
                    .unwrap();
                    for i in 0..3 {
                        let expected: f64 = (0..3)
                            .map(|j| entry(&a, 5, upper, unit, trans != b'N', i, j) * initial[j])
                            .sum();
                        assert_eq!(x[at(i as i32)], expected);
                    }
                    for (index, value) in x.iter().enumerate() {
                        if !(0..3).any(|i| at(i) == index) {
                            assert_eq!(value.to_bits(), gap.to_bits());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn multiply_and_solve_match_independent_dense_products() {
    for left in [false, true] {
        for upper in [false, true] {
            for unit in [false, true] {
                for trans in *b"NTc" {
                    let a = triangle(upper, unit, 4);
                    let mut b = vec![f64::from_bits(0x7ff8000000000067); 17];
                    for j in 0..3 {
                        for i in 0..3 {
                            b[i + j * 5] = (1 + i + 3 * j) as f64;
                        }
                    }
                    let original = b.clone();
                    let (side, uplo, diag) = (
                        if left { b'L' } else { b'r' },
                        if upper { b'U' } else { b'l' },
                        if unit { b'U' } else { b'n' },
                    );
                    DTRMM(side, uplo, trans, diag, 3, 3, 0.5, &a, 4, &mut b, 5).unwrap();
                    for j in 0..3 {
                        for i in 0..3 {
                            let expected: f64 = (0..3)
                                .map(|k| {
                                    if left {
                                        entry(&a, 4, upper, unit, trans != b'N', i, k)
                                            * original[k + j * 5]
                                    } else {
                                        original[i + k * 5]
                                            * entry(&a, 4, upper, unit, trans != b'N', k, j)
                                    }
                                })
                                .sum();
                            assert_eq!(b[i + j * 5], 0.5 * expected);
                        }
                    }
                    DTRSM(side, uplo, trans, diag, 3, 3, 2.0, &a, 4, &mut b, 5).unwrap();
                    assert_eq!(
                        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        original.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );
                }
            }
        }
    }
}

#[test]
fn alpha_zero_clears_positive_zero_without_reading_a_or_initial_b() {
    for solve in [false, true] {
        let mut b = [
            f64::NAN,
            f64::NEG_INFINITY,
            -0.0,
            f64::from_bits(0x7ff0000000000001),
        ];
        let f = if solve { DTRSM } else { DTRMM };
        f(b'R', b'L', b'C', b'N', 2, 2, -0.0, &[], 2, &mut b, 2).unwrap();
        assert!(b.iter().all(|v| v.to_bits() == 0));
    }
}

#[test]
fn unit_singleton_never_reads_the_diagonal() {
    for trans in b"NTC" {
        let mut x = [3.0];
        DTRMV(b'U', *trans, b'U', 1, &[], 1, &mut x, 1).unwrap();
        assert_eq!(x, [3.0]);
        for side in b"LR" {
            let mut b = [3.0];
            DTRMM(*side, b'L', *trans, b'U', 1, 1, 2.0, &[], 1, &mut b, 1).unwrap();
            assert_eq!(b, [6.0]);
            DTRSM(*side, b'U', *trans, b'U', 1, 1, 0.5, &[], 1, &mut b, 1).unwrap();
            assert_eq!(b, [3.0]);
        }
    }
}

#[test]
fn zero_vector_skips_nonunit_diagonal_in_nontranspose_branches() {
    let mut x = [-0.0];
    DTRMV(b'U', b'N', b'N', 1, &[], 1, &mut x, 1).unwrap();
    assert_eq!(x[0].to_bits(), (-0.0_f64).to_bits());
    DTRSM(b'L', b'L', b'N', b'N', 1, 1, 1.0, &[], 1, &mut x, 1).unwrap();
    assert_eq!(x[0].to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn argument_priority_precedes_quick_returns_and_alpha_zero() {
    let error = DTRMV(255, b'?', b'?', -1, &[], 0, &mut [], 0).unwrap_err();
    let MatrixError::Xerbla { event } = error else {
        panic!("XERBLA");
    };
    assert_eq!(event.argument, 1);
    let error = DTRMM(b'R', b'U', b'N', b'U', 0, 0, 0.0, &[], 0, &mut [], 0).unwrap_err();
    let MatrixError::Xerbla { event } = error else {
        panic!("XERBLA");
    };
    assert_eq!(event.argument, 9);
    assert!(DTRSM(b'L', b'U', b'N', b'U', 0, 2, 1.0, &[], 1, &mut [], 1).is_ok());
}

#[test]
fn explicit_stride_after_last_overflow_is_a_separate_safe_error() {
    let mut x = [1.0];
    assert_eq!(
        DTRMV(b'L', b'N', b'U', 1, &[], 1, &mut x, i32::MIN),
        Err(MatrixError::IntegerOverflow)
    );
    // The opposite traversal's unused final update stays in the i32 range.
    DTRMV(b'U', b'N', b'U', 1, &[], 1, &mut x, i32::MIN).unwrap();
    assert_eq!(x, [1.0]);
    assert_eq!(
        DTRMV(b'U', b'N', b'U', 2, &[], 2, &mut x, i32::MIN),
        Err(MatrixError::IntegerOverflow)
    );
}

#[test]
fn singular_triangular_solve_keeps_blas_ieee_behavior() {
    let mut b = [1.0];
    DTRSM(b'L', b'U', b'N', b'N', 1, 1, 1.0, &[0.0], 1, &mut b, 1).unwrap();
    assert_eq!(b, [f64::INFINITY]);
    let mut b = [0.0];
    DTRSM(b'L', b'U', b'N', b'N', 1, 1, 1.0, &[0.0], 1, &mut b, 1).unwrap();
    assert_eq!(b[0].to_bits(), 0);
    DTRSM(b'R', b'U', b'N', b'N', 1, 1, 1.0, &[0.0], 1, &mut b, 1).unwrap();
    assert!(b[0].is_nan());
}
