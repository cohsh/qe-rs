// CTBMV added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS3.7.0 BLAS/SRC/ztbmv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! The shared triangular traversal preserves each reached integer
//! expression and store, including zero skips and implicit unit diagonals.
use super::access::*;
use super::complex_triangular_mv::triangular_entry;

triangular_entry! {
    /// Replace X by op(A)*X using the original in-place triangular band loops.
    pub fn ZTBMV(UPLO, TRANS, DIAG, N, (K), A: &[Complex64], (LDA), X, INCX) { Multiply, b"ZTBMV " }
}
triangular_entry! {
    pub fn CTBMV(UPLO, TRANS, DIAG, N, (K), A: &[Complex32], (LDA), X, INCX) { Multiply, b"CTBMV " }
}

#[cfg(test)]
mod tests {
    use super::{bit_pair as bits, test_value as c, *};

    #[test]
    fn triangles_conjugation_diagonals_strides_and_band_edges_keep_guards() {
        for UPLO in *b"ul" {
            for TRANS in *b"ntc" {
                for DIAG in *b"un" {
                    for K in [0_i32, 1, 3] {
                        let expected = if K == 0 {
                            match (DIAG, TRANS) {
                                (b'u', _) => [c(7.0, 2.0), c(11.0, -3.0)],
                                (b'n', b'c') => [c(16.0, -3.0), c(58.0, -4.0)],
                                _ => [c(12.0, 11.0), c(52.0, -26.0)],
                            }
                        } else {
                            match (DIAG, UPLO, TRANS) {
                                (b'n', b'u', b'n') | (b'n', b'l', b't') => {
                                    [c(39.0, -20.0), c(52.0, -26.0)]
                                }
                                (b'n', b'l', b'n') | (b'n', b'u', b't') => {
                                    [c(12.0, 11.0), c(77.0, -34.0)]
                                }
                                (b'n', b'u', b'c') => [c(16.0, -3.0), c(75.0, 16.0)],
                                (b'n', b'l', b'c') => [c(55.0, 10.0), c(58.0, -4.0)],
                                (b'u', b'u', b'n') | (b'u', b'l', b't') => {
                                    [c(34.0, -29.0), c(11.0, -3.0)]
                                }
                                (b'u', b'l', b'n') | (b'u', b'u', b't') => {
                                    [c(7.0, 2.0), c(36.0, -11.0)]
                                }
                                (b'u', b'u', b'c') => [c(7.0, 2.0), c(28.0, 17.0)],
                                (b'u', b'l', b'c') => [c(46.0, 15.0), c(11.0, -3.0)],
                                _ => unreachable!(),
                            }
                        };
                        let LDA = K + 3;
                        let guard = c(f64::from_bits(0x7ff0_0000_0000_02a5), -0.0);
                        let mut A = vec![guard; (2 * LDA + 2) as usize];
                        let row = if UPLO == b'u' { K as usize } else { 0 };
                        A[row] = c(2.0, 1.0);
                        A[LDA as usize + row] = c(5.0, -1.0);
                        if K != 0 {
                            if UPLO == b'u' {
                                A[(LDA + K - 1) as usize] = c(3.0, -2.0);
                            } else {
                                A[1] = c(3.0, -2.0);
                            }
                        }
                        let before: Vec<_> = A.iter().copied().map(bits).collect();
                        for INCX in [1_i32, 2, -1, -3] {
                            let last = INCX.unsigned_abs() as usize;
                            let (first, second) = if INCX > 0 { (0, last) } else { (last, 0) };
                            let mut X = vec![guard; last + 3];
                            X[first] = c(7.0, 2.0);
                            X[second] = c(11.0, -3.0);
                            let X_before: Vec<_> = X.iter().copied().map(bits).collect();
                            ZTBMV(UPLO, TRANS, DIAG, 2, K, &A, LDA, &mut X, INCX).unwrap();
                            assert_eq!(bits(X[first]), bits(expected[0]));
                            assert_eq!(bits(X[second]), bits(expected[1]));
                            assert_eq!(A.iter().copied().map(bits).collect::<Vec<_>>(), before);
                            for (index, value) in X.iter().copied().enumerate() {
                                if index != first && index != second {
                                    assert_eq!(bits(value), X_before[index]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn info_priority_and_k_plus_one_precede_empty_return() {
        for (UPLO, TRANS, DIAG, N, K, LDA, INCX, INFO) in [
            (b'?', b'?', b'?', -1, -1, -1, 0, 1),
            (b'U', b'?', b'?', -1, -1, -1, 0, 2),
            (b'U', b'N', b'?', -1, -1, -1, 0, 3),
            (b'U', b'N', b'U', -1, -1, -1, 0, 4),
            (b'U', b'N', b'U', 0, -1, -1, 0, 5),
            (b'U', b'N', b'U', 0, 0, 0, 0, 7),
            (b'U', b'N', b'U', 0, 0, 1, 0, 9),
        ] {
            assert_eq!(
                ZTBMV(UPLO, TRANS, DIAG, N, K, &[], LDA, &mut [], INCX),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZTBMV ", INFO)
                })
            );
        }
        assert_eq!(
            ZTBMV(b'U', b'N', b'U', 0, i32::MAX, &[], i32::MAX, &mut [], 0),
            Err(MatrixError::IntegerOverflow)
        );
    }

    #[test]
    fn empty_return_skips_starts_and_unreached_band_work() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                ZTBMV(
                    UPLO,
                    TRANS,
                    b'N',
                    0,
                    i32::MAX - 1,
                    &[],
                    i32::MAX,
                    &mut [],
                    i32::MIN,
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn unit_singletons_keep_both_raw_components_and_skip_missing_diagonals() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1, 2, -1, -3] {
                    for K in [0, 1, i32::MAX - 1] {
                        for word in [
                            0,
                            0x8000_0000_0000_0000,
                            0x7ff8_0000_0000_00a5,
                            0xfff0_0000_0000_00b6,
                        ] {
                            let mut X = [c(
                                f64::from_bits(word),
                                f64::from_bits(word ^ (1_u64 << 63)),
                            )];
                            let before = bits(X[0]);
                            ZTBMV(UPLO, TRANS, b'U', 1, K, &[], K + 1, &mut X, INCX).unwrap();
                            assert_eq!(bits(X[0]), before);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn complex_zero_skips_apply_only_to_nontranspose_columns() {
        for UPLO in *b"UL" {
            let mut X = [c(-0.0, 0.0); 3];
            ZTBMV(UPLO, b'N', b'N', 3, 1, &[], 2, &mut X, 1).unwrap();
            assert!(
                X.iter()
                    .copied()
                    .all(|value| bits(value) == bits(c(-0.0, 0.0)))
            );
            for TRANS in *b"TC" {
                assert_eq!(
                    ZTBMV(UPLO, TRANS, b'N', 1, 0, &[], 1, &mut X, 1),
                    Err(MatrixError::InsufficientStorage {
                        array: "A",
                        required: 1,
                        actual: 0
                    })
                );
            }
        }
    }

    #[test]
    fn missing_diagonal_retains_prior_complex_offdiagonal_store() {
        let mut X = [c(3.0, 1.0), c(2.0, -1.0)];
        assert_eq!(
            ZTBMV(
                b'U',
                b'N',
                b'N',
                2,
                1,
                &[c(0.0, 0.0), c(1.0, 0.0), c(5.0, 2.0)],
                2,
                &mut X,
                1
            ),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(X, [c(15.0, 0.0), c(2.0, -1.0)]);
    }

    #[test]
    fn pre_store_band_starts_and_post_store_stride_updates_remain_distinct() {
        for UPLO in *b"UL" {
            for TRANS in *b"TC" {
                let INCX = if UPLO == b'U' { i32::MIN } else { i32::MAX };
                let mut X = [c(3.0, 1.0)];
                assert_eq!(
                    ZTBMV(UPLO, TRANS, b'U', 1, 0, &[], 1, &mut X, INCX),
                    Err(MatrixError::IntegerOverflow)
                );
                assert_eq!(X, [c(3.0, 1.0)]);
            }
            let INCX = if UPLO == b'U' { i32::MAX } else { i32::MIN };
            let mut X = [c(3.0, 1.0)];
            assert_eq!(
                ZTBMV(UPLO, b'N', b'N', 1, 0, &[c(2.0, -1.0)], 1, &mut X, INCX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(X, [c(7.0, -1.0)]);
        }
    }

    #[test]
    fn j_plus_k_is_checked_before_min_but_skipped_zero_column_does_not_reach_it() {
        let mut X = [c(3.0, 0.0), c(2.0, 0.0)];
        assert_eq!(
            ZTBMV(b'L', b'N', b'U', 2, i32::MAX - 1, &[], i32::MAX, &mut X, 1),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(X, [c(3.0, 0.0), c(2.0, 0.0)]);
        let mut X = [c(3.0, 0.0), c(0.0, 0.0)];
        ZTBMV(
            b'L',
            b'N',
            b'U',
            2,
            i32::MAX - 1,
            &[c(0.0, 0.0), c(2.0, 0.0)],
            i32::MAX,
            &mut X,
            1,
        )
        .unwrap();
        assert_eq!(X, [c(3.0, 0.0), c(6.0, 0.0)]);
    }

    #[test]
    fn zero_width_unit_band_transports_entire_complex_vector_without_a() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1_i32, 2, -1, -3] {
                    let len = 1 + 2 * INCX.unsigned_abs() as usize;
                    let mut X = vec![
                        c(
                            f64::from_bits(0x7ff0_0000_0000_00a5),
                            f64::from_bits(0xfff8_0000_0000_00b6)
                        );
                        len + 2
                    ];
                    X[0] = c(-0.0, 0.0);
                    X[len - 1] = c(1.0, -1.0);
                    let before: Vec<_> = X.iter().copied().map(bits).collect();
                    ZTBMV(UPLO, TRANS, b'U', 3, 0, &[], 1, &mut X, INCX).unwrap();
                    assert_eq!(X.iter().copied().map(bits).collect::<Vec<_>>(), before);
                }
            }
        }
    }

    #[test]
    fn zero_imaginary_diagonal_still_uses_full_complex_multiply() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                let mut X = [c(1.0, 0.0)];
                ZTBMV(
                    UPLO,
                    TRANS,
                    b'N',
                    1,
                    0,
                    &[c(f64::INFINITY, 0.0)],
                    1,
                    &mut X,
                    1,
                )
                .unwrap();
                assert_eq!(X[0].re, f64::INFINITY);
                assert!(X[0].im.is_nan());
                let mut X = [c(0.0, 1.0)];
                ZTBMV(
                    UPLO,
                    TRANS,
                    b'N',
                    1,
                    0,
                    &[c(f64::INFINITY, 0.0)],
                    1,
                    &mut X,
                    1,
                )
                .unwrap();
                assert!(X[0].re.is_nan());
                assert_eq!(X[0].im, f64::INFINITY);
            }
        }
    }
}
