// STBMV added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS3.7.0 BLAS/SRC/dtbmv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! The shared triangular traversal preserves each reached integer
//! expression and store, including zero skips and implicit unit diagonals.
use super::access::*;
use super::complex_triangular_mv::triangular_entry;

triangular_entry! {
    /// Replace X by op(A)*X using the original in-place triangular band loops.
    pub fn DTBMV(UPLO, TRANS, DIAG, N, (K), A: &[f64], (LDA), X, INCX) { Multiply, b"DTBMV " }
}
triangular_entry! {
    pub fn STBMV(UPLO, TRANS, DIAG, N, (K), A: &[f32], (LDA), X, INCX) { Multiply, b"STBMV " }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangles_operations_diagonals_strides_and_band_edges_keep_guards() {
        for UPLO in *b"ul" {
            for TRANS in *b"ntc" {
                for DIAG in *b"un" {
                    for K in [0_i32, 1, 3] {
                        let upper_product = (UPLO == b'u') == (TRANS == b'n');
                        let expected = match (K == 0, DIAG == b'u', upper_product) {
                            (true, true, _) => [7.0_f64, 11.0],
                            (true, false, _) => [14.0_f64, 55.0],
                            (false, false, true) => [47.0_f64, 55.0],
                            (false, false, false) => [14.0_f64, 76.0],
                            (false, true, true) => [40.0_f64, 11.0],
                            (false, true, false) => [7.0_f64, 32.0],
                        };
                        let LDA = K + 3;
                        let guard = f64::from_bits(0x7ff0_0000_0000_02a5);
                        let mut A = vec![guard; (2 * LDA + 2) as usize];
                        let row = if UPLO == b'u' { K as usize } else { 0 };
                        A[row] = 2.0;
                        A[LDA as usize + row] = 5.0;
                        if K != 0 {
                            if UPLO == b'u' {
                                A[(LDA + K - 1) as usize] = 3.0;
                            } else {
                                A[1] = 3.0;
                            }
                        }
                        let A_before: Vec<_> = A.iter().map(|v| v.to_bits()).collect();
                        for INCX in [1_i32, 2, -1, -3] {
                            let last = INCX.unsigned_abs() as usize;
                            let (first, second) = if INCX > 0 { (0, last) } else { (last, 0) };
                            let mut X = vec![guard; last + 3];
                            X[first] = 7.0;
                            X[second] = 11.0;
                            let X_before: Vec<_> = X.iter().map(|v| v.to_bits()).collect();
                            DTBMV(UPLO, TRANS, DIAG, 2, K, &A, LDA, &mut X, INCX).unwrap();
                            assert_eq!(X[first].to_bits(), expected[0].to_bits());
                            assert_eq!(X[second].to_bits(), expected[1].to_bits());
                            assert_eq!(A.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), A_before);
                            for (index, value) in X.iter().enumerate() {
                                if index != first && index != second {
                                    assert_eq!(value.to_bits(), X_before[index]);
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
                DTBMV(UPLO, TRANS, DIAG, N, K, &[], LDA, &mut [], INCX),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"DTBMV ", INFO)
                })
            );
        }
        assert_eq!(
            DTBMV(b'U', b'N', b'U', 0, i32::MAX, &[], i32::MAX, &mut [], 0),
            Err(MatrixError::IntegerOverflow)
        );
    }

    #[test]
    fn empty_return_skips_starts_and_unreached_band_work() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                DTBMV(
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
    fn unit_singletons_keep_raw_words_and_skip_missing_diagonals() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1, 2, -1, -3] {
                    for K in [0, 1, i32::MAX - 1] {
                        for bits in [
                            0x8000_0000_0000_0000,
                            0x7ff8_0000_0000_00a5,
                            0x7ff0_0000_0000_00a5,
                        ] {
                            let mut X = [f64::from_bits(bits)];
                            DTBMV(UPLO, TRANS, b'U', 1, K, &[], K + 1, &mut X, INCX).unwrap();
                            assert_eq!(X[0].to_bits(), bits);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn zero_skips_apply_only_to_nontranspose_columns() {
        for UPLO in *b"UL" {
            let mut X = [-0.0_f64; 3];
            DTBMV(UPLO, b'N', b'N', 3, 1, &[], 2, &mut X, 1).unwrap();
            assert!(X.iter().all(|v| v.to_bits() == (-0.0_f64).to_bits()));
            assert!(matches!(
                DTBMV(UPLO, b'T', b'N', 1, 0, &[], 1, &mut X, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required: 1,
                    actual: 0
                })
            ));
        }
    }

    #[test]
    fn missing_diagonal_retains_prior_offdiagonal_store() {
        let mut X = [3.0_f64, 2.0];
        assert_eq!(
            DTBMV(b'U', b'N', b'N', 2, 1, &[0.0, 1.0, 5.0], 2, &mut X, 1),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(X, [13.0, 2.0]);
    }

    #[test]
    fn pre_store_band_starts_and_post_store_stride_updates_remain_distinct() {
        for UPLO in *b"UL" {
            let INCX = if UPLO == b'U' { i32::MIN } else { i32::MAX };
            let mut X = [3.0_f64];
            assert_eq!(
                DTBMV(UPLO, b'T', b'U', 1, 0, &[], 1, &mut X, INCX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(X, [3.0]);
            let INCX = if UPLO == b'U' { i32::MAX } else { i32::MIN };
            assert_eq!(
                DTBMV(UPLO, b'N', b'N', 1, 0, &[2.0], 1, &mut X, INCX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(X, [6.0]);
        }
    }

    #[test]
    fn j_plus_k_is_checked_before_min_but_skipped_zero_column_does_not_reach_it() {
        let mut X = [3.0_f64, 2.0];
        assert_eq!(
            DTBMV(b'L', b'N', b'U', 2, i32::MAX - 1, &[], i32::MAX, &mut X, 1),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(X, [3.0, 2.0]);
        let mut X = [3.0_f64, 0.0];
        DTBMV(
            b'L',
            b'N',
            b'U',
            2,
            i32::MAX - 1,
            &[0.0, 2.0],
            i32::MAX,
            &mut X,
            1,
        )
        .unwrap();
        assert_eq!(X, [3.0, 6.0]);
    }

    #[test]
    fn zero_width_unit_band_transports_entire_logical_vector_without_a() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1_i32, 2, -1, -3] {
                    let len = 1 + 2 * INCX.unsigned_abs() as usize;
                    let mut X = vec![f64::from_bits(0x7ff0_0000_0000_00a5); len + 2];
                    X[0] = -0.0;
                    X[len - 1] = 1.0;
                    let before: Vec<_> = X.iter().map(|v| v.to_bits()).collect();
                    DTBMV(UPLO, TRANS, b'U', 3, 0, &[], 1, &mut X, INCX).unwrap();
                    assert_eq!(X.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), before);
                }
            }
        }
    }
}
