// STBSV, CTBSV, ZTBSV added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS3.7.0 BLAS/SRC/dtbsv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! The shared triangular traversal preserves each reached integer
//! expression and store, including zero skips and implicit unit diagonals.
use super::access::*;
use super::complex_triangular_mv::triangular_entry;

triangular_entry! {
    /// Solve op(A)*X=X with the original scalar triangular band algorithm.
    pub fn DTBSV(UPLO, TRANS, DIAG, N, (K), A: &[f64], (LDA), X, INCX) { Solve, b"DTBSV " }
}
triangular_entry! {
    pub fn STBSV(UPLO, TRANS, DIAG, N, (K), A: &[f32], (LDA), X, INCX) { Solve, b"STBSV " }
}
triangular_entry! {
    pub fn CTBSV(UPLO, TRANS, DIAG, N, (K), A: &[Complex32], (LDA), X, INCX) { Solve, b"CTBSV " }
}
triangular_entry! {
    pub fn ZTBSV(UPLO, TRANS, DIAG, N, (K), A: &[Complex64], (LDA), X, INCX) { Solve, b"ZTBSV " }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poison() -> f64 {
        f64::from_bits(0xFFF8_0000_0000_004B)
    }

    #[test]
    fn original_argument_priority_and_k_plus_one_precede_quick_return() {
        for (UPLO, TRANS, DIAG, N, K, LDA, INCX, INFO) in [
            (b'?', b'?', b'?', -1, -1, 0, 0, 1),
            (b'U', b'?', b'?', -1, -1, 0, 0, 2),
            (b'U', b'N', b'?', -1, -1, 0, 0, 3),
            (b'U', b'N', b'U', -1, -1, 0, 0, 4),
            (b'U', b'N', b'U', 0, -1, 0, 0, 5),
            (b'U', b'N', b'U', 0, 1, 1, 0, 7),
            (b'U', b'N', b'U', 0, 1, 2, 0, 9),
        ] {
            assert_eq!(
                DTBSV(UPLO, TRANS, DIAG, N, K, &[], LDA, &mut [], INCX),
                Err(illegal(b"DTBSV ", INFO))
            );
        }
        assert_eq!(
            DTBSV(b'L', b'N', b'U', 0, i32::MAX, &[], i32::MAX, &mut [], 0),
            Err(MatrixError::IntegerOverflow)
        );
    }

    #[test]
    fn empty_return_skips_unreached_starts_and_band_arithmetic() {
        crate::blas::complex_triangular_mv::check_empty_solve(poison(), |u, t, d, x| {
            DTBSV(u, t, d, 0, i32::MAX - 1, &[], i32::MAX, x, i32::MIN)
        });
    }

    #[test]
    fn unit_singletons_skip_diagonal_and_keep_all_raw_words() {
        for K in [0, 1, 4] {
            crate::blas::complex_triangular_mv::check_unit_solve(poison(), |u, t, inc, x| {
                DTBSV(u, t, b'U', 1, K, &[], K + 1, x, inc)
            });
        }
    }

    #[test]
    fn six_operations_diag_signed_strides_and_band_edges_keep_guards() {
        let full = [[2.0, 1.0, 4.0], [1.0, 4.0, -2.0], [4.0, -2.0, 8.0]];
        for UPLO in *b"Ul" {
            let upper = UPLO == b'U';
            for TRANS in *b"NtC" {
                for DIAG in *b"Un" {
                    let unit = DIAG == b'U';
                    for K in [0_i32, 1, 2, 4] {
                        let LDA = K + 3;
                        let mut A = vec![poison(); LDA as usize * 3];
                        for (i, row) in full.iter().enumerate() {
                            for (j, &value) in row.iter().enumerate() {
                                if (upper && i <= j || !upper && i >= j)
                                    && i.abs_diff(j) <= K as usize
                                    && !(unit && i == j)
                                {
                                    let band = if upper { K as usize + i - j } else { i - j };
                                    A[j * LDA as usize + band] = value;
                                }
                            }
                        }
                        let A_before: Vec<_> = A.iter().copied().map(f64::to_bits).collect();
                        let forward = upper == (TRANS == b'N');
                        let rhs = match (K, unit, forward) {
                            (0, true, _) => [1.0, 2.0, 3.0],
                            (0, false, _) => [2.0, 8.0, 24.0],
                            (1, true, true) => [3.0, -4.0, 3.0],
                            (1, true, false) => [1.0, 3.0, -1.0],
                            (1, false, true) => [4.0, 2.0, 24.0],
                            (1, false, false) => [2.0, 9.0, 20.0],
                            (_, true, true) => [15.0, -4.0, 3.0],
                            (_, true, false) => [1.0, 3.0, 3.0],
                            (_, false, true) => [16.0, 2.0, 24.0],
                            (_, false, false) => [2.0, 9.0, 24.0],
                        };
                        for INCX in [1_i32, 2, 3, -1, -2, -3] {
                            let span = 1 + 2 * INCX.unsigned_abs() as usize;
                            let start = if INCX > 0 { 0 } else { span - 1 };
                            let positions =
                                [0_i32, 1, 2].map(|i| 2 + (start as i32 + i * INCX) as usize);
                            let mut X = vec![poison(); span + 4];
                            for (index, value) in positions.into_iter().zip(rhs) {
                                X[index] = value;
                            }
                            let before: Vec<_> = X.iter().copied().map(f64::to_bits).collect();
                            DTBSV(UPLO, TRANS, DIAG, 3, K, &A, LDA, &mut X[2..], INCX).unwrap();
                            for (index, value) in positions.into_iter().zip([1.0_f64, 2.0, 3.0]) {
                                assert_eq!(X[index].to_bits(), value.to_bits());
                            }
                            for (index, &word) in before.iter().enumerate() {
                                if !positions.contains(&index) {
                                    assert_eq!(X[index].to_bits(), word);
                                }
                            }
                            assert_eq!(
                                A.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
                                A_before
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn current_x_zero_skips_do_not_become_transpose_shortcuts() {
        let mut upper = [1.0, 1.0];
        DTBSV(
            b'U',
            b'N',
            b'N',
            2,
            1,
            &[poison(), poison(), 1.0, 1.0],
            2,
            &mut upper,
            1,
        )
        .unwrap();
        assert_eq!(upper, [0.0, 1.0]);
        let mut lower = [1.0, 1.0];
        DTBSV(
            b'L',
            b'N',
            b'N',
            2,
            1,
            &[1.0, 1.0, poison(), poison()],
            2,
            &mut lower,
            1,
        )
        .unwrap();
        assert_eq!(lower, [1.0, 0.0]);
        for UPLO in *b"UL" {
            let mut X = [0.0, -0.0, 0.0];
            let before = X.map(f64::to_bits);
            DTBSV(UPLO, b'N', b'N', 3, 1, &[], 2, &mut X, 1).unwrap();
            assert_eq!(X.map(f64::to_bits), before);
            assert!(matches!(
                DTBSV(UPLO, b'T', b'N', 3, 1, &[], 2, &mut X, 1),
                Err(MatrixError::InsufficientStorage { array: "A", .. })
            ));
        }
    }

    #[test]
    fn reached_missing_band_storage_retains_distinct_store_prefixes() {
        let mut X = [2.0, 6.0];
        assert!(matches!(
            DTBSV(b'L', b'N', b'N', 2, 1, &[2.0], 2, &mut X, 1),
            Err(MatrixError::InsufficientStorage { array: "A", .. })
        ));
        assert_eq!(X, [1.0, 6.0]);
        let mut X = [2.0, 6.0];
        assert!(matches!(
            DTBSV(b'L', b'T', b'N', 2, 1, &[2.0], 2, &mut X, 1),
            Err(MatrixError::InsufficientStorage { array: "A", .. })
        ));
        assert_eq!(X, [2.0, 6.0]);
        let mut X = [2.0, 6.0];
        assert!(matches!(
            DTBSV(b'U', b'T', b'N', 2, 1, &[poison(), 2.0, 4.0], 2, &mut X, 1),
            Err(MatrixError::InsufficientStorage { array: "A", .. })
        ));
        assert_eq!(X, [1.0, 6.0]);
    }

    #[test]
    fn pre_column_kx_updates_and_post_store_steps_keep_source_order() {
        for (UPLO, INCX) in [(b'L', i32::MAX), (b'U', i32::MIN)] {
            let mut X = [2.0];
            assert_eq!(
                DTBSV(UPLO, b'N', b'N', 1, 0, &[2.0], 1, &mut X, INCX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(X, [2.0]);
        }
        for (UPLO, INCX) in [(b'U', i32::MAX), (b'L', i32::MIN)] {
            let mut X = [2.0];
            assert_eq!(
                DTBSV(UPLO, b'T', b'N', 1, 0, &[2.0], 1, &mut X, INCX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(X, [1.0]);
        }
    }

    #[test]
    fn reached_j_plus_k_is_checked_before_clipping_the_band_window() {
        let mut X = [0.0, 1.0];
        assert_eq!(
            DTBSV(b'L', b'N', b'U', 2, i32::MAX - 1, &[], i32::MAX, &mut X, 1),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(X, [0.0, 1.0]);
    }

    #[test]
    fn singular_band_diagonal_retains_skip_and_ieee_division() {
        for UPLO in *b"UL" {
            let mut X = [-0.0];
            DTBSV(UPLO, b'N', b'N', 1, 0, &[0.0], 1, &mut X, 1).unwrap();
            assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
            DTBSV(UPLO, b'T', b'N', 1, 0, &[0.0], 1, &mut X, 1).unwrap();
            assert!(X[0].is_nan());
            let mut X = [1.0];
            DTBSV(UPLO, b'N', b'N', 1, 0, &[0.0], 1, &mut X, 1).unwrap();
            assert_eq!(X[0].to_bits(), f64::INFINITY.to_bits());
        }
    }
}
