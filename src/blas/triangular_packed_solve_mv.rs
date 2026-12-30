// STPSV, CTPSV, ZTPSV added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS3.7.0 BLAS/SRC/dtpsv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! The shared triangular traversal preserves each reached integer
//! expression and store, including zero skips and implicit unit diagonals.
use super::access::*;
use super::complex_triangular_mv::triangular_entry;

triangular_entry! {
    /// Solve op(A)*X=X in place with the original packed triangular algorithm.
    pub fn DTPSV(UPLO, TRANS, DIAG, N, AP: &[f64], X, INCX) { Solve, b"DTPSV " }
}
triangular_entry! {
    pub fn STPSV(UPLO, TRANS, DIAG, N, AP: &[f32], X, INCX) { Solve, b"STPSV " }
}
triangular_entry! {
    pub fn CTPSV(UPLO, TRANS, DIAG, N, AP: &[Complex32], X, INCX) { Solve, b"CTPSV " }
}
triangular_entry! {
    pub fn ZTPSV(UPLO, TRANS, DIAG, N, AP: &[Complex64], X, INCX) { Solve, b"ZTPSV " }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn poison() -> f64 {
        f64::from_bits(0xFFF8_0000_0000_002A)
    }

    #[test]
    fn original_argument_priority_precedes_empty_return() {
        for (UPLO, TRANS, DIAG, N, INCX, INFO) in [
            (b'?', b'?', b'?', -1, 0, 1),
            (b'U', b'?', b'?', -1, 0, 2),
            (b'U', b'N', b'?', -1, 0, 3),
            (b'U', b'N', b'U', -1, 0, 4),
            (b'U', b'N', b'U', 0, 0, 7),
        ] {
            assert_eq!(
                DTPSV(UPLO, TRANS, DIAG, N, &[], &mut [], INCX),
                Err(illegal(b"DTPSV ", INFO))
            );
        }
    }

    #[test]
    fn empty_return_skips_packed_product_starts_and_all_storage() {
        crate::blas::complex_triangular_mv::check_empty_solve(poison(), |u, t, d, x| {
            DTPSV(u, t, d, 0, &[], x, i32::MIN)
        });
    }

    #[test]
    fn unit_singletons_skip_packed_diagonal_and_keep_raw_words() {
        crate::blas::complex_triangular_mv::check_unit_solve(poison(), |u, t, inc, x| {
            DTPSV(u, t, b'U', 1, &[], x, inc)
        });
    }

    #[test]
    fn all_six_operations_diag_and_signed_stride_paths_follow_packing() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for DIAG in *b"UN" {
                    let mut packed = if UPLO == b'U' {
                        [2.0, 2.0, 4.0, 1.0, 2.0, 8.0]
                    } else {
                        [2.0, 2.0, 1.0, 4.0, 2.0, 8.0]
                    };
                    if DIAG == b'U' {
                        for index in if UPLO == b'U' { [0, 2, 5] } else { [0, 3, 5] } {
                            packed[index] = poison();
                        }
                    }
                    let mut AP = [poison(); 9];
                    AP[1..7].copy_from_slice(&packed);
                    let before_AP = AP.map(f64::to_bits);
                    let upper_n_or_lower_t = (UPLO == b'U') == (TRANS == b'N');
                    let rhs = match (DIAG, upper_n_or_lower_t) {
                        (b'N', true) => [9.0, 14.0, 24.0],
                        (b'N', false) => [2.0, 10.0, 29.0],
                        (_, true) => [8.0, 8.0, 3.0],
                        (_, false) => [1.0, 4.0, 8.0],
                    };
                    for INCX in [1_i32, 2, -1, -2, 3, -3] {
                        let step = INCX.unsigned_abs() as usize;
                        let positions = if INCX > 0 {
                            [1, 1 + step, 1 + 2 * step]
                        } else {
                            [1 + 2 * step, 1 + step, 1]
                        };
                        let mut X = [poison(); 9];
                        for (position, value) in positions.into_iter().zip(rhs) {
                            X[position] = value;
                        }
                        let before = X.map(f64::to_bits);
                        DTPSV(UPLO, TRANS, DIAG, 3, &AP[1..], &mut X[1..], INCX).unwrap();
                        for (position, expected) in positions.into_iter().zip([1.0_f64, 2.0, 3.0]) {
                            assert_eq!(X[position].to_bits(), expected.to_bits());
                        }
                        for (index, value) in X.into_iter().enumerate() {
                            if !positions.contains(&index) {
                                assert_eq!(value.to_bits(), before[index]);
                            }
                        }
                        assert_eq!(AP.map(f64::to_bits), before_AP);
                    }
                }
            }
        }
    }

    #[test]
    fn no_transpose_zero_skip_does_not_skip_transposed_division() {
        for UPLO in *b"UL" {
            for INCX in [1, 2, -2] {
                let mut X = [-0.0_f64];
                DTPSV(UPLO, b'N', b'N', 1, &[], &mut X, INCX).unwrap();
                assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
                for TRANS in *b"TC" {
                    assert!(matches!(
                        DTPSV(UPLO, TRANS, b'N', 1, &[], &mut X, INCX),
                        Err(MatrixError::InsufficientStorage { array: "AP", .. })
                    ));
                    assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
                }
            }
        }
    }

    #[test]
    fn reached_missing_packed_diagonal_retains_distinct_store_prefixes() {
        let mut X = [2.0, 6.0];
        assert!(matches!(
            DTPSV(b'L', b'N', b'N', 2, &[2.0, 2.0], &mut X, 1),
            Err(MatrixError::InsufficientStorage {
                array: "AP",
                required: 3,
                actual: 2
            })
        ));
        assert_eq!(X, [1.0, 4.0]);
        let mut X = [2.0, 6.0];
        assert!(matches!(
            DTPSV(b'U', b'T', b'N', 2, &[2.0, 2.0], &mut X, 1),
            Err(MatrixError::InsufficientStorage {
                array: "AP",
                required: 3,
                actual: 2
            })
        ));
        assert_eq!(X, [1.0, 6.0]);
    }

    #[test]
    fn original_packed_product_is_checked_only_in_reached_branches() {
        for (UPLO, TRANS) in [(b'U', b'N'), (b'L', b'T'), (b'L', b'C')] {
            assert_eq!(
                DTPSV(UPLO, TRANS, b'U', 65_535, &[], &mut [], 1),
                Err(MatrixError::IntegerOverflow)
            );
        }
        for (UPLO, TRANS) in [(b'L', b'N'), (b'U', b'T'), (b'U', b'C')] {
            assert!(matches!(
                DTPSV(UPLO, TRANS, b'U', 65_535, &[], &mut [], 1),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 1,
                    actual: 0
                })
            ));
        }
        assert!(matches!(
            DTPSV(b'U', b'N', b'U', 46_340, &[], &mut [], 1),
            Err(MatrixError::InsufficientStorage {
                array: "X",
                required: 46_340,
                actual: 0
            })
        ));
    }

    #[test]
    fn reached_start_and_post_store_stride_overflows_preserve_prefix() {
        let mut X = [2.0, 6.0];
        let before = X.map(f64::to_bits);
        assert_eq!(
            DTPSV(b'U', b'N', b'U', 2, &[], &mut X, i32::MIN),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(X.map(f64::to_bits), before);
        for (UPLO, TRANS, INCX) in [
            (b'L', b'N', i32::MAX),
            (b'U', b'N', i32::MIN),
            (b'U', b'T', i32::MAX),
            (b'L', b'T', i32::MIN),
        ] {
            let mut X = [2.0];
            assert_eq!(
                DTPSV(UPLO, TRANS, b'N', 1, &[2.0], &mut X, INCX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(X, [1.0]);
        }
    }

    #[test]
    fn singular_packed_diagonal_keeps_skip_and_source_ieee_division() {
        let mut X = [-0.0_f64];
        DTPSV(b'U', b'N', b'N', 1, &[0.0], &mut X, 1).unwrap();
        assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
        DTPSV(b'U', b'T', b'N', 1, &[0.0], &mut X, 1).unwrap();
        assert!(X[0].is_nan());
        let mut X = [1.0];
        DTPSV(b'U', b'C', b'N', 1, &[0.0], &mut X, 1).unwrap();
        assert_eq!(X[0], f64::INFINITY);
    }
}
