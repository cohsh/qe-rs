// STRSV, CTRSV, ZTRSV added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS3.7.0 BLAS/SRC/dtrsv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! The shared triangular traversal preserves each reached integer
//! expression and store, including zero skips and implicit unit diagonals.
use super::access::*;
use super::complex_triangular_mv::triangular_entry;

triangular_entry! {
    /// Solve op(A)*X=X in place using the original triangular scalar algorithm.
    pub fn DTRSV(UPLO, TRANS, DIAG, N, A: &[f64], (LDA), X, INCX) { Solve, b"DTRSV " }
}
triangular_entry! {
    pub fn STRSV(UPLO, TRANS, DIAG, N, A: &[f32], (LDA), X, INCX) { Solve, b"STRSV " }
}
triangular_entry! {
    pub fn CTRSV(UPLO, TRANS, DIAG, N, A: &[Complex32], (LDA), X, INCX) { Solve, b"CTRSV " }
}
triangular_entry! {
    pub fn ZTRSV(UPLO, TRANS, DIAG, N, A: &[Complex64], (LDA), X, INCX) { Solve, b"ZTRSV " }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poison() -> f64 {
        f64::from_bits(0xFFF8_0000_0000_002A)
    }

    #[test]
    fn conjugate_solve_divides_by_the_conjugated_diagonal_with_reversed_stride() {
        let z = |re, im| Complex32 { re, im };
        let guard = z(97.0, -31.0);
        let a = [z(0.0, 1.0), guard, z(1.0, 1.0), z(2.0, 0.0)];
        let mut x = [z(-1.0, 3.0), guard, z(2.0, -1.0)];
        CTRSV(b'U', b'C', b'N', 2, &a, 2, &mut x, -2).unwrap();
        assert_eq!(x, [z(-2.0, 1.0), guard, z(1.0, 2.0)]);
    }

    #[test]
    fn original_argument_priority_precedes_empty_return() {
        for (UPLO, TRANS, DIAG, N, LDA, INCX, INFO) in [
            (b'?', b'?', b'?', -1, 0, 0, 1),
            (b'U', b'?', b'?', -1, 0, 0, 2),
            (b'U', b'N', b'?', -1, 0, 0, 3),
            (b'U', b'N', b'U', -1, 0, 0, 4),
            (b'U', b'N', b'U', 0, 0, 0, 6),
            (b'U', b'N', b'U', 0, 1, 0, 8),
        ] {
            assert_eq!(
                DTRSV(UPLO, TRANS, DIAG, N, &[], LDA, &mut [], INCX),
                Err(illegal(b"DTRSV ", INFO))
            );
        }
    }

    #[test]
    fn empty_return_preserves_raw_storage_without_start_arithmetic() {
        crate::blas::complex_triangular_mv::check_empty_solve(poison(), |u, t, d, x| {
            DTRSV(u, t, d, 0, &[], 1, x, i32::MIN)
        });
    }

    #[test]
    fn unit_singletons_skip_diagonal_and_preserve_raw_words() {
        crate::blas::complex_triangular_mv::check_unit_solve(poison(), |u, t, inc, x| {
            DTRSV(u, t, b'U', 1, &[], 1, x, inc)
        });
    }

    #[test]
    fn six_operations_diag_and_signed_stride_paths_keep_guards() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for DIAG in *b"UN" {
                    let mut A = [poison(); 8];
                    if DIAG == b'N' {
                        A[0] = 2.0;
                        A[4] = 4.0;
                    }
                    A[if UPLO == b'U' { 3 } else { 1 }] = 2.0;
                    let before_A = A.map(f64::to_bits);
                    let upper_n_or_lower_t = (UPLO == b'U') == (TRANS == b'N');
                    let rhs = match (DIAG, upper_n_or_lower_t) {
                        (b'N', true) => [6.0, 8.0],
                        (b'N', false) => [2.0, 10.0],
                        (_, true) => [5.0, 2.0],
                        (_, false) => [1.0, 4.0],
                    };
                    for INCX in [1_i32, 2, -1, -2, 3, -3] {
                        let step = INCX.unsigned_abs() as usize;
                        let positions = if INCX > 0 {
                            [1, 1 + step]
                        } else {
                            [1 + step, 1]
                        };
                        let mut X = [poison(); 7];
                        X[positions[0]] = rhs[0];
                        X[positions[1]] = rhs[1];
                        let before = X.map(f64::to_bits);
                        DTRSV(UPLO, TRANS, DIAG, 2, &A, 3, &mut X[1..], INCX).unwrap();
                        assert_eq!(
                            [X[positions[0]].to_bits(), X[positions[1]].to_bits()],
                            [1.0_f64.to_bits(), 2.0_f64.to_bits()]
                        );
                        for (index, value) in X.into_iter().enumerate() {
                            if !positions.contains(&index) {
                                assert_eq!(value.to_bits(), before[index]);
                            }
                        }
                        assert_eq!(A.map(f64::to_bits), before_A);
                    }
                }
            }
        }
    }

    #[test]
    fn no_transpose_zero_skip_is_not_a_transpose_shortcut() {
        for UPLO in *b"UL" {
            for INCX in [1, 2, -2] {
                let mut X = [-0.0_f64];
                DTRSV(UPLO, b'N', b'N', 1, &[], 1, &mut X, INCX).unwrap();
                assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
                for TRANS in *b"TC" {
                    assert!(matches!(
                        DTRSV(UPLO, TRANS, b'N', 1, &[], 1, &mut X, INCX),
                        Err(MatrixError::InsufficientStorage { array: "A", .. })
                    ));
                    assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
                }
            }
        }
    }

    #[test]
    fn reached_missing_diagonal_retains_source_specific_store_prefix() {
        let mut X = [2.0, 6.0];
        assert!(matches!(
            DTRSV(b'L', b'N', b'N', 2, &[2.0, 2.0], 2, &mut X, 1),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 2
            })
        ));
        assert_eq!(X, [1.0, 4.0]);
        let mut X = [2.0, 6.0];
        assert!(matches!(
            DTRSV(b'U', b'T', b'N', 2, &[2.0, poison(), 2.0], 2, &mut X, 1),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        ));
        assert_eq!(X, [1.0, 6.0]);
    }

    #[test]
    fn reached_start_and_post_store_steps_keep_integer_semantics() {
        let mut X = [2.0, 6.0];
        let before = X.map(f64::to_bits);
        assert_eq!(
            DTRSV(b'U', b'N', b'U', 2, &[], 2, &mut X, i32::MIN),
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
                DTRSV(UPLO, TRANS, b'N', 1, &[2.0], 1, &mut X, INCX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(X, [1.0]);
        }
    }

    #[test]
    fn singular_diagonal_keeps_reference_skip_and_ieee_division() {
        let mut X = [-0.0_f64];
        DTRSV(b'U', b'N', b'N', 1, &[0.0], 1, &mut X, 1).unwrap();
        assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
        DTRSV(b'U', b'T', b'N', 1, &[0.0], 1, &mut X, 1).unwrap();
        assert!(X[0].is_nan());
        let mut X = [1.0];
        DTRSV(b'U', b'C', b'N', 1, &[0.0], 1, &mut X, 1).unwrap();
        assert_eq!(X[0], f64::INFINITY);
    }
}
