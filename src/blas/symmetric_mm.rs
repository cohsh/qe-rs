// SSYMM added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS 3.7.0 BLAS/SRC/dsymm.f at QE7.6 LAPACK
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Original 11181 B, SHA256
// 8a5561ef5a49018c8fcb2f5e358124e1a34a2420345536fe879622d5929e39c0.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Real symmetric matrix multiplication in single and double precision.
//!
//! Only the selected triangle of A is referenced. A and B may overlap
//! each other. The mutable destination C is disjoint. Reached bounds errors
//! preserve earlier stores and each source INTEGER step is checked.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::collapsible_else_if,
    clippy::assign_op_pattern,
    reason = "Retain original arguments, declarations, branches and operand order"
)]

use super::access::Real;
#[cfg(test)]
use super::access::XERBLA;
use super::access::{
    LSAME, MatrixError, matrix_get, matrix_set, source_add, source_do, source_sub,
};

// Original C := ALPHA*A*B+BETA*C or ALPHA*B*A+BETA*C.
// UPLO selects the stored triangle of real symmetric A.
// Invalid original arguments return the existing structured XERBLA event.
super::access::matrix_kernel! {
fn dsymm_kernel<R:Real>(SIDE, UPLO, M, N, ALPHA, A, LDA, B, LDB, BETA, C:out, LDC) [R] {
    let (mut TEMP1, mut TEMP2, mut I, mut J, mut K);
    let UPPER=super::access::structured_check::<R>(b"DSYMM ", SIDE,UPLO,M,N,LDA,LDB,LDC)?;
    if super::access::quick_product(M,N,1,ALPHA,BETA,||super::access::scale_matrix(M, N, None, BETA, C, LDC))? {
        return Ok(());
    }


    let zero = R::ZERO;
    if LSAME(SIDE, b'L') {
        if UPPER {
            source_do!(J, 1_i32, N, 1_i32, {
                source_do!(I, 1_i32, M, 1_i32, {
                    TEMP1 = ALPHA * matrix_get(B, I, J, LDB, "B")?;
                    TEMP2 = zero;
                    source_do!(K, 1_i32, source_sub(I, 1)?, 1_i32, {
                        let value =
                            matrix_get(C, K, J, LDC, "C")? + TEMP1 * matrix_get(A, K, I, LDA, "A")?;
                        matrix_set(C, K, J, LDC, "C", value)?;
                        TEMP2 =
                            TEMP2 + matrix_get(B, K, J, LDB, "B")? * matrix_get(A, K, I, LDA, "A")?;
                    });
                    if BETA == zero {
                        let value = TEMP1 * matrix_get(A, I, I, LDA, "A")? + ALPHA * TEMP2;
                        matrix_set(C, I, J, LDC, "C", value)?;
                    } else {
                        let value = BETA * matrix_get(C, I, J, LDC, "C")?
                            + TEMP1 * matrix_get(A, I, I, LDA, "A")?
                            + ALPHA * TEMP2;
                        matrix_set(C, I, J, LDC, "C", value)?;
                    }
                });
            });
        } else {
            source_do!(J, 1_i32, N, 1_i32, {
                source_do!(I, M, 1_i32, -1_i32, {
                    TEMP1 = ALPHA * matrix_get(B, I, J, LDB, "B")?;
                    TEMP2 = zero;
                    source_do!(K, source_add(I, 1)?, M, 1_i32, {
                        let value =
                            matrix_get(C, K, J, LDC, "C")? + TEMP1 * matrix_get(A, K, I, LDA, "A")?;
                        matrix_set(C, K, J, LDC, "C", value)?;
                        TEMP2 =
                            TEMP2 + matrix_get(B, K, J, LDB, "B")? * matrix_get(A, K, I, LDA, "A")?;
                    });
                    if BETA == zero {
                        let value = TEMP1 * matrix_get(A, I, I, LDA, "A")? + ALPHA * TEMP2;
                        matrix_set(C, I, J, LDC, "C", value)?;
                    } else {
                        let value = BETA * matrix_get(C, I, J, LDC, "C")?
                            + TEMP1 * matrix_get(A, I, I, LDA, "A")?
                            + ALPHA * TEMP2;
                        matrix_set(C, I, J, LDC, "C", value)?;
                    }
                });
            });
        }
    } else {
        source_do!(J, 1_i32, N, 1_i32, {
            TEMP1 = ALPHA * matrix_get(A, J, J, LDA, "A")?;
            if BETA == zero {
                source_do!(I, 1_i32, M, 1_i32, {
                    let value = TEMP1 * matrix_get(B, I, J, LDB, "B")?;
                    matrix_set(C, I, J, LDC, "C", value)?;
                });
            } else {
                source_do!(I, 1_i32, M, 1_i32, {
                    let value = BETA * matrix_get(C, I, J, LDC, "C")?
                        + TEMP1 * matrix_get(B, I, J, LDB, "B")?;
                    matrix_set(C, I, J, LDC, "C", value)?;
                });
            }
            source_do!(K, 1_i32, source_sub(J, 1)?, 1_i32, {
                if UPPER {
                    TEMP1 = ALPHA * matrix_get(A, K, J, LDA, "A")?;
                } else {
                    TEMP1 = ALPHA * matrix_get(A, J, K, LDA, "A")?;
                }
                source_do!(I, 1_i32, M, 1_i32, {
                    let value =
                        matrix_get(C, I, J, LDC, "C")? + TEMP1 * matrix_get(B, I, K, LDB, "B")?;
                    matrix_set(C, I, J, LDC, "C", value)?;
                });
            });
            source_do!(K, source_add(J, 1)?, N, 1_i32, {
                if UPPER {
                    TEMP1 = ALPHA * matrix_get(A, J, K, LDA, "A")?;
                } else {
                    TEMP1 = ALPHA * matrix_get(A, K, J, LDA, "A")?;
                }
                source_do!(I, 1_i32, M, 1_i32, {
                    let value =
                        matrix_get(C, I, J, LDC, "C")? + TEMP1 * matrix_get(B, I, K, LDB, "B")?;
                    matrix_set(C, I, J, LDC, "C", value)?;
                });
            });
        });
    }
    Ok(())
}
}

super::access::matrix_entries! {
    pub fn DSYMM(SIDE, UPLO, M, N, ALPHA, A, LDA, B, LDB, BETA, C:out, LDC) { "dsymm.f", f64, dsymm_kernel }
    pub fn SSYMM(SIDE, UPLO, M, N, ALPHA, A, LDA, B, LDB, BETA, C:out, LDC) { "ssymm.f", f32, dsymm_kernel }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poison() -> f64 {
        f64::from_bits(0x7ff0_0000_0000_0051)
    }

    #[test]
    fn argument_priority_precedes_empty_and_zero_alpha_returns() {
        for (SIDE, UPLO, M, N, LDA, LDB, LDC, INFO) in [
            (b'?', b'?', -1, -1, 0, 0, 0, 1),
            (b'L', b'?', -1, -1, 0, 0, 0, 2),
            (b'L', b'U', -1, -1, 0, 0, 0, 3),
            (b'R', b'L', 0, -1, 0, 0, 0, 4),
            (b'L', b'U', 2, 0, 1, 0, 0, 7),
            (b'R', b'L', 0, 2, 1, 0, 0, 7),
            (b'L', b'U', 2, 0, 2, 1, 0, 9),
            (b'L', b'U', 2, 0, 2, 2, 1, 12),
        ] {
            assert_eq!(
                DSYMM(SIDE, UPLO, M, N, 0.0, &[], LDA, &[], LDB, 1.0, &mut [], LDC),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"DSYMM ", INFO)
                })
            );
        }
    }

    #[test]
    fn global_quicks_preserve_raw_storage_and_unused_large_bounds() {
        for SIDE in *b"Lr" {
            for UPLO in *b"Ul" {
                let mut C = [poison()];
                let before = C[0].to_bits();
                DSYMM(
                    SIDE,
                    UPLO,
                    0,
                    i32::MAX,
                    poison(),
                    &[],
                    if SIDE == b'L' { 1 } else { i32::MAX },
                    &[],
                    1,
                    poison(),
                    &mut C,
                    1,
                )
                .unwrap();
                assert_eq!(C[0].to_bits(), before);
                DSYMM(
                    SIDE,
                    UPLO,
                    i32::MAX,
                    0,
                    poison(),
                    &[],
                    if SIDE == b'L' { i32::MAX } else { 1 },
                    &[],
                    i32::MAX,
                    poison(),
                    &mut C,
                    i32::MAX,
                )
                .unwrap();
                assert_eq!(C[0].to_bits(), before);
                DSYMM(
                    SIDE,
                    UPLO,
                    i32::MAX,
                    i32::MAX,
                    -0.0,
                    &[],
                    i32::MAX,
                    &[],
                    i32::MAX,
                    1.0,
                    &mut C,
                    i32::MAX,
                )
                .unwrap();
                assert_eq!(C[0].to_bits(), before);
            }
        }
    }

    #[test]
    fn zero_alpha_scales_only_c_and_preserves_padding() {
        for SIDE in *b"LR" {
            for UPLO in *b"UL" {
                for (BETA, expected) in [(-0.0, 0.0_f64), (-2.0, -2.0_f64)] {
                    let mut C = [poison(); 7];
                    if BETA != 0.0 {
                        for index in [0, 1, 3, 4] {
                            C[index] = 1.0;
                        }
                    }
                    DSYMM(SIDE, UPLO, 2, 2, 0.0, &[], 2, &[], 2, BETA, &mut C, 3).unwrap();
                    for (index, actual) in C.into_iter().enumerate() {
                        assert_eq!(
                            actual.to_bits(),
                            if matches!(index, 0 | 1 | 3 | 4) {
                                expected.to_bits()
                            } else {
                                poison().to_bits()
                            }
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn side_and_triangle_paths_preserve_symmetric_entries_and_guards() {
        for SIDE in *b"Lr" {
            for UPLO in *b"Ul" {
                let mut A = [poison(); 7];
                A[0] = 2.0;
                A[4] = -1.0;
                A[if UPLO == b'U' { 3 } else { 1 }] = 5.0;
                let before_A = A.map(f64::to_bits);
                let mut B = [poison(); 9];
                B[0] = 1.0;
                B[1] = 0.0;
                B[4] = 0.0;
                B[5] = 1.0;
                let before_B = B.map(f64::to_bits);
                for (ALPHA, BETA, expected) in [
                    (1.0, 0.0, [2.0, 5.0, 5.0, -1.0]),
                    (1.0, 1.0, [3.0, 6.0, 6.0, 0.0]),
                    (2.0, -1.0, [3.0, 9.0, 9.0, -3.0]),
                ] {
                    let mut C = [poison(); 7];
                    if BETA != 0.0 {
                        for index in [0, 1, 3, 4] {
                            C[index] = 1.0;
                        }
                    }
                    DSYMM(SIDE, UPLO, 2, 2, ALPHA, &A, 3, &B, 4, BETA, &mut C, 3).unwrap();
                    for (position, wanted) in [0, 1, 3, 4].into_iter().zip(expected) {
                        assert_eq!(C[position], wanted);
                    }
                    for position in [2, 5, 6] {
                        assert_eq!(C[position].to_bits(), poison().to_bits());
                    }
                    assert_eq!(A.map(f64::to_bits), before_A);
                    assert_eq!(B.map(f64::to_bits), before_B);
                }
            }
        }
    }

    #[test]
    fn reached_short_a_retains_side_and_triangle_store_prefixes() {
        let A = [1.0, poison(), 2.0];
        let mut C = [poison(); 2];
        assert_eq!(
            DSYMM(b'L', b'U', 2, 1, 1.0, &A, 2, &[1.0, 1.0], 2, 0.0, &mut C, 2),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(C[0], 3.0);
        assert_eq!(C[1].to_bits(), poison().to_bits());
        let mut C = [poison(); 2];
        assert_eq!(
            DSYMM(b'L', b'L', 2, 1, 1.0, &A, 2, &[1.0, 1.0], 2, 0.0, &mut C, 2),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(C.map(f64::to_bits), [poison().to_bits(); 2]);
        let mut C = [poison(); 4];
        assert_eq!(
            DSYMM(
                b'R',
                b'U',
                2,
                2,
                1.0,
                &A,
                2,
                &[1.0, 0.0, 0.0, 1.0],
                2,
                0.0,
                &mut C,
                2
            ),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(C[0], 1.0);
        assert_eq!(C[1], 2.0);
        assert_eq!(C[2].to_bits(), poison().to_bits());
        assert_eq!(C[3].to_bits(), poison().to_bits());
    }

    #[test]
    fn reached_short_b_and_c_preserve_earlier_completed_stores() {
        let A = [1.0, poison(), 1.0, 1.0];
        let mut C = [poison(); 2];
        assert_eq!(
            DSYMM(b'L', b'U', 2, 1, 1.0, &A, 2, &[1.0], 2, 0.0, &mut C, 2),
            Err(MatrixError::InsufficientStorage {
                array: "B",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(C[0], 1.0);
        assert_eq!(C[1].to_bits(), poison().to_bits());
        let mut C = [poison()];
        assert_eq!(
            DSYMM(b'L', b'U', 2, 1, 1.0, &A, 2, &[1.0, 1.0], 2, 0.0, &mut C, 2),
            Err(MatrixError::InsufficientStorage {
                array: "C",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(C[0], 2.0);
        let mut C = [poison(); 2];
        assert_eq!(
            DSYMM(b'R', b'U', 2, 1, 1.0, &[1.0], 1, &[1.0], 2, 0.0, &mut C, 2),
            Err(MatrixError::InsufficientStorage {
                array: "B",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(C[0], 1.0);
        assert_eq!(C[1].to_bits(), poison().to_bits());
    }

    #[test]
    fn zero_entries_do_not_introduce_a_or_b_skip() {
        for SIDE in *b"LR" {
            for UPLO in *b"UL" {
                let mut C = [poison()];
                DSYMM(
                    SIDE,
                    UPLO,
                    1,
                    1,
                    1.0,
                    &[f64::INFINITY],
                    1,
                    &[0.0],
                    1,
                    0.0,
                    &mut C,
                    1,
                )
                .unwrap();
                assert!(C[0].is_nan());
                let mut C = [poison()];
                let array = if SIDE == b'L' { "B" } else { "A" };
                assert_eq!(
                    DSYMM(SIDE, UPLO, 1, 1, 1.0, &[], 1, &[], 1, 0.0, &mut C, 1),
                    Err(MatrixError::InsufficientStorage {
                        array,
                        required: 1,
                        actual: 0
                    })
                );
                assert_eq!(C[0].to_bits(), poison().to_bits());
            }
        }
    }

    #[test]
    fn source_loops_check_empty_bounds_and_final_steps_after_body() {
        fn final_step(updates: &mut usize) -> Result<(), MatrixError> {
            let mut I;
            source_do!(I, i32::MAX, i32::MAX, 1_i32, {
                *updates += 1;
            });
            Ok(())
        }
        fn empty_and_descending(updates: &mut usize) -> Result<(), MatrixError> {
            let mut I;
            source_do!(I, 2_i32, 1_i32, 1_i32, {
                *updates += 1;
            });
            assert_eq!(I, 2);
            source_do!(I, 1_i32, 1_i32, -1_i32, {
                *updates += 1;
            });
            assert_eq!(I, 0);
            Ok(())
        }
        let mut updates = 0;
        assert_eq!(final_step(&mut updates), Err(MatrixError::IntegerOverflow));
        assert_eq!(updates, 1);
        updates = 0;
        empty_and_descending(&mut updates).unwrap();
        assert_eq!(updates, 1);
    }
}
