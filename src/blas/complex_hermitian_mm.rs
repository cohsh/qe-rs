// Derived from Reference BLAS 3.7.0 BLAS/SRC/zhemm.f at QE7.6 LAPACK
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Original11371B SHA256
// f912b9e2a1f4599d5b394fb4213856e579a8ce281a9af687472a84f3c2285cea.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! ZHEMM and the shared traversal for ZSYMM.
//!
//! Both variants retain the left-lower descending row loop, the two right
//! column ranges and the original order of stores to C. ZHEMM conjugates
//! the mirrored triangle and promotes the real diagonal to complex before
//! multiplication. The symmetric variant uses both components unchanged.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::collapsible_else_if,
    reason = "Retain original arguments, declarations, branches and expression grouping"
)]

use super::access::*;

matrix_update! {
/// Original C := ALPHA*A*B+BETA*C or ALPHA*B*A+BETA*C.
/// Only UPLO and real diagonal A components participate in arithmetic.
/// Original invalid arguments produce the existing structured XERBLA event.
pub fn ZHEMM(SIDE, UPLO, M, N, ALPHA, A, LDA, B, LDB, BETA: Complex64, C, LDC) {
    structured_mm(true, SIDE, UPLO, M, N, ALPHA, A, LDA, B, LDB, BETA, C, LDC)
}
}

// The Hermitian and symmetric variants share every loop and store. Only
// mirrored entries and the imaginary part of the diagonal differ.
pub(super) fn structured_mm(
    hermitian: bool,
    SIDE: u8,
    UPLO: u8,
    M: i32,
    N: i32,
    ALPHA: Complex64,
    A: &[Complex64],
    LDA: i32,
    B: &[Complex64],
    LDB: i32,
    BETA: Complex64,
    C: &mut [Complex64],
    LDC: i32,
) -> Result<(), MatrixError> {
    let mirrored = |value: Complex64| if hermitian { DCONJG(value) } else { value };
    let diagonal = |value: Complex64| {
        if hermitian {
            complex_from_real(DBLE(value))
        } else {
            value
        }
    };
    let (mut TEMP1, mut TEMP2, mut I, mut INFO, mut J, mut K, NROWA, UPPER);

    if LSAME(SIDE, b'L') {
        NROWA = M;
    } else {
        NROWA = N;
    }
    UPPER = LSAME(UPLO, b'U');

    INFO = 0;
    if !LSAME(SIDE, b'L') && !LSAME(SIDE, b'R') {
        INFO = 1;
    } else if !UPPER && !LSAME(UPLO, b'L') {
        INFO = 2;
    } else if M < 0 {
        INFO = 3;
    } else if N < 0 {
        INFO = 4;
    } else if LDA < 1.max(NROWA) {
        INFO = 7;
    } else if LDB < 1.max(M) {
        INFO = 9;
    } else if LDC < 1.max(M) {
        INFO = 12;
    }
    if INFO != 0 {
        return Err(illegal(if hermitian { b"ZHEMM " } else { b"ZSYMM " }, INFO));
    }
    if M == 0 || N == 0 || (ALPHA == ZERO && BETA == ONE) {
        return Ok(());
    }

    if ALPHA == ZERO {
        if BETA == ZERO {
            source_do!(J, 1_i32, N, 1_i32, {
                source_do!(I, 1_i32, M, 1_i32, {
                    matrix_set(C, I, J, LDC, "C", ZERO)?;
                });
            });
        } else {
            source_do!(J, 1_i32, N, 1_i32, {
                source_do!(I, 1_i32, M, 1_i32, {
                    let value = complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                    matrix_set(C, I, J, LDC, "C", value)?;
                });
            });
        }
        return Ok(());
    }

    if LSAME(SIDE, b'L') {
        if UPPER {
            source_do!(J, 1_i32, N, 1_i32, {
                source_do!(I, 1_i32, M, 1_i32, {
                    TEMP1 = complex_product(ALPHA, matrix_get(B, I, J, LDB, "B")?);
                    TEMP2 = ZERO;
                    source_do!(
                        K,
                        1_i32,
                        I.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        1_i32,
                        {
                            let value = complex_sum(
                                matrix_get(C, K, J, LDC, "C")?,
                                complex_product(TEMP1, matrix_get(A, K, I, LDA, "A")?),
                            );
                            matrix_set(C, K, J, LDC, "C", value)?;
                            TEMP2 = complex_sum(
                                TEMP2,
                                complex_product(
                                    matrix_get(B, K, J, LDB, "B")?,
                                    mirrored(matrix_get(A, K, I, LDA, "A")?),
                                ),
                            );
                        }
                    );
                    if BETA == ZERO {
                        let value = complex_sum(
                            complex_product(TEMP1, diagonal(matrix_get(A, I, I, LDA, "A")?)),
                            complex_product(ALPHA, TEMP2),
                        );
                        matrix_set(C, I, J, LDC, "C", value)?;
                    } else {
                        let value = complex_sum(
                            complex_sum(
                                complex_product(BETA, matrix_get(C, I, J, LDC, "C")?),
                                complex_product(TEMP1, diagonal(matrix_get(A, I, I, LDA, "A")?)),
                            ),
                            complex_product(ALPHA, TEMP2),
                        );
                        matrix_set(C, I, J, LDC, "C", value)?;
                    }
                });
            });
        } else {
            source_do!(J, 1_i32, N, 1_i32, {
                source_do!(I, M, 1_i32, -1_i32, {
                    TEMP1 = complex_product(ALPHA, matrix_get(B, I, J, LDB, "B")?);
                    TEMP2 = ZERO;
                    source_do!(
                        K,
                        I.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                        M,
                        1_i32,
                        {
                            let value = complex_sum(
                                matrix_get(C, K, J, LDC, "C")?,
                                complex_product(TEMP1, matrix_get(A, K, I, LDA, "A")?),
                            );
                            matrix_set(C, K, J, LDC, "C", value)?;
                            TEMP2 = complex_sum(
                                TEMP2,
                                complex_product(
                                    matrix_get(B, K, J, LDB, "B")?,
                                    mirrored(matrix_get(A, K, I, LDA, "A")?),
                                ),
                            );
                        }
                    );
                    if BETA == ZERO {
                        let value = complex_sum(
                            complex_product(TEMP1, diagonal(matrix_get(A, I, I, LDA, "A")?)),
                            complex_product(ALPHA, TEMP2),
                        );
                        matrix_set(C, I, J, LDC, "C", value)?;
                    } else {
                        let value = complex_sum(
                            complex_sum(
                                complex_product(BETA, matrix_get(C, I, J, LDC, "C")?),
                                complex_product(TEMP1, diagonal(matrix_get(A, I, I, LDA, "A")?)),
                            ),
                            complex_product(ALPHA, TEMP2),
                        );
                        matrix_set(C, I, J, LDC, "C", value)?;
                    }
                });
            });
        }
    } else {
        source_do!(J, 1_i32, N, 1_i32, {
            TEMP1 = complex_product(ALPHA, diagonal(matrix_get(A, J, J, LDA, "A")?));
            if BETA == ZERO {
                source_do!(I, 1_i32, M, 1_i32, {
                    let value = complex_product(TEMP1, matrix_get(B, I, J, LDB, "B")?);
                    matrix_set(C, I, J, LDC, "C", value)?;
                });
            } else {
                source_do!(I, 1_i32, M, 1_i32, {
                    let value = complex_sum(
                        complex_product(BETA, matrix_get(C, I, J, LDC, "C")?),
                        complex_product(TEMP1, matrix_get(B, I, J, LDB, "B")?),
                    );
                    matrix_set(C, I, J, LDC, "C", value)?;
                });
            }
            source_do!(
                K,
                1_i32,
                J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                1_i32,
                {
                    if UPPER {
                        TEMP1 = complex_product(ALPHA, matrix_get(A, K, J, LDA, "A")?);
                    } else {
                        TEMP1 = complex_product(ALPHA, mirrored(matrix_get(A, J, K, LDA, "A")?));
                    }
                    source_do!(I, 1_i32, M, 1_i32, {
                        let value = complex_sum(
                            matrix_get(C, I, J, LDC, "C")?,
                            complex_product(TEMP1, matrix_get(B, I, K, LDB, "B")?),
                        );
                        matrix_set(C, I, J, LDC, "C", value)?;
                    });
                }
            );
            source_do!(
                K,
                J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                N,
                1_i32,
                {
                    if UPPER {
                        TEMP1 = complex_product(ALPHA, mirrored(matrix_get(A, J, K, LDA, "A")?));
                    } else {
                        TEMP1 = complex_product(ALPHA, matrix_get(A, K, J, LDA, "A")?);
                    }
                    source_do!(I, 1_i32, M, 1_i32, {
                        let value = complex_sum(
                            matrix_get(C, I, J, LDC, "C")?,
                            complex_product(TEMP1, matrix_get(B, I, K, LDB, "B")?),
                        );
                        matrix_set(C, I, J, LDC, "C", value)?;
                    });
                }
            );
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{bit_pair as raw, test_value as value, *};

    #[test]
    fn all_side_uplo_paths_conjugate_and_ignore_diagonal_imaginary_padding() {
        for SIDE in *b"Lr" {
            for UPLO in *b"Ul" {
                let mut A = [poison_matrix(); 7];
                A[0].re = 2.0;
                A[4].re = 3.0;
                if UPLO == b'U' {
                    A[3] = value(1.0, 2.0);
                } else {
                    A[1] = value(1.0, -2.0);
                }
                let before_A = A.map(raw);
                let B = padded_identity();
                let before_B = B.map(raw);
                for (BETA, expected) in [
                    (
                        ZERO,
                        [
                            value(2.0, 0.0),
                            value(1.0, -2.0),
                            value(1.0, 2.0),
                            value(3.0, 0.0),
                        ],
                    ),
                    (
                        ONE,
                        [
                            value(3.0, 0.0),
                            value(2.0, -2.0),
                            value(2.0, 2.0),
                            value(4.0, 0.0),
                        ],
                    ),
                ] {
                    let mut C = [poison_matrix(); 7];
                    if BETA != ZERO {
                        for index in [0, 1, 3, 4] {
                            C[index] = ONE;
                        }
                    }
                    ZHEMM(SIDE, UPLO, 2, 2, ONE, &A, 3, &B, 4, BETA, &mut C, 3).unwrap();
                    for (position, wanted) in [0, 1, 3, 4].into_iter().zip(expected) {
                        assert_eq!(C[position], wanted);
                    }
                    for position in [2, 5, 6] {
                        assert_eq!(raw(C[position]), raw(poison_matrix()));
                    }
                    assert_eq!(A.map(raw), before_A);
                    assert_eq!(B.map(raw), before_B);
                }
            }
        }
    }

    #[test]
    fn reached_short_a_preserves_triangle_and_side_specific_store_prefixes() {
        let A = [ONE, poison_matrix(), value(2.0, 0.0)];
        let mut C = [poison_matrix(); 2];
        assert_eq!(
            ZHEMM(
                b'L',
                b'U',
                2,
                1,
                ONE,
                &A,
                2,
                &[ONE, ONE],
                2,
                ZERO,
                &mut C,
                2
            ),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(C[0], value(3.0, 0.0));
        assert_eq!(raw(C[1]), raw(poison_matrix()));
        let mut C = [poison_matrix(); 2];
        assert_eq!(
            ZHEMM(
                b'L',
                b'L',
                2,
                1,
                ONE,
                &A,
                2,
                &[ONE, ONE],
                2,
                ZERO,
                &mut C,
                2
            ),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(C.map(raw), [raw(poison_matrix()); 2]);
        let mut C = [poison_matrix(); 4];
        assert_eq!(
            ZHEMM(
                b'R',
                b'U',
                2,
                2,
                ONE,
                &A,
                2,
                &[ONE, ZERO, ZERO, ONE],
                2,
                ZERO,
                &mut C,
                2
            ),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(C[0], ONE);
        assert_eq!(C[1], value(2.0, 0.0));
        assert_eq!(raw(C[2]), raw(poison_matrix()));
        assert_eq!(raw(C[3]), raw(poison_matrix()));
    }

    #[test]
    fn right_real_promotion_retains_both_zero_cross_terms() {
        let product = complex_real_product(value(f64::INFINITY, 3.0), 2.0);
        assert_eq!(product.re.to_bits(), f64::INFINITY.to_bits());
        assert!(product.im.is_nan());
        assert_eq!(
            raw(complex_real_product(value(-0.0, 0.0), -2.0)),
            raw(value(0.0, -0.0))
        );
        assert_eq!(complex_real_product(value(3.0, 4.0), 2.0), value(6.0, 8.0));
    }

    #[test]
    fn source_loop_empty_and_final_steps_keep_checked_integer_semantics() {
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
