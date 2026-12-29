// Derived from Reference BLAS3.7.0 BLAS/SRC/zsyrk.f at QE7.6 LAPACK
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Original10665B SHA256
// 65a9bbe3e193ca4a7770e103295488c77d83b7c2dbcda7890675691dda23293a.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Complete unregistered source candidate for original ZSYRK.
//!
//! Preserve complex ALPHA/BETA, all upper/lower and TRANS=N/T source paths,
//! full complex diagonals, source scalar/zero-column skips and grouping.
//! A is readonly and disjoint from mutable C and copied ALPHA/BETA. In-place
//! C updates retain completed stores on reached storage/INTEGER errors, with
//! no eager whole-matrix check, input snapshot or normalization.
//! This symmetric operation has no conjugation or real diagonal projection.
//! N/T K0 and source product grouping remain distinct, including nonfinite
//! and gradual-underflow behavior that requires ordinary native validation.
//!
//! Original10 arguments,7 locals(TEMP;I,INFO,J,L,NROWA;UPPER) and complex
//! ONE/ZERO retain declaration spelling. Checked matrix/arithmetic/error/DO
//! helpers are additional Rust safety names, not original BLAS procedures.
//! No native typecheck/Clippy/test/FP/ABI/numerical compatibility is claimed;
//! other aliases/platforms/compilers/kinds/character sets/parallel/GPU and
//! full BLAS/LAPACK/QE remain pending. No extra theorem gate is imposed.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::collapsible_else_if,
    reason = "Retain original arguments, declarations, branches and expression grouping"
)]

use super::matrix::{LSAME, MatrixError};
use crate::fortran::Complex64;
use crate::lapack::{XERBLA, XerblaOutput};

// Array offset arithmetic is native-sized, distinct from explicit source i32
// loop bounds and postincrements. Reads/stores are checked only when reached.
fn matrix_index(row: i32, column: i32, leading: i32) -> Result<usize, MatrixError> {
    let row = usize::try_from(row.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)?;
    let column = usize::try_from(column.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)?;
    let leading = usize::try_from(leading).map_err(|_| MatrixError::IntegerOverflow)?;
    column
        .checked_mul(leading)
        .and_then(|offset| offset.checked_add(row))
        .ok_or(MatrixError::IntegerOverflow)
}

fn matrix_get(
    values: &[Complex64],
    row: i32,
    column: i32,
    leading: i32,
    array: &'static str,
) -> Result<Complex64, MatrixError> {
    let index = matrix_index(row, column, leading)?;
    values
        .get(index)
        .copied()
        .ok_or(MatrixError::InsufficientStorage {
            array,
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual: values.len(),
        })
}

fn matrix_set(
    values: &mut [Complex64],
    row: i32,
    column: i32,
    leading: i32,
    array: &'static str,
    value: Complex64,
) -> Result<(), MatrixError> {
    let index = matrix_index(row, column, leading)?;
    let actual = values.len();
    let target = values
        .get_mut(index)
        .ok_or(MatrixError::InsufficientStorage {
            array,
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual,
        })?;
    *target = value;
    Ok(())
}

fn complex_product(left: Complex64, right: Complex64) -> Complex64 {
    Complex64 {
        re: left.re * right.re - left.im * right.im,
        im: left.re * right.im + left.im * right.re,
    }
}

fn complex_sum(left: Complex64, right: Complex64) -> Complex64 {
    Complex64 {
        re: left.re + right.re,
        im: left.im + right.im,
    }
}

fn illegal(INFO: i32) -> MatrixError {
    let event: XerblaOutput = XERBLA(b"ZSYRK ", INFO);
    MatrixError::Xerbla { event }
}

// Additional ascending source DO adaptation. Evaluate first/bound once and
// retain each named source i32 counter's empty and post-final values.
macro_rules! source_do {
    ($index:ident, $first:expr, $upper:expr, $body:block) => {{
        let source_first = $first;
        let source_upper = $upper;
        $index = source_first;
        while $index <= source_upper {
            $body
            $index = $index
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?;
        }
    }};
}

/// Original C := ALPHA*A*A**T + BETA*C or ALPHA*A**T*A + BETA*C.
/// Only UPLO's triangle is stored; every diagonal remains fully complex.
/// Original invalid arguments become the existing structured XERBLA event.
pub fn ZSYRK(
    UPLO: u8,
    TRANS: u8,
    N: i32,
    K: i32,
    ALPHA: Complex64,
    A: &[Complex64],
    LDA: i32,
    BETA: Complex64,
    C: &mut [Complex64],
    LDC: i32,
) -> Result<(), MatrixError> {
    let mut TEMP;
    let mut I;
    let mut INFO;
    let mut J;
    let mut L;
    let NROWA;
    let UPPER;
    const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };

    if LSAME(TRANS, b'N') {
        NROWA = N;
    } else {
        NROWA = K;
    }
    UPPER = LSAME(UPLO, b'U');
    INFO = 0;
    if !UPPER && !LSAME(UPLO, b'L') {
        INFO = 1;
    } else if !LSAME(TRANS, b'N') && !LSAME(TRANS, b'T') {
        INFO = 2;
    } else if N < 0 {
        INFO = 3;
    } else if K < 0 {
        INFO = 4;
    } else if LDA < 1.max(NROWA) {
        INFO = 7;
    } else if LDC < 1.max(N) {
        INFO = 10;
    }
    if INFO != 0 {
        return Err(illegal(INFO));
    }
    if N == 0 || ((ALPHA == ZERO || K == 0) && BETA == ONE) {
        return Ok(());
    }

    if ALPHA == ZERO {
        if UPPER {
            if BETA == ZERO {
                source_do!(J, 1_i32, N, {
                    source_do!(I, 1_i32, J, {
                        matrix_set(C, I, J, LDC, "C", ZERO)?;
                    });
                });
            } else {
                source_do!(J, 1_i32, N, {
                    source_do!(I, 1_i32, J, {
                        let value = complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                        matrix_set(C, I, J, LDC, "C", value)?;
                    });
                });
            }
        } else {
            if BETA == ZERO {
                source_do!(J, 1_i32, N, {
                    source_do!(I, J, N, {
                        matrix_set(C, I, J, LDC, "C", ZERO)?;
                    });
                });
            } else {
                source_do!(J, 1_i32, N, {
                    source_do!(I, J, N, {
                        let value = complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                        matrix_set(C, I, J, LDC, "C", value)?;
                    });
                });
            }
        }
        return Ok(());
    }

    if LSAME(TRANS, b'N') {
        if UPPER {
            source_do!(J, 1_i32, N, {
                if BETA == ZERO {
                    source_do!(I, 1_i32, J, {
                        matrix_set(C, I, J, LDC, "C", ZERO)?;
                    });
                } else if BETA != ONE {
                    source_do!(I, 1_i32, J, {
                        let value = complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                        matrix_set(C, I, J, LDC, "C", value)?;
                    });
                }
                source_do!(L, 1_i32, K, {
                    if matrix_get(A, J, L, LDA, "A")? != ZERO {
                        TEMP = complex_product(ALPHA, matrix_get(A, J, L, LDA, "A")?);
                        source_do!(I, 1_i32, J, {
                            let value = complex_sum(
                                matrix_get(C, I, J, LDC, "C")?,
                                complex_product(TEMP, matrix_get(A, I, L, LDA, "A")?),
                            );
                            matrix_set(C, I, J, LDC, "C", value)?;
                        });
                    }
                });
            });
        } else {
            source_do!(J, 1_i32, N, {
                if BETA == ZERO {
                    source_do!(I, J, N, {
                        matrix_set(C, I, J, LDC, "C", ZERO)?;
                    });
                } else if BETA != ONE {
                    source_do!(I, J, N, {
                        let value = complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                        matrix_set(C, I, J, LDC, "C", value)?;
                    });
                }
                source_do!(L, 1_i32, K, {
                    if matrix_get(A, J, L, LDA, "A")? != ZERO {
                        TEMP = complex_product(ALPHA, matrix_get(A, J, L, LDA, "A")?);
                        source_do!(I, J, N, {
                            let value = complex_sum(
                                matrix_get(C, I, J, LDC, "C")?,
                                complex_product(TEMP, matrix_get(A, I, L, LDA, "A")?),
                            );
                            matrix_set(C, I, J, LDC, "C", value)?;
                        });
                    }
                });
            });
        }
    } else {
        if UPPER {
            source_do!(J, 1_i32, N, {
                source_do!(I, 1_i32, J, {
                    TEMP = ZERO;
                    source_do!(L, 1_i32, K, {
                        TEMP = complex_sum(
                            TEMP,
                            complex_product(
                                matrix_get(A, L, I, LDA, "A")?,
                                matrix_get(A, L, J, LDA, "A")?,
                            ),
                        );
                    });
                    if BETA == ZERO {
                        let value = complex_product(ALPHA, TEMP);
                        matrix_set(C, I, J, LDC, "C", value)?;
                    } else {
                        let value = complex_sum(
                            complex_product(ALPHA, TEMP),
                            complex_product(BETA, matrix_get(C, I, J, LDC, "C")?),
                        );
                        matrix_set(C, I, J, LDC, "C", value)?;
                    }
                });
            });
        } else {
            source_do!(J, 1_i32, N, {
                source_do!(I, J, N, {
                    TEMP = ZERO;
                    source_do!(L, 1_i32, K, {
                        TEMP = complex_sum(
                            TEMP,
                            complex_product(
                                matrix_get(A, L, I, LDA, "A")?,
                                matrix_get(A, L, J, LDA, "A")?,
                            ),
                        );
                    });
                    if BETA == ZERO {
                        let value = complex_product(ALPHA, TEMP);
                        matrix_set(C, I, J, LDC, "C", value)?;
                    } else {
                        let value = complex_sum(
                            complex_product(ALPHA, TEMP),
                            complex_product(BETA, matrix_get(C, I, J, LDC, "C")?),
                        );
                        matrix_set(C, I, J, LDC, "C", value)?;
                    }
                });
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };

    fn value(re: f64, im: f64) -> Complex64 {
        Complex64 { re, im }
    }
    fn raw(value: Complex64) -> [u64; 2] {
        [value.re.to_bits(), value.im.to_bits()]
    }
    fn poison() -> Complex64 {
        value(
            f64::from_bits(0x7ff0_0000_0000_0042),
            f64::from_bits(0xfff8_0000_0000_0081),
        )
    }

    #[test]
    fn original_info_priority_and_n_t_domain_precede_quicks() {
        for (UPLO, TRANS, N, K, LDA, LDC, INFO) in [
            (b'?', b'?', -1, -1, 0, 0, 1),
            (b'U', b'C', -1, -1, 0, 0, 2),
            (b'L', b'N', -1, -1, 0, 0, 3),
            (b'U', b'T', 0, -1, 0, 0, 4),
            (b'U', b'T', 0, 2, 1, 1, 7),
            (b'L', b'N', 2, 0, 1, 2, 7),
            (b'U', b'N', 0, 0, 1, 0, 10),
        ] {
            assert_eq!(
                ZSYRK(UPLO, TRANS, N, K, ZERO, &[], LDA, ONE, &mut [], LDC),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZSYRK ", INFO)
                })
            );
        }
    }

    #[test]
    fn global_quicks_preserve_full_complex_raw_diagonals_and_unused_extents() {
        for UPLO in *b"Ul" {
            for TRANS in *b"Nt" {
                let mut C = [poison()];
                let before = C.map(raw);
                ZSYRK(
                    UPLO,
                    TRANS,
                    0,
                    i32::MAX,
                    poison(),
                    &[],
                    if TRANS == b'N' { 1 } else { i32::MAX },
                    poison(),
                    &mut C,
                    1,
                )
                .unwrap();
                ZSYRK(
                    UPLO,
                    TRANS,
                    i32::MAX,
                    i32::MAX,
                    value(-0.0, 0.0),
                    &[],
                    i32::MAX,
                    ONE,
                    &mut C,
                    i32::MAX,
                )
                .unwrap();
                ZSYRK(
                    UPLO,
                    TRANS,
                    i32::MAX,
                    0,
                    poison(),
                    &[],
                    if TRANS == b'N' { i32::MAX } else { 1 },
                    ONE,
                    &mut C,
                    i32::MAX,
                )
                .unwrap();
                assert_eq!(C.map(raw), before);
            }
        }
    }

    #[test]
    fn alpha_zero_scales_or_zeros_only_the_full_complex_triangle() {
        for UPLO in *b"UL" {
            for TRANS in *b"NT" {
                let active = if UPLO == b'U' { [0, 3, 4] } else { [0, 1, 4] };
                for (BETA, expected) in [(ZERO, ZERO), (value(0.0, 1.0), value(-3.0, 2.0))] {
                    let mut C = [poison(); 7];
                    if BETA != ZERO {
                        for i in active {
                            C[i] = value(2.0, 3.0);
                        }
                    }
                    ZSYRK(
                        UPLO,
                        TRANS,
                        2,
                        i32::MAX,
                        value(-0.0, 0.0),
                        &[],
                        if TRANS == b'N' { 2 } else { i32::MAX },
                        BETA,
                        &mut C,
                        3,
                    )
                    .unwrap();
                    for (i, v) in C.into_iter().enumerate() {
                        if active.contains(&i) {
                            assert_eq!(raw(v), raw(expected));
                        } else {
                            assert_eq!(raw(v), raw(poison()));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn all_four_main_paths_use_unconjugated_products_and_complex_diagonals() {
        for UPLO in *b"Ul" {
            for TRANS in *b"Nt" {
                let (A, LDA) = if TRANS == b'N' {
                    (vec![value(1.0, 1.0), value(2.0, -1.0), poison()], 3)
                } else {
                    (
                        vec![value(1.0, 1.0), poison(), value(2.0, -1.0), poison()],
                        2,
                    )
                };
                let before_A: Vec<_> = A.iter().copied().map(raw).collect();
                let active = if UPLO == b'U' { [0, 3, 4] } else { [0, 1, 4] };
                for (ALPHA, BETA, expected) in [
                    (
                        ONE,
                        ZERO,
                        [value(0.0, 2.0), value(3.0, 1.0), value(3.0, -4.0)],
                    ),
                    (
                        value(0.0, 1.0),
                        value(0.0, 1.0),
                        [value(-6.0, 3.0), value(-5.0, 6.0), value(0.0, 6.0)],
                    ),
                ] {
                    let mut C = [poison(); 7];
                    if BETA != ZERO {
                        for i in active {
                            C[i] = value(3.0, 4.0);
                        }
                    }
                    ZSYRK(UPLO, TRANS, 2, 1, ALPHA, &A, LDA, BETA, &mut C, 3).unwrap();
                    for (i, wanted) in active.into_iter().zip(expected) {
                        assert_eq!(C[i], wanted);
                    }
                    for (i, item) in C.into_iter().enumerate() {
                        if !active.contains(&i) {
                            assert_eq!(raw(item), raw(poison()));
                        }
                    }
                    assert_eq!(A.iter().copied().map(raw).collect::<Vec<_>>(), before_A);
                }
            }
        }
    }

    #[test]
    fn n_zero_columns_skip_even_diagonal_storage_without_a_transpose_shortcut() {
        let A = [ZERO; 4];
        for UPLO in *b"UL" {
            ZSYRK(UPLO, b'N', 2, 2, poison(), &A, 2, ONE, &mut [], 2).unwrap();
            assert_eq!(
                ZSYRK(UPLO, b'T', 2, 2, poison(), &A, 2, ONE, &mut [], 2),
                Err(MatrixError::InsufficientStorage {
                    array: "C",
                    required: 1,
                    actual: 0
                })
            );
        }
    }

    #[test]
    fn k_zero_keeps_n_literal_stores_and_t_alpha_times_zero_distinct() {
        for UPLO in *b"UL" {
            let mut C = [poison()];
            ZSYRK(
                UPLO,
                b'N',
                1,
                0,
                value(f64::INFINITY, 0.0),
                &[],
                1,
                ZERO,
                &mut C,
                1,
            )
            .unwrap();
            assert_eq!(raw(C[0]), raw(ZERO));
            let mut C = [poison()];
            ZSYRK(
                UPLO,
                b'T',
                1,
                0,
                value(f64::INFINITY, 0.0),
                &[],
                1,
                ZERO,
                &mut C,
                1,
            )
            .unwrap();
            assert!(C[0].re.is_nan() && C[0].im.is_nan());
        }
    }

    #[test]
    fn reached_short_a_preserves_column_scaling_and_prior_complex_updates() {
        let A = [value(1.0, 1.0)];
        for (UPLO, TRANS, LDA, expected) in [
            (b'U', b'N', 2, [value(0.0, 2.0), poison(), ZERO, ZERO]),
            (b'L', b'N', 2, [value(0.0, 2.0), ZERO, poison(), poison()]),
            (
                b'U',
                b'T',
                1,
                [value(0.0, 2.0), poison(), poison(), poison()],
            ),
            (
                b'L',
                b'T',
                1,
                [value(0.0, 2.0), poison(), poison(), poison()],
            ),
        ] {
            let mut C = [poison(); 4];
            assert_eq!(
                ZSYRK(UPLO, TRANS, 2, 1, ONE, &A, LDA, ZERO, &mut C, 2),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(C.map(raw), expected.map(raw));
        }
    }

    #[test]
    fn source_do_empty_and_post_final_integer_values_are_preserved() {
        fn last_step(updates: &mut usize) -> Result<(), MatrixError> {
            let mut I;
            source_do!(I, i32::MAX, i32::MAX, {
                *updates += 1;
            });
            Ok(())
        }
        fn empty(updates: &mut usize) -> Result<(), MatrixError> {
            let mut L;
            source_do!(L, 1_i32, 0_i32, {
                *updates += 1;
            });
            assert_eq!(L, 1);
            Ok(())
        }
        let mut updates = 0;
        assert_eq!(last_step(&mut updates), Err(MatrixError::IntegerOverflow));
        assert_eq!(updates, 1);
        updates = 0;
        empty(&mut updates).unwrap();
        assert_eq!(updates, 0);
    }

    #[test]
    fn n_and_t_keep_distinct_source_product_grouping_at_underflow() {
        let tiny = f64::from_bits(0x0008_0000_0000_0000);
        let large = f64::from_bits(0x7fe0_0000_0000_0000);
        let A = [value(tiny, 0.0)];
        for UPLO in *b"UL" {
            let mut C = [poison()];
            ZSYRK(UPLO, b'N', 1, 1, value(large, 0.0), &A, 1, ZERO, &mut C, 1).unwrap();
            assert_eq!(raw(C[0]), raw(value(tiny, 0.0)));
            let mut C = [poison()];
            ZSYRK(UPLO, b'T', 1, 1, value(large, 0.0), &A, 1, ZERO, &mut C, 1).unwrap();
            assert_eq!(raw(C[0]), raw(ZERO));
        }
    }
}
