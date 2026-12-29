// Derived from Reference BLAS 3.7.0 BLAS/SRC/zsymm.f at QE7.6 LAPACK
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Original11169B SHA256
// 616b8038f605c0de9049f7a1876139581ba7e5d7c28f9efd1b3b4e06451dd6df.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Complete unregistered source candidate for the original ZSYMM body.
//!
//! A is complex symmetric: its diagonal and selected offdiagonal entries keep
//! both components. No DBLE projection, conjugation or Hermitian rule is used.
//! All SIDE/UPLO/BETA/ALPHA-zero paths, source expression grouping and reached
//! reads/stores remain. A/B are readonly (and may overlap each other), C is
//! disjoint mutable storage, and ALPHA/BETA are copied values. Original mutable
//! dummy/scalar aliases are not added to this ordinary safe API.
//!
//! Original12args,8locals(TEMP1,TEMP2;I,INFO,J,K,NROWA;UPPER),complex ONE/ZERO
//! retain spelling. Private matrix/arithmetic/error helpers and source_do are
//! additional Rust safety machinery. Source INTEGER32 bounds/postincrements
//! and only reached storage are checked; completed C stores survive errors.
//! There is no eager full-matrix check, snapshot, unsafe, FFI, oracle or model.
//! Native type/Clippy/tests, GNU complex lowering/special values/FP controls,
//! ABI/configurations and finite numerical qualification remain pending.
//! Source preparation grants no numerical/full-QE credit or provider proof.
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
    let event: XerblaOutput = XERBLA(b"ZSYMM ", INFO);
    MatrixError::Xerbla { event }
}

// Additional Rust loop adaptation. Evaluate first/bound/increment once and
// retain the named source i32 variable and post-final step, even on descending
// loops. Empty loops evaluate their initial and bound expressions first.
macro_rules! source_do {
    ($index:ident, $first:expr, $upper:expr, $increment:expr, $body:block) => {{
        let source_first = $first;
        let source_upper = $upper;
        let source_increment = $increment;
        $index = source_first;
        while (source_increment > 0 && $index <= source_upper)
            || (source_increment < 0 && $index >= source_upper)
        {
            $body
            $index = $index
                .checked_add(source_increment)
                .ok_or(MatrixError::IntegerOverflow)?;
        }
    }};
}

/// Original C := ALPHA*A*B+BETA*C or ALPHA*B*A+BETA*C.
/// UPLO selects complex symmetric A; diagonal imaginary parts participate.
/// Original invalid arguments produce the existing structured XERBLA event.
pub fn ZSYMM(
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
    let mut TEMP1;
    let mut TEMP2;
    let mut I;
    let mut INFO;
    let mut J;
    let mut K;
    let NROWA;
    let UPPER;
    const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };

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
        return Err(illegal(INFO));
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
                                    matrix_get(A, K, I, LDA, "A")?,
                                ),
                            );
                        }
                    );
                    if BETA == ZERO {
                        let value = complex_sum(
                            complex_product(TEMP1, matrix_get(A, I, I, LDA, "A")?),
                            complex_product(ALPHA, TEMP2),
                        );
                        matrix_set(C, I, J, LDC, "C", value)?;
                    } else {
                        let value = complex_sum(
                            complex_sum(
                                complex_product(BETA, matrix_get(C, I, J, LDC, "C")?),
                                complex_product(TEMP1, matrix_get(A, I, I, LDA, "A")?),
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
                                    matrix_get(A, K, I, LDA, "A")?,
                                ),
                            );
                        }
                    );
                    if BETA == ZERO {
                        let value = complex_sum(
                            complex_product(TEMP1, matrix_get(A, I, I, LDA, "A")?),
                            complex_product(ALPHA, TEMP2),
                        );
                        matrix_set(C, I, J, LDC, "C", value)?;
                    } else {
                        let value = complex_sum(
                            complex_sum(
                                complex_product(BETA, matrix_get(C, I, J, LDC, "C")?),
                                complex_product(TEMP1, matrix_get(A, I, I, LDA, "A")?),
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
            TEMP1 = complex_product(ALPHA, matrix_get(A, J, J, LDA, "A")?);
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
                        TEMP1 = complex_product(ALPHA, matrix_get(A, J, K, LDA, "A")?);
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
                        TEMP1 = complex_product(ALPHA, matrix_get(A, J, K, LDA, "A")?);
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
    use super::*;

    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };
    const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };

    fn value(re: f64, im: f64) -> Complex64 {
        Complex64 { re, im }
    }

    fn raw(value: Complex64) -> (u64, u64) {
        (value.re.to_bits(), value.im.to_bits())
    }

    fn poison() -> Complex64 {
        value(
            f64::from_bits(0x7ff0_0000_0000_0051),
            f64::from_bits(0xfff8_0000_0000_0037),
        )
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
                ZSYMM(
                    SIDE,
                    UPLO,
                    M,
                    N,
                    ZERO,
                    &[],
                    LDA,
                    &[],
                    LDB,
                    ONE,
                    &mut [],
                    LDC
                ),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZSYMM ", INFO)
                })
            );
        }
    }

    #[test]
    fn global_quicks_preserve_raw_storage_and_unused_large_bounds() {
        for SIDE in *b"Lr" {
            for UPLO in *b"Ul" {
                let mut C = [poison()];
                let before = raw(C[0]);
                ZSYMM(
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
                assert_eq!(raw(C[0]), before);
                ZSYMM(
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
                assert_eq!(raw(C[0]), before);
                ZSYMM(
                    SIDE,
                    UPLO,
                    i32::MAX,
                    i32::MAX,
                    value(-0.0, 0.0),
                    &[],
                    i32::MAX,
                    &[],
                    i32::MAX,
                    value(1.0, -0.0),
                    &mut C,
                    i32::MAX,
                )
                .unwrap();
                assert_eq!(raw(C[0]), before);
            }
        }
    }

    #[test]
    fn zero_alpha_scales_only_c_and_preserves_padding() {
        for SIDE in *b"LR" {
            for UPLO in *b"UL" {
                for (BETA, expected) in [(ZERO, ZERO), (value(2.0, -1.0), value(2.0, -1.0))] {
                    let mut C = [poison(); 7];
                    if BETA != ZERO {
                        for index in [0, 1, 3, 4] {
                            C[index] = ONE;
                        }
                    }
                    ZSYMM(SIDE, UPLO, 2, 2, ZERO, &[], 2, &[], 2, BETA, &mut C, 3).unwrap();
                    for (index, actual) in C.into_iter().enumerate() {
                        assert_eq!(
                            raw(actual),
                            raw(if matches!(index, 0 | 1 | 3 | 4) {
                                expected
                            } else {
                                poison()
                            })
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn all_side_uplo_paths_use_complex_symmetric_entries_without_conjugation() {
        for SIDE in *b"Lr" {
            for UPLO in *b"Ul" {
                let mut A = [poison(); 7];
                A[0] = value(2.0, 3.0);
                A[4] = value(-1.0, 4.0);
                A[if UPLO == b'U' { 3 } else { 1 }] = value(5.0, -2.0);
                let before_A = A.map(raw);
                let mut B = [poison(); 9];
                B[0] = ONE;
                B[1] = ZERO;
                B[4] = ZERO;
                B[5] = ONE;
                let before_B = B.map(raw);
                for (BETA, expected) in [
                    (
                        ZERO,
                        [
                            value(2.0, 3.0),
                            value(5.0, -2.0),
                            value(5.0, -2.0),
                            value(-1.0, 4.0),
                        ],
                    ),
                    (
                        ONE,
                        [
                            value(3.0, 3.0),
                            value(6.0, -2.0),
                            value(6.0, -2.0),
                            value(0.0, 4.0),
                        ],
                    ),
                ] {
                    let mut C = [poison(); 7];
                    if BETA != ZERO {
                        for index in [0, 1, 3, 4] {
                            C[index] = ONE;
                        }
                    }
                    ZSYMM(SIDE, UPLO, 2, 2, ONE, &A, 3, &B, 4, BETA, &mut C, 3).unwrap();
                    for (position, wanted) in [0, 1, 3, 4].into_iter().zip(expected) {
                        assert_eq!(C[position], wanted);
                    }
                    for position in [2, 5, 6] {
                        assert_eq!(raw(C[position]), raw(poison()));
                    }
                    assert_eq!(A.map(raw), before_A);
                    assert_eq!(B.map(raw), before_B);
                }
            }
        }
    }

    #[test]
    fn diagonal_imaginary_component_participates_in_both_sides() {
        for SIDE in *b"LR" {
            for UPLO in *b"UL" {
                let mut C = [poison()];
                ZSYMM(
                    SIDE,
                    UPLO,
                    1,
                    1,
                    ONE,
                    &[value(0.0, 1.0)],
                    1,
                    &[value(1.0, 1.0)],
                    1,
                    ZERO,
                    &mut C,
                    1,
                )
                .unwrap();
                assert_eq!(C[0], value(-1.0, 1.0));
            }
        }
    }

    #[test]
    fn reached_short_a_retains_side_and_triangle_store_prefixes() {
        let A = [ONE, poison(), value(2.0, 0.0)];
        let mut C = [poison(); 2];
        assert_eq!(
            ZSYMM(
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
        assert_eq!(raw(C[1]), raw(poison()));
        let mut C = [poison(); 2];
        assert_eq!(
            ZSYMM(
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
        assert_eq!(C.map(raw), [raw(poison()); 2]);
        let mut C = [poison(); 4];
        assert_eq!(
            ZSYMM(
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
        assert_eq!(raw(C[2]), raw(poison()));
        assert_eq!(raw(C[3]), raw(poison()));
    }

    #[test]
    fn reached_short_b_and_c_preserve_earlier_completed_stores() {
        let A = [ONE, poison(), ONE, ONE];
        let mut C = [poison(); 2];
        assert_eq!(
            ZSYMM(b'L', b'U', 2, 1, ONE, &A, 2, &[ONE], 2, ZERO, &mut C, 2),
            Err(MatrixError::InsufficientStorage {
                array: "B",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(C[0], ONE);
        assert_eq!(raw(C[1]), raw(poison()));
        let mut C = [poison()];
        assert_eq!(
            ZSYMM(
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
                array: "C",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(C[0], value(2.0, 0.0));
        let mut C = [poison(); 2];
        assert_eq!(
            ZSYMM(b'R', b'U', 2, 1, ONE, &[ONE], 1, &[ONE], 2, ZERO, &mut C, 2),
            Err(MatrixError::InsufficientStorage {
                array: "B",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(C[0], ONE);
        assert_eq!(raw(C[1]), raw(poison()));
    }

    #[test]
    fn zero_entries_do_not_introduce_a_or_b_skip() {
        for SIDE in *b"LR" {
            for UPLO in *b"UL" {
                let mut C = [poison()];
                ZSYMM(
                    SIDE,
                    UPLO,
                    1,
                    1,
                    ONE,
                    &[value(f64::INFINITY, 0.0)],
                    1,
                    &[ZERO],
                    1,
                    ZERO,
                    &mut C,
                    1,
                )
                .unwrap();
                assert!(C[0].re.is_nan());
                assert!(C[0].im.is_nan());
                let mut C = [poison()];
                let array = if SIDE == b'L' { "B" } else { "A" };
                assert_eq!(
                    ZSYMM(SIDE, UPLO, 1, 1, ONE, &[], 1, &[], 1, ZERO, &mut C, 1),
                    Err(MatrixError::InsufficientStorage {
                        array,
                        required: 1,
                        actual: 0
                    })
                );
                assert_eq!(raw(C[0]), raw(poison()));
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
