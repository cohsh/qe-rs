// Derived from Reference BLAS 3.7.0 BLAS/SRC/ztrmm.f at QE7.6 LAPACK
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Original14454B SHA256
// ee1b99b0a8eaea1bef61d0448f34d852c7789a351a5d9c8eca5cda9862bc5ffb.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Unregistered complete source candidate for the original ZTRMM body.
//!
//! Preserve SIDE/UPLO/TRANSA/DIAG, original validation and quick-return order,
//! all source zero/one skips, unit-diagonal nonreads and in-place B updates.
//! The read-only A and mutable B arguments are disjoint, with copied ALPHA.
//! Reached source INTEGER32 bounds/updates and storage errors retain prior
//! completed writes. No eager whole-matrix check or input snapshot is used.
//! Complex multiplication retains source operand order and four real products;
//! DCONJG changes only the imaginary sign. No real/complex mixed product occurs.
//! Native type checking, Clippy, tests, reference comparisons, GNU lowering,
//! FP controls/flags/traps, ABI, other aliases/platforms/configs remain pending.
//!
//! Original11arguments,10locals(TEMP;I,INFO,J,K,NROWA;LSIDE,NOCONJ,NOUNIT,
//! UPPER),ONE/ZERO retain declaration spelling. Matrix/arithmetic/error/loop
//! helpers are additional Rust safety machinery, not new original procedures.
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

fn DCONJG(value: Complex64) -> Complex64 {
    Complex64 {
        re: value.re,
        im: -value.im,
    }
}

fn illegal(INFO: i32) -> MatrixError {
    let event: XerblaOutput = XERBLA(b"ZTRMM ", INFO);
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

/// Original B := ALPHA*op(A)*B or ALPHA*B*op(A), in the source loop order.
/// Unit diagonals, unused triangles and source-skipped entries are not read.
/// Invalid original arguments produce the existing structured XERBLA event.
pub fn ZTRMM(
    SIDE: u8,
    UPLO: u8,
    TRANSA: u8,
    DIAG: u8,
    M: i32,
    N: i32,
    ALPHA: Complex64,
    A: &[Complex64],
    LDA: i32,
    B: &mut [Complex64],
    LDB: i32,
) -> Result<(), MatrixError> {
    let mut TEMP;
    let mut I;
    let mut INFO;
    let mut J;
    let mut K;
    let NROWA;
    let LSIDE;
    let NOCONJ;
    let NOUNIT;
    let UPPER;
    const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };

    LSIDE = LSAME(SIDE, b'L');
    if LSIDE {
        NROWA = M;
    } else {
        NROWA = N;
    }
    NOCONJ = LSAME(TRANSA, b'T');
    NOUNIT = LSAME(DIAG, b'N');
    UPPER = LSAME(UPLO, b'U');

    INFO = 0;
    if !LSIDE && !LSAME(SIDE, b'R') {
        INFO = 1;
    } else if !UPPER && !LSAME(UPLO, b'L') {
        INFO = 2;
    } else if !LSAME(TRANSA, b'N') && !LSAME(TRANSA, b'T') && !LSAME(TRANSA, b'C') {
        INFO = 3;
    } else if !LSAME(DIAG, b'U') && !LSAME(DIAG, b'N') {
        INFO = 4;
    } else if M < 0 {
        INFO = 5;
    } else if N < 0 {
        INFO = 6;
    } else if LDA < 1.max(NROWA) {
        INFO = 9;
    } else if LDB < 1.max(M) {
        INFO = 11;
    }
    if INFO != 0 {
        return Err(illegal(INFO));
    }
    if M == 0 || N == 0 {
        return Ok(());
    }
    if ALPHA == ZERO {
        source_do!(J, 1_i32, N, 1_i32, {
            source_do!(I, 1_i32, M, 1_i32, {
                matrix_set(B, I, J, LDB, "B", ZERO)?;
            });
        });
        return Ok(());
    }

    if LSIDE {
        if LSAME(TRANSA, b'N') {
            if UPPER {
                source_do!(J, 1_i32, N, 1_i32, {
                    source_do!(K, 1_i32, M, 1_i32, {
                        if matrix_get(B, K, J, LDB, "B")? != ZERO {
                            TEMP = complex_product(ALPHA, matrix_get(B, K, J, LDB, "B")?);
                            source_do!(
                                I,
                                1_i32,
                                K.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                                1_i32,
                                {
                                    let value = complex_sum(
                                        matrix_get(B, I, J, LDB, "B")?,
                                        complex_product(TEMP, matrix_get(A, I, K, LDA, "A")?),
                                    );
                                    matrix_set(B, I, J, LDB, "B", value)?;
                                }
                            );
                            if NOUNIT {
                                TEMP = complex_product(TEMP, matrix_get(A, K, K, LDA, "A")?);
                            }
                            matrix_set(B, K, J, LDB, "B", TEMP)?;
                        }
                    });
                });
            } else {
                source_do!(J, 1_i32, N, 1_i32, {
                    source_do!(K, M, 1_i32, -1_i32, {
                        if matrix_get(B, K, J, LDB, "B")? != ZERO {
                            TEMP = complex_product(ALPHA, matrix_get(B, K, J, LDB, "B")?);
                            matrix_set(B, K, J, LDB, "B", TEMP)?;
                            if NOUNIT {
                                let value = complex_product(
                                    matrix_get(B, K, J, LDB, "B")?,
                                    matrix_get(A, K, K, LDA, "A")?,
                                );
                                matrix_set(B, K, J, LDB, "B", value)?;
                            }
                            source_do!(
                                I,
                                K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                                M,
                                1_i32,
                                {
                                    let value = complex_sum(
                                        matrix_get(B, I, J, LDB, "B")?,
                                        complex_product(TEMP, matrix_get(A, I, K, LDA, "A")?),
                                    );
                                    matrix_set(B, I, J, LDB, "B", value)?;
                                }
                            );
                        }
                    });
                });
            }
        } else {
            if UPPER {
                source_do!(J, 1_i32, N, 1_i32, {
                    source_do!(I, M, 1_i32, -1_i32, {
                        TEMP = matrix_get(B, I, J, LDB, "B")?;
                        if NOCONJ {
                            if NOUNIT {
                                TEMP = complex_product(TEMP, matrix_get(A, I, I, LDA, "A")?);
                            }
                            source_do!(
                                K,
                                1_i32,
                                I.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                                1_i32,
                                {
                                    TEMP = complex_sum(
                                        TEMP,
                                        complex_product(
                                            matrix_get(A, K, I, LDA, "A")?,
                                            matrix_get(B, K, J, LDB, "B")?,
                                        ),
                                    );
                                }
                            );
                        } else {
                            if NOUNIT {
                                TEMP =
                                    complex_product(TEMP, DCONJG(matrix_get(A, I, I, LDA, "A")?));
                            }
                            source_do!(
                                K,
                                1_i32,
                                I.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                                1_i32,
                                {
                                    TEMP = complex_sum(
                                        TEMP,
                                        complex_product(
                                            DCONJG(matrix_get(A, K, I, LDA, "A")?),
                                            matrix_get(B, K, J, LDB, "B")?,
                                        ),
                                    );
                                }
                            );
                        }
                        let value = complex_product(ALPHA, TEMP);
                        matrix_set(B, I, J, LDB, "B", value)?;
                    });
                });
            } else {
                source_do!(J, 1_i32, N, 1_i32, {
                    source_do!(I, 1_i32, M, 1_i32, {
                        TEMP = matrix_get(B, I, J, LDB, "B")?;
                        if NOCONJ {
                            if NOUNIT {
                                TEMP = complex_product(TEMP, matrix_get(A, I, I, LDA, "A")?);
                            }
                            source_do!(
                                K,
                                I.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                                M,
                                1_i32,
                                {
                                    TEMP = complex_sum(
                                        TEMP,
                                        complex_product(
                                            matrix_get(A, K, I, LDA, "A")?,
                                            matrix_get(B, K, J, LDB, "B")?,
                                        ),
                                    );
                                }
                            );
                        } else {
                            if NOUNIT {
                                TEMP =
                                    complex_product(TEMP, DCONJG(matrix_get(A, I, I, LDA, "A")?));
                            }
                            source_do!(
                                K,
                                I.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                                M,
                                1_i32,
                                {
                                    TEMP = complex_sum(
                                        TEMP,
                                        complex_product(
                                            DCONJG(matrix_get(A, K, I, LDA, "A")?),
                                            matrix_get(B, K, J, LDB, "B")?,
                                        ),
                                    );
                                }
                            );
                        }
                        let value = complex_product(ALPHA, TEMP);
                        matrix_set(B, I, J, LDB, "B", value)?;
                    });
                });
            }
        }
    } else {
        if LSAME(TRANSA, b'N') {
            if UPPER {
                source_do!(J, N, 1_i32, -1_i32, {
                    TEMP = ALPHA;
                    if NOUNIT {
                        TEMP = complex_product(TEMP, matrix_get(A, J, J, LDA, "A")?);
                    }
                    source_do!(I, 1_i32, M, 1_i32, {
                        let value = complex_product(TEMP, matrix_get(B, I, J, LDB, "B")?);
                        matrix_set(B, I, J, LDB, "B", value)?;
                    });
                    source_do!(
                        K,
                        1_i32,
                        J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        1_i32,
                        {
                            if matrix_get(A, K, J, LDA, "A")? != ZERO {
                                TEMP = complex_product(ALPHA, matrix_get(A, K, J, LDA, "A")?);
                                source_do!(I, 1_i32, M, 1_i32, {
                                    let value = complex_sum(
                                        matrix_get(B, I, J, LDB, "B")?,
                                        complex_product(TEMP, matrix_get(B, I, K, LDB, "B")?),
                                    );
                                    matrix_set(B, I, J, LDB, "B", value)?;
                                });
                            }
                        }
                    );
                });
            } else {
                source_do!(J, 1_i32, N, 1_i32, {
                    TEMP = ALPHA;
                    if NOUNIT {
                        TEMP = complex_product(TEMP, matrix_get(A, J, J, LDA, "A")?);
                    }
                    source_do!(I, 1_i32, M, 1_i32, {
                        let value = complex_product(TEMP, matrix_get(B, I, J, LDB, "B")?);
                        matrix_set(B, I, J, LDB, "B", value)?;
                    });
                    source_do!(
                        K,
                        J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                        N,
                        1_i32,
                        {
                            if matrix_get(A, K, J, LDA, "A")? != ZERO {
                                TEMP = complex_product(ALPHA, matrix_get(A, K, J, LDA, "A")?);
                                source_do!(I, 1_i32, M, 1_i32, {
                                    let value = complex_sum(
                                        matrix_get(B, I, J, LDB, "B")?,
                                        complex_product(TEMP, matrix_get(B, I, K, LDB, "B")?),
                                    );
                                    matrix_set(B, I, J, LDB, "B", value)?;
                                });
                            }
                        }
                    );
                });
            }
        } else {
            if UPPER {
                source_do!(K, 1_i32, N, 1_i32, {
                    source_do!(
                        J,
                        1_i32,
                        K.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        1_i32,
                        {
                            if matrix_get(A, J, K, LDA, "A")? != ZERO {
                                if NOCONJ {
                                    TEMP = complex_product(ALPHA, matrix_get(A, J, K, LDA, "A")?);
                                } else {
                                    TEMP = complex_product(
                                        ALPHA,
                                        DCONJG(matrix_get(A, J, K, LDA, "A")?),
                                    );
                                }
                                source_do!(I, 1_i32, M, 1_i32, {
                                    let value = complex_sum(
                                        matrix_get(B, I, J, LDB, "B")?,
                                        complex_product(TEMP, matrix_get(B, I, K, LDB, "B")?),
                                    );
                                    matrix_set(B, I, J, LDB, "B", value)?;
                                });
                            }
                        }
                    );
                    TEMP = ALPHA;
                    if NOUNIT {
                        if NOCONJ {
                            TEMP = complex_product(TEMP, matrix_get(A, K, K, LDA, "A")?);
                        } else {
                            TEMP = complex_product(TEMP, DCONJG(matrix_get(A, K, K, LDA, "A")?));
                        }
                    }
                    if TEMP != ONE {
                        source_do!(I, 1_i32, M, 1_i32, {
                            let value = complex_product(TEMP, matrix_get(B, I, K, LDB, "B")?);
                            matrix_set(B, I, K, LDB, "B", value)?;
                        });
                    }
                });
            } else {
                source_do!(K, N, 1_i32, -1_i32, {
                    source_do!(
                        J,
                        K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                        N,
                        1_i32,
                        {
                            if matrix_get(A, J, K, LDA, "A")? != ZERO {
                                if NOCONJ {
                                    TEMP = complex_product(ALPHA, matrix_get(A, J, K, LDA, "A")?);
                                } else {
                                    TEMP = complex_product(
                                        ALPHA,
                                        DCONJG(matrix_get(A, J, K, LDA, "A")?),
                                    );
                                }
                                source_do!(I, 1_i32, M, 1_i32, {
                                    let value = complex_sum(
                                        matrix_get(B, I, J, LDB, "B")?,
                                        complex_product(TEMP, matrix_get(B, I, K, LDB, "B")?),
                                    );
                                    matrix_set(B, I, J, LDB, "B", value)?;
                                });
                            }
                        }
                    );
                    TEMP = ALPHA;
                    if NOUNIT {
                        if NOCONJ {
                            TEMP = complex_product(TEMP, matrix_get(A, K, K, LDA, "A")?);
                        } else {
                            TEMP = complex_product(TEMP, DCONJG(matrix_get(A, K, K, LDA, "A")?));
                        }
                    }
                    if TEMP != ONE {
                        source_do!(I, 1_i32, M, 1_i32, {
                            let value = complex_product(TEMP, matrix_get(B, I, K, LDB, "B")?);
                            matrix_set(B, I, K, LDB, "B", value)?;
                        });
                    }
                });
            }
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
    fn original_argument_priority_precedes_empty_and_alpha_zero_paths() {
        for (SIDE, UPLO, TRANSA, DIAG, M, N, LDA, LDB, INFO) in [
            (b'?', b'?', b'?', b'?', -1, -1, 0, 0, 1),
            (b'L', b'?', b'?', b'?', -1, -1, 0, 0, 2),
            (b'L', b'U', b'?', b'?', -1, -1, 0, 0, 3),
            (b'L', b'U', b'N', b'?', -1, -1, 0, 0, 4),
            (b'L', b'U', b'N', b'U', -1, -1, 0, 0, 5),
            (b'L', b'U', b'N', b'U', 0, -1, 0, 0, 6),
            (b'L', b'U', b'N', b'U', 2, 0, 1, 0, 9),
            (b'R', b'L', b'C', b'N', 0, 2, 1, 1, 9),
            (b'L', b'U', b'N', b'U', 2, 0, 2, 1, 11),
        ] {
            assert_eq!(
                ZTRMM(SIDE, UPLO, TRANSA, DIAG, M, N, ZERO, &[], LDA, &mut [], LDB),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZTRMM ", INFO)
                })
            );
        }
    }

    #[test]
    fn empty_quicks_skip_unreached_extents_and_large_loop_bounds() {
        for SIDE in *b"Lr" {
            for UPLO in *b"Ul" {
                for TRANSA in *b"NtC" {
                    for DIAG in *b"Un" {
                        let mut B = [poison()];
                        let before = B.map(raw);
                        ZTRMM(
                            SIDE,
                            UPLO,
                            TRANSA,
                            DIAG,
                            0,
                            i32::MAX,
                            poison(),
                            &[],
                            if SIDE == b'L' { 1 } else { i32::MAX },
                            &mut B,
                            1,
                        )
                        .unwrap();
                        ZTRMM(
                            SIDE,
                            UPLO,
                            TRANSA,
                            DIAG,
                            i32::MAX,
                            0,
                            poison(),
                            &[],
                            if SIDE == b'L' { i32::MAX } else { 1 },
                            &mut B,
                            i32::MAX,
                        )
                        .unwrap();
                        assert_eq!(B.map(raw), before);
                    }
                }
            }
        }
    }

    #[test]
    fn zero_alpha_writes_literal_rectangular_zero_without_a_or_b_reads() {
        for SIDE in *b"LR" {
            for UPLO in *b"UL" {
                for TRANSA in *b"NTC" {
                    for DIAG in *b"UN" {
                        let mut B = [poison(); 7];
                        ZTRMM(
                            SIDE,
                            UPLO,
                            TRANSA,
                            DIAG,
                            2,
                            2,
                            value(-0.0, 0.0),
                            &[],
                            2,
                            &mut B,
                            3,
                        )
                        .unwrap();
                        for (index, item) in B.into_iter().enumerate() {
                            assert_eq!(
                                raw(item),
                                raw(if matches!(index, 0 | 1 | 3 | 4) {
                                    ZERO
                                } else {
                                    poison()
                                })
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn all_twenty_four_paths_keep_triangle_unit_diagonal_and_padding() {
        for SIDE in *b"Lr" {
            for UPLO in *b"Ul" {
                for TRANSA in *b"NtC" {
                    for DIAG in *b"Un" {
                        let mut A = [poison(); 7];
                        let (d1, d2) = if DIAG == b'U' {
                            (ONE, ONE)
                        } else {
                            (value(2.0, 1.0), value(3.0, -1.0))
                        };
                        if DIAG != b'U' {
                            A[0] = d1;
                            A[4] = d2;
                        }
                        let (lower, upper) = if UPLO == b'U' {
                            A[3] = value(1.0, 2.0);
                            (ZERO, A[3])
                        } else {
                            A[1] = value(-2.0, 1.0);
                            (A[1], ZERO)
                        };
                        let expected = match TRANSA.to_ascii_uppercase() {
                            b'N' => [d1, lower, upper, d2],
                            b'T' => [d1, upper, lower, d2],
                            _ => [
                                value(d1.re, -d1.im),
                                value(upper.re, -upper.im),
                                value(lower.re, -lower.im),
                                value(d2.re, -d2.im),
                            ],
                        };
                        let before_A = A.map(raw);
                        let mut B = [poison(); 7];
                        B[0] = ONE;
                        B[1] = ZERO;
                        B[3] = ZERO;
                        B[4] = ONE;
                        ZTRMM(SIDE, UPLO, TRANSA, DIAG, 2, 2, ONE, &A, 3, &mut B, 3).unwrap();
                        for (index, wanted) in [0, 1, 3, 4].into_iter().zip(expected) {
                            assert_eq!(B[index], wanted);
                        }
                        for index in [2, 5, 6] {
                            assert_eq!(raw(B[index]), raw(poison()));
                        }
                        assert_eq!(A.map(raw), before_A);
                    }
                }
            }
        }
    }

    #[test]
    fn nonidentity_in_place_products_distinguish_side_and_conjugation() {
        let A = [poison(), poison(), value(0.0, 1.0), poison()];
        for (SIDE, TRANSA, expected) in [
            (
                b'L',
                b'N',
                [
                    value(1.0, 2.0),
                    value(2.0, 0.0),
                    value(3.0, 4.0),
                    value(4.0, 0.0),
                ],
            ),
            (
                b'L',
                b'T',
                [
                    value(1.0, 0.0),
                    value(2.0, 1.0),
                    value(3.0, 0.0),
                    value(4.0, 3.0),
                ],
            ),
            (
                b'L',
                b'C',
                [
                    value(1.0, 0.0),
                    value(2.0, -1.0),
                    value(3.0, 0.0),
                    value(4.0, -3.0),
                ],
            ),
            (
                b'R',
                b'N',
                [
                    value(1.0, 0.0),
                    value(2.0, 0.0),
                    value(3.0, 1.0),
                    value(4.0, 2.0),
                ],
            ),
            (
                b'R',
                b'T',
                [
                    value(1.0, 3.0),
                    value(2.0, 4.0),
                    value(3.0, 0.0),
                    value(4.0, 0.0),
                ],
            ),
            (
                b'R',
                b'C',
                [
                    value(1.0, -3.0),
                    value(2.0, -4.0),
                    value(3.0, 0.0),
                    value(4.0, 0.0),
                ],
            ),
        ] {
            let mut B = [
                value(1.0, 0.0),
                value(2.0, 0.0),
                value(3.0, 0.0),
                value(4.0, 0.0),
            ];
            ZTRMM(SIDE, b'U', TRANSA, b'U', 2, 2, ONE, &A, 2, &mut B, 2).unwrap();
            assert_eq!(B, expected);
        }
    }

    #[test]
    fn left_no_transpose_zero_columns_skip_a_and_preserve_signed_zero_bits() {
        for UPLO in *b"UL" {
            let mut B = [value(-0.0, 0.0), value(0.0, -0.0)];
            let before = B.map(raw);
            ZTRMM(b'L', UPLO, b'N', b'N', 2, 1, poison(), &[], 2, &mut B, 2).unwrap();
            assert_eq!(B.map(raw), before);
        }
    }

    #[test]
    fn right_transpose_zero_offdiagonals_and_temp_one_skip_b_storage() {
        for UPLO in *b"UL" {
            let A = if UPLO == b'U' {
                vec![poison(), poison(), ZERO]
            } else {
                vec![poison(), ZERO]
            };
            for TRANSA in *b"TC" {
                ZTRMM(b'R', UPLO, TRANSA, b'U', 1, 2, ONE, &A, 2, &mut [], 1).unwrap();
                assert_eq!(
                    ZTRMM(
                        b'R',
                        UPLO,
                        TRANSA,
                        b'U',
                        1,
                        2,
                        value(2.0, 0.0),
                        &A,
                        2,
                        &mut [],
                        1
                    ),
                    Err(MatrixError::InsufficientStorage {
                        array: "B",
                        required: if UPLO == b'U' { 1 } else { 2 },
                        actual: 0
                    })
                );
            }
        }
        // The source also skips B when a nonunit diagonal product is ONE.
        // Each pure-real reciprocal product is exactly representable; the
        // subnormal/large pairs exercise gradual inputs without an FP golden.
        let tiny = f64::from_bits(0x0008_0000_0000_0000);
        let large = f64::from_bits(0x7fe0_0000_0000_0000);
        for UPLO in *b"UL" {
            for TRANSA in *b"TC" {
                for (alpha, diagonal) in [
                    (2.0, 0.5),
                    (-2.0, -0.5),
                    (0.5, 2.0),
                    (-0.5, -2.0),
                    (tiny, large),
                    (-tiny, -large),
                    (large, tiny),
                    (-large, -tiny),
                ] {
                    let mut A = vec![poison(); 9];
                    for J in 0..3 {
                        for I in 0..3 {
                            if I == J {
                                A[J * 3 + I] = value(diagonal, -0.0);
                            } else if (UPLO == b'U' && I < J) || (UPLO == b'L' && I > J) {
                                A[J * 3 + I] = ZERO;
                            }
                        }
                    }
                    ZTRMM(
                        b'R',
                        UPLO,
                        TRANSA,
                        b'N',
                        2,
                        3,
                        value(alpha, 0.0),
                        &A,
                        3,
                        &mut [],
                        2,
                    )
                    .unwrap();
                }
            }
        }
    }

    #[test]
    fn left_no_transpose_short_diagonal_retains_distinct_store_prefixes() {
        let A = [value(2.0, 0.0), poison(), value(3.0, 0.0)];
        let mut B = [ONE, ONE];
        assert_eq!(
            ZTRMM(
                b'L',
                b'U',
                b'N',
                b'N',
                2,
                1,
                value(2.0, 0.0),
                &A,
                2,
                &mut B,
                2
            ),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(B, [value(10.0, 0.0), ONE]);
        let mut B = [ONE, ONE];
        assert_eq!(
            ZTRMM(
                b'L',
                b'L',
                b'N',
                b'N',
                2,
                1,
                value(2.0, 0.0),
                &A,
                2,
                &mut B,
                2
            ),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(B, [ONE, value(2.0, 0.0)]);
    }

    #[test]
    fn right_conjugate_updates_earlier_columns_before_missing_diagonal_error() {
        let A = [value(2.0, 0.0), poison(), value(3.0, 1.0)];
        let mut B = [ONE, value(2.0, 0.0)];
        assert_eq!(
            ZTRMM(b'R', b'U', b'C', b'N', 1, 2, ONE, &A, 2, &mut B, 1),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(B, [value(8.0, -2.0), value(2.0, 0.0)]);
    }

    #[test]
    fn source_do_empty_bounds_and_final_steps_are_checked_when_reached() {
        fn final_step(updates: &mut usize) -> Result<(), MatrixError> {
            let mut I;
            source_do!(I, i32::MAX, i32::MAX, 1_i32, {
                *updates += 1;
            });
            Ok(())
        }
        fn empty_then_descending(updates: &mut usize) -> Result<(), MatrixError> {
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
        fn overflow_before_empty_loop(updates: &mut usize) -> Result<(), MatrixError> {
            let I = i32::MAX;
            let mut K;
            source_do!(
                K,
                I.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                0_i32,
                1_i32,
                {
                    *updates += 1;
                }
            );
            Ok(())
        }
        let mut updates = 0;
        assert_eq!(final_step(&mut updates), Err(MatrixError::IntegerOverflow));
        assert_eq!(updates, 1);
        updates = 0;
        empty_then_descending(&mut updates).unwrap();
        assert_eq!(updates, 1);
        updates = 0;
        assert_eq!(
            overflow_before_empty_loop(&mut updates),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(updates, 0);
    }
}
