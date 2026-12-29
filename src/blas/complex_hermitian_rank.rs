// Derived from Reference BLAS 3.7.0 BLAS/SRC/{zher,zher2}.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Unregistered complete source candidates for ZHER and ZHER2.
//!
//! A is column major and disjoint from read-only X/Y; ALPHA is copied.
//! Preserve UPLO/INFO priority, quicks, four source paths, exact diagonal
//! DBLE expressions, conjugations and reached index/storage error order.
//! Every reached diagonal assignment converts a real result to complex with
//! positive-zero imaginary part; the N0/ALPHA0 quick does not touch it.
//!
//! ZHER promotes real ALPHA to complex (ALPHA,+0) before the TEMP product,
//! matching fixed GNU13.3 O0/O3 original-source IR. ZHER2 retains four-product
//! complex arithmetic. Exception flags and full native equivalence remain
//! unvalidated; fixed-profile comparisons retain the strict criteria.
//! Private storage/arithmetic/source_do helpers are Rust adaptations. DBLE
//! and DCONJG retain original intrinsic spelling, not additional BLAS bodies.
//! Option<i32> represents original locals unassigned in the unit-stride path;
//! the nonunit source branches alone read them, without a fabricated value.
//! Fortran ABI, other character sets, alias extensions and parallel/device
//! configurations are not certified by this source candidate.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Retain original argument/local names, branches and statement order"
)]

use super::matrix::{LSAME, MatrixError};
use crate::fortran::Complex64;
use crate::lapack::XERBLA;

// Additional Rust helpers for reached one-based storage. Fortran array
// addressing is native-sized rather than an explicit default-INTEGER product.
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

fn vector_get(
    values: &[Complex64],
    index: i32,
    array: &'static str,
) -> Result<Complex64, MatrixError> {
    let index = usize::try_from(index.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)?;
    values
        .get(index)
        .copied()
        .ok_or(MatrixError::InsufficientStorage {
            array,
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual: values.len(),
        })
}

fn matrix_get(
    values: &[Complex64],
    row: i32,
    column: i32,
    leading: i32,
) -> Result<Complex64, MatrixError> {
    let index = matrix_index(row, column, leading)?;
    values
        .get(index)
        .copied()
        .ok_or(MatrixError::InsufficientStorage {
            array: "A",
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual: values.len(),
        })
}

fn matrix_set(
    values: &mut [Complex64],
    row: i32,
    column: i32,
    leading: i32,
    value: Complex64,
) -> Result<(), MatrixError> {
    let index = matrix_index(row, column, leading)?;
    let actual = values.len();
    let target = values
        .get_mut(index)
        .ok_or(MatrixError::InsufficientStorage {
            array: "A",
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual,
        })?;
    *target = value;
    Ok(())
}

// Additional helper for the exact 1-(length-1)*increment start expression.
fn negative_start(length: i32, increment: i32) -> Result<i32, MatrixError> {
    length
        .checked_sub(1)
        .and_then(|value| value.checked_mul(increment))
        .and_then(|value| 1_i32.checked_sub(value))
        .ok_or(MatrixError::IntegerOverflow)
}

// Additional arithmetic helpers: no algebraic elimination of signed-zero
// terms or special-value provider replacement is introduced here.
fn real_complex_product(left: f64, right: Complex64) -> Complex64 {
    // GNU13.3 original-source O0/O3 GIMPLE promotes real ALPHA before
    // multiplication. Preserve the zero cross terms, including 0*Inf.
    complex_product(Complex64 { re: left, im: 0.0 }, right)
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

fn complex_from_real(value: f64) -> Complex64 {
    Complex64 { re: value, im: 0.0 }
}

fn DBLE(value: Complex64) -> f64 {
    value.re
}

fn DCONJG(value: Complex64) -> Complex64 {
    Complex64 {
        re: value.re,
        im: -value.im,
    }
}

fn illegal(routine: &[u8], INFO: i32) -> MatrixError {
    MatrixError::Xerbla {
        event: XERBLA(routine, INFO),
    }
}

// Additional invariant guard: original unassigned locals have no invented
// numeric initial value. Every call below is confined to a nonunit branch
// after its corresponding source assignment has produced Some(value).
fn source_assigned(value: Option<i32>) -> i32 {
    value.expect("original nonunit-stride local was assigned before its reached read")
}

// Original unit-step DO: retain named control variables, the evaluated start
// even for an empty loop, and the final checked default-INTEGER increment.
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

/// Hermitian rank one update with real ALPHA and source-specific diagonals.
pub fn ZHER(
    UPLO: u8,
    N: i32,
    ALPHA: f64,
    X: &[Complex64],
    INCX: i32,
    A: &mut [Complex64],
    LDA: i32,
) -> Result<(), MatrixError> {
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };
    let mut TEMP;
    let mut I;
    let mut INFO;
    let mut IX;
    let mut J;
    let mut JX;
    let KX;

    INFO = 0;
    if !LSAME(UPLO, b'U') && !LSAME(UPLO, b'L') {
        INFO = 1;
    } else if N < 0 {
        INFO = 2;
    } else if INCX == 0 {
        INFO = 5;
    } else if LDA < 1.max(N) {
        INFO = 7;
    }
    if INFO != 0 {
        return Err(illegal(b"ZHER  ", INFO));
    }
    if N == 0 || ALPHA == DBLE(ZERO) {
        return Ok(());
    }

    if INCX <= 0 {
        KX = Some(negative_start(N, INCX)?);
    } else if INCX != 1 {
        KX = Some(1_i32);
    } else {
        KX = None;
    }

    if LSAME(UPLO, b'U') {
        if INCX == 1 {
            source_do!(J, 1_i32, N, {
                if vector_get(X, J, "X")? != ZERO {
                    TEMP = real_complex_product(ALPHA, DCONJG(vector_get(X, J, "X")?));
                    source_do!(
                        I,
                        1_i32,
                        J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        {
                            let value = complex_sum(
                                matrix_get(A, I, J, LDA)?,
                                complex_product(vector_get(X, I, "X")?, TEMP),
                            );
                            matrix_set(A, I, J, LDA, value)?;
                        }
                    );
                    let value = DBLE(matrix_get(A, J, J, LDA)?)
                        + DBLE(complex_product(vector_get(X, J, "X")?, TEMP));
                    matrix_set(A, J, J, LDA, complex_from_real(value))?;
                } else {
                    let value = DBLE(matrix_get(A, J, J, LDA)?);
                    matrix_set(A, J, J, LDA, complex_from_real(value))?;
                }
            });
        } else {
            JX = source_assigned(KX);
            source_do!(J, 1_i32, N, {
                if vector_get(X, JX, "X")? != ZERO {
                    TEMP = real_complex_product(ALPHA, DCONJG(vector_get(X, JX, "X")?));
                    IX = source_assigned(KX);
                    source_do!(
                        I,
                        1_i32,
                        J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        {
                            let value = complex_sum(
                                matrix_get(A, I, J, LDA)?,
                                complex_product(vector_get(X, IX, "X")?, TEMP),
                            );
                            matrix_set(A, I, J, LDA, value)?;
                            IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        }
                    );
                    let value = DBLE(matrix_get(A, J, J, LDA)?)
                        + DBLE(complex_product(vector_get(X, JX, "X")?, TEMP));
                    matrix_set(A, J, J, LDA, complex_from_real(value))?;
                } else {
                    let value = DBLE(matrix_get(A, J, J, LDA)?);
                    matrix_set(A, J, J, LDA, complex_from_real(value))?;
                }
                JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
            });
        }
    } else if INCX == 1 {
        source_do!(J, 1_i32, N, {
            if vector_get(X, J, "X")? != ZERO {
                TEMP = real_complex_product(ALPHA, DCONJG(vector_get(X, J, "X")?));
                let value = DBLE(matrix_get(A, J, J, LDA)?)
                    + DBLE(complex_product(TEMP, vector_get(X, J, "X")?));
                matrix_set(A, J, J, LDA, complex_from_real(value))?;
                source_do!(
                    I,
                    J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                    N,
                    {
                        let value = complex_sum(
                            matrix_get(A, I, J, LDA)?,
                            complex_product(vector_get(X, I, "X")?, TEMP),
                        );
                        matrix_set(A, I, J, LDA, value)?;
                    }
                );
            } else {
                let value = DBLE(matrix_get(A, J, J, LDA)?);
                matrix_set(A, J, J, LDA, complex_from_real(value))?;
            }
        });
    } else {
        JX = source_assigned(KX);
        source_do!(J, 1_i32, N, {
            if vector_get(X, JX, "X")? != ZERO {
                TEMP = real_complex_product(ALPHA, DCONJG(vector_get(X, JX, "X")?));
                let value = DBLE(matrix_get(A, J, J, LDA)?)
                    + DBLE(complex_product(TEMP, vector_get(X, JX, "X")?));
                matrix_set(A, J, J, LDA, complex_from_real(value))?;
                IX = JX;
                source_do!(
                    I,
                    J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                    N,
                    {
                        IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        let value = complex_sum(
                            matrix_get(A, I, J, LDA)?,
                            complex_product(vector_get(X, IX, "X")?, TEMP),
                        );
                        matrix_set(A, I, J, LDA, value)?;
                    }
                );
            } else {
                let value = DBLE(matrix_get(A, J, J, LDA)?);
                matrix_set(A, J, J, LDA, complex_from_real(value))?;
            }
            JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
        });
    }
    Ok(())
}

/// Hermitian rank two update, preserving ALPHA*conjg(Y) and conjg(ALPHA*X).
pub fn ZHER2(
    UPLO: u8,
    N: i32,
    ALPHA: Complex64,
    X: &[Complex64],
    INCX: i32,
    Y: &[Complex64],
    INCY: i32,
    A: &mut [Complex64],
    LDA: i32,
) -> Result<(), MatrixError> {
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };
    let mut TEMP1;
    let mut TEMP2;
    let mut I;
    let mut INFO;
    let mut IX;
    let mut IY;
    let mut J;
    let mut JX;
    let mut JY;
    let KX;
    let KY;

    INFO = 0;
    if !LSAME(UPLO, b'U') && !LSAME(UPLO, b'L') {
        INFO = 1;
    } else if N < 0 {
        INFO = 2;
    } else if INCX == 0 {
        INFO = 5;
    } else if INCY == 0 {
        INFO = 7;
    } else if LDA < 1.max(N) {
        INFO = 9;
    }
    if INFO != 0 {
        return Err(illegal(b"ZHER2 ", INFO));
    }
    if N == 0 || ALPHA == ZERO {
        return Ok(());
    }

    if INCX != 1 || INCY != 1 {
        if INCX > 0 {
            KX = Some(1_i32);
        } else {
            KX = Some(negative_start(N, INCX)?);
        }
        if INCY > 0 {
            KY = Some(1_i32);
        } else {
            KY = Some(negative_start(N, INCY)?);
        }
        JX = KX;
        JY = KY;
    } else {
        KX = None;
        KY = None;
        JX = None;
        JY = None;
    }

    if LSAME(UPLO, b'U') {
        if INCX == 1 && INCY == 1 {
            source_do!(J, 1_i32, N, {
                if vector_get(X, J, "X")? != ZERO || vector_get(Y, J, "Y")? != ZERO {
                    TEMP1 = complex_product(ALPHA, DCONJG(vector_get(Y, J, "Y")?));
                    TEMP2 = DCONJG(complex_product(ALPHA, vector_get(X, J, "X")?));
                    source_do!(
                        I,
                        1_i32,
                        J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        {
                            let value = complex_sum(
                                complex_sum(
                                    matrix_get(A, I, J, LDA)?,
                                    complex_product(vector_get(X, I, "X")?, TEMP1),
                                ),
                                complex_product(vector_get(Y, I, "Y")?, TEMP2),
                            );
                            matrix_set(A, I, J, LDA, value)?;
                        }
                    );
                    let value = DBLE(matrix_get(A, J, J, LDA)?)
                        + DBLE(complex_sum(
                            complex_product(vector_get(X, J, "X")?, TEMP1),
                            complex_product(vector_get(Y, J, "Y")?, TEMP2),
                        ));
                    matrix_set(A, J, J, LDA, complex_from_real(value))?;
                } else {
                    let value = DBLE(matrix_get(A, J, J, LDA)?);
                    matrix_set(A, J, J, LDA, complex_from_real(value))?;
                }
            });
        } else {
            source_do!(J, 1_i32, N, {
                if vector_get(X, source_assigned(JX), "X")? != ZERO
                    || vector_get(Y, source_assigned(JY), "Y")? != ZERO
                {
                    TEMP1 =
                        complex_product(ALPHA, DCONJG(vector_get(Y, source_assigned(JY), "Y")?));
                    TEMP2 = DCONJG(complex_product(
                        ALPHA,
                        vector_get(X, source_assigned(JX), "X")?,
                    ));
                    IX = source_assigned(KX);
                    IY = source_assigned(KY);
                    source_do!(
                        I,
                        1_i32,
                        J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        {
                            let value = complex_sum(
                                complex_sum(
                                    matrix_get(A, I, J, LDA)?,
                                    complex_product(vector_get(X, IX, "X")?, TEMP1),
                                ),
                                complex_product(vector_get(Y, IY, "Y")?, TEMP2),
                            );
                            matrix_set(A, I, J, LDA, value)?;
                            IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                            IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                        }
                    );
                    let value = DBLE(matrix_get(A, J, J, LDA)?)
                        + DBLE(complex_sum(
                            complex_product(vector_get(X, source_assigned(JX), "X")?, TEMP1),
                            complex_product(vector_get(Y, source_assigned(JY), "Y")?, TEMP2),
                        ));
                    matrix_set(A, J, J, LDA, complex_from_real(value))?;
                } else {
                    let value = DBLE(matrix_get(A, J, J, LDA)?);
                    matrix_set(A, J, J, LDA, complex_from_real(value))?;
                }
                JX = Some(
                    source_assigned(JX)
                        .checked_add(INCX)
                        .ok_or(MatrixError::IntegerOverflow)?,
                );
                JY = Some(
                    source_assigned(JY)
                        .checked_add(INCY)
                        .ok_or(MatrixError::IntegerOverflow)?,
                );
            });
        }
    } else if INCX == 1 && INCY == 1 {
        source_do!(J, 1_i32, N, {
            if vector_get(X, J, "X")? != ZERO || vector_get(Y, J, "Y")? != ZERO {
                TEMP1 = complex_product(ALPHA, DCONJG(vector_get(Y, J, "Y")?));
                TEMP2 = DCONJG(complex_product(ALPHA, vector_get(X, J, "X")?));
                let value = DBLE(matrix_get(A, J, J, LDA)?)
                    + DBLE(complex_sum(
                        complex_product(vector_get(X, J, "X")?, TEMP1),
                        complex_product(vector_get(Y, J, "Y")?, TEMP2),
                    ));
                matrix_set(A, J, J, LDA, complex_from_real(value))?;
                source_do!(
                    I,
                    J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                    N,
                    {
                        let value = complex_sum(
                            complex_sum(
                                matrix_get(A, I, J, LDA)?,
                                complex_product(vector_get(X, I, "X")?, TEMP1),
                            ),
                            complex_product(vector_get(Y, I, "Y")?, TEMP2),
                        );
                        matrix_set(A, I, J, LDA, value)?;
                    }
                );
            } else {
                let value = DBLE(matrix_get(A, J, J, LDA)?);
                matrix_set(A, J, J, LDA, complex_from_real(value))?;
            }
        });
    } else {
        source_do!(J, 1_i32, N, {
            if vector_get(X, source_assigned(JX), "X")? != ZERO
                || vector_get(Y, source_assigned(JY), "Y")? != ZERO
            {
                TEMP1 = complex_product(ALPHA, DCONJG(vector_get(Y, source_assigned(JY), "Y")?));
                TEMP2 = DCONJG(complex_product(
                    ALPHA,
                    vector_get(X, source_assigned(JX), "X")?,
                ));
                let value = DBLE(matrix_get(A, J, J, LDA)?)
                    + DBLE(complex_sum(
                        complex_product(vector_get(X, source_assigned(JX), "X")?, TEMP1),
                        complex_product(vector_get(Y, source_assigned(JY), "Y")?, TEMP2),
                    ));
                matrix_set(A, J, J, LDA, complex_from_real(value))?;
                IX = source_assigned(JX);
                IY = source_assigned(JY);
                source_do!(
                    I,
                    J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                    N,
                    {
                        IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                        let value = complex_sum(
                            complex_sum(
                                matrix_get(A, I, J, LDA)?,
                                complex_product(vector_get(X, IX, "X")?, TEMP1),
                            ),
                            complex_product(vector_get(Y, IY, "Y")?, TEMP2),
                        );
                        matrix_set(A, I, J, LDA, value)?;
                    }
                );
            } else {
                let value = DBLE(matrix_get(A, J, J, LDA)?);
                matrix_set(A, J, J, LDA, complex_from_real(value))?;
            }
            JX = Some(
                source_assigned(JX)
                    .checked_add(INCX)
                    .ok_or(MatrixError::IntegerOverflow)?,
            );
            JY = Some(
                source_assigned(JY)
                    .checked_add(INCY)
                    .ok_or(MatrixError::IntegerOverflow)?,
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

    fn bits(value: Complex64) -> (u64, u64) {
        (value.re.to_bits(), value.im.to_bits())
    }

    #[test]
    fn argument_priority_precedes_empty_and_zero_alpha_returns() {
        for (UPLO, N, INCX, LDA, INFO) in [
            (b'?', -1, 0, 0, 1),
            (b'U', -1, 0, 0, 2),
            (b'U', 0, 0, 0, 5),
            (b'L', 0, 1, 0, 7),
        ] {
            match ZHER(UPLO, N, 0.0, &[], INCX, &mut [], LDA) {
                Err(MatrixError::Xerbla { event }) => assert_eq!(event, XERBLA(b"ZHER  ", INFO)),
                other => panic!("expected original ZHER INFO={INFO}, got {other:?}"),
            }
        }
        for (UPLO, N, INCX, INCY, LDA, INFO) in [
            (b'?', -1, 0, 0, 0, 1),
            (b'U', -1, 0, 0, 0, 2),
            (b'L', 0, 0, 0, 0, 5),
            (b'L', 0, 1, 0, 0, 7),
            (b'U', 0, 1, 1, 0, 9),
        ] {
            match ZHER2(UPLO, N, ZERO, &[], INCX, &[], INCY, &mut [], LDA) {
                Err(MatrixError::Xerbla { event }) => assert_eq!(event, XERBLA(b"ZHER2 ", INFO)),
                other => panic!("expected original ZHER2 INFO={INFO}, got {other:?}"),
            }
        }
    }

    #[test]
    fn quick_returns_preserve_even_diagonal_raw_words() {
        let poison = Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0042),
            im: f64::from_bits(0xfff8_0000_0000_0024),
        };
        for UPLO in *b"Ul" {
            let mut A = [poison];
            assert_eq!(ZHER(UPLO, 0, f64::NAN, &[], i32::MIN, &mut A, 1), Ok(()));
            assert_eq!(
                ZHER(UPLO, i32::MAX, -0.0, &[], i32::MIN, &mut A, i32::MAX),
                Ok(())
            );
            assert_eq!(
                ZHER2(UPLO, 0, ONE, &[], i32::MIN, &[], i32::MAX, &mut A, 1),
                Ok(())
            );
            assert_eq!(
                ZHER2(
                    UPLO,
                    i32::MAX,
                    Complex64 { re: -0.0, im: -0.0 },
                    &[],
                    i32::MIN,
                    &[],
                    i32::MAX,
                    &mut A,
                    i32::MAX,
                ),
                Ok(())
            );
            assert_eq!(bits(A[0]), bits(poison));
        }
    }

    #[test]
    fn zero_columns_only_project_reached_diagonals_to_real() {
        let poison = Complex64 {
            re: f64::from_bits(0xfff8_0000_0000_0042),
            im: f64::NEG_INFINITY,
        };
        for UPLO in *b"UL" {
            for INCX in [1, -2] {
                let X = if INCX == 1 {
                    vec![ZERO; 3]
                } else {
                    vec![ZERO, poison, ZERO, poison, ZERO]
                };
                let mut A = [poison; 11];
                ZHER(UPLO, 3, f64::NAN, &X, INCX, &mut A, 4).unwrap();
                for (index, value) in A.into_iter().enumerate() {
                    if [0, 5, 10].contains(&index) {
                        assert_eq!(value.re.to_bits(), poison.re.to_bits());
                        assert_eq!(value.im.to_bits(), 0);
                    } else {
                        assert_eq!(bits(value), bits(poison));
                    }
                }
                let mut A = [poison; 11];
                ZHER2(UPLO, 3, poison, &X, INCX, &X, INCX, &mut A, 4).unwrap();
                for (index, value) in A.into_iter().enumerate() {
                    if [0, 5, 10].contains(&index) {
                        assert_eq!(value.re.to_bits(), poison.re.to_bits());
                        assert_eq!(value.im.to_bits(), 0);
                    } else {
                        assert_eq!(bits(value), bits(poison));
                    }
                }
            }
        }
    }

    #[test]
    fn rank_one_upper_lower_negative_stride_and_padding() {
        let poison = Complex64 {
            re: f64::NAN,
            im: f64::INFINITY,
        };
        let x0 = Complex64 { re: 1.0, im: 2.0 };
        let x1 = Complex64 { re: 3.0, im: -1.0 };
        for (UPLO, target, expected) in [
            (b'U', 3, Complex64 { re: 2.0, im: 14.0 }),
            (b'l', 1, Complex64 { re: 2.0, im: -14.0 }),
        ] {
            for (X, INCX) in [(vec![x0, x1], 1), (vec![x1, poison, x0], -2)] {
                let mut A = [poison; 7];
                A[0] = Complex64 {
                    re: 1.0,
                    im: f64::NAN,
                };
                A[4] = Complex64 {
                    re: 2.0,
                    im: f64::NAN,
                };
                A[target] = ZERO;
                ZHER(UPLO, 2, 2.0, &X, INCX, &mut A, 3).unwrap();
                assert_eq!(bits(A[0]), bits(Complex64 { re: 11.0, im: 0.0 }));
                assert_eq!(bits(A[4]), bits(Complex64 { re: 22.0, im: 0.0 }));
                assert_eq!(bits(A[target]), bits(expected));
                for index in [1, 2, 3, 5, 6] {
                    if index != target {
                        assert_eq!(bits(A[index]), bits(poison));
                    }
                }
            }
        }
    }

    #[test]
    fn rank_two_conjugates_alpha_times_x_and_keeps_triangle() {
        let poison = Complex64 {
            re: f64::NAN,
            im: f64::NEG_INFINITY,
        };
        let alpha = Complex64 { re: 1.0, im: 1.0 };
        let x1 = Complex64 { re: 2.0, im: 0.0 };
        for (UPLO, target, expected) in [
            (b'u', 3, Complex64 { re: 3.0, im: -1.0 }),
            (b'L', 1, Complex64 { re: 3.0, im: 1.0 }),
        ] {
            for (X, INCX, Y, INCY) in [
                (vec![ONE, x1], 1, vec![ONE, ONE], 1),
                (vec![x1, poison, ONE], -2, vec![ONE, poison, poison, ONE], 3),
            ] {
                let mut A = [poison; 7];
                A[0] = Complex64 {
                    re: 0.0,
                    im: f64::NAN,
                };
                A[4] = Complex64 {
                    re: 0.0,
                    im: f64::NAN,
                };
                A[target] = ZERO;
                ZHER2(UPLO, 2, alpha, &X, INCX, &Y, INCY, &mut A, 3).unwrap();
                assert_eq!(bits(A[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
                assert_eq!(bits(A[4]), bits(Complex64 { re: 4.0, im: 0.0 }));
                assert_eq!(bits(A[target]), bits(expected));
                for index in [1, 2, 3, 5, 6] {
                    if index != target {
                        assert_eq!(bits(A[index]), bits(poison));
                    }
                }
            }
        }
    }

    #[test]
    fn reached_short_vector_keeps_prior_diagonal_store() {
        for UPLO in *b"UL" {
            let mut A = [ZERO; 2];
            assert_eq!(
                ZHER(UPLO, 2, 1.0, &[ONE], 1, &mut A, 2),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(bits(A[0]), bits(ONE));
            assert_eq!(bits(A[1]), bits(ZERO));
            let mut A = [ZERO; 2];
            assert_eq!(
                ZHER2(UPLO, 2, ONE, &[ONE], 1, &[ONE, ONE], 1, &mut A, 2),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(bits(A[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
            assert_eq!(bits(A[1]), bits(ZERO));
        }
    }

    #[test]
    fn starts_and_final_steps_are_checked_only_when_reached() {
        for UPLO in *b"UL" {
            let mut A = [ZERO];
            assert_eq!(
                ZHER(UPLO, 1, 1.0, &[ONE], i32::MAX, &mut A, 1),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(bits(A[0]), bits(ONE));
            let mut A = [ZERO];
            assert_eq!(
                ZHER2(UPLO, 1, ONE, &[ONE], i32::MAX, &[ONE], 1, &mut A, 1),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(bits(A[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
            let mut A = [ZERO];
            assert_eq!(
                ZHER(UPLO, 2, 1.0, &[], i32::MIN, &mut A, 2),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(bits(A[0]), bits(ZERO));
            assert_eq!(
                ZHER2(UPLO, 2, ONE, &[], 1, &[], i32::MIN, &mut A, 2),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(bits(A[0]), bits(ZERO));
            assert_eq!(
                ZHER(UPLO, 1, 1.0, &[ONE], i32::MIN, &mut A, i32::MAX),
                Ok(())
            );
            assert_eq!(
                ZHER2(UPLO, 1, ONE, &[ONE], i32::MIN, &[ONE], 1, &mut A, i32::MAX),
                Ok(())
            );
        }
    }

    #[test]
    fn real_alpha_promotion_preserves_infinite_input_nan_propagation() {
        // Minimal regression for frozen IEEE_inf cases318..321. Promoting
        // ALPHA=1 to (1,+0) retains the 0*(-Inf) term in TEMP.imag.
        let poison = Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0042),
            im: f64::from_bits(0xfff8_0000_0000_0024),
        };
        let infinite = Complex64 {
            re: f64::NEG_INFINITY,
            im: 0.0,
        };
        for UPLO in *b"UL" {
            for (X, INCX) in [(vec![infinite, ONE], 1), (vec![ONE, poison, infinite], -2)] {
                let mut A = [poison; 7];
                A[0] = Complex64 {
                    re: 2.0,
                    im: f64::NAN,
                };
                A[4] = Complex64 {
                    re: 2.0,
                    im: f64::NAN,
                };
                let target = if UPLO == b'U' { 3 } else { 1 };
                A[target] = ZERO;
                ZHER(UPLO, 2, 1.0, &X, INCX, &mut A, 3).unwrap();
                assert!(A[0].re.is_nan());
                assert_eq!(A[0].im.to_bits(), 0);
                assert_eq!(bits(A[4]), bits(Complex64 { re: 3.0, im: 0.0 }));
                for index in [1, 2, 3, 5, 6] {
                    if index != target {
                        assert_eq!(bits(A[index]), bits(poison));
                    }
                }
            }
        }
    }
}
