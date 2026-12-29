// Derived from Reference BLAS 3.7.0 BLAS/SRC/{zhpr,zhpr2}.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Unregistered complete source candidates for ZHPR and ZHPR2.
//!
//! AP is packed by column and disjoint from read-only X/Y; ALPHA is copied.
//! Preserve INFO priority, source quick returns, each original DO and manual
//! K/KK/IX/IY/JX/JY update. Packed INTEGER expressions retain their original
//! left-to-right additions/subtractions, including reached empty-loop bounds.
//! A zero column still projects its diagonal real part with imaginary +0;
//! the N0/ALPHA0 global quick performs no array access or packed-size product.
//!
//! Private helpers and Option<i32> for source-unassigned unit-path locals are
//! Rust safety adaptations. DBLE/DCONJG retain original intrinsic spelling.
//! ZHPR promotes real ALPHA to complex (ALPHA,+0), matching fixed GNU13.3
//! O0/O3 original-source IR. Complex products retain all four terms and source
//! sum/conjugation order. Exception flags, Fortran ABI and full numerical
//! equivalence remain unvalidated. No different-
//! dummy mutable alias extension or new original module/type is introduced.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Retain original argument/local names, branches and statement order"
)]

use super::matrix::{LSAME, MatrixError};
use crate::fortran::Complex64;
use crate::lapack::XERBLA;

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

// Additional reached packed storage helpers: no eager n*(n+1)/2 check.
fn packed_get(values: &[Complex64], index: i32) -> Result<Complex64, MatrixError> {
    vector_get(values, index, "AP")
}

fn packed_set(values: &mut [Complex64], index: i32, value: Complex64) -> Result<(), MatrixError> {
    let index = usize::try_from(index.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)?;
    let actual = values.len();
    let target = values
        .get_mut(index)
        .ok_or(MatrixError::InsufficientStorage {
            array: "AP",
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
    // GNU13.3 original ZHPR O0/O3 IR promotes real ALPHA before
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

/// Packed Hermitian rank one update with real ALPHA.
pub fn ZHPR(
    UPLO: u8,
    N: i32,
    ALPHA: f64,
    X: &[Complex64],
    INCX: i32,
    AP: &mut [Complex64],
) -> Result<(), MatrixError> {
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };
    let mut TEMP;
    let mut I;
    let mut INFO;
    let mut IX;
    let mut J;
    let mut JX;
    let mut K;
    let mut KK;
    let KX;

    INFO = 0;
    if !LSAME(UPLO, b'U') && !LSAME(UPLO, b'L') {
        INFO = 1;
    } else if N < 0 {
        INFO = 2;
    } else if INCX == 0 {
        INFO = 5;
    }
    if INFO != 0 {
        return Err(illegal(b"ZHPR  ", INFO));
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

    KK = 1_i32;
    if LSAME(UPLO, b'U') {
        if INCX == 1 {
            source_do!(J, 1_i32, N, {
                if vector_get(X, J, "X")? != ZERO {
                    TEMP = real_complex_product(ALPHA, DCONJG(vector_get(X, J, "X")?));
                    K = KK;
                    source_do!(
                        I,
                        1_i32,
                        J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        {
                            let value = complex_sum(
                                packed_get(AP, K)?,
                                complex_product(vector_get(X, I, "X")?, TEMP),
                            );
                            packed_set(AP, K, value)?;
                            K = K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                        }
                    );
                    let value = DBLE(packed_get(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                    )?) + DBLE(complex_product(vector_get(X, J, "X")?, TEMP));
                    packed_set(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                        complex_from_real(value),
                    )?;
                } else {
                    let value = DBLE(packed_get(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                    )?);
                    packed_set(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                        complex_from_real(value),
                    )?;
                }
                KK = KK.checked_add(J).ok_or(MatrixError::IntegerOverflow)?;
            });
        } else {
            JX = source_assigned(KX);
            source_do!(J, 1_i32, N, {
                if vector_get(X, JX, "X")? != ZERO {
                    TEMP = real_complex_product(ALPHA, DCONJG(vector_get(X, JX, "X")?));
                    IX = source_assigned(KX);
                    source_do!(
                        K,
                        KK,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(2)
                            .ok_or(MatrixError::IntegerOverflow)?,
                        {
                            let value = complex_sum(
                                packed_get(AP, K)?,
                                complex_product(vector_get(X, IX, "X")?, TEMP),
                            );
                            packed_set(AP, K, value)?;
                            IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        }
                    );
                    let value = DBLE(packed_get(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                    )?) + DBLE(complex_product(vector_get(X, JX, "X")?, TEMP));
                    packed_set(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                        complex_from_real(value),
                    )?;
                } else {
                    let value = DBLE(packed_get(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                    )?);
                    packed_set(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                        complex_from_real(value),
                    )?;
                }
                JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                KK = KK.checked_add(J).ok_or(MatrixError::IntegerOverflow)?;
            });
        }
    } else if INCX == 1 {
        source_do!(J, 1_i32, N, {
            if vector_get(X, J, "X")? != ZERO {
                TEMP = real_complex_product(ALPHA, DCONJG(vector_get(X, J, "X")?));
                let value =
                    DBLE(packed_get(AP, KK)?) + DBLE(complex_product(TEMP, vector_get(X, J, "X")?));
                packed_set(AP, KK, complex_from_real(value))?;
                K = KK.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                source_do!(
                    I,
                    J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                    N,
                    {
                        let value = complex_sum(
                            packed_get(AP, K)?,
                            complex_product(vector_get(X, I, "X")?, TEMP),
                        );
                        packed_set(AP, K, value)?;
                        K = K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                    }
                );
            } else {
                let value = DBLE(packed_get(AP, KK)?);
                packed_set(AP, KK, complex_from_real(value))?;
            }
            KK = KK
                .checked_add(N)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_sub(J)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?;
        });
    } else {
        JX = source_assigned(KX);
        source_do!(J, 1_i32, N, {
            if vector_get(X, JX, "X")? != ZERO {
                TEMP = real_complex_product(ALPHA, DCONJG(vector_get(X, JX, "X")?));
                let value = DBLE(packed_get(AP, KK)?)
                    + DBLE(complex_product(TEMP, vector_get(X, JX, "X")?));
                packed_set(AP, KK, complex_from_real(value))?;
                IX = JX;
                source_do!(
                    K,
                    KK.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                    KK.checked_add(N)
                        .ok_or(MatrixError::IntegerOverflow)?
                        .checked_sub(J)
                        .ok_or(MatrixError::IntegerOverflow)?,
                    {
                        IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        let value = complex_sum(
                            packed_get(AP, K)?,
                            complex_product(vector_get(X, IX, "X")?, TEMP),
                        );
                        packed_set(AP, K, value)?;
                    }
                );
            } else {
                let value = DBLE(packed_get(AP, KK)?);
                packed_set(AP, KK, complex_from_real(value))?;
            }
            JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
            KK = KK
                .checked_add(N)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_sub(J)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?;
        });
    }
    Ok(())
}

/// Packed Hermitian rank two update retaining source TEMP/conjugation order.
pub fn ZHPR2(
    UPLO: u8,
    N: i32,
    ALPHA: Complex64,
    X: &[Complex64],
    INCX: i32,
    Y: &[Complex64],
    INCY: i32,
    AP: &mut [Complex64],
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
    let mut K;
    let mut KK;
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
    }
    if INFO != 0 {
        return Err(illegal(b"ZHPR2 ", INFO));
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

    KK = 1_i32;
    if LSAME(UPLO, b'U') {
        if INCX == 1 && INCY == 1 {
            source_do!(J, 1_i32, N, {
                if vector_get(X, J, "X")? != ZERO || vector_get(Y, J, "Y")? != ZERO {
                    TEMP1 = complex_product(ALPHA, DCONJG(vector_get(Y, J, "Y")?));
                    TEMP2 = DCONJG(complex_product(ALPHA, vector_get(X, J, "X")?));
                    K = KK;
                    source_do!(
                        I,
                        1_i32,
                        J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        {
                            let value = complex_sum(
                                complex_sum(
                                    packed_get(AP, K)?,
                                    complex_product(vector_get(X, I, "X")?, TEMP1),
                                ),
                                complex_product(vector_get(Y, I, "Y")?, TEMP2),
                            );
                            packed_set(AP, K, value)?;
                            K = K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                        }
                    );
                    let value = DBLE(packed_get(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                    )?) + DBLE(complex_sum(
                        complex_product(vector_get(X, J, "X")?, TEMP1),
                        complex_product(vector_get(Y, J, "Y")?, TEMP2),
                    ));
                    packed_set(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                        complex_from_real(value),
                    )?;
                } else {
                    let value = DBLE(packed_get(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                    )?);
                    packed_set(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                        complex_from_real(value),
                    )?;
                }
                KK = KK.checked_add(J).ok_or(MatrixError::IntegerOverflow)?;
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
                        K,
                        KK,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(2)
                            .ok_or(MatrixError::IntegerOverflow)?,
                        {
                            let value = complex_sum(
                                complex_sum(
                                    packed_get(AP, K)?,
                                    complex_product(vector_get(X, IX, "X")?, TEMP1),
                                ),
                                complex_product(vector_get(Y, IY, "Y")?, TEMP2),
                            );
                            packed_set(AP, K, value)?;
                            IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                            IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                        }
                    );
                    let value = DBLE(packed_get(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                    )?) + DBLE(complex_sum(
                        complex_product(vector_get(X, source_assigned(JX), "X")?, TEMP1),
                        complex_product(vector_get(Y, source_assigned(JY), "Y")?, TEMP2),
                    ));
                    packed_set(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                        complex_from_real(value),
                    )?;
                } else {
                    let value = DBLE(packed_get(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                    )?);
                    packed_set(
                        AP,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                        complex_from_real(value),
                    )?;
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
                KK = KK.checked_add(J).ok_or(MatrixError::IntegerOverflow)?;
            });
        }
    } else if INCX == 1 && INCY == 1 {
        source_do!(J, 1_i32, N, {
            if vector_get(X, J, "X")? != ZERO || vector_get(Y, J, "Y")? != ZERO {
                TEMP1 = complex_product(ALPHA, DCONJG(vector_get(Y, J, "Y")?));
                TEMP2 = DCONJG(complex_product(ALPHA, vector_get(X, J, "X")?));
                let value = DBLE(packed_get(AP, KK)?)
                    + DBLE(complex_sum(
                        complex_product(vector_get(X, J, "X")?, TEMP1),
                        complex_product(vector_get(Y, J, "Y")?, TEMP2),
                    ));
                packed_set(AP, KK, complex_from_real(value))?;
                K = KK.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                source_do!(
                    I,
                    J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                    N,
                    {
                        let value = complex_sum(
                            complex_sum(
                                packed_get(AP, K)?,
                                complex_product(vector_get(X, I, "X")?, TEMP1),
                            ),
                            complex_product(vector_get(Y, I, "Y")?, TEMP2),
                        );
                        packed_set(AP, K, value)?;
                        K = K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                    }
                );
            } else {
                let value = DBLE(packed_get(AP, KK)?);
                packed_set(AP, KK, complex_from_real(value))?;
            }
            KK = KK
                .checked_add(N)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_sub(J)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?;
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
                let value = DBLE(packed_get(AP, KK)?)
                    + DBLE(complex_sum(
                        complex_product(vector_get(X, source_assigned(JX), "X")?, TEMP1),
                        complex_product(vector_get(Y, source_assigned(JY), "Y")?, TEMP2),
                    ));
                packed_set(AP, KK, complex_from_real(value))?;
                IX = source_assigned(JX);
                IY = source_assigned(JY);
                source_do!(
                    K,
                    KK.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                    KK.checked_add(N)
                        .ok_or(MatrixError::IntegerOverflow)?
                        .checked_sub(J)
                        .ok_or(MatrixError::IntegerOverflow)?,
                    {
                        IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                        let value = complex_sum(
                            complex_sum(
                                packed_get(AP, K)?,
                                complex_product(vector_get(X, IX, "X")?, TEMP1),
                            ),
                            complex_product(vector_get(Y, IY, "Y")?, TEMP2),
                        );
                        packed_set(AP, K, value)?;
                    }
                );
            } else {
                let value = DBLE(packed_get(AP, KK)?);
                packed_set(AP, KK, complex_from_real(value))?;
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
            KK = KK
                .checked_add(N)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_sub(J)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?;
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
    fn argument_priority_precedes_quick_returns() {
        for (UPLO, N, INCX, INFO) in [(b'?', -1, 0, 1), (b'U', -1, 0, 2), (b'L', 0, 0, 5)] {
            match ZHPR(UPLO, N, 0.0, &[], INCX, &mut []) {
                Err(MatrixError::Xerbla { event }) => assert_eq!(event, XERBLA(b"ZHPR  ", INFO)),
                other => panic!("expected original ZHPR INFO={INFO}, got {other:?}"),
            }
        }
        for (UPLO, N, INCX, INCY, INFO) in [
            (b'?', -1, 0, 0, 1),
            (b'U', -1, 0, 0, 2),
            (b'L', 0, 0, 0, 5),
            (b'U', 0, 1, 0, 7),
        ] {
            match ZHPR2(UPLO, N, ZERO, &[], INCX, &[], INCY, &mut []) {
                Err(MatrixError::Xerbla { event }) => assert_eq!(event, XERBLA(b"ZHPR2 ", INFO)),
                other => panic!("expected original ZHPR2 INFO={INFO}, got {other:?}"),
            }
        }
    }

    #[test]
    fn quick_returns_skip_starts_packed_sizes_and_diagonal_projection() {
        let poison = Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0042),
            im: f64::from_bits(0xfff8_0000_0000_0024),
        };
        for UPLO in *b"Ul" {
            let mut AP = [poison];
            assert_eq!(ZHPR(UPLO, 0, f64::NAN, &[], i32::MIN, &mut AP), Ok(()));
            assert_eq!(ZHPR(UPLO, i32::MAX, -0.0, &[], i32::MIN, &mut AP), Ok(()));
            assert_eq!(
                ZHPR2(UPLO, 0, ONE, &[], i32::MIN, &[], i32::MAX, &mut AP),
                Ok(())
            );
            assert_eq!(
                ZHPR2(
                    UPLO,
                    i32::MAX,
                    Complex64 { re: -0.0, im: -0.0 },
                    &[],
                    i32::MIN,
                    &[],
                    i32::MAX,
                    &mut AP
                ),
                Ok(())
            );
            assert_eq!(bits(AP[0]), bits(poison));
        }
    }

    #[test]
    fn zero_columns_project_only_packed_diagonals_and_keep_tail() {
        let poison = Complex64 {
            re: f64::from_bits(0xfff0_0000_0000_0042),
            im: f64::NEG_INFINITY,
        };
        for UPLO in *b"UL" {
            for INCX in [1, -2] {
                let X = if INCX == 1 {
                    vec![ZERO; 3]
                } else {
                    vec![ZERO, poison, ZERO, poison, ZERO]
                };
                let diagonals = if UPLO == b'U' { [0, 2, 5] } else { [0, 3, 5] };
                let mut AP = [poison; 8];
                ZHPR(UPLO, 3, f64::NAN, &X, INCX, &mut AP).unwrap();
                for (index, value) in AP.into_iter().enumerate() {
                    if diagonals.contains(&index) {
                        assert_eq!(value.re.to_bits(), poison.re.to_bits());
                        assert_eq!(value.im.to_bits(), 0);
                    } else {
                        assert_eq!(bits(value), bits(poison));
                    }
                }
                let mut AP = [poison; 8];
                ZHPR2(UPLO, 3, poison, &X, INCX, &X, INCX, &mut AP).unwrap();
                for (index, value) in AP.into_iter().enumerate() {
                    if diagonals.contains(&index) {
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
    fn rank_one_packed_order_negative_strides_and_real_alpha() {
        let poison = Complex64 {
            re: f64::NAN,
            im: f64::INFINITY,
        };
        let x0 = Complex64 { re: 1.0, im: 2.0 };
        let x1 = Complex64 { re: 3.0, im: -1.0 };
        for (UPLO, expected) in [
            (b'U', Complex64 { re: 2.0, im: 14.0 }),
            (b'l', Complex64 { re: 2.0, im: -14.0 }),
        ] {
            for (X, INCX) in [(vec![x0, x1], 1), (vec![x1, poison, x0], -2)] {
                let mut AP = [
                    Complex64 {
                        re: 1.0,
                        im: f64::NAN,
                    },
                    ZERO,
                    Complex64 {
                        re: 2.0,
                        im: f64::NAN,
                    },
                    poison,
                ];
                ZHPR(UPLO, 2, 2.0, &X, INCX, &mut AP).unwrap();
                assert_eq!(bits(AP[0]), bits(Complex64 { re: 11.0, im: 0.0 }));
                assert_eq!(bits(AP[1]), bits(expected));
                assert_eq!(bits(AP[2]), bits(Complex64 { re: 22.0, im: 0.0 }));
                assert_eq!(bits(AP[3]), bits(poison));
            }
        }
    }

    #[test]
    fn rank_two_keeps_conjugation_and_mixed_stride_packing() {
        let poison = Complex64 {
            re: f64::NAN,
            im: f64::NEG_INFINITY,
        };
        let alpha = Complex64 { re: 1.0, im: 1.0 };
        let x1 = Complex64 { re: 2.0, im: 0.0 };
        for (UPLO, expected) in [
            (b'u', Complex64 { re: 3.0, im: -1.0 }),
            (b'L', Complex64 { re: 3.0, im: 1.0 }),
        ] {
            for (X, INCX, Y, INCY) in [
                (vec![ONE, x1], 1, vec![ONE, ONE], 1),
                (vec![x1, poison, ONE], -2, vec![ONE, poison, poison, ONE], 3),
            ] {
                let mut AP = [ZERO, ZERO, ZERO, poison];
                ZHPR2(UPLO, 2, alpha, &X, INCX, &Y, INCY, &mut AP).unwrap();
                assert_eq!(bits(AP[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
                assert_eq!(bits(AP[1]), bits(expected));
                assert_eq!(bits(AP[2]), bits(Complex64 { re: 4.0, im: 0.0 }));
                assert_eq!(bits(AP[3]), bits(poison));
            }
        }
    }

    #[test]
    fn reached_short_storage_preserves_completed_packed_stores() {
        for UPLO in *b"UL" {
            let mut AP = [ZERO; 2];
            assert_eq!(
                ZHPR(UPLO, 2, 1.0, &[ONE, ONE], 1, &mut AP),
                Err(MatrixError::InsufficientStorage {
                    array: "AP",
                    required: 3,
                    actual: 2
                })
            );
            assert_eq!(AP, [ONE; 2]);
            let mut AP = [ZERO; 2];
            assert_eq!(
                ZHPR2(UPLO, 2, ONE, &[ONE, ONE], 1, &[ONE, ONE], 1, &mut AP),
                Err(MatrixError::InsufficientStorage {
                    array: "AP",
                    required: 3,
                    actual: 2
                })
            );
            assert_eq!(AP, [Complex64 { re: 2.0, im: 0.0 }; 2]);
            let mut AP = [ZERO; 3];
            assert_eq!(
                ZHPR(UPLO, 2, 1.0, &[ONE], 1, &mut AP),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(AP, [ONE, ZERO, ZERO]);
            let mut AP = [ZERO; 3];
            assert_eq!(
                ZHPR2(UPLO, 2, ONE, &[ONE], 1, &[ONE, ONE], 1, &mut AP),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(AP, [Complex64 { re: 2.0, im: 0.0 }, ZERO, ZERO]);
        }
    }

    #[test]
    fn reached_negative_starts_and_final_stride_updates_keep_prefix() {
        for UPLO in *b"UL" {
            let mut AP = [ZERO];
            assert_eq!(
                ZHPR(UPLO, 1, 1.0, &[ONE], i32::MAX, &mut AP),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(AP, [ONE]);
            let mut AP = [ZERO];
            assert_eq!(
                ZHPR2(UPLO, 1, ONE, &[ONE], i32::MAX, &[ONE], 1, &mut AP),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(AP, [Complex64 { re: 2.0, im: 0.0 }]);
            let mut AP = [ZERO];
            assert_eq!(
                ZHPR(UPLO, 2, 1.0, &[], i32::MIN, &mut AP),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(AP, [ZERO]);
            assert_eq!(
                ZHPR2(UPLO, 2, ONE, &[], 1, &[], i32::MIN, &mut AP),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(AP, [ZERO]);
            assert_eq!(ZHPR(UPLO, 1, 1.0, &[ONE], i32::MIN, &mut AP), Ok(()));
            assert_eq!(AP, [ONE]);
            let mut AP = [ZERO];
            assert_eq!(
                ZHPR2(UPLO, 1, ONE, &[ONE], i32::MIN, &[ONE], 1, &mut AP),
                Ok(())
            );
            assert_eq!(AP, [Complex64 { re: 2.0, im: 0.0 }]);
        }
    }

    #[test]
    fn real_alpha_promotion_preserves_infinite_input_nan_propagation() {
        // Same mixed-product defect diagnosed in the unpacked HER cases.
        // Fixed original ZHPR IR also retains ALPHA's complex zero terms.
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
                let mut AP = [
                    Complex64 {
                        re: 2.0,
                        im: f64::NAN,
                    },
                    ZERO,
                    Complex64 {
                        re: 2.0,
                        im: f64::NAN,
                    },
                    poison,
                ];
                ZHPR(UPLO, 2, 1.0, &X, INCX, &mut AP).unwrap();
                assert!(AP[0].re.is_nan());
                assert_eq!(AP[0].im.to_bits(), 0);
                assert_eq!(bits(AP[2]), bits(Complex64 { re: 3.0, im: 0.0 }));
                assert_eq!(bits(AP[3]), bits(poison));
            }
        }
    }
}
