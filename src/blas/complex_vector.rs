// Derived from Reference BLAS 3.8.0, BLAS/SRC/{dcabs1,dzasum,izamax,dznrm2}.f,
// pinned by QE 7.6's external/lapack gitlink
// 12d825396fcef1e0a1b27be9f119f9e554621e55. See licenses/lapack-LICENSE.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation; 2000-2017 University of California Berkeley; 2006-2017
// University of Colorado Denver. All rights reserved.

//! Source candidate for the four complex binary64 reference BLAS reductions.
//!
//! The Fortran default INTEGER profile is signed integer32. Invalid storage or
//! overflowing reached index arithmetic produces an additional safe Rust error;
//! quick returns do not inspect the array. These read-only slice APIs preserve
//! array contents and permit overlapping immutable argument views. They do not
//! expose Fortran ABI, exception flags/traps, or asynchronous array mutation.
#![allow(non_snake_case)]
#![allow(
    clippy::assign_op_pattern,
    clippy::let_and_return,
    clippy::needless_late_init,
    reason = "Preserve original result/local names, assignments and branch order"
)]

use crate::blas::VectorError;
use crate::fortran::Complex64;

// Additional Rust safety helper: translate one reached one-based subscript.
// There is deliberately no eager whole-array bounds or stride validation.
fn complex_at<'a>(
    values: &'a [Complex64],
    index: i32,
    array: &'static str,
) -> Result<&'a Complex64, VectorError> {
    let position = usize::try_from(index.checked_sub(1).ok_or(VectorError::IndexOverflow)?)
        .map_err(|_| VectorError::IndexOverflow)?;
    values
        .get(position)
        .ok_or(VectorError::InsufficientStorage {
            array,
            required: position + 1,
            actual: values.len(),
        })
}

// Additional Rust arithmetic helper for the original integer exponent **2.
// Evaluate the incoming quotient once, then multiply it by itself.
fn square(value: f64) -> f64 {
    value * value
}

/// `ABS(DBLE(Z)) + ABS(DIMAG(Z))`, with the original component/addition order.
pub fn DCABS1(Z: &Complex64) -> f64 {
    let DCABS1 = Z.re.abs() + Z.im.abs();
    DCABS1
}

/// Sum of complex component absolute values; nonpositive `N`/`INCX` returns +0.
pub fn DZASUM(N: i32, ZX: &[Complex64], INCX: i32) -> Result<f64, VectorError> {
    let mut DZASUM = 0.0;
    let mut STEMP = 0.0;
    let mut I;
    let NINCX;
    if N <= 0 || INCX <= 0 {
        return Ok(DZASUM);
    }
    if INCX == 1 {
        I = 1_i32;
        while I <= N {
            STEMP = STEMP + DCABS1(complex_at(ZX, I, "ZX")?);
            I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
        }
    } else {
        NINCX = N.checked_mul(INCX).ok_or(VectorError::IndexOverflow)?;
        I = 1_i32;
        while I <= NINCX {
            STEMP = STEMP + DCABS1(complex_at(ZX, I, "ZX")?);
            I = I.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
        }
    }
    DZASUM = STEMP;
    Ok(DZASUM)
}

/// One-based position of the first strict maximum component absolute sum.
/// `N == 1` with positive `INCX` returns one without reading `ZX`.
pub fn IZAMAX(N: i32, ZX: &[Complex64], INCX: i32) -> Result<i32, VectorError> {
    let mut IZAMAX = 0;
    let mut DMAX;
    let mut I;
    let mut IX;
    if N < 1 || INCX <= 0 {
        return Ok(IZAMAX);
    }
    IZAMAX = 1;
    if N == 1 {
        return Ok(IZAMAX);
    }
    if INCX == 1 {
        DMAX = DCABS1(complex_at(ZX, 1, "ZX")?);
        I = 2_i32;
        while I <= N {
            if DCABS1(complex_at(ZX, I, "ZX")?) > DMAX {
                IZAMAX = I;
                DMAX = DCABS1(complex_at(ZX, I, "ZX")?);
            }
            I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
        }
    } else {
        IX = 1_i32;
        DMAX = DCABS1(complex_at(ZX, 1, "ZX")?);
        IX = IX.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
        I = 2_i32;
        while I <= N {
            if DCABS1(complex_at(ZX, IX, "ZX")?) > DMAX {
                IZAMAX = I;
                DMAX = DCABS1(complex_at(ZX, IX, "ZX")?);
            }
            IX = IX.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
            I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
        }
    }
    Ok(IZAMAX)
}

/// Original scaled real-then-imaginary sum of squares, including its IEEE paths.
/// Repeated infinities may yield NaN, as in the original recurrence.
pub fn DZNRM2(N: i32, X: &[Complex64], INCX: i32) -> Result<f64, VectorError> {
    const ONE: f64 = 1.0;
    const ZERO: f64 = 0.0;
    let NORM;
    let mut SCALE;
    let mut SSQ;
    let mut TEMP;
    let mut IX;
    if N < 1 || INCX < 1 {
        NORM = ZERO;
    } else {
        SCALE = ZERO;
        SSQ = ONE;
        // Additional Rust local for the original DO upper-bound expression.
        let loop_upper = N
            .checked_sub(1)
            .and_then(|value| value.checked_mul(INCX))
            .and_then(|value| 1_i32.checked_add(value))
            .ok_or(VectorError::IndexOverflow)?;
        IX = 1_i32;
        while IX <= loop_upper {
            if complex_at(X, IX, "X")?.re != ZERO {
                TEMP = complex_at(X, IX, "X")?.re.abs();
                if SCALE < TEMP {
                    SSQ = ONE + SSQ * square(SCALE / TEMP);
                    SCALE = TEMP;
                } else {
                    SSQ = SSQ + square(TEMP / SCALE);
                }
            }
            if complex_at(X, IX, "X")?.im != ZERO {
                TEMP = complex_at(X, IX, "X")?.im.abs();
                if SCALE < TEMP {
                    SSQ = ONE + SSQ * square(SCALE / TEMP);
                    SCALE = TEMP;
                } else {
                    SSQ = SSQ + square(TEMP / SCALE);
                }
            }
            IX = IX.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
        }
        NORM = SCALE * SSQ.sqrt();
    }
    let DZNRM2 = NORM;
    Ok(DZNRM2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_returns_and_single_max_do_not_read_storage() {
        for (N, INCX) in [(0, i32::MAX), (i32::MIN, 1), (1, 0), (2, i32::MIN)] {
            assert_eq!(DZASUM(N, &[], INCX).unwrap().to_bits(), 0);
            assert_eq!(DZNRM2(N, &[], INCX).unwrap().to_bits(), 0);
            assert_eq!(IZAMAX(N, &[], INCX).unwrap(), 0);
        }
        assert_eq!(IZAMAX(1, &[], i32::MAX).unwrap(), 1);
    }

    #[test]
    fn positive_stride_skips_poison_and_keeps_first_tie() {
        let ZX = [
            Complex64 { re: 3.0, im: -4.0 },
            Complex64 {
                re: f64::NAN,
                im: f64::INFINITY,
            },
            Complex64 { re: -1.0, im: 6.0 },
        ];
        let before = ZX.map(|value| (value.re.to_bits(), value.im.to_bits()));
        assert!(DZASUM(2, &ZX, 2).unwrap().is_finite());
        assert!(DZNRM2(2, &ZX, 2).unwrap().is_finite());
        assert_eq!(IZAMAX(2, &ZX, 2).unwrap(), 1);
        assert_eq!(
            ZX.map(|value| (value.re.to_bits(), value.im.to_bits())),
            before
        );
    }

    #[test]
    fn ieee_paths_keep_source_comparisons_and_scaled_recurrence() {
        let zero = Complex64 { re: -0.0, im: -0.0 };
        let nan = Complex64 {
            re: f64::NAN,
            im: 0.0,
        };
        let inf = Complex64 {
            re: f64::INFINITY,
            im: 0.0,
        };
        assert_eq!(DCABS1(&zero).to_bits(), 0);
        assert_eq!(DZNRM2(1, &[zero], 1).unwrap().to_bits(), 0);
        assert!(DCABS1(&nan).is_nan());
        assert!(DZNRM2(1, &[nan], 1).unwrap().is_nan());
        assert!(DZNRM2(1, &[inf], 1).unwrap().is_infinite());
        assert!(DZNRM2(2, &[inf, inf], 1).unwrap().is_nan());
        assert_eq!(IZAMAX(2, &[nan, inf], 1).unwrap(), 1);
        assert_eq!(IZAMAX(3, &[zero, nan, inf], 1).unwrap(), 3);
    }

    #[test]
    fn bounds_and_overflow_fail_only_when_source_reaches_them() {
        let zero = Complex64::default();
        assert_eq!(DZASUM(2, &[], i32::MAX), Err(VectorError::IndexOverflow));
        assert_eq!(
            DZASUM(2, &[], 1),
            Err(VectorError::InsufficientStorage {
                array: "ZX",
                required: 1,
                actual: 0,
            })
        );
        assert_eq!(
            IZAMAX(2, &[], i32::MAX),
            Err(VectorError::InsufficientStorage {
                array: "ZX",
                required: 1,
                actual: 0,
            })
        );
        assert_eq!(
            IZAMAX(2, &[zero], i32::MAX),
            Err(VectorError::IndexOverflow)
        );
        assert_eq!(DZNRM2(2, &[], i32::MAX), Err(VectorError::IndexOverflow));
        assert_eq!(
            DZNRM2(1, &[], i32::MAX),
            Err(VectorError::InsufficientStorage {
                array: "X",
                required: 1,
                actual: 0,
            })
        );
        assert_eq!(
            DZNRM2(1, &[zero], i32::MAX),
            Err(VectorError::IndexOverflow)
        );
        assert_eq!(
            DZASUM(1, &[zero], i32::MAX),
            Err(VectorError::IndexOverflow)
        );
    }
}
