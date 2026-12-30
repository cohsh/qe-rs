// Derived from Reference BLAS 3.8.0, BLAS/SRC/{dcabs1,dzasum,izamax,dznrm2}.f,
// pinned by QE 7.6's external/lapack gitlink
// 12d825396fcef1e0a1b27be9f119f9e554621e55. See licenses/lapack-LICENSE.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation; 2000-2017 University of California Berkeley; 2006-2017
// University of Colorado Denver. All rights reserved.

//! Complex Level 1 reductions, including SCABS1, SCASUM, ICAMAX and SCNRM2.
//! Single precision additions and shared traversal, 2026-12-30.

use super::access::*;
use super::vector::VectorResult;

pub(crate) fn abs1<R: Real>(Z: &Complex<R>) -> R {
    Z.re.abs() + Z.im.abs()
}

pub fn DCABS1(Z: &Complex64) -> f64 {
    abs1(Z)
}
pub fn SCABS1(Z: &Complex32) -> f32 {
    abs1(Z)
}

// SCASUM adds the two components directly to STEMP. DZASUM rounds
// their sum in DCABS1 before adding it to STEMP.
pub(crate) fn asum<R: VectorReal>(
    N: i32,
    ZX: &[Complex<R>],
    INCX: i32,
    update: impl Fn(R, &Complex<R>) -> R,
) -> VectorResult<R> {
    let mut STEMP = R::ZERO;
    walk_positive(N, INCX, |I| {
        STEMP = update(STEMP, complex_at(ZX, I, R::X)?);
        Ok(())
    })?;
    Ok(STEMP)
}

pub fn DZASUM(N: i32, ZX: &[Complex64], INCX: i32) -> VectorResult<f64> {
    asum(N, ZX, INCX, |STEMP, z| STEMP + DCABS1(z))
}

pub fn SCASUM(N: i32, CX: &[Complex32], INCX: i32) -> VectorResult<f32> {
    asum(N, CX, INCX, |STEMP, z| STEMP + z.re.abs() + z.im.abs())
}

pub(crate) fn iamax<R: VectorReal>(
    N: i32,
    ZX: &[Complex<R>],
    INCX: i32,
    magnitude: impl Fn(&Complex<R>) -> R,
) -> VectorResult<i32> {
    if N < 1 || INCX <= 0 {
        return Ok(0);
    }
    if N == 1 {
        return Ok(1);
    }
    let mut IZAMAX = 1;
    let mut DMAX = magnitude(complex_at(ZX, 1, R::X)?);
    let mut IX = 1_i32.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
    let mut I = 2;
    while I <= N {
        let value = magnitude(complex_at(ZX, IX, R::X)?);
        if value > DMAX {
            IZAMAX = I;
            DMAX = value;
        }
        IX = IX.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
        I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
    }
    Ok(IZAMAX)
}

pub fn IZAMAX(N: i32, ZX: &[Complex64], INCX: i32) -> VectorResult<i32> {
    iamax(N, ZX, INCX, abs1)
}
pub fn ICAMAX(N: i32, CX: &[Complex32], INCX: i32) -> VectorResult<i32> {
    iamax(N, CX, INCX, abs1)
}

fn nrm2<R: Real>(N: i32, X: &[Complex<R>], INCX: i32) -> VectorResult<R> {
    if N < 1 || INCX < 1 {
        return Ok(R::ZERO);
    }
    let mut SCALE = R::ZERO;
    let mut SSQ = R::ONE;
    let loop_upper =
        crate::precision::positive_extent(N, INCX).ok_or(VectorError::IndexOverflow)? as i32;
    let mut IX = 1;
    while IX <= loop_upper {
        let value = complex_at(X, IX, "X")?;
        for part in [value.re, value.im] {
            if part != R::ZERO {
                crate::precision::lassq_step(part, &mut SCALE, &mut SSQ);
            }
        }
        IX = IX.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
    }
    Ok(SCALE * SSQ.sqrt())
}

pub fn DZNRM2(N: i32, X: &[Complex64], INCX: i32) -> VectorResult<f64> {
    nrm2(N, X, INCX)
}
pub fn SCNRM2(N: i32, X: &[Complex32], INCX: i32) -> VectorResult<f32> {
    nrm2(N, X, INCX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scasum_rounds_after_each_component() {
        let large = 16_777_216.0_f32;
        let cx = [Complex32::from_real(large), Complex32 { re: -1.0, im: 1.0 }];
        // The two unit increments are each half an ulp at this magnitude.
        assert_eq!(SCASUM(2, &cx, 1), Ok(large));
        assert_eq!(SCABS1(&cx[1]), 2.0);
    }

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
