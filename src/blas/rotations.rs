// Translated from Reference BLAS, BLAS/SRC/{s,d}rot{,g,m,mg}.f,
// {csrot,zdrot,crotg,zrotg}.f at LAPACK 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.

//! Plane rotations and modified Givens transformations. Rust translation, 2026-12-30.
//! The two real precisions share the same evaluation order. In-place vector
//! arguments are disjoint, with the original feedback at zero increments.

use super::vector::{VectorResult, pairs};
use crate::fortran::{Complex, Complex32, Complex64};
use crate::precision::{Real, complex_product, scale_parts, square};

pub(crate) fn rotate<T: Copy, R: Copy>(
    N: i32,
    X: &mut [T],
    INCX: i32,
    Y: &mut [T],
    INCY: i32,
    (C, S): (R, R),
    transform: impl Fn(R, R, T, T) -> (T, T),
) -> VectorResult {
    for (IX, IY) in pairs(N, INCX, X.len(), INCY, Y.len())? {
        let (STEMP, next_y) = transform(C, S, X[IX], Y[IY]);
        Y[IY] = next_y;
        X[IX] = STEMP;
    }
    Ok(())
}

// Real coefficients apply separately to both components of a complex vector.
pub(crate) fn components<T: Real>(C: T, S: T, X: T, Y: T) -> (T, T) {
    (C * X + S * Y, C * Y - S * X)
}

fn complex_rotation<T: Real>(
    C: T,
    S: T,
    CX: Complex<T>,
    CY: Complex<T>,
) -> (Complex<T>, Complex<T>) {
    let (xr, yr) = components(C, S, CX.re, CY.re);
    let (xi, yi) = components(C, S, CX.im, CY.im);
    (Complex { re: xr, im: xi }, Complex { re: yr, im: yi })
}

// Bind the original argument names to the common checked traversal.
// The real coefficient type differs from the element type for complex vectors.
macro_rules! rotations {
    ($(pub fn $name:ident($n:ident, $x:ident: &mut [$t:ty], $ix:ident,
                          $y:ident, $iy:ident, $c:ident: $r:ty, $s:ident) { $kernel:ident })+) => {
        $(pub fn $name($n: i32, $x: &mut [$t], $ix: i32, $y: &mut [$t], $iy: i32,
                       $c: $r, $s: $r) -> VectorResult {
            rotate($n, $x, $ix, $y, $iy, ($c, $s), $kernel)
        })+
    };
}

rotations! {
    pub fn SROT(N, SX: &mut [f32], INCX, SY, INCY, C: f32, S) { components }
    pub fn DROT(N, DX: &mut [f64], INCX, DY, INCY, C: f64, S) { components }
    pub fn CSROT(N, CX: &mut [Complex32], INCX, CY, INCY, C: f32, S) { complex_rotation }
    pub fn ZDROT(N, CX: &mut [Complex64], INCX, CY, INCY, C: f64, S) { complex_rotation }
}

fn rotg<T: Real>(SA: &mut T, SB: &mut T, C: &mut T, S: &mut T) {
    let ROE = if SA.abs() > SB.abs() { *SA } else { *SB };
    let SCALE = SA.abs() + SB.abs();
    let (mut R, mut Z);
    if SCALE == T::ZERO {
        *C = T::ONE;
        *S = T::ZERO;
        R = T::ZERO;
        Z = T::ZERO;
    } else {
        R = SCALE * (square(*SA / SCALE) + square(*SB / SCALE)).sqrt();
        R = T::ONE.copysign(ROE) * R;
        *C = *SA / R;
        *S = *SB / R;
        Z = T::ONE;
        if SA.abs() > SB.abs() {
            Z = *S;
        }
        if SB.abs() >= SA.abs() && *C != T::ZERO {
            Z = T::ONE / *C;
        }
    }
    *SA = R;
    *SB = Z;
}

pub fn SROTG(SA: &mut f32, SB: &mut f32, C: &mut f32, S: &mut f32) {
    rotg(SA, SB, C, S)
}

pub fn DROTG(DA: &mut f64, DB: &mut f64, C: &mut f64, S: &mut f64) {
    rotg(DA, DB, C, S)
}

pub(crate) fn divide<T: Real>(z: Complex<T>, scalar: T) -> Complex<T> {
    Complex {
        re: z.re / scalar,
        im: z.im / scalar,
    }
}

fn complex_rotg<T: Real>(CA: &mut Complex<T>, CB: Complex<T>, C: &mut T, S: &mut Complex<T>) {
    let abs = |z: Complex<T>| z.re.hypot(z.im);
    if abs(*CA) == T::ZERO {
        *C = T::ZERO;
        *S = Complex::from_real(T::ONE);
        *CA = CB;
    } else {
        let SCALE = abs(*CA) + abs(CB);
        let NORM =
            SCALE * (square(abs(divide(*CA, SCALE))) + square(abs(divide(CB, SCALE)))).sqrt();
        let ALPHA = divide(*CA, abs(*CA));
        *C = abs(*CA) / NORM;
        *S = divide(complex_product(ALPHA, CB.conj()), NORM);
        *CA = scale_parts(ALPHA, NORM);
    }
}

pub fn CROTG(CA: &mut Complex32, CB: Complex32, C: &mut f32, S: &mut Complex32) {
    complex_rotg(CA, CB, C, S)
}

pub fn ZROTG(CA: &mut Complex64, CB: Complex64, C: &mut f64, S: &mut Complex64) {
    complex_rotg(CA, CB, C, S)
}

fn rotm<T: Real>(
    N: i32,
    SX: &mut [T],
    INCX: i32,
    SY: &mut [T],
    INCY: i32,
    SPARAM: &[T; 5],
) -> VectorResult {
    let SFLAG = SPARAM[0];
    if N <= 0 || SFLAG + T::from_f64(2.0) == T::ZERO {
        return Ok(());
    }
    for (KX, KY) in pairs(N, INCX, SX.len(), INCY, SY.len())? {
        let W = SX[KX];
        let Z = SY[KY];
        if SFLAG < T::ZERO {
            SX[KX] = W * SPARAM[1] + Z * SPARAM[3];
            SY[KY] = W * SPARAM[2] + Z * SPARAM[4];
        } else if SFLAG == T::ZERO {
            SX[KX] = W + Z * SPARAM[3];
            SY[KY] = W * SPARAM[2] + Z;
        } else {
            SX[KX] = W * SPARAM[1] + Z;
            SY[KY] = -W + SPARAM[4] * Z;
        }
    }
    Ok(())
}

pub fn SROTM(
    N: i32,
    SX: &mut [f32],
    INCX: i32,
    SY: &mut [f32],
    INCY: i32,
    SPARAM: &[f32; 5],
) -> VectorResult {
    rotm(N, SX, INCX, SY, INCY, SPARAM)
}

pub fn DROTM(
    N: i32,
    DX: &mut [f64],
    INCX: i32,
    DY: &mut [f64],
    INCY: i32,
    DPARAM: &[f64; 5],
) -> VectorResult {
    rotm(N, DX, INCX, DY, INCY, DPARAM)
}

/// Additional Rust errors for an unassigned flag or a nonterminating
/// scale loop in the reference. An error leaves all outputs unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotmgError {
    UndefinedFlag,
    InfiniteScale,
}

impl std::fmt::Display for RotmgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "modified Givens parameters outside the reference domain: {self:?}"
        )
    }
}

impl std::error::Error for RotmgError {}

fn rotmg<T: Real>(
    SD1: &mut T,
    SD2: &mut T,
    SX1: &mut T,
    SY1: T,
    SPARAM: &mut [T; 5],
    GAMSQ: T,
    RGAMSQ: T,
) -> Result<(), RotmgError> {
    let (ZERO, ONE, TWO) = (T::ZERO, T::ONE, T::from_f64(2.0));
    let GAM = T::from_f64(4096.0);
    let mut SFLAG;
    let mut H = [ZERO; 4];
    let (mut d1, mut d2, mut x1) = (*SD1, *SD2, *SX1);
    let clear = |d1: &mut T, d2: &mut T, x1: &mut T| {
        *d1 = ZERO;
        *d2 = ZERO;
        *x1 = ZERO;
        -ONE
    };
    if d1 < ZERO {
        SFLAG = clear(&mut d1, &mut d2, &mut x1);
    } else {
        let SP2 = d2 * SY1;
        if SP2 == ZERO {
            SPARAM[0] = -TWO;
            return Ok(());
        }
        let SP1 = d1 * x1;
        let SQ2 = SP2 * SY1;
        let SQ1 = SP1 * x1;
        if SQ1.abs() > SQ2.abs() {
            let SH21 = -SY1 / x1;
            let SH12 = SP2 / SP1;
            let SU = ONE - SH12 * SH21;
            if SU <= ZERO || SU.is_nan() {
                return Err(RotmgError::UndefinedFlag);
            }
            SFLAG = ZERO;
            H[1] = SH21;
            H[2] = SH12;
            d1 /= SU;
            d2 /= SU;
            x1 *= SU;
        } else if SQ2 < ZERO {
            SFLAG = clear(&mut d1, &mut d2, &mut x1);
        } else {
            SFLAG = ONE;
            let SH11 = SP1 / SP2;
            let SH22 = x1 / SY1;
            let SU = ONE + SH11 * SH22;
            H[0] = SH11;
            H[3] = SH22;
            let STEMP = d2 / SU;
            d2 = d1 / SU;
            d1 = STEMP;
            x1 = SY1 * SU;
        }
        // Rescale the first row, then the second. The flag test is repeated
        // on every iteration, even after it was set to -1.
        for (row, d) in [&mut d1, &mut d2].into_iter().enumerate() {
            if *d == ZERO {
                continue;
            }
            let magnitude = |v: T| if row == 0 { v } else { v.abs() };
            while magnitude(*d) <= RGAMSQ || magnitude(*d) >= GAMSQ {
                if *d == ZERO || d.abs() > T::MAX || (row == 0 && *d < ZERO) {
                    return Err(RotmgError::InfiniteScale);
                }
                if SFLAG == ZERO {
                    H[0] = ONE;
                    H[3] = ONE;
                } else {
                    H[1] = -ONE;
                    H[2] = ONE;
                }
                SFLAG = -ONE;
                if magnitude(*d) <= RGAMSQ {
                    *d *= square(GAM);
                    if row == 0 {
                        x1 /= GAM;
                    }
                    H[row] /= GAM;
                    H[row + 2] /= GAM;
                } else {
                    *d /= square(GAM);
                    if row == 0 {
                        x1 *= GAM;
                    }
                    H[row] *= GAM;
                    H[row + 2] *= GAM;
                }
            }
        }
    }
    *SD1 = d1;
    *SD2 = d2;
    *SX1 = x1;
    if SFLAG < ZERO {
        SPARAM[1..].copy_from_slice(&H);
    } else if SFLAG == ZERO {
        SPARAM[2..4].copy_from_slice(&H[1..3]);
    } else {
        SPARAM[1] = H[0];
        SPARAM[4] = H[3];
    }
    SPARAM[0] = SFLAG;
    Ok(())
}

// The decimal cutoffs differ between the two original sources. In both,
// scaling itself uses GAM**2, even when the cutoff rounds differently.
pub fn SROTMG(
    SD1: &mut f32,
    SD2: &mut f32,
    SX1: &mut f32,
    SY1: f32,
    SPARAM: &mut [f32; 5],
) -> Result<(), RotmgError> {
    rotmg(SD1, SD2, SX1, SY1, SPARAM, 1.67772e7, 5.96046e-8)
}

pub fn DROTMG(
    DD1: &mut f64,
    DD2: &mut f64,
    DX1: &mut f64,
    DY1: f64,
    DPARAM: &mut [f64; 5],
) -> Result<(), RotmgError> {
    rotmg(DD1, DD2, DX1, DY1, DPARAM, 16_777_216.0, 5.9604645e-8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_stride_feeds_back_and_bad_storage_is_transactional() {
        let mut x = [1.0_f32];
        let mut y = [2.0, 9.0, 3.0];
        SROT(2, &mut x, 0, &mut y, -2, 0.0, 1.0).unwrap();
        assert_eq!(x, [2.0]);
        assert_eq!(y, [-3.0, 9.0, -1.0]);
        assert!(SROT(3, &mut x, 0, &mut y, -2, 1.0, 0.0).is_err());
        assert_eq!(y, [-3.0, 9.0, -1.0]);
        assert!(SROTM(i32::MAX, &mut [], 1, &mut [], 1, &[-2.0; 5]).is_ok());
    }

    #[test]
    fn modified_givens_writes_only_the_entries_selected_by_the_flag() {
        let (mut d1, mut d2, mut x1) = (4.0, 1.0, 3.0);
        let mut parameters = [7.0, 8.0, 9.0, 10.0, 11.0];
        DROTMG(&mut d1, &mut d2, &mut x1, 0.0, &mut parameters).unwrap();
        assert_eq!(parameters, [-2.0, 8.0, 9.0, 10.0, 11.0]);
        DROTMG(&mut d1, &mut d2, &mut x1, 1.0, &mut parameters).unwrap();
        assert_eq!(parameters, [0.0, 8.0, -1.0 / 3.0, 1.0 / 12.0, 11.0]);
        let (mut x, mut y) = ([3.0], [1.0]);
        DROTM(1, &mut x, 1, &mut y, 1, &parameters).unwrap();
        assert_eq!(y, [0.0]);
        assert!((x[0] - x1).abs() < 1.0e-15);
    }

    #[test]
    fn invalid_scaling_returns_before_mutation() {
        let mut d1 = f64::INFINITY;
        let mut d2 = 2.0;
        let mut x1 = 1.0;
        let mut p = [41.0; 5];
        assert_eq!(
            DROTMG(&mut d1, &mut d2, &mut x1, 1.0, &mut p),
            Err(RotmgError::InfiniteScale)
        );
        assert_eq!((d1, d2, x1, p), (f64::INFINITY, 2.0, 1.0, [41.0; 5]));
    }
}
