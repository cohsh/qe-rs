//! Shared arithmetic for the single and double precision reference kernels.
//! LAPACK and BLAS at 12d825396fcef1e0a1b27be9f119f9e554621e55.
//! Copyright University of Tennessee, University of California Berkeley and
//! University of Colorado Denver. See licenses/lapack-LICENSE.

use crate::fortran::Complex;
use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

pub(crate) trait Real:
    Copy
    + Default
    + Debug
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    const ZERO: Self;
    const ONE: Self;
    const EPSILON: Self;
    const MIN_POSITIVE: Self;
    const MAX: Self;
    const RADIX: Self;
    const DIGITS: Self;
    const MIN_EXP: Self;
    const MAX_EXP: Self;
    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;
    fn ln(self) -> Self;
    fn powi(self, exponent: i32) -> Self;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn is_nan(self) -> bool;
    fn is_finite(self) -> bool;
    fn max(self, y: Self) -> Self;
    fn hypot(self, y: Self) -> Self;
    fn copysign(self, y: Self) -> Self;
}

macro_rules! real_type {
    ($t:ty) => {
        impl Real for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const EPSILON: Self = <$t>::EPSILON;
            const MIN_POSITIVE: Self = <$t>::MIN_POSITIVE;
            const MAX: Self = <$t>::MAX;
            const RADIX: Self = <$t>::RADIX as Self;
            const DIGITS: Self = <$t>::MANTISSA_DIGITS as Self;
            const MIN_EXP: Self = <$t>::MIN_EXP as Self;
            const MAX_EXP: Self = <$t>::MAX_EXP as Self;
            fn from_f64(x: f64) -> Self {
                x as Self
            }
            fn to_f64(self) -> f64 {
                f64::from(self)
            }
            fn ln(self) -> Self {
                self.ln()
            }
            fn powi(self, exponent: i32) -> Self {
                self.powi(exponent)
            }
            fn abs(self) -> Self {
                self.abs()
            }
            fn sqrt(self) -> Self {
                self.sqrt()
            }
            fn is_nan(self) -> bool {
                self.is_nan()
            }
            fn is_finite(self) -> bool {
                self.is_finite()
            }
            fn max(self, y: Self) -> Self {
                self.max(y)
            }
            fn hypot(self, y: Self) -> Self {
                self.hypot(y)
            }
            fn copysign(self, y: Self) -> Self {
                self.copysign(y)
            }
        }
    };
}
real_type!(f32);
real_type!(f64);

pub(crate) fn positive_extent(n: i32, inc: i32) -> Option<usize> {
    if n <= 0 {
        return Some(0);
    }
    if inc <= 0 {
        return None;
    }
    Some((n - 1).checked_mul(inc)?.checked_add(1)? as usize)
}

/// Square an already rounded operand, as in the original integer power.
pub(crate) fn square<T: Real>(value: T) -> T {
    value * value
}

/// The caller applies the original zero and NaN tests before each update.
pub(crate) fn lassq_step<R: Real>(value: R, scale: &mut R, sumsq: &mut R) {
    lassq_step_if(value, scale, sumsq, false)
}

pub(crate) fn lassq_step_if<R: Real>(value: R, scale: &mut R, sumsq: &mut R, force_rescale: bool) {
    lassq_step_signed(value.abs(), scale, sumsq, force_rescale)
}

/// The packed Hermitian norm passes the signed diagonal to this step.
pub(crate) fn lassq_step_signed<R: Real>(
    magnitude: R,
    scale: &mut R,
    sumsq: &mut R,
    force_rescale: bool,
) {
    if *scale < magnitude || force_rescale {
        let ratio = *scale / magnitude;
        *sumsq = R::ONE + *sumsq * square(ratio);
        *scale = magnitude;
    } else {
        let ratio = magnitude / *scale;
        *sumsq += square(ratio);
    }
}

pub(crate) fn complex_product<T: Real>(left: Complex<T>, right: Complex<T>) -> Complex<T> {
    Complex {
        re: left.re * right.re - left.im * right.im,
        im: left.re * right.im + left.im * right.re,
    }
}
pub(crate) fn complex_sum<T: Real>(left: Complex<T>, right: Complex<T>) -> Complex<T> {
    Complex {
        re: left.re + right.re,
        im: left.im + right.im,
    }
}

/// Preserve the zero cross terms of complex promotion, including zero times infinity.
pub(crate) fn real_complex_product<T: Real>(left: T, right: Complex<T>) -> Complex<T> {
    complex_product(Complex::from_real(left), right)
}
pub(crate) fn complex_real_product<T: Real>(left: Complex<T>, right: T) -> Complex<T> {
    complex_product(left, Complex::from_real(right))
}

/// Scale the two components independently where the source does so explicitly.
pub(crate) fn scale_parts<T: Real>(value: Complex<T>, factor: T) -> Complex<T> {
    Complex {
        re: value.re * factor,
        im: value.im * factor,
    }
}
#[allow(non_snake_case)]
pub(crate) fn DBLE<T: Real>(value: Complex<T>) -> T {
    value.re
}

#[allow(non_snake_case)]
pub(crate) fn DCONJG<T: Real>(value: Complex<T>) -> Complex<T> {
    value.conj()
}
pub(crate) fn complex_from_real<T: Real>(value: T) -> Complex<T> {
    Complex::from_real(value)
}

pub(crate) fn complex_difference<T: Real>(left: Complex<T>, right: Complex<T>) -> Complex<T> {
    Complex {
        re: left.re - right.re,
        im: left.im - right.im,
    }
}

/// Fortran intrinsic complex division. Divide each numerator directly.
/// LAPACK DLADIV has a separate contract using a scaled reciprocal.
pub(crate) fn complex_quotient<T: Real>(left: Complex<T>, right: Complex<T>) -> Complex<T> {
    if right.re == T::ZERO && right.im == T::ZERO {
        return scale_parts(left, T::from_f64(f64::INFINITY).copysign(right.re));
    }
    // Divide through by the larger denominator component.
    let swap = right.re.abs() < right.im.abs();
    let (a, b, c, d) = if swap {
        (left.im, left.re, right.im, right.re)
    } else {
        (left.re, left.im, right.re, right.im)
    };
    let ratio = d / c;
    let denominator = c + d * ratio;
    let real = a + b * ratio;
    let imag = if swap { a * ratio - b } else { b - a * ratio };
    if (!real.is_finite() || !imag.is_finite() || !denominator.is_finite())
        && [a, b, c, d].into_iter().all(T::is_finite)
    {
        return crate::lapack::complex_division::complex_ladiv(left, right);
    }
    Complex {
        re: real / denominator,
        im: imag / denominator,
    }
}

// Preserve each precision-specific entry while sharing the typed kernel.
macro_rules! precision_entries {
    ($(pub fn $name:ident($($arg:ident:$ty:ty),+) -> $out:ty { $kernel:ident })+) => {
        $(pub fn $name($($arg:$ty),+) -> $out { $kernel($($arg),+) })+
    }
}
pub(crate) use precision_entries;
