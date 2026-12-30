// Derived from Reference BLAS 3.8.0, BLAS/SRC/{s,d}{asum,axpy,copy,dot,
// scal,swap}.f, {isamax,idamax,dsdot,sdsdot}.f, pinned by QE 7.6's
// external/lapack gitlink
// 12d825396fcef1e0a1b27be9f119f9e554621e55. See licenses/lapack-LICENSE.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation; 2000-2017 University of California Berkeley; 2006-2017
// University of Colorado Denver. All rights reserved.

//! Single, double and mixed precision BLAS level-one kernels.
//! Single and mixed precision translations and shared kernels, 2026-12-30.
//! The shared bodies retain the double precision local spellings. Each
//! public entry point keeps its original dummy names and result precision.
//!
//! Indices and increments have the reference's signed default-integer32
//! semantics. Negative increments start at `(1-n)*inc`; zero increments
//! repeatedly access the same element where the original permits them.
//! Arrays must not alias. Out-of-bounds and overflowing reference index
//! arithmetic are rejected before any mutation. These are calling-precondition
//! errors, not newly invented BLAS diagnostics.
#![allow(non_snake_case)]

use crate::precision::Real;
use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VectorError {
    IndexOverflow,
    InsufficientStorage {
        array: &'static str,
        required: usize,
        actual: usize,
    },
}

impl fmt::Display for VectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IndexOverflow => write!(f, "reference integer32 index arithmetic overflows"),
            Self::InsufficientStorage {
                array,
                required,
                actual,
            } => write!(f, "{array} needs {required} elements, received {actual}"),
        }
    }
}

impl std::error::Error for VectorError {}

/// Shared Level 1 precondition result for in-place operations and reductions.
pub type VectorResult<T = ()> = Result<T, VectorError>;

#[derive(Clone, Copy)]
struct Layout {
    start: i64,
    step: i64,
}

impl Layout {
    fn index(self, position: usize) -> usize {
        (self.start + position as i64 * self.step) as usize
    }
}

fn layout(n: i32, inc: i32, len: usize, array: &'static str) -> VectorResult<Layout> {
    if n <= 0 {
        return Ok(Layout { start: 0, step: 0 });
    }
    let (start, step) =
        crate::dense::vector_layout(n, inc).map_err(|_| VectorError::IndexOverflow)?;
    let required = 1 + (i64::from(n - 1) * step.abs()) as usize;
    if len < required {
        return Err(VectorError::InsufficientStorage {
            array,
            required,
            actual: len,
        });
    }
    Ok(Layout { start, step })
}

fn positive_layout(n: i32, inc: i32, len: usize) -> VectorResult<Layout> {
    // DASUM/DSCAL explicitly compute NINCX=N*INCX. The loop also advances
    // beyond its last element, as checked by layout.
    n.checked_mul(inc).ok_or(VectorError::IndexOverflow)?;
    layout(n, inc, len, "x")
}

/// Checked vector pairs in the order visited by the BLAS index variables.
/// The final index increments also cover the equal positive stride N*INCX.
pub(super) fn pairs(
    n: i32,
    incx: i32,
    nx: usize,
    incy: i32,
    ny: usize,
) -> VectorResult<impl Iterator<Item = (usize, usize)>> {
    let lx = layout(n, incx, nx, "x")?;
    let ly = layout(n, incy, ny, "y")?;
    Ok((0..n.max(0) as usize).map(move |i| (lx.index(i), ly.index(i))))
}

/// Sum of absolute values. Nonpositive `n` or `incx` returns positive zero.
pub fn DASUM(N: i32, DX: &[f64], INCX: i32) -> VectorResult<f64> {
    asum(N, DX, INCX)
}

pub fn SASUM(N: i32, SX: &[f32], INCX: i32) -> VectorResult<f32> {
    asum(N, SX, INCX)
}

fn asum<R: Real>(N: i32, DX: &[R], INCX: i32) -> VectorResult<R> {
    let mut DTEMP = R::ZERO;
    if N <= 0 || INCX <= 0 {
        return Ok(DTEMP);
    }
    let lx = positive_layout(N, INCX, DX.len())?;
    let N = N as usize;
    if INCX == 1 {
        let M = N % 6;
        for &value in &DX[..M] {
            DTEMP += value.abs();
        }
        for I in (M..N).step_by(6) {
            // Keep the original six-term left-associated expression.
            DTEMP = DTEMP
                + DX[I].abs()
                + DX[I + 1].abs()
                + DX[I + 2].abs()
                + DX[I + 3].abs()
                + DX[I + 4].abs()
                + DX[I + 5].abs();
        }
    } else {
        for I in 0..N {
            DTEMP += DX[lx.index(I)].abs();
        }
    }
    Ok(DTEMP)
}

/// `y := y + a*x`; a zero multiplier returns before accessing either array.
pub fn DAXPY(N: i32, DA: f64, DX: &[f64], INCX: i32, DY: &mut [f64], INCY: i32) -> VectorResult {
    axpy(N, DA, DX, INCX, DY, INCY)
}

pub fn SAXPY(N: i32, SA: f32, SX: &[f32], INCX: i32, SY: &mut [f32], INCY: i32) -> VectorResult {
    axpy(N, SA, SX, INCX, SY, INCY)
}

fn axpy<R: Real>(N: i32, DA: R, DX: &[R], INCX: i32, DY: &mut [R], INCY: i32) -> VectorResult {
    if N <= 0 || DA == R::ZERO {
        return Ok(());
    }
    // The source unrolls the unit-stride path by four. Every assignment is
    // independent in that path; this scalar walk retains assignment order.
    for (IX, IY) in pairs(N, INCX, DX.len(), INCY, DY.len())? {
        DY[IY] += DA * DX[IX];
    }
    Ok(())
}

/// Copy in reference traversal order; negative and zero strides are supported.
pub fn DCOPY(N: i32, DX: &[f64], INCX: i32, DY: &mut [f64], INCY: i32) -> VectorResult {
    copy(N, DX, INCX, DY, INCY)
}

pub fn SCOPY(N: i32, SX: &[f32], INCX: i32, SY: &mut [f32], INCY: i32) -> VectorResult {
    copy(N, SX, INCX, SY, INCY)
}

fn copy<R: Copy>(N: i32, DX: &[R], INCX: i32, DY: &mut [R], INCY: i32) -> VectorResult {
    for (IX, IY) in pairs(N, INCX, DX.len(), INCY, DY.len())? {
        DY[IY] = DX[IX];
    }
    Ok(())
}

/// Inner product, with the reference's five-element unit-stride unrolling.
pub fn DDOT(N: i32, DX: &[f64], INCX: i32, DY: &[f64], INCY: i32) -> VectorResult<f64> {
    dot(N, DX, INCX, DY, INCY, None)
}

pub fn SDOT(N: i32, SX: &[f32], INCX: i32, SY: &[f32], INCY: i32) -> VectorResult<f32> {
    dot(N, SX, INCX, SY, INCY, None)
}

/// Convert both inputs before each product. Accumulate and return binary64.
pub fn DSDOT(N: i32, SX: &[f32], INCX: i32, SY: &[f32], INCY: i32) -> VectorResult<f64> {
    dot(N, SX, INCX, SY, INCY, Some(0.0))
}

/// Accumulate from the widened bias and round to binary32 only on return.
pub fn SDSDOT(N: i32, SB: f32, SX: &[f32], INCX: i32, SY: &[f32], INCY: i32) -> VectorResult<f32> {
    let DSDOT = dot(N, SX, INCX, SY, INCY, Some(f64::from(SB)))?;
    Ok(DSDOT as f32)
}

// DSDOT and SDSDOT both start from a binary64 bias and use a scalar loop.
fn dot<T: Copy + Into<R>, R: Real>(
    N: i32,
    DX: &[T],
    INCX: i32,
    DY: &[T],
    INCY: i32,
    bias: Option<R>,
) -> VectorResult<R> {
    let mut DTEMP = bias.unwrap_or(R::ZERO);
    let indices = pairs(N, INCX, DX.len(), INCY, DY.len())?;
    let product = |IX: usize, IY: usize| {
        let left: R = DX[IX].into();
        let right: R = DY[IY].into();
        left * right
    };
    let N = N.max(0) as usize;
    if bias.is_none() && INCX == 1 && INCY == 1 {
        let M = N % 5;
        for I in 0..M {
            DTEMP += product(I, I);
        }
        for I in (M..N).step_by(5) {
            DTEMP = DTEMP
                + product(I, I)
                + product(I + 1, I + 1)
                + product(I + 2, I + 2)
                + product(I + 3, I + 3)
                + product(I + 4, I + 4);
        }
    } else {
        for (IX, IY) in indices {
            DTEMP += product(IX, IY);
        }
    }
    Ok(DTEMP)
}

/// Scale a vector; nonpositive `n` or `incx` is a no-op.
pub fn DSCAL(N: i32, DA: f64, DX: &mut [f64], INCX: i32) -> VectorResult {
    scal(N, DA, DX, INCX)
}

pub fn SSCAL(N: i32, SA: f32, SX: &mut [f32], INCX: i32) -> VectorResult {
    scal(N, SA, SX, INCX)
}

fn scal<R: Real>(N: i32, DA: R, DX: &mut [R], INCX: i32) -> VectorResult {
    if N <= 0 || INCX <= 0 {
        return Ok(());
    }
    let lx = positive_layout(N, INCX, DX.len())?;
    for I in 0..N as usize {
        DX[lx.index(I)] = DA * DX[lx.index(I)];
    }
    Ok(())
}

/// Swap the two vectors in reference traversal order.
pub fn DSWAP(N: i32, DX: &mut [f64], INCX: i32, DY: &mut [f64], INCY: i32) -> VectorResult {
    swap(N, DX, INCX, DY, INCY)
}

pub fn SSWAP(N: i32, SX: &mut [f32], INCX: i32, SY: &mut [f32], INCY: i32) -> VectorResult {
    swap(N, SX, INCX, SY, INCY)
}

fn swap<R>(N: i32, DX: &mut [R], INCX: i32, DY: &mut [R], INCY: i32) -> VectorResult {
    for (IX, IY) in pairs(N, INCX, DX.len(), INCY, DY.len())? {
        std::mem::swap(&mut DX[IX], &mut DY[IY]);
    }
    Ok(())
}

/// One-based position of the first strict maximum absolute value, or zero.
/// A one-element call returns one without dereferencing `x`, as in the source.
pub fn IDAMAX(N: i32, DX: &[f64], INCX: i32) -> VectorResult<i32> {
    iamax(N, DX, INCX)
}

pub fn ISAMAX(N: i32, SX: &[f32], INCX: i32) -> VectorResult<i32> {
    iamax(N, SX, INCX)
}

fn iamax<R: Real>(N: i32, DX: &[R], INCX: i32) -> VectorResult<i32> {
    if N < 1 || INCX <= 0 {
        return Ok(0);
    }
    if N == 1 {
        return Ok(1);
    }
    let lx = layout(N, INCX, DX.len(), "x")?;
    let mut IDAMAX = 1;
    let mut DMAX = DX[0].abs();
    for I in 1..N as usize {
        let value = DX[lx.index(I)].abs();
        if value > DMAX {
            IDAMAX = (I + 1) as i32;
            DMAX = value;
        }
    }
    Ok(IDAMAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_dot_widens_before_multiplication_and_rounds_after_the_bias() {
        let large = 16_777_216.0_f32;
        let x = [large, 1.0, -large];
        let y = [1.0; 3];
        assert_eq!(SDOT(3, &x, 1, &y, 1), Ok(0.0));
        assert_eq!(DSDOT(3, &x, 1, &y, 1), Ok(1.0));
        assert_eq!(SDSDOT(3, -0.5, &x, 1, &y, 1), Ok(0.5));
        assert_eq!(DSDOT(1, &[4097.0], 1, &[4097.0], 1), Ok(16_785_409.0));
        assert_eq!(
            SDSDOT(0, -0.0, &[], 1, &[], 1).unwrap().to_bits(),
            (-0.0_f32).to_bits()
        );
    }

    #[test]
    fn single_precision_norm_keeps_the_scaled_recurrence() {
        use crate::blas::SNRM2;
        let scale = 2.0_f32.powi(70);
        let x = [3.0 * scale, f32::NAN, 4.0 * scale];
        assert_eq!(SNRM2(2, &x, 2), Ok(5.0 * scale));
        assert_eq!(SNRM2(1, &[-3.0], i32::MAX), Ok(3.0));
        assert_eq!(SNRM2(1, &[], 0), Ok(0.0));
        assert!(SNRM2(2, &[f32::INFINITY; 2], 1).unwrap().is_nan());
    }
}
