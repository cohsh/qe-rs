// Derived from Reference BLAS 3.8.0, BLAS/SRC/{dasum,daxpy,dcopy,ddot,
// dscal,dswap,idamax}.f, pinned by QE 7.6's external/lapack gitlink
// 12d825396fcef1e0a1b27be9f119f9e554621e55. See licenses/lapack-LICENSE.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation; 2000-2017 University of California Berkeley; 2006-2017
// University of Colorado Denver. All rights reserved.

//! Real double precision BLAS level-one kernels, without FFI.
//!
//! Indices and increments have the reference's signed default-integer32
//! semantics. Negative increments start at `(1-n)*inc`; zero increments
//! repeatedly access the same element where the original permits them.
//! Arrays must not alias. Out-of-bounds and overflowing reference index
//! arithmetic are rejected before any mutation. These are calling-precondition
//! errors, not newly invented BLAS diagnostics.
#![allow(non_snake_case)]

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

fn layout(n: i32, inc: i32, len: usize, array: &'static str) -> Result<Layout, VectorError> {
    debug_assert!(n > 0);
    let step = i64::from(inc);
    let span = (i64::from(n) - 1) * step;
    let start = if inc < 0 { -span } else { 0 };
    let last = start + span;
    // IX/IY are one based in the original, including the increment after the
    // last access. Validate those operations as well as the accessed bounds.
    let next = last + step;
    if [start + 1, last + 1, next + 1]
        .iter()
        .any(|&index| index < i64::from(i32::MIN) || index > i64::from(i32::MAX))
    {
        return Err(VectorError::IndexOverflow);
    }
    let required = (start.max(last) + 1) as usize;
    if len < required {
        return Err(VectorError::InsufficientStorage {
            array,
            required,
            actual: len,
        });
    }
    Ok(Layout { start, step })
}

fn positive_layout(n: i32, inc: i32, len: usize) -> Result<Layout, VectorError> {
    // DASUM/DSCAL explicitly compute NINCX=N*INCX. The loop also advances
    // beyond its last element, as checked by layout.
    n.checked_mul(inc).ok_or(VectorError::IndexOverflow)?;
    layout(n, inc, len, "x")
}

/// Sum of absolute values. Nonpositive `n` or `incx` returns positive zero.
pub fn DASUM(N: i32, DX: &[f64], INCX: i32) -> Result<f64, VectorError> {
    let mut DTEMP = 0.0;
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
pub fn DAXPY(
    N: i32,
    DA: f64,
    DX: &[f64],
    INCX: i32,
    DY: &mut [f64],
    INCY: i32,
) -> Result<(), VectorError> {
    if N <= 0 || DA == 0.0 {
        return Ok(());
    }
    let lx = layout(N, INCX, DX.len(), "x")?;
    let ly = layout(N, INCY, DY.len(), "y")?;
    // The source unrolls the unit-stride path by four. Every assignment is
    // independent in that path; this scalar walk retains assignment order.
    for I in 0..N as usize {
        DY[ly.index(I)] += DA * DX[lx.index(I)];
    }
    Ok(())
}

/// Copy in reference traversal order; negative and zero strides are supported.
pub fn DCOPY(N: i32, DX: &[f64], INCX: i32, DY: &mut [f64], INCY: i32) -> Result<(), VectorError> {
    if N <= 0 {
        return Ok(());
    }
    let lx = layout(N, INCX, DX.len(), "x")?;
    let ly = layout(N, INCY, DY.len(), "y")?;
    for I in 0..N as usize {
        DY[ly.index(I)] = DX[lx.index(I)];
    }
    Ok(())
}

/// Inner product, with the reference's five-element unit-stride unrolling.
pub fn DDOT(N: i32, DX: &[f64], INCX: i32, DY: &[f64], INCY: i32) -> Result<f64, VectorError> {
    let mut DTEMP = 0.0;
    if N <= 0 {
        return Ok(DTEMP);
    }
    let lx = layout(N, INCX, DX.len(), "x")?;
    let ly = layout(N, INCY, DY.len(), "y")?;
    let N = N as usize;
    if INCX == 1 && INCY == 1 {
        let M = N % 5;
        for I in 0..M {
            DTEMP += DX[I] * DY[I];
        }
        for I in (M..N).step_by(5) {
            DTEMP = DTEMP
                + DX[I] * DY[I]
                + DX[I + 1] * DY[I + 1]
                + DX[I + 2] * DY[I + 2]
                + DX[I + 3] * DY[I + 3]
                + DX[I + 4] * DY[I + 4];
        }
    } else {
        for I in 0..N {
            DTEMP += DX[lx.index(I)] * DY[ly.index(I)];
        }
    }
    Ok(DTEMP)
}

/// Scale a vector; nonpositive `n` or `incx` is a no-op.
pub fn DSCAL(N: i32, DA: f64, DX: &mut [f64], INCX: i32) -> Result<(), VectorError> {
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
pub fn DSWAP(
    N: i32,
    DX: &mut [f64],
    INCX: i32,
    DY: &mut [f64],
    INCY: i32,
) -> Result<(), VectorError> {
    if N <= 0 {
        return Ok(());
    }
    let lx = layout(N, INCX, DX.len(), "x")?;
    let ly = layout(N, INCY, DY.len(), "y")?;
    for I in 0..N as usize {
        std::mem::swap(&mut DX[lx.index(I)], &mut DY[ly.index(I)]);
    }
    Ok(())
}

/// One-based position of the first strict maximum absolute value, or zero.
/// A one-element call returns one without dereferencing `x`, as in the source.
pub fn IDAMAX(N: i32, DX: &[f64], INCX: i32) -> Result<i32, VectorError> {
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
