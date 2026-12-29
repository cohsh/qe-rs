// Derived from Reference BLAS 3.8.0, BLAS/SRC/{zswap,zdotu,zdotc}.f,
// pinned by QE 7.6 external/lapack gitlink
// 12d825396fcef1e0a1b27be9f119f9e554621e55. See licenses/lapack-LICENSE.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation; 2000-2017 University of California Berkeley; 2006-2017
// University of Colorado Denver. All rights reserved.

//! Three unregistered source-level complex BLAS candidates; no native evidence.
//!
//! All three retain N/ZX/INCX/ZY/INCY and ZTEMP/I/IX/IY. The dot function-result
//! names and ZDOTC's DCONJG reference are retained. Additional Rust storage,
//! start-index and complex arithmetic helpers are identified below. There are
//! three original procedures, fifteen dummies, twelve local declarations and
//! no original modules, types or named parameters.
//!
//! ZSWAP uses safe shared Cells and preserves its two stores in source order.
//! Distinct updated/read dummy overlaps are an additional sequential Rust API
//! contract, not original Fortran argument-association evidence. The dots use
//! immutable Complex64 views, allowing read-only overlap without changing inputs.
//! Reached storage or signed-INTEGER32 errors retain preceding swap stores and
//! return an error rather than inventing a dot result. No eager layout snapshot
//! or whole-array prevalidation is performed.
//!
//! Complex products use explicit four-product real/imaginary expressions, with
//! sequential source accumulation. GNU special-value/overflow lowering remains
//! unvalidated; ordinary and IEEE differences must be measured under frozen
//! criteria and kept as failures until arithmetic is corrected. No separate
//! compiler/provider theorem is a prerequisite to that measurement. This safe
//! API exports no Fortran ABI, exception control or parallel Cell sharing.
#![allow(non_snake_case)]
#![allow(
    clippy::needless_late_init,
    reason = "Preserve original declarations, branch and index update order"
)]

use std::cell::Cell;

use crate::blas::VectorError;
use crate::fortran::Complex64;

// Additional Rust helper for one reached one-based mutable-storage subscript.
fn complex_cell<'a>(
    values: &'a [Cell<Complex64>],
    index: i32,
    array: &'static str,
) -> Result<&'a Cell<Complex64>, VectorError> {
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

// Additional Rust helper for one reached read-only complex value.
fn complex_value(
    values: &[Complex64],
    index: i32,
    array: &'static str,
) -> Result<Complex64, VectorError> {
    let position = usize::try_from(index.checked_sub(1).ok_or(VectorError::IndexOverflow)?)
        .map_err(|_| VectorError::IndexOverflow)?;
    values
        .get(position)
        .copied()
        .ok_or(VectorError::InsufficientStorage {
            array,
            required: position + 1,
            actual: values.len(),
        })
}

// Additional Rust helper for the original (-N+1)*INC + 1 expression.
fn negative_start(n: i32, increment: i32) -> Result<i32, VectorError> {
    n.checked_neg()
        .and_then(|value| value.checked_add(1))
        .and_then(|value| value.checked_mul(increment))
        .and_then(|value| value.checked_add(1))
        .ok_or(VectorError::IndexOverflow)
}

// Additional Rust arithmetic helpers; no FMA, reassociation or provider call.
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

// The original intrinsic name is retained. This implements conjugation, not
// an additional original BLAS procedure or an exported Fortran intrinsic ABI.
fn DCONJG(value: Complex64) -> Complex64 {
    Complex64 {
        re: value.re,
        im: -value.im,
    }
}

/// Swap in original traversal and assignment order, retaining prior stores on error.
pub fn ZSWAP(
    N: i32,
    ZX: &[Cell<Complex64>],
    INCX: i32,
    ZY: &[Cell<Complex64>],
    INCY: i32,
) -> Result<(), VectorError> {
    let mut ZTEMP;
    let mut I;
    let mut IX;
    let mut IY;
    if N <= 0 {
        return Ok(());
    }
    if INCX == 1 && INCY == 1 {
        I = 1_i32;
        while I <= N {
            ZTEMP = complex_cell(ZX, I, "ZX")?.get();
            let value = complex_cell(ZY, I, "ZY")?.get();
            complex_cell(ZX, I, "ZX")?.set(value);
            complex_cell(ZY, I, "ZY")?.set(ZTEMP);
            I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
        }
    } else {
        IX = 1_i32;
        IY = 1_i32;
        if INCX < 0 {
            IX = negative_start(N, INCX)?;
        }
        if INCY < 0 {
            IY = negative_start(N, INCY)?;
        }
        I = 1_i32;
        while I <= N {
            ZTEMP = complex_cell(ZX, IX, "ZX")?.get();
            let value = complex_cell(ZY, IY, "ZY")?.get();
            complex_cell(ZX, IX, "ZX")?.set(value);
            complex_cell(ZY, IY, "ZY")?.set(ZTEMP);
            IX = IX.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
            IY = IY.checked_add(INCY).ok_or(VectorError::IndexOverflow)?;
            I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
        }
    }
    Ok(())
}

/// Unconjugated complex inner product with source-order accumulation.
pub fn ZDOTU(
    N: i32,
    ZX: &[Complex64],
    INCX: i32,
    ZY: &[Complex64],
    INCY: i32,
) -> Result<Complex64, VectorError> {
    let mut ZTEMP = Complex64 { re: 0.0, im: 0.0 };
    let mut ZDOTU = Complex64 { re: 0.0, im: 0.0 };
    let mut I;
    let mut IX;
    let mut IY;
    if N <= 0 {
        return Ok(ZDOTU);
    }
    if INCX == 1 && INCY == 1 {
        I = 1_i32;
        while I <= N {
            ZTEMP = complex_sum(
                ZTEMP,
                complex_product(complex_value(ZX, I, "ZX")?, complex_value(ZY, I, "ZY")?),
            );
            I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
        }
    } else {
        IX = 1_i32;
        IY = 1_i32;
        if INCX < 0 {
            IX = negative_start(N, INCX)?;
        }
        if INCY < 0 {
            IY = negative_start(N, INCY)?;
        }
        I = 1_i32;
        while I <= N {
            ZTEMP = complex_sum(
                ZTEMP,
                complex_product(complex_value(ZX, IX, "ZX")?, complex_value(ZY, IY, "ZY")?),
            );
            IX = IX.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
            IY = IY.checked_add(INCY).ok_or(VectorError::IndexOverflow)?;
            I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
        }
    }
    ZDOTU = ZTEMP;
    Ok(ZDOTU)
}

/// Conjugate only the first input, then accumulate in original order.
pub fn ZDOTC(
    N: i32,
    ZX: &[Complex64],
    INCX: i32,
    ZY: &[Complex64],
    INCY: i32,
) -> Result<Complex64, VectorError> {
    let mut ZTEMP = Complex64 { re: 0.0, im: 0.0 };
    let mut ZDOTC = Complex64 { re: 0.0, im: 0.0 };
    let mut I;
    let mut IX;
    let mut IY;
    if N <= 0 {
        return Ok(ZDOTC);
    }
    if INCX == 1 && INCY == 1 {
        I = 1_i32;
        while I <= N {
            ZTEMP = complex_sum(
                ZTEMP,
                complex_product(
                    DCONJG(complex_value(ZX, I, "ZX")?),
                    complex_value(ZY, I, "ZY")?,
                ),
            );
            I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
        }
    } else {
        IX = 1_i32;
        IY = 1_i32;
        if INCX < 0 {
            IX = negative_start(N, INCX)?;
        }
        if INCY < 0 {
            IY = negative_start(N, INCY)?;
        }
        I = 1_i32;
        while I <= N {
            ZTEMP = complex_sum(
                ZTEMP,
                complex_product(
                    DCONJG(complex_value(ZX, IX, "ZX")?),
                    complex_value(ZY, IY, "ZY")?,
                ),
            );
            IX = IX.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
            IY = IY.checked_add(INCY).ok_or(VectorError::IndexOverflow)?;
            I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
        }
    }
    ZDOTC = ZTEMP;
    Ok(ZDOTC)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(value: Complex64) -> (u64, u64) {
        (value.re.to_bits(), value.im.to_bits())
    }

    fn cells<const N: usize>(values: [Complex64; N]) -> [Cell<Complex64>; N] {
        values.map(Cell::new)
    }

    #[test]
    fn nonpositive_calls_return_without_accessing_arrays() {
        for N in [0, i32::MIN] {
            assert_eq!(ZSWAP(N, &[], i32::MIN, &[], i32::MAX), Ok(()));
            assert_eq!(
                words(ZDOTU(N, &[], i32::MIN, &[], i32::MAX).unwrap()),
                (0, 0)
            );
            assert_eq!(
                words(ZDOTC(N, &[], i32::MIN, &[], i32::MAX).unwrap()),
                (0, 0)
            );
        }
    }

    #[test]
    fn swap_preserves_raw_words_and_zero_stride_feedback() {
        let a = Complex64 {
            re: -0.0,
            im: f64::from_bits(0x7ff8_0000_0000_0031),
        };
        let b = Complex64 { re: 2.0, im: 3.0 };
        let c = Complex64 { re: 4.0, im: 5.0 };
        let d = Complex64 { re: 6.0, im: 7.0 };
        let x = cells([a, b]);
        let y = cells([c, d]);
        ZSWAP(2, &x, -1, &y, 0).unwrap();
        assert_eq!(words(x[0].get()), words(b));
        assert_eq!(words(x[1].get()), words(c));
        assert_eq!(words(y[0].get()), words(a));
        assert_eq!(words(y[1].get()), words(d));
        // Distinct updated dummy overlap is an additional Rust-only contract.
        let bank = cells([a, b, c]);
        ZSWAP(2, &bank[..2], 1, &bank[1..], 1).unwrap();
        assert_eq!(
            bank.map(|value| words(value.get())),
            [words(b), words(c), words(a)]
        );
    }

    #[test]
    fn dots_conjugate_only_first_input_and_skip_stride_holes() {
        let i = Complex64 { re: 0.0, im: 1.0 };
        let one = Complex64 { re: 1.0, im: 0.0 };
        assert_eq!(
            ZDOTU(1, &[i], 1, &[one], 1).unwrap().im.to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            ZDOTC(1, &[i], 1, &[one], 1).unwrap().im.to_bits(),
            (-1.0_f64).to_bits()
        );
        let poison = Complex64 {
            re: f64::NAN,
            im: f64::NAN,
        };
        let x = [i, poison, i];
        let y = [one, poison, one];
        assert!(ZDOTU(2, &x, 2, &y, 2).unwrap().im.is_finite());
        assert!(ZDOTC(2, &x, 2, &y, 2).unwrap().im.is_finite());
        // Both dummies are read-only, so these shared input views are valid.
        assert_eq!(ZDOTC(2, &x, 2, &x, 2).unwrap().im.to_bits(), 0);
        assert_eq!(words(x[1]), words(poison));
    }

    #[test]
    fn reached_errors_preserve_swap_prefix_and_reject_overflow() {
        let a = Complex64 { re: 1.0, im: 2.0 };
        let b = Complex64 { re: 3.0, im: 4.0 };
        let c = Complex64 { re: 5.0, im: 6.0 };
        let x = cells([a, b]);
        let y = cells([c]);
        assert_eq!(
            ZSWAP(2, &x, 1, &y, 1),
            Err(VectorError::InsufficientStorage {
                array: "ZY",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(words(x[0].get()), words(c));
        assert_eq!(words(y[0].get()), words(a));
        assert_eq!(words(x[1].get()), words(b));
        let x = cells([a]);
        let y = cells([b]);
        assert_eq!(
            ZSWAP(1, &x, i32::MAX, &y, 1),
            Err(VectorError::IndexOverflow)
        );
        assert_eq!(words(x[0].get()), words(b));
        assert_eq!(words(y[0].get()), words(a));
        assert_eq!(
            ZDOTU(2, &[], i32::MIN, &[], 1),
            Err(VectorError::IndexOverflow)
        );
        assert_eq!(
            ZDOTC(2, &[], i32::MIN, &[], 1),
            Err(VectorError::IndexOverflow)
        );
        assert_eq!(
            ZDOTU(1, &[], 1, &[b], 1),
            Err(VectorError::InsufficientStorage {
                array: "ZX",
                required: 1,
                actual: 0
            })
        );
        assert_eq!(
            ZDOTC(1, &[a], i32::MAX, &[b], 1),
            Err(VectorError::IndexOverflow)
        );
    }
}
