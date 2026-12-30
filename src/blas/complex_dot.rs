// Derived from Reference BLAS 3.8.0, BLAS/SRC/{zswap,zdotu,zdotc}.f,
// pinned by QE 7.6 external/lapack gitlink
// 12d825396fcef1e0a1b27be9f119f9e554621e55. See licenses/lapack-LICENSE.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation; 2000-2017 University of California Berkeley; 2006-2017
// University of Colorado Denver. All rights reserved.

//! ZSWAP, ZDOTU and ZDOTC on strided complex vectors.
//!
//! The swap shares the traversal in ZCOPY. Cells allow sequential feedback at
//! repeated addresses. Mutable dummy overlap is a Rust extension. ZDOTC
//! conjugates ZX before multiplication. Both dot products accumulate into
//! ZTEMP in the original order and return it directly.
#![allow(non_snake_case)]
#![allow(
    clippy::needless_late_init,
    reason = "Preserve original declarations, branch and index update order"
)]

use super::access::level1_start as negative_start;
use super::access::*;

/// Swap in original traversal and assignment order, retaining prior stores on error.
pub fn ZSWAP(
    N: i32,
    ZX: &[ComplexCell],
    INCX: i32,
    ZY: &[ComplexCell],
    INCY: i32,
) -> Result<(), VectorError> {
    transfer_cells(N, ZX, INCX, ZY, INCY, true)
}

/// Unconjugated complex inner product with source-order accumulation.
pub fn ZDOTU(
    N: i32,
    ZX: &[Complex64],
    INCX: i32,
    ZY: &[Complex64],
    INCY: i32,
) -> Result<Complex64, VectorError> {
    dot(false, N, ZX, INCX, ZY, INCY)
}

/// Conjugate only the first input, then accumulate in original order.
pub fn ZDOTC(
    N: i32,
    ZX: &[Complex64],
    INCX: i32,
    ZY: &[Complex64],
    INCY: i32,
) -> Result<Complex64, VectorError> {
    dot(true, N, ZX, INCX, ZY, INCY)
}

fn dot(
    conjugate: bool,
    N: i32,
    ZX: &[Complex64],
    INCX: i32,
    ZY: &[Complex64],
    INCY: i32,
) -> Result<Complex64, VectorError> {
    let mut ZTEMP = Complex64 { re: 0.0, im: 0.0 };
    let op = |z| if conjugate { DCONJG(z) } else { z };
    let (mut I, mut IX, mut IY);
    if N <= 0 {
        return Ok(ZTEMP);
    }
    if INCX == 1 && INCY == 1 {
        I = 1_i32;
        while I <= N {
            ZTEMP = complex_sum(
                ZTEMP,
                complex_product(op(complex_value(ZX, I, "ZX")?), complex_value(ZY, I, "ZY")?),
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
                    op(complex_value(ZX, IX, "ZX")?),
                    complex_value(ZY, IY, "ZY")?,
                ),
            );
            IX = IX.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
            IY = IY.checked_add(INCY).ok_or(VectorError::IndexOverflow)?;
            I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
        }
    }
    Ok(ZTEMP)
}

#[cfg(test)]
mod tests {
    use super::{bit_pair as words, *};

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
