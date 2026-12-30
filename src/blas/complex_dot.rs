// Derived from Reference BLAS 3.8.0, BLAS/SRC/{zswap,zdotu,zdotc}.f,
// pinned by QE 7.6 external/lapack gitlink
// 12d825396fcef1e0a1b27be9f119f9e554621e55. See licenses/lapack-LICENSE.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation; 2000-2017 University of California Berkeley; 2006-2017
// University of Colorado Denver. All rights reserved.

//! CSWAP, CDOTU, CDOTC and their double precision counterparts.
//! Single precision additions and shared traversal, 2026-12-30.

use super::access::*;
use super::vector::VectorResult;

pub fn ZSWAP(N: i32, ZX: &[ComplexCell], INCX: i32, ZY: &[ComplexCell], INCY: i32) -> VectorResult {
    transfer_cells(N, ZX, INCX, ZY, INCY, true)
}
pub fn CSWAP(
    N: i32,
    CX: &[ComplexCell<f32>],
    INCX: i32,
    CY: &[ComplexCell<f32>],
    INCY: i32,
) -> VectorResult {
    transfer_cells(N, CX, INCX, CY, INCY, true)
}

fn dot<R: VectorReal>(
    conjugate: bool,
    N: i32,
    ZX: &[Complex<R>],
    INCX: i32,
    ZY: &[Complex<R>],
    INCY: i32,
) -> VectorResult<Complex<R>> {
    let mut ZTEMP = Complex::default();
    walk_pairs(N, INCX, INCY, |IX, IY| {
        let x = *complex_at(ZX, IX, R::X)?;
        let left = if conjugate { DCONJG(x) } else { x };
        let right = *complex_at(ZY, IY, R::Y)?;
        ZTEMP = complex_sum(ZTEMP, complex_product(left, right));
        Ok(())
    })?;
    Ok(ZTEMP)
}

macro_rules! dots {
    ($(pub fn $name:ident($n:ident,$x:ident:&[$t:ty],$ix:ident,$y:ident,$iy:ident) { $conj:literal })+) => {
        $(pub fn $name($n:i32,$x:&[$t],$ix:i32,$y:&[$t],$iy:i32)->VectorResult<$t>{
            dot($conj,$n,$x,$ix,$y,$iy)
        })+
    }
}
dots! {
    pub fn ZDOTU(N,ZX:&[Complex64],INCX,ZY,INCY) { false }
    pub fn ZDOTC(N,ZX:&[Complex64],INCX,ZY,INCY) { true }
    pub fn CDOTU(N,CX:&[Complex32],INCX,CY,INCY) { false }
    pub fn CDOTC(N,CX:&[Complex32],INCX,CY,INCY) { true }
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
