// Derived from Reference BLAS 3.8.0, BLAS/SRC/{zcopy,zaxpy,zscal,zdscal}.f,
// pinned by QE 7.6 external/lapack gitlink
// 12d825396fcef1e0a1b27be9f119f9e554621e55. See licenses/lapack-LICENSE.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation; 2000-2017 University of California Berkeley; 2006-2017
// University of Colorado Denver. All rights reserved.

//! CCOPY, CAXPY, CSCAL and CSSCAL share the double precision traversal.
//! Single precision additions and shared traversal, 2026-12-30.

use super::access::*;
use super::vector::VectorResult;

use super::complex_vector::abs1;
use std::cell::Cell;

pub fn ZCOPY(N: i32, ZX: &[ComplexCell], INCX: i32, ZY: &[ComplexCell], INCY: i32) -> VectorResult {
    transfer_cells(N, ZX, INCX, ZY, INCY, false)
}
pub fn CCOPY(
    N: i32,
    CX: &[ComplexCell<f32>],
    INCX: i32,
    CY: &[ComplexCell<f32>],
    INCY: i32,
) -> VectorResult {
    transfer_cells(N, CX, INCX, CY, INCY, false)
}

fn axpy<R: VectorReal>(
    N: i32,
    ZA: &ComplexCell<R>,
    ZX: &[ComplexCell<R>],
    INCX: i32,
    ZY: &[ComplexCell<R>],
    INCY: i32,
) -> VectorResult {
    if N <= 0 || abs1(&ZA.get()) == R::ZERO {
        return Ok(());
    }
    walk_pairs(N, INCX, INCY, |IX, IY| {
        let target = complex_at(ZY, IY, R::Y)?;
        let prior = target.get();
        let alpha = ZA.get();
        let input = complex_at(ZX, IX, R::X)?.get();
        target.set(complex_sum(prior, complex_product(alpha, input)));
        Ok(())
    })
}

pub fn ZAXPY(
    N: i32,
    ZA: &ComplexCell,
    ZX: &[ComplexCell],
    INCX: i32,
    ZY: &[ComplexCell],
    INCY: i32,
) -> VectorResult {
    axpy(N, ZA, ZX, INCX, ZY, INCY)
}
pub fn CAXPY(
    N: i32,
    CA: &ComplexCell<f32>,
    CX: &[ComplexCell<f32>],
    INCX: i32,
    CY: &[ComplexCell<f32>],
    INCY: i32,
) -> VectorResult {
    axpy(N, CA, CX, INCX, CY, INCY)
}

// Evaluate the coefficient again before each reached store. Cell permits
// repeated addresses without taking a snapshot of the whole vector.
fn scale<R: VectorReal, A: Copy>(
    N: i32,
    alpha: &Cell<A>,
    ZX: &[ComplexCell<R>],
    INCX: i32,
    product: impl Fn(A, Complex<R>) -> Complex<R>,
) -> VectorResult {
    walk_positive(N, INCX, |I| {
        let a = alpha.get();
        let x = complex_at(ZX, I, R::X)?;
        x.set(product(a, x.get()));
        Ok(())
    })
}

fn complex_scale<R: VectorReal>(
    N: i32,
    ZA: &ComplexCell<R>,
    ZX: &[ComplexCell<R>],
    INCX: i32,
) -> VectorResult {
    scale(N, ZA, ZX, INCX, complex_product)
}

crate::precision::precision_entries! {
    pub fn ZSCAL(N:i32,ZA:&ComplexCell,ZX:&[ComplexCell],INCX:i32)->VectorResult{complex_scale}
    pub fn CSCAL(N:i32,CA:&ComplexCell<f32>,CX:&[ComplexCell<f32>],INCX:i32)->VectorResult{complex_scale}
}

/// ZDSCAL multiplies by DCMPLX(DA,0) including both zero cross terms.
pub fn ZDSCAL(N: i32, DA: &Cell<f64>, ZX: &[ComplexCell], INCX: i32) -> VectorResult {
    scale(N, DA, ZX, INCX, real_complex_product)
}

/// CSSCAL multiplies the real and imaginary components separately.
pub fn CSSCAL(N: i32, SA: &Cell<f32>, CX: &[ComplexCell<f32>], INCX: i32) -> VectorResult {
    scale(N, SA, CX, INCX, |a, z| Complex32 {
        re: a * z.re,
        im: a * z.im,
    })
}

#[cfg(test)]
mod tests {
    use super::{bit_pair as words, *};

    #[test]
    fn csscal_keeps_the_finite_component_when_the_other_is_infinite() {
        let cx = [Cell::new(Complex32 {
            re: f32::INFINITY,
            im: -0.0,
        })];
        CSSCAL(1, &Cell::new(2.0), &cx, 1).unwrap();
        assert_eq!(cx[0].get().re, f32::INFINITY);
        assert_eq!(cx[0].get().im.to_bits(), (-0.0_f32).to_bits());
    }

    #[test]
    fn quick_returns_do_not_touch_array_storage() {
        let poison = Cell::new(Complex64 {
            re: f64::NAN,
            im: f64::INFINITY,
        });
        let real = Cell::new(f64::NAN);
        assert_eq!(ZCOPY(0, &[], i32::MIN, &[], i32::MAX), Ok(()));
        assert_eq!(ZAXPY(0, &poison, &[], i32::MIN, &[], i32::MAX), Ok(()));
        let zero = Cell::new(Complex64 { re: -0.0, im: 0.0 });
        assert_eq!(ZAXPY(2, &zero, &[], i32::MIN, &[], i32::MAX), Ok(()));
        for (N, INCX) in [(0, i32::MAX), (i32::MIN, 1), (1, 0), (2, i32::MIN)] {
            assert_eq!(ZSCAL(N, &poison, &[], INCX), Ok(()));
            assert_eq!(ZDSCAL(N, &real, &[], INCX), Ok(()));
        }
        let missing = Err(VectorError::InsufficientStorage {
            array: "ZX",
            required: 1,
            actual: 0,
        });
        assert_eq!(ZSCAL(1, &zero, &[], 1), missing);
        assert_eq!(ZDSCAL(1, &Cell::new(0.0), &[], 1), missing);
    }

    #[test]
    fn copy_preserves_words_and_sequential_cell_feedback() {
        let first = Complex64 {
            re: -0.0,
            im: f64::from_bits(0x7ff8_0000_0000_0017),
        };
        let second = Complex64 { re: 2.0, im: -3.0 };
        let input = cells([first, second]);
        let output = cells([Complex64::default(); 2]);
        ZCOPY(2, &input, -1, &output, 1).unwrap();
        assert_eq!(words(output[0].get()), words(second));
        assert_eq!(words(output[1].get()), words(first));
        ZCOPY(2, &input, 0, &output, 1).unwrap();
        assert!(
            output
                .iter()
                .all(|value| words(value.get()) == words(first))
        );
        // Distinct-dummy overlap is a Rust sequential extension, not a
        // Fortran-defined differential case.
        let bank = cells([first, second, second, second]);
        ZCOPY(3, &bank[..3], 1, &bank[1..], 1).unwrap();
        assert!(bank.iter().all(|value| words(value.get()) == words(first)));
    }

    #[test]
    fn shared_coefficient_is_reloaded_after_each_whole_store() {
        // These distinct-dummy aliases test the added safe Cell contract only.
        let initial = [
            Complex64 { re: 2.0, im: 1.0 },
            Complex64 { re: 3.0, im: -1.0 },
        ];
        let whole = cells(initial);
        let split = cells(initial);
        ZSCAL(2, &whole[0], &whole, 1).unwrap();
        ZSCAL(1, &split[0], &split[..1], 1).unwrap();
        ZSCAL(1, &split[0], &split[1..], 1).unwrap();
        assert_eq!(
            whole.map(|value| words(value.get())),
            split.map(|value| words(value.get()))
        );
        let whole = cells(initial);
        let split = cells(initial);
        let input = cells([Complex64 { re: 1.0, im: 1.0 }; 2]);
        ZAXPY(2, &whole[0], &input, 1, &whole, 1).unwrap();
        ZAXPY(1, &split[0], &input[..1], 1, &split[..1], 1).unwrap();
        ZAXPY(1, &split[0], &input[1..], 1, &split[1..], 1).unwrap();
        assert_eq!(
            whole.map(|value| words(value.get())),
            split.map(|value| words(value.get()))
        );
        // A zero destination increment within one dummy is source-defined.
        let alpha = Cell::new(initial[0]);
        let whole = cells([initial[1]]);
        let split = cells([initial[1]]);
        ZAXPY(2, &alpha, &input, 1, &whole, 0).unwrap();
        ZAXPY(1, &alpha, &input[..1], 1, &split, 1).unwrap();
        ZAXPY(1, &alpha, &input[1..], 1, &split, 1).unwrap();
        assert_eq!(words(whole[0].get()), words(split[0].get()));
    }

    #[test]
    fn reached_errors_keep_prior_stores_and_do_not_snapshot() {
        let input = cells([Complex64 { re: 2.0, im: 3.0 }; 2]);
        let output = cells([Complex64::default()]);
        assert_eq!(
            ZCOPY(2, &input, 1, &output, 1),
            Err(VectorError::InsufficientStorage {
                array: "ZY",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(words(output[0].get()), words(input[0].get()));
        let output = cells([Complex64::default()]);
        assert_eq!(
            ZCOPY(1, &input, 1, &output, i32::MAX),
            Err(VectorError::IndexOverflow)
        );
        assert_eq!(words(output[0].get()), words(input[0].get()));
        let scale = Cell::new(Complex64 { re: 1.0, im: 1.0 });
        let wide = cells([Complex64 { re: 2.0, im: 3.0 }]);
        let unit = cells([Complex64 { re: 2.0, im: 3.0 }]);
        assert_eq!(
            ZSCAL(1, &scale, &wide, i32::MAX),
            Err(VectorError::IndexOverflow)
        );
        ZSCAL(1, &scale, &unit, 1).unwrap();
        assert_eq!(words(wide[0].get()), words(unit[0].get()));
        let real = Cell::new(2.0);
        let before = words(wide[0].get());
        assert_eq!(
            ZDSCAL(2, &real, &wide, i32::MAX),
            Err(VectorError::IndexOverflow)
        );
        assert_eq!(words(wide[0].get()), before);
    }
}
