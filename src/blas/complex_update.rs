// Derived from Reference BLAS 3.8.0, BLAS/SRC/{zcopy,zaxpy,zscal,zdscal}.f,
// pinned by QE 7.6 external/lapack gitlink
// 12d825396fcef1e0a1b27be9f119f9e554621e55. See licenses/lapack-LICENSE.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation; 2000-2017 University of California Berkeley; 2006-2017
// University of Colorado Denver. All rights reserved.

//! Four source-level complex vector updates; numerical validation is pending.
//!
//! All original procedure/dummy/local spellings and source traversal are kept.
//! Additional Rust `Cell` views permit overlapping storage without unsafe code.
//! Their sequential behavior is an explicit safe API extension: read/write
//! overlap between distinct Fortran dummies, including a coefficient alias,
//! is not thereby given original-Fortran argument-association validation.
//! Repeated zero-stride accesses within one dummy retain source feedback.
//!
//! Each assignment reads its complete RHS before storing one complete complex
//! value. ZA/DA are read again for every reached assignment. Reached bounds and
//! integer32 overflow yield the existing VectorError, retaining prior stores.
//! No whole-call snapshot, eager whole-layout check or zero/one scale shortcut
//! is introduced. No native ABI, floating exception control or thread safety is
//! exported by this safe storage API.
//!
//! The additional complex_product helper expands four products and real/imag
//! sum/difference, including all +0 cross terms for DCMPLX(DA,0)*ZX. This is a
//! concrete source-level arithmetic implementation, not a claim about every
//! GNU complex intrinsic lowering or its nonfinite/overflow recovery. Ordinary
//! and IEEE inputs require future fixed-profile differential validation; a
//! mismatch must remain a failure and be addressed in arithmetic, not hidden
//! by changing criteria. No prerequisite compiler/provider theorem is added.
//!
//! Original declarations: ZCOPY(N,ZX,INCX,ZY,INCY), locals I/IX/IY;
//! ZAXPY(N,ZA,ZX,INCX,ZY,INCY), locals I/IX/IY, external DCABS1;
//! ZSCAL(N,ZA,ZX,INCX) and ZDSCAL(N,DA,ZX,INCX), locals I/NINCX;
//! ZDSCAL also declares intrinsic DCMPLX. These are four source procedures,
//! nineteen dummy occurrences, ten local declarations and no named parameters.
#![allow(non_snake_case)]
#![allow(
    clippy::needless_late_init,
    reason = "Preserve original declarations, branches and index update order"
)]

use std::cell::Cell;

use super::complex_vector::DCABS1;
use crate::blas::VectorError;
use crate::fortran::Complex64;

// Additional Rust safety helper for one reached one-based subscript.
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

// Additional Rust helper for the source expression (-N+1)*INC + 1.
fn negative_start(n: i32, increment: i32) -> Result<i32, VectorError> {
    n.checked_neg()
        .and_then(|value| value.checked_add(1))
        .and_then(|value| value.checked_mul(increment))
        .and_then(|value| value.checked_add(1))
        .ok_or(VectorError::IndexOverflow)
}

// Additional Rust arithmetic helpers. No FMA, component shortcut, NaN filter,
// provider delegation, distribution model or expected-answer data is used.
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

/// Copy current source values in original order, including zero/negative strides.
pub fn ZCOPY(
    N: i32,
    ZX: &[Cell<Complex64>],
    INCX: i32,
    ZY: &[Cell<Complex64>],
    INCY: i32,
) -> Result<(), VectorError> {
    let mut I;
    let mut IX;
    let mut IY;
    if N <= 0 {
        return Ok(());
    }
    if INCX == 1 && INCY == 1 {
        I = 1_i32;
        while I <= N {
            let value = complex_cell(ZX, I, "ZX")?.get();
            complex_cell(ZY, I, "ZY")?.set(value);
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
            let value = complex_cell(ZX, IX, "ZX")?.get();
            complex_cell(ZY, IY, "ZY")?.set(value);
            IX = IX.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
            IY = IY.checked_add(INCY).ok_or(VectorError::IndexOverflow)?;
            I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
        }
    }
    Ok(())
}

/// `ZY := ZY + ZA*ZX`, with the original DCABS1 zero-alpha quick return.
pub fn ZAXPY(
    N: i32,
    ZA: &Cell<Complex64>,
    ZX: &[Cell<Complex64>],
    INCX: i32,
    ZY: &[Cell<Complex64>],
    INCY: i32,
) -> Result<(), VectorError> {
    let mut I;
    let mut IX;
    let mut IY;
    if N <= 0 {
        return Ok(());
    }
    if DCABS1(&ZA.get()) == 0.0 {
        return Ok(());
    }
    if INCX == 1 && INCY == 1 {
        I = 1_i32;
        while I <= N {
            let target = complex_cell(ZY, I, "ZY")?;
            let prior = target.get();
            let alpha = ZA.get();
            let input = complex_cell(ZX, I, "ZX")?.get();
            target.set(complex_sum(prior, complex_product(alpha, input)));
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
            let target = complex_cell(ZY, IY, "ZY")?;
            let prior = target.get();
            let alpha = ZA.get();
            let input = complex_cell(ZX, IX, "ZX")?.get();
            target.set(complex_sum(prior, complex_product(alpha, input)));
            IX = IX.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
            IY = IY.checked_add(INCY).ok_or(VectorError::IndexOverflow)?;
            I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
        }
    }
    Ok(())
}

/// Complex scaling; zero and one coefficients still execute the original stores.
pub fn ZSCAL(
    N: i32,
    ZA: &Cell<Complex64>,
    ZX: &[Cell<Complex64>],
    INCX: i32,
) -> Result<(), VectorError> {
    let mut I;
    let NINCX;
    if N <= 0 || INCX <= 0 {
        return Ok(());
    }
    if INCX == 1 {
        I = 1_i32;
        while I <= N {
            let alpha = ZA.get();
            let target = complex_cell(ZX, I, "ZX")?;
            let input = target.get();
            target.set(complex_product(alpha, input));
            I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
        }
    } else {
        NINCX = N.checked_mul(INCX).ok_or(VectorError::IndexOverflow)?;
        I = 1_i32;
        while I <= NINCX {
            let alpha = ZA.get();
            let target = complex_cell(ZX, I, "ZX")?;
            let input = target.get();
            target.set(complex_product(alpha, input));
            I = I.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
        }
    }
    Ok(())
}

/// Preserve the source `DCMPLX(DA,+0)*ZX`, including its complex cross terms.
pub fn ZDSCAL(
    N: i32,
    DA: &Cell<f64>,
    ZX: &[Cell<Complex64>],
    INCX: i32,
) -> Result<(), VectorError> {
    let mut I;
    let NINCX;
    if N <= 0 || INCX <= 0 {
        return Ok(());
    }
    if INCX == 1 {
        I = 1_i32;
        while I <= N {
            let alpha = Complex64 {
                re: DA.get(),
                im: 0.0,
            };
            let target = complex_cell(ZX, I, "ZX")?;
            let input = target.get();
            target.set(complex_product(alpha, input));
            I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
        }
    } else {
        NINCX = N.checked_mul(INCX).ok_or(VectorError::IndexOverflow)?;
        I = 1_i32;
        while I <= NINCX {
            let alpha = Complex64 {
                re: DA.get(),
                im: 0.0,
            };
            let target = complex_cell(ZX, I, "ZX")?;
            let input = target.get();
            target.set(complex_product(alpha, input));
            I = I.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
        }
    }
    Ok(())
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
