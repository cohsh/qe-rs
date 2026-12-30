// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Reverse-communication one-norm estimates and complex magnitude helpers.
//! LACON's saved jump, index and iteration are explicit caller state.
//! Each independent estimate owns three integers, as in LACN2.

#![allow(clippy::too_many_arguments, reason = "Preserve LAPACK argument order")]
use super::linear::{Outcome, lapack};
use super::lu::machine;
use super::norms::Entry;
use super::positive_tridiagonal::Refine;
use super::{LapackError, storage};
use crate::blas::{self, access::VectorReal};
use crate::fortran::{Complex, Complex32, Complex64};
use crate::precision::Real;

fn max1<R: VectorReal>(n: i32, x: &[Complex<R>], incx: i32) -> Outcome<i32> {
    Ok(blas::complex_vector::iamax(n, x, incx, |z| z.magnitude())?)
}
fn sum1<R: VectorReal>(n: i32, x: &[Complex<R>], incx: i32) -> Outcome<R> {
    if n > 0 && incx <= 0 {
        return Err(LapackError::InvalidArgument("INCX"));
    }
    Ok(blas::complex_vector::asum(n, x, incx, |sum, z| {
        sum + z.magnitude()
    })?)
}

crate::precision::precision_entries! {
    pub fn ICMAX1(N:i32,CX:&[Complex32],INCX:i32)->Outcome<i32>{max1}
    pub fn IZMAX1(N:i32,ZX:&[Complex64],INCX:i32)->Outcome<i32>{max1}
    pub fn SCSUM1(N:i32,CX:&[Complex32],INCX:i32)->Outcome<f32>{sum1}
    pub fn DZSUM1(N:i32,CX:&[Complex64],INCX:i32)->Outcome<f64>{sum1}
}

pub(super) trait Estimate: Refine {
    fn sum(values: &[Self]) -> Outcome<Self::Kind>;
    fn maximum(values: &[Self]) -> Outcome<i32>;
}

macro_rules! estimates {
    ($t:ty,$sum:path,$max:path) => {
        impl Estimate for $t {
            fn sum(values: &[Self]) -> Outcome<Self::Kind> {
                Ok($sum(values.len() as i32, values, 1)?)
            }
            fn maximum(values: &[Self]) -> Outcome<i32> {
                Ok($max(values.len() as i32, values, 1)?)
            }
        }
    };
}
estimates!(f32, blas::SASUM, blas::ISAMAX);
estimates!(f64, blas::DASUM, blas::IDAMAX);
estimates!(Complex32, SCSUM1, ICMAX1);
estimates!(Complex64, DZSUM1, IZMAX1);

fn sign<R: Real>(value: R) -> i32 {
    if R::ONE.copysign(value) < R::ZERO {
        -1
    } else {
        1
    }
}

fn normalize<T: Estimate>(x: &mut [T], isgn: &mut [i32]) -> Outcome<()> {
    if T::COMPLEX {
        let safmin = machine::<T::Kind>(b'S');
        for value in x {
            let magnitude = value.magnitude();
            *value = if magnitude > safmin {
                value.divide_real(magnitude)
            } else {
                T::one()
            };
        }
    } else {
        storage("ISGN", isgn.len(), x.len())?;
        for (value, entry) in x.iter_mut().zip(isgn) {
            *entry = sign(value.real());
            *value = T::from_real(T::Kind::from_f64(*entry as f64));
        }
    }
    Ok(())
}

fn next<T: Estimate>(
    _: &[u8],
    N: i32,
    V: &mut [T],
    X: &mut [T],
    ISGN: &mut [i32],
    EST: &mut T::Kind,
    KASE: &mut i32,
    ISAVE: &mut [i32],
) -> Outcome<()> {
    if N < 1 {
        return Err(LapackError::InvalidArgument("N"));
    }
    let n = N as usize;
    storage("ISAVE", ISAVE.len(), 3)?;
    storage("X", X.len(), n)?;
    let x = &mut X[..n];
    if *KASE == 0 {
        x.fill(T::from_real(T::Kind::ONE / T::Kind::from_f64(N as f64)));
        *KASE = 1;
        ISAVE[0] = 1;
        return Ok(());
    }
    storage("V", V.len(), n)?;
    let v = &mut V[..n];
    let mut unit = false;
    match ISAVE[0] {
        1 if n == 1 => {
            v[0] = x[0];
            *EST = v[0].magnitude();
            *KASE = 0;
            return Ok(());
        }
        1 | 3 => {
            let initial = ISAVE[0] == 1;
            let old = *EST;
            if !initial {
                v.copy_from_slice(x);
            }
            *EST = T::sum(x)?;
            if !T::COMPLEX {
                storage("ISGN", ISGN.len(), n)?;
            }
            let changed =
                T::COMPLEX || x.iter().zip(ISGN.iter()).any(|(a, &s)| sign(a.real()) != s);
            if initial || (changed && (*EST > old || EST.is_nan() || old.is_nan())) {
                normalize(x, ISGN)?;
                *KASE = 2;
                ISAVE[0] = if initial { 2 } else { 4 };
                return Ok(());
            }
        }
        2 => {
            ISAVE[1] = T::maximum(x)?;
            ISAVE[2] = 2;
            unit = true;
        }
        4 => {
            let old = ISAVE[1];
            if !(1..=N).contains(&old) {
                return Err(LapackError::InvalidArgument("ISAVE"));
            }
            ISAVE[1] = T::maximum(x)?;
            let prior = x[old as usize - 1];
            let last = if T::COMPLEX {
                prior.magnitude()
            } else {
                prior.real()
            };
            if last != x[ISAVE[1] as usize - 1].magnitude() && ISAVE[2] < 5 {
                ISAVE[2] += 1;
                unit = true;
            }
        }
        5 => {
            let denom = N.checked_mul(3).ok_or(LapackError::IntegerOverflow)?;
            let temp = T::Kind::from_f64(2.) * (T::sum(x)? / T::Kind::from_f64(denom as f64));
            if temp > *EST {
                v.copy_from_slice(x);
                *EST = temp;
            }
            *KASE = 0;
            return Ok(());
        }
        _ => return Err(LapackError::InvalidArgument("ISAVE")),
    }
    *KASE = 1;
    if unit {
        x.fill(T::default());
        x[ISAVE[1] as usize - 1] = T::one();
        ISAVE[0] = 3;
    } else {
        let mut alternate = T::Kind::ONE;
        for (i, value) in x.iter_mut().enumerate() {
            *value = T::from_real(
                alternate
                    * (T::Kind::ONE
                        + T::Kind::from_f64(i as f64) / T::Kind::from_f64((n - 1) as f64)),
            );
            alternate = -alternate;
        }
        ISAVE[0] = 5;
    }
    Ok(())
}

fn complex_next<T: Estimate>(
    name: &[u8],
    N: i32,
    V: &mut [T],
    X: &mut [T],
    EST: &mut T::Kind,
    KASE: &mut i32,
    ISAVE: &mut [i32],
) -> Outcome<()> {
    next(name, N, V, X, &mut [], EST, KASE, ISAVE)
}

pub(super) fn estimate<T: Estimate>(
    n: usize,
    work: &mut [T],
    signs: &mut [i32],
    mut apply: impl FnMut(i32, &mut [T]) -> Outcome<()>,
) -> Outcome<T::Kind> {
    storage("WORK", work.len(), 2 * n)?;
    let (x, tail) = work.split_at_mut(n);
    let (mut est, mut kase, mut state) = (T::Kind::ZERO, 0, [0; 3]);
    loop {
        next(
            b"LACN2", n as i32, tail, x, signs, &mut est, &mut kase, &mut state,
        )?;
        if kase == 0 {
            return Ok(est);
        }
        apply(kase, x)?;
    }
}

lapack! {
    pub fn SLACN2(N, V:out, X:out, ISGN:pivots, EST:value, KASE:flag, ISAVE:pivots) { "slacn2.f", f32, (), next }
    pub fn DLACN2(N, V:out, X:out, ISGN:pivots, EST:value, KASE:flag, ISAVE:pivots) { "dlacn2.f", f64, (), next }
    pub fn CLACN2(N, V:out, X:out, EST:value, KASE:flag, ISAVE:pivots) { "clacn2.f", Complex32, (), complex_next }
    pub fn ZLACN2(N, V:out, X:out, EST:value, KASE:flag, ISAVE:pivots) { "zlacn2.f", Complex64, (), complex_next }
    pub fn SLACON(N, V:out, X:out, ISGN:pivots, EST:value, KASE:flag, state:pivots) { "slacon.f", f32, (), next }
    pub fn DLACON(N, V:out, X:out, ISGN:pivots, EST:value, KASE:flag, state:pivots) { "dlacon.f", f64, (), next }
    pub fn CLACON(N, V:out, X:out, EST:value, KASE:flag, state:pivots) { "clacon.f", Complex32, (), complex_next }
    pub fn ZLACON(N, V:out, X:out, EST:value, KASE:flag, state:pivots) { "zlacon.f", Complex64, (), complex_next }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn modulus_selection_differs_from_the_blas_component_sum() {
        let x = [Complex32 { re: 3., im: 4. }, Complex32::from_real(6.)];
        assert_eq!(ICMAX1(2, &x, 1), Ok(2));
        assert_eq!(SCSUM1(2, &x, 1), Ok(11.));
    }
}
