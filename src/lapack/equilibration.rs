// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! LAPACK equilibration factors and conditional matrix scaling.
//! INFO and EQUED are return values. On failure, preserve the factors and
//! condition estimates written by the source before its first bad row.

#![allow(
    clippy::too_many_arguments,
    reason = "Keep the original LAPACK arguments"
)]

use super::linear::{
    Field, Outcome, Triangle, adapter, lapack, leading, nonnegative, upper, width,
};
use super::lu::machine;
use super::{LapackError, matrix_storage_for, storage};
use crate::blas::{Scalar, matrix::LSAME};
use crate::fortran::{Complex32, Complex64};
use crate::precision::Real;
use std::ops::Range;

type Kind<T> = <T as Scalar>::Kind;

fn minimum<R: Real>(a: R, b: R) -> R {
    if a < b || b.is_nan() { a } else { b }
}

fn power<R: Real>(base: R, exponent: R) -> Outcome<R> {
    if !exponent.is_finite() {
        return Err(LapackError::UndefinedIntegerConversion);
    }
    Ok(base.powi(exponent.to_f64() as i32))
}

// P*EQU uses the real diagonal even when the off-diagonal input is complex.
// The radix variant still forms SCOND from the original extrema.
fn positive<T: Field>(
    name: &[u8],
    layout: Triangle,
    UPLO: Option<u8>,
    radix: bool,
    N: i32,
    A: &[T],
    S: &mut [Kind<T>],
    SCOND: &mut Kind<T>,
    AMAX: &mut Kind<T>,
) -> Outcome<i32> {
    let upper = match UPLO {
        Some(part) => upper(name, part, 1)?,
        None => true,
    };
    let n = nonnegative(name, N, if UPLO.is_some() { 2 } else { 1 })?;
    if let Triangle::Band(kd, _) = layout {
        nonnegative(name, kd, 3)?;
    }
    layout.check(name, N, if UPLO.is_some() { 5 } else { 3 })?;
    if n == 0 {
        *SCOND = Kind::<T>::ONE;
        *AMAX = Kind::<T>::ZERO;
        return Ok(0);
    }
    layout.extent(N, A.len())?;
    storage("S", S.len(), n)?;
    let S = &mut S[..n];
    let base = machine::<Kind<T>>(b'B');
    let tmp = if radix {
        Kind::<T>::from_f64(-0.5) / base.ln()
    } else {
        Kind::<T>::ZERO
    };
    S[0] = A[layout.position(upper, n, 0, 0)].real();
    let mut smin = S[0];
    *AMAX = S[0];
    for (i, value) in S.iter_mut().enumerate().skip(1) {
        *value = A[layout.position(upper, n, i, i)].real();
        smin = minimum(smin, *value);
        *AMAX = (*AMAX).max(*value);
    }
    if smin <= Kind::<T>::ZERO {
        if let Some(index) = S.iter().position(|&x| x <= Kind::<T>::ZERO) {
            return Ok(index as i32 + 1);
        }
    } else {
        for value in S {
            *value = if radix {
                power(base, tmp * value.ln())?
            } else {
                Kind::<T>::ONE / value.sqrt()
            };
        }
        *SCOND = smin.sqrt() / AMAX.sqrt();
    }
    Ok(0)
}

#[derive(Clone, Copy)]
pub(super) struct General {
    m: usize,
    n: usize,
    ld: usize,
    band: Option<(usize, usize)>,
}
impl General {
    pub(super) fn new(
        name: &[u8],
        M: i32,
        N: i32,
        band: Option<(i32, i32)>,
        LD: i32,
    ) -> Outcome<Self> {
        let m = nonnegative(name, M, 1)?;
        let n = nonnegative(name, N, 2)?;
        if let Some((kl, ku)) = band {
            let l = nonnegative(name, kl, 3)?;
            let u = nonnegative(name, ku, 4)?;
            let rows = width(kl.checked_add(ku).ok_or(LapackError::IntegerOverflow)?)?;
            let ld = leading(name, LD, rows, 6)?;
            Ok(Self {
                m,
                n,
                ld,
                band: Some((l, u)),
            })
        } else {
            Ok(Self {
                m,
                n,
                ld: leading(name, LD, M, 4)?,
                band: None,
            })
        }
    }
    pub(super) fn check(self, len: usize) -> Outcome<()> {
        let (label, rows) = if let Some((kl, ku)) = self.band {
            if self.n + kl > i32::MAX as usize || self.m + ku + 1 > i32::MAX as usize {
                return Err(LapackError::IntegerOverflow);
            }
            ("AB", kl + ku + 1)
        } else {
            ("A", self.m)
        };
        matrix_storage_for(label, rows as i32, self.n as i32, self.ld as i32, len)
    }
    pub(super) fn rows(self, j: usize) -> Range<usize> {
        match self.band {
            Some((kl, ku)) => j.saturating_sub(ku)..self.m.min(j + kl + 1),
            None => 0..self.m,
        }
    }
    pub(super) fn index(self, i: usize, j: usize) -> usize {
        j * self.ld
            + match self.band {
                Some((_, ku)) => ku + i - j,
                None => i,
            }
    }
}

// Native logarithm and truncation occur before inversion. The same
// reduction is used for row and column maxima, including the first zero.
fn invert<R: Real>(
    values: &mut [R],
    radix: bool,
    condition: &mut R,
    amax: Option<&mut R>,
    offset: i32,
) -> Outcome<i32> {
    let smlnum = machine::<R>(b'S');
    let bignum = R::ONE / smlnum;
    if radix {
        let base = machine::<R>(b'B');
        let logrdx = base.ln();
        for v in &mut *values {
            if *v > R::ZERO {
                *v = power(base, v.ln() / logrdx)?;
            }
        }
    }
    let mut rcmin = bignum;
    let mut rcmax = R::ZERO;
    for &v in values.iter() {
        rcmin = minimum(rcmin, v);
        rcmax = rcmax.max(v);
    }
    if let Some(amax) = amax {
        *amax = rcmax;
    }
    if rcmin == R::ZERO {
        if let Some(i) = values.iter().position(|&v| v == R::ZERO) {
            return offset
                .checked_add(i as i32 + 1)
                .ok_or(LapackError::IntegerOverflow);
        }
    } else {
        for v in values {
            *v = R::ONE / minimum((*v).max(smlnum), bignum);
        }
        *condition = rcmin.max(smlnum) / minimum(rcmax, bignum);
    }
    Ok(0)
}

fn general<T: Field>(
    name: &[u8],
    radix: bool,
    M: i32,
    N: i32,
    band: Option<(i32, i32)>,
    A: &[T],
    LD: i32,
    R: &mut [Kind<T>],
    C: &mut [Kind<T>],
    ROWCND: &mut Kind<T>,
    COLCND: &mut Kind<T>,
    AMAX: &mut Kind<T>,
) -> Outcome<i32> {
    let layout = General::new(name, M, N, band, LD)?;
    if M == 0 || N == 0 {
        *ROWCND = Kind::<T>::ONE;
        *COLCND = Kind::<T>::ONE;
        *AMAX = Kind::<T>::ZERO;
        return Ok(0);
    }
    layout.check(A.len())?;
    storage("R", R.len(), layout.m)?;
    let R = &mut R[..layout.m];
    R.fill(Kind::<T>::ZERO);
    for j in 0..layout.n {
        for i in layout.rows(j) {
            R[i] = R[i].max(A[layout.index(i, j)].abs1());
        }
    }
    let info = invert(R, radix, ROWCND, Some(AMAX), 0)?;
    if info != 0 {
        return Ok(info);
    }
    storage("C", C.len(), layout.n)?;
    let C = &mut C[..layout.n];
    C.fill(Kind::<T>::ZERO);
    for (j, value) in C.iter_mut().enumerate() {
        for i in layout.rows(j) {
            *value = (*value).max(A[layout.index(i, j)].abs1() * R[i]);
        }
    }
    invert(C, radix, COLCND, None, M)
}

fn keep<R: Real>(condition: R, amax: R) -> bool {
    let small = machine::<R>(b'S') / machine::<R>(b'P');
    let large = R::ONE / small;
    condition >= R::from_f64(0.1) && amax >= small && amax <= large
}

fn scale_general<T: Field>(
    name: &[u8],
    M: i32,
    N: i32,
    band: Option<(i32, i32)>,
    A: &mut [T],
    LD: i32,
    R: &[Kind<T>],
    C: &[Kind<T>],
    ROWCND: Kind<T>,
    COLCND: Kind<T>,
    AMAX: Kind<T>,
) -> Outcome<u8> {
    if M <= 0 || N <= 0 {
        return Ok(b'N');
    }
    let rows = !keep(ROWCND, AMAX);
    let cols = COLCND < Kind::<T>::from_f64(0.1) || COLCND.is_nan();
    let equed = match (rows, cols) {
        (false, false) => return Ok(b'N'),
        (true, true) => b'B',
        (true, false) => b'R',
        (false, true) => b'C',
    };
    let layout = General::new(name, M, N, band, LD)?;
    layout.check(A.len())?;
    if rows {
        storage("R", R.len(), layout.m)?;
    }
    if cols {
        storage("C", C.len(), layout.n)?;
    }
    for j in 0..layout.n {
        let cj = if cols { C[j] } else { Kind::<T>::ONE };
        for i in layout.rows(j) {
            let factor = if rows && cols {
                cj * R[i]
            } else if rows {
                R[i]
            } else {
                cj
            };
            let p = layout.index(i, j);
            A[p] = T::from_real(factor).times(A[p]);
        }
    }
    Ok(equed)
}

fn scale_triangle<T: Field>(
    _: &[u8],
    hermitian: bool,
    UPLO: u8,
    N: i32,
    layout: Triangle,
    A: &mut [T],
    S: &[Kind<T>],
    SCOND: Kind<T>,
    AMAX: Kind<T>,
) -> Outcome<u8> {
    if N <= 0 || keep(SCOND, AMAX) {
        return Ok(b'N');
    }
    let n = N as usize;
    let upper = LSAME(UPLO, b'U');
    let kd = match layout {
        Triangle::Band(k, _) => {
            usize::try_from(k).map_err(|_| LapackError::InvalidArgument("KD"))?
        }
        _ => n - 1,
    };
    layout.extent(N, A.len())?;
    storage("S", S.len(), n)?;
    for j in 0..n {
        let cj = S[j];
        let rows = if upper {
            j.saturating_sub(kd)..j + 1
        } else {
            j..n.min(j + kd + 1)
        };
        for i in rows {
            let p = layout.position(upper, n, i, j);
            let factor = cj * S[i];
            A[p] = if hermitian && i == j {
                T::from_real(factor * A[p].real())
            } else {
                T::from_real(factor).times(A[p])
            };
        }
    }
    Ok(b'Y')
}

adapter!(poequ<T:Field>(mode:bool,N:i32,A:&[T],LDA:i32,S:&mut[Kind<T>],SCOND:&mut Kind<T>,AMAX:&mut Kind<T>) -> i32,
    positive(Triangle::Dense(LDA),None,mode,N,A,S,SCOND,AMAX));

adapter!(ppequ<T:Field>(UPLO:u8,N:i32,AP:&[T],S:&mut[Kind<T>],SCOND:&mut Kind<T>,AMAX:&mut Kind<T>) -> i32,
    positive(Triangle::Packed,Some(UPLO),false,N,AP,S,SCOND,AMAX));

adapter!(pbequ<T:Field>(UPLO:u8,N:i32,KD:i32,AB:&[T],LDAB:i32,S:&mut[Kind<T>],SCOND:&mut Kind<T>,AMAX:&mut Kind<T>) -> i32,
    positive(Triangle::Band(KD,LDAB),Some(UPLO),false,N,AB,S,SCOND,AMAX));

// General storage adds the two bandwidth arguments for both stages.
macro_rules! general_adapters {
    ($compute:ident,$apply:ident,$a:ident,$ld:ident,[$($kl:ident,$ku:ident)?],$band:expr)=>{
        adapter!($compute<T:Field>(mode:bool,M:i32,N:i32,$($kl:i32,$ku:i32,)? $a:&[T],$ld:i32,
            R:&mut[Kind<T>],C:&mut[Kind<T>],ROWCND:&mut Kind<T>,COLCND:&mut Kind<T>,AMAX:&mut Kind<T>) -> i32,
            general(mode,M,N,$band,$a,$ld,R,C,ROWCND,COLCND,AMAX));
        adapter!($apply<T:Field>(M:i32,N:i32,$($kl:i32,$ku:i32,)? $a:&mut[T],$ld:i32,
            R:&[Kind<T>],C:&[Kind<T>],ROWCND:Kind<T>,COLCND:Kind<T>,AMAX:Kind<T>) -> u8,
            scale_general(M,N,$band,$a,$ld,R,C,ROWCND,COLCND,AMAX));
    };
}
general_adapters!(geequ, laqge, A, LDA, [], None);
general_adapters!(gbequ, laqgb, AB, LDAB, [KL, KU], Some((KL, KU)));

adapter!(laqsy<T:Field>(mode:bool,UPLO:u8,N:i32,A:&mut[T],LDA:i32,S:&[Kind<T>],SCOND:Kind<T>,AMAX:Kind<T>) -> u8,
    scale_triangle(mode,UPLO,N,Triangle::Dense(LDA),A,S,SCOND,AMAX));

adapter!(laqsp<T:Field>(mode:bool,UPLO:u8,N:i32,AP:&mut[T],S:&[Kind<T>],SCOND:Kind<T>,AMAX:Kind<T>) -> u8,
    scale_triangle(mode,UPLO,N,Triangle::Packed,AP,S,SCOND,AMAX));

adapter!(laqsb<T:Field>(mode:bool,UPLO:u8,N:i32,KD:i32,AB:&mut[T],LDAB:i32,S:&[Kind<T>],SCOND:Kind<T>,AMAX:Kind<T>) -> u8,
    scale_triangle(mode,UPLO,N,Triangle::Band(KD,LDAB),AB,S,SCOND,AMAX));

lapack! {
    pub fn SPOEQU(N, A, LDA, S:scales, SCOND:value, AMAX:value) { "spoequ.f", f32, i32, poequ(false) }
    pub fn DPOEQU(N, A, LDA, S:scales, SCOND:value, AMAX:value) { "dpoequ.f", f64, i32, poequ(false) }
    pub fn CPOEQU(N, A, LDA, S:scales, SCOND:value, AMAX:value) { "cpoequ.f", Complex32, i32, poequ(false) }
    pub fn ZPOEQU(N, A, LDA, S:scales, SCOND:value, AMAX:value) { "zpoequ.f", Complex64, i32, poequ(false) }
    pub fn SPOEQUB(N, A, LDA, S:scales, SCOND:value, AMAX:value) { "spoequb.f", f32, i32, poequ(true) }
    pub fn DPOEQUB(N, A, LDA, S:scales, SCOND:value, AMAX:value) { "dpoequb.f", f64, i32, poequ(true) }
    pub fn CPOEQUB(N, A, LDA, S:scales, SCOND:value, AMAX:value) { "cpoequb.f", Complex32, i32, poequ(true) }
    pub fn ZPOEQUB(N, A, LDA, S:scales, SCOND:value, AMAX:value) { "zpoequb.f", Complex64, i32, poequ(true) }
    pub fn SPPEQU(UPLO, N, AP, S:scales, SCOND:value, AMAX:value) { "sppequ.f", f32, i32, ppequ }
    pub fn DPPEQU(UPLO, N, AP, S:scales, SCOND:value, AMAX:value) { "dppequ.f", f64, i32, ppequ }
    pub fn CPPEQU(UPLO, N, AP, S:scales, SCOND:value, AMAX:value) { "cppequ.f", Complex32, i32, ppequ }
    pub fn ZPPEQU(UPLO, N, AP, S:scales, SCOND:value, AMAX:value) { "zppequ.f", Complex64, i32, ppequ }
    pub fn SPBEQU(UPLO, N, KD, AB:read, LDAB, S:scales, SCOND:value, AMAX:value) { "spbequ.f", f32, i32, pbequ }
    pub fn DPBEQU(UPLO, N, KD, AB:read, LDAB, S:scales, SCOND:value, AMAX:value) { "dpbequ.f", f64, i32, pbequ }
    pub fn CPBEQU(UPLO, N, KD, AB:read, LDAB, S:scales, SCOND:value, AMAX:value) { "cpbequ.f", Complex32, i32, pbequ }
    pub fn ZPBEQU(UPLO, N, KD, AB:read, LDAB, S:scales, SCOND:value, AMAX:value) { "zpbequ.f", Complex64, i32, pbequ }
    pub fn SGEEQU(M, N, A, LDA, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "sgeequ.f", f32, i32, geequ(false) }
    pub fn DGEEQU(M, N, A, LDA, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "dgeequ.f", f64, i32, geequ(false) }
    pub fn CGEEQU(M, N, A, LDA, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "cgeequ.f", Complex32, i32, geequ(false) }
    pub fn ZGEEQU(M, N, A, LDA, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "zgeequ.f", Complex64, i32, geequ(false) }
    pub fn SGEEQUB(M, N, A, LDA, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "sgeequb.f", f32, i32, geequ(true) }
    pub fn DGEEQUB(M, N, A, LDA, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "dgeequb.f", f64, i32, geequ(true) }
    pub fn CGEEQUB(M, N, A, LDA, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "cgeequb.f", Complex32, i32, geequ(true) }
    pub fn ZGEEQUB(M, N, A, LDA, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "zgeequb.f", Complex64, i32, geequ(true) }
    pub fn SGBEQU(M, N, KL, KU, AB:read, LDAB, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "sgbequ.f", f32, i32, gbequ(false) }
    pub fn DGBEQU(M, N, KL, KU, AB:read, LDAB, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "dgbequ.f", f64, i32, gbequ(false) }
    pub fn CGBEQU(M, N, KL, KU, AB:read, LDAB, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "cgbequ.f", Complex32, i32, gbequ(false) }
    pub fn ZGBEQU(M, N, KL, KU, AB:read, LDAB, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "zgbequ.f", Complex64, i32, gbequ(false) }
    pub fn SGBEQUB(M, N, KL, KU, AB:read, LDAB, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "sgbequb.f", f32, i32, gbequ(true) }
    pub fn DGBEQUB(M, N, KL, KU, AB:read, LDAB, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "dgbequb.f", f64, i32, gbequ(true) }
    pub fn CGBEQUB(M, N, KL, KU, AB:read, LDAB, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "cgbequb.f", Complex32, i32, gbequ(true) }
    pub fn ZGBEQUB(M, N, KL, KU, AB:read, LDAB, R:scales, C:scales, ROWCND:value, COLCND:value, AMAX:value) { "zgbequb.f", Complex64, i32, gbequ(true) }
    pub fn SLAQGE(M, N, A:out, LDA, R:factors, C:factors, ROWCND:real, COLCND:real, AMAX:real) { "slaqge.f", f32, u8, laqge }
    pub fn DLAQGE(M, N, A:out, LDA, R:factors, C:factors, ROWCND:real, COLCND:real, AMAX:real) { "dlaqge.f", f64, u8, laqge }
    pub fn CLAQGE(M, N, A:out, LDA, R:factors, C:factors, ROWCND:real, COLCND:real, AMAX:real) { "claqge.f", Complex32, u8, laqge }
    pub fn ZLAQGE(M, N, A:out, LDA, R:factors, C:factors, ROWCND:real, COLCND:real, AMAX:real) { "zlaqge.f", Complex64, u8, laqge }
    pub fn SLAQGB(M, N, KL, KU, AB:out, LDAB, R:factors, C:factors, ROWCND:real, COLCND:real, AMAX:real) { "slaqgb.f", f32, u8, laqgb }
    pub fn DLAQGB(M, N, KL, KU, AB:out, LDAB, R:factors, C:factors, ROWCND:real, COLCND:real, AMAX:real) { "dlaqgb.f", f64, u8, laqgb }
    pub fn CLAQGB(M, N, KL, KU, AB:out, LDAB, R:factors, C:factors, ROWCND:real, COLCND:real, AMAX:real) { "claqgb.f", Complex32, u8, laqgb }
    pub fn ZLAQGB(M, N, KL, KU, AB:out, LDAB, R:factors, C:factors, ROWCND:real, COLCND:real, AMAX:real) { "zlaqgb.f", Complex64, u8, laqgb }
    pub fn SLAQSY(UPLO, N, A:out, LDA, S:factors, SCOND:real, AMAX:real) { "slaqsy.f", f32, u8, laqsy(false) }
    pub fn DLAQSY(UPLO, N, A:out, LDA, S:factors, SCOND:real, AMAX:real) { "dlaqsy.f", f64, u8, laqsy(false) }
    pub fn CLAQSY(UPLO, N, A:out, LDA, S:factors, SCOND:real, AMAX:real) { "claqsy.f", Complex32, u8, laqsy(false) }
    pub fn ZLAQSY(UPLO, N, A:out, LDA, S:factors, SCOND:real, AMAX:real) { "zlaqsy.f", Complex64, u8, laqsy(false) }
    pub fn SLAQSP(UPLO, N, AP:out, S:factors, SCOND:real, AMAX:real) { "slaqsp.f", f32, u8, laqsp(false) }
    pub fn DLAQSP(UPLO, N, AP:out, S:factors, SCOND:real, AMAX:real) { "dlaqsp.f", f64, u8, laqsp(false) }
    pub fn CLAQSP(UPLO, N, AP:out, S:factors, SCOND:real, AMAX:real) { "claqsp.f", Complex32, u8, laqsp(false) }
    pub fn ZLAQSP(UPLO, N, AP:out, S:factors, SCOND:real, AMAX:real) { "zlaqsp.f", Complex64, u8, laqsp(false) }
    pub fn SLAQSB(UPLO, N, KD, AB:out, LDAB, S:factors, SCOND:real, AMAX:real) { "slaqsb.f", f32, u8, laqsb(false) }
    pub fn DLAQSB(UPLO, N, KD, AB:out, LDAB, S:factors, SCOND:real, AMAX:real) { "dlaqsb.f", f64, u8, laqsb(false) }
    pub fn CLAQSB(UPLO, N, KD, AB:out, LDAB, S:factors, SCOND:real, AMAX:real) { "claqsb.f", Complex32, u8, laqsb(false) }
    pub fn ZLAQSB(UPLO, N, KD, AB:out, LDAB, S:factors, SCOND:real, AMAX:real) { "zlaqsb.f", Complex64, u8, laqsb(false) }
    pub fn CLAQHE(UPLO, N, A:out, LDA, S:factors, SCOND:real, AMAX:real) { "claqhe.f", Complex32, u8, laqsy(true) }
    pub fn ZLAQHE(UPLO, N, A:out, LDA, S:factors, SCOND:real, AMAX:real) { "zlaqhe.f", Complex64, u8, laqsy(true) }
    pub fn CLAQHP(UPLO, N, AP:out, S:factors, SCOND:real, AMAX:real) { "claqhp.f", Complex32, u8, laqsp(true) }
    pub fn ZLAQHP(UPLO, N, AP:out, S:factors, SCOND:real, AMAX:real) { "zlaqhp.f", Complex64, u8, laqsp(true) }
    pub fn CLAQHB(UPLO, N, KD, AB:out, LDAB, S:factors, SCOND:real, AMAX:real) { "claqhb.f", Complex32, u8, laqsb(true) }
    pub fn ZLAQHB(UPLO, N, KD, AB:out, LDAB, S:factors, SCOND:real, AMAX:real) { "zlaqhb.f", Complex64, u8, laqsb(true) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_row_keeps_columns_and_condition_estimates_unwritten() {
        let (mut rows, mut cols) = ([0.; 2], [-3.; 2]);
        let (mut r, mut c, mut a) = (-4., -5., -6.);
        let info = DGEEQU(
            2,
            2,
            &[1., 0., -2., 0.],
            2,
            &mut rows,
            &mut cols,
            &mut r,
            &mut c,
            &mut a,
        );
        assert_eq!(info, Ok(2));
        assert_eq!((rows, cols, r, c, a), ([2., 0.], [-3.; 2], -4., -5., 2.));
    }

    #[test]
    fn hermitian_scaling_projects_only_the_active_diagonal() {
        let mut a = [Complex32 { re: 1., im: 2. }; 4];
        assert_eq!(CLAQHE(b'U', 2, &mut a, 2, &[2., 3.], 0.01, 1.), Ok(b'Y'));
        assert_eq!(a[0], Complex32::from_real(4.));
        assert_eq!(a[1].im, 2.);
        assert_eq!(a[2].im, 12.);
        assert_eq!(a[3], Complex32::from_real(9.));
    }
}
