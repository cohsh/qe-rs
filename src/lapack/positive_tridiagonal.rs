// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Real symmetric and complex Hermitian positive definite tridiagonal
//! factorization, solution, iterative refinement and error bounds.

#![allow(clippy::too_many_arguments, reason = "Keep LAPACK argument positions")]

use super::aux_matrix::{Region, copy_matrix};
use super::factor_ops::{MaxIndex, inverse_norm, ptcon};
use super::linear::{Outcome, lapack, leading, nonnegative, upper, width};
use super::lu::machine;
use super::triangle_solve::Factor;
use super::{ILAENV, LapackError, illegal, matrix_storage_for, storage};
use crate::blas::{self, Scalar, matrix::LSAME};
use crate::fortran::{Complex32, Complex64};
use crate::precision::Real;
use std::cell::Cell;

type R<T> = <T as Scalar>::Kind;

pub(super) trait Refine: Factor {
    const IAMAX: MaxIndex<Self::Kind>;
    fn reduce(self, original: Self, next: Self::Kind) -> Self::Kind;
    fn axpy(alpha: Self, work: &mut [Self], x: &mut [Self]) -> Outcome<()>;
    fn correct(work: &mut [Self], x: &mut [Self]) -> Outcome<()> {
        Self::axpy(Self::one(), work, x)
    }
}

macro_rules! refinements{
    (@reduce real,$f:ident,$e:ident,$d:ident)=>{$d-$f*$e};
    (@reduce complex,$f:ident,$e:ident,$d:ident)=>{$d-$f.re*$e.re-$f.im*$e.im};
    (@apply real,$axpy:ident,$alpha:ident,$w:ident,$x:ident)=>{blas::$axpy($w.len() as i32,$alpha,$w,1,$x,1)?};
    (@apply complex,$axpy:ident,$alpha:ident,$w:ident,$x:ident)=>{
        blas::$axpy($w.len() as i32,&Cell::new($alpha),Cell::from_mut($w).as_slice_of_cells(),1,Cell::from_mut($x).as_slice_of_cells(),1)?
    };
    ($t:ty,$mode:ident,$iamax:ident,$axpy:ident)=>{
        impl Refine for $t{
            const IAMAX:MaxIndex<Self::Kind>=blas::$iamax;
            fn reduce(self,e:Self,d:Self::Kind)->Self::Kind{refinements!(@reduce $mode,self,e,d)}
            fn axpy(alpha:Self,w:&mut[Self],x:&mut[Self])->Outcome<()>{
                refinements!(@apply $mode,$axpy,alpha,w,x);
                Ok(())
            }
        }
    };
}
refinements!(f32, real, ISAMAX, SAXPY);
refinements!(Complex32, complex, ISAMAX, CAXPY);
refinements!(f64, real, IDAMAX, DAXPY);
refinements!(Complex64, complex, IDAMAX, ZAXPY);

fn coefficients<T: Scalar>(n: usize, d: &[R<T>], e: &[T]) -> Outcome<()> {
    storage("d", d.len(), n)?;
    storage("e", e.len(), n.saturating_sub(1))
}

fn trf<T: Refine>(name: &[u8], N: i32, D: &mut [R<T>], E: &mut [T]) -> Outcome<i32> {
    let n = nonnegative(name, N, 1)?;
    if n == 0 {
        return Ok(0);
    }
    coefficients(n, D, E)?;
    let i4 = (n - 1) % 4;
    let blocks = (i4..n - 1).step_by(4).flat_map(|i| i..i + 4);
    for i in (0..i4).chain(blocks) {
        if D[i] <= R::<T>::ZERO {
            return Ok(i as i32 + 1);
        }
        let old = E[i];
        E[i] = old.divide_real(D[i]);
        D[i + 1] = E[i].reduce(old, D[i + 1]);
    }
    Ok(if D[n - 1] <= R::<T>::ZERO { N } else { 0 })
}

fn ts2<T: Factor>(
    _: &[u8],
    IUPLO: i32,
    N: i32,
    NRHS: i32,
    D: &[R<T>],
    E: &[T],
    B: &mut [T],
    LDB: i32,
) -> Outcome<()> {
    if N <= 0 {
        return Ok(());
    }
    if N == 1 {
        storage("d", D.len(), 1)?;
        return T::scale_stride(NRHS, B, R::<T>::ONE / D[0], LDB);
    }
    let separate = T::COMPLEX && NRHS <= 2;
    // The complex short-panel path enters J=1 before its final J test.
    let count = if separate { NRHS.max(1) } else { NRHS };
    if count <= 0 {
        return Ok(());
    }
    let n = N as usize;
    storage("d", D.len(), n)?;
    if LDB < N {
        return Err(LapackError::InsufficientStorage {
            array: "leading dimension",
            required: n,
            actual: LDB.max(0) as usize,
        });
    }
    storage("e", E.len(), n - 1)?;
    matrix_storage_for("b", N, count, LDB, B.len())?;
    for b in B.chunks_mut(LDB as usize).take(count as usize) {
        for i in 1..n {
            b[i] = b[i].minus(b[i - 1].times(E[i - 1].conjugated(IUPLO == 1)));
        }
        if separate {
            for i in 0..n {
                b[i] = b[i].divide_real(D[i]);
            }
        } else {
            b[n - 1] = b[n - 1].divide_real(D[n - 1]);
        }
        for i in (0..n - 1).rev() {
            let value = if separate {
                b[i]
            } else {
                b[i].divide_real(D[i])
            };
            b[i] = value.minus(b[i + 1].times(E[i].conjugated(IUPLO != 1)));
        }
    }
    Ok(())
}

fn dimensions(name: &[u8], N: i32, NRHS: i32, LDB: i32, first: i32) -> Outcome<usize> {
    let n = nonnegative(name, N, first)?;
    nonnegative(name, NRHS, first + 1)?;
    leading(name, LDB, N, first + 5)?;
    Ok(n)
}

fn trs<T: Factor>(
    name: &[u8],
    UPLO: u8,
    N: i32,
    NRHS: i32,
    D: &[R<T>],
    E: &[T],
    B: &mut [T],
    LDB: i32,
) -> Outcome<i32> {
    let is_upper = T::COMPLEX && upper(name, UPLO, 1)?;
    let n = dimensions(name, N, NRHS, LDB, if T::COMPLEX { 2 } else { 1 })?;
    if n == 0 || NRHS == 0 {
        return Ok(0);
    }
    coefficients(n, D, E)?;
    matrix_storage_for("b", N, NRHS, LDB, B.len())?;
    let mut routine = *b"DPTTRS";
    routine[0] = name[0];
    let nb = if NRHS == 1 {
        1
    } else {
        ILAENV(1, &routine, &[UPLO], N, NRHS, -1, -1)?.max(1)
    };
    for j in (0..NRHS).step_by(nb as usize) {
        ts2(
            name,
            i32::from(is_upper),
            N,
            nb.min(NRHS - j),
            D,
            E,
            &mut B[j as usize * LDB as usize..],
            LDB,
        )?;
    }
    Ok(0)
}

fn sv<T: Refine>(
    name: &[u8],
    N: i32,
    NRHS: i32,
    D: &mut [R<T>],
    E: &mut [T],
    B: &mut [T],
    LDB: i32,
) -> Outcome<i32> {
    dimensions(name, N, NRHS, LDB, 1)?;
    let info = trf(name, N, D, E)?;
    if info != 0 {
        return Ok(info);
    }
    trs(name, b'L', N, NRHS, D, E, B, LDB)
}

pub(super) fn new_factors(name: &[u8], fact: u8) -> Outcome<bool> {
    if LSAME(fact, b'N') {
        Ok(true)
    } else if LSAME(fact, b'F') {
        Ok(false)
    } else {
        Err(illegal(name, -1))
    }
}

pub(super) fn columns<'a, T>(
    n: usize,
    nrhs: i32,
    b: &'a [T],
    ldb: i32,
    x: &'a mut [T],
    ldx: i32,
) -> impl Iterator<Item = (usize, (&'a [T], &'a mut [T]))> {
    b.chunks(ldb as usize)
        .zip(x.chunks_mut(ldx as usize))
        .take(nrhs as usize)
        .map(move |(b, x)| (&b[..n], &mut x[..n]))
        .enumerate()
}

pub(super) fn refine_dimensions(
    name: &[u8],
    N: i32,
    NRHS: i32,
    LDB: i32,
    LDX: i32,
    first: i32,
    b_arg: i32,
) -> Outcome<usize> {
    let n = nonnegative(name, N, first)?;
    nonnegative(name, NRHS, first + 1)?;
    leading(name, LDB, N, b_arg)?;
    leading(name, LDX, N, b_arg + 2)?;
    Ok(n)
}

pub(super) fn estimates<R: Real>(
    n: usize,
    nrhs: usize,
    ferr: &mut [R],
    berr: &mut [R],
) -> Outcome<bool> {
    storage("FERR", ferr.len(), nrhs)?;
    storage("BERR", berr.len(), nrhs)?;
    if n == 0 {
        ferr[..nrhs].fill(R::ZERO);
        berr[..nrhs].fill(R::ZERO);
    }
    Ok(n > 0 && nrhs > 0)
}

// Common stopping criterion and guarded componentwise error estimates
// for the positive definite and general tridiagonal refinement routines.
pub(super) struct Bounds<T> {
    nz: T,
    eps: T,
    safe1: T,
    safe2: T,
}

impl<R: Real> Bounds<R> {
    pub(super) fn new(nz: i32) -> Self {
        let nz = R::from_f64(nz as f64);
        let eps = machine::<R>(b'E');
        let safe1 = nz * machine::<R>(b'S');
        Self {
            nz,
            eps,
            safe1,
            safe2: safe1 / eps,
        }
    }
    pub(super) fn backward<T: Refine + Scalar<Kind = R>>(
        &self,
        residual: &[T],
        weights: &[R],
    ) -> R {
        let mut s = R::ZERO;
        for (&v, &w) in residual.iter().zip(weights) {
            let ratio = if w > self.safe2 {
                v.abs1() / w
            } else {
                (v.abs1() + self.safe1) / (w + self.safe1)
            };
            s = s.max(ratio);
        }
        s
    }
    pub(super) fn repeat(&self, err: R, last: R, count: i32) -> bool {
        err > self.eps && R::from_f64(2.) * err <= last && count <= 5
    }
    pub(super) fn forward<T: Refine + Scalar<Kind = R>>(&self, residual: &[T], weights: &mut [R]) {
        for (&v, w) in residual.iter().zip(weights) {
            let value = v.abs1() + self.nz * self.eps * *w;
            *w = if *w > self.safe2 {
                value
            } else {
                value + self.safe1
            };
        }
    }
}

pub(super) fn refine_column<T: Refine>(
    bounds: &Bounds<T::Kind>,
    x: &mut [T],
    w: &mut [T],
    rw: &mut [T::Kind],
    residual: impl Fn(&[T], &mut [T], &mut [T::Kind]) -> Outcome<()>,
    solve: impl Fn(&mut [T]) -> Outcome<()>,
) -> Outcome<T::Kind> {
    let mut count = 1;
    let mut last = T::Kind::from_f64(3.);
    loop {
        residual(x, w, rw)?;
        let berr = bounds.backward(w, rw);
        if !bounds.repeat(berr, last, count) {
            bounds.forward(w, rw);
            return Ok(berr);
        }
        solve(w)?;
        T::correct(w, x)?;
        last = berr;
        count += 1;
    }
}

pub(super) fn normalize<T: Refine>(
    estimate: &mut T::Kind,
    x: &[T],
    magnitude: impl Fn(T) -> T::Kind,
) {
    let mut maximum = T::Kind::ZERO;
    for &v in x {
        maximum = maximum.max(magnitude(v));
    }
    if maximum != T::Kind::ZERO {
        *estimate /= maximum;
    }
}

fn ptrfs<T: Refine>(
    name: &[u8],
    UPLO: u8,
    N: i32,
    NRHS: i32,
    D: &[R<T>],
    E: &[T],
    DF: &[R<T>],
    EF: &[T],
    B: &[T],
    LDB: i32,
    X: &mut [T],
    LDX: i32,
    FERR: &mut [R<T>],
    BERR: &mut [R<T>],
    WORK: &mut [T],
    RWORK: &mut [R<T>],
) -> Outcome<i32> {
    let up = T::COMPLEX && upper(name, UPLO, 1)?;
    let first = if T::COMPLEX { 2 } else { 1 };
    let n = refine_dimensions(name, N, NRHS, LDB, LDX, first, first + 7)?;
    if !estimates(n, NRHS as usize, FERR, BERR)? {
        return Ok(0);
    }
    coefficients(n, D, E)?;
    coefficients(n, DF, EF)?;
    matrix_storage_for("B", N, NRHS, LDB, B.len())?;
    matrix_storage_for("X", N, NRHS, LDX, X.len())?;
    storage("WORK", WORK.len(), n)?;
    storage("RWORK", RWORK.len(), n)?;
    let w = &mut WORK[..n];
    let rw = &mut RWORK[..n];
    let bounds = Bounds::new(4);
    for (j, (b, x)) in columns(n, NRHS, B, LDB, X, LDX) {
        BERR[j] = refine_column(
            &bounds,
            x,
            w,
            rw,
            |x, w, rw| {
                for i in 0..n {
                    let mut v = b[i];
                    let mut weight = v.abs1();
                    let edge =
                        |k: usize, neighbor: usize, conj: bool, v: &mut T, weight: &mut R<T>| {
                            let product = E[k].conjugated(conj).times(x[neighbor]);
                            *v = v.minus(product);
                            *weight += if T::COMPLEX {
                                E[k].abs1() * x[neighbor].abs1()
                            } else {
                                product.abs1()
                            };
                        };
                    if i > 0 {
                        edge(i - 1, i - 1, up, &mut v, &mut weight);
                    }
                    let dx = T::from_real(D[i]).times(x[i]);
                    v = v.minus(dx);
                    weight += dx.abs1();
                    if i + 1 < n {
                        edge(i, i + 1, !up, &mut v, &mut weight);
                    }
                    w[i] = v;
                    rw[i] = weight;
                }
                Ok(())
            },
            |w| trs(name, UPLO, N, 1, DF, EF, w, N).map(|_| ()),
        )?;
        let i = (T::IAMAX)(N, rw, 1)? as usize - 1;
        let factor = rw[i];
        FERR[j] = factor * inverse_norm(T::IAMAX, N, DF, EF, rw)?;
        normalize(&mut FERR[j], x, |v| v.magnitude());
    }
    Ok(0)
}

fn ptsvx<T: Refine>(
    name: &[u8],
    FACT: u8,
    (N, NRHS): (i32, i32),
    (D, E): (&[R<T>], &[T]),
    (DF, EF): (&mut [R<T>], &mut [T]),
    (B, LDB): (&[T], i32),
    (X, LDX): (&mut [T], i32),
    RCOND: &mut R<T>,
    (FERR, BERR): (&mut [R<T>], &mut [R<T>]),
    (WORK, RWORK): (&mut [T], &mut [R<T>]),
) -> Outcome<i32> {
    let nofact = new_factors(name, FACT)?;
    let n = refine_dimensions(name, N, NRHS, LDB, LDX, 2, 9)?;
    coefficients(n, D, E)?;
    coefficients(n, DF, EF)?;
    if nofact {
        DF[..n].copy_from_slice(&D[..n]);
        let edges = n.saturating_sub(1);
        EF[..edges].copy_from_slice(&E[..edges]);
        let info = trf(name, N, DF, EF)?;
        if info != 0 {
            *RCOND = R::<T>::ZERO;
            return Ok(info);
        }
    }
    let anorm = super::norms::tridiagonal(b'1', N, D, E, None)?;
    ptcon(name, T::IAMAX, N, DF, EF, anorm, RCOND, RWORK)?;
    copy_matrix(Region::Full, N, NRHS, B, LDB, X, LDX, Some)?;
    trs(name, b'L', N, NRHS, DF, EF, X, LDX)?;
    ptrfs(
        name, b'L', N, NRHS, D, E, DF, EF, B, LDB, X, LDX, FERR, BERR, WORK, RWORK,
    )?;
    if *RCOND < machine::<R<T>>(b'E') {
        return width(N);
    }
    Ok(0)
}

// Real drivers combine the two workspaces in one array. Complex drivers
// pass the real weights separately. Preserve both public calling conventions.
pub(super) fn split_real_work<T>(n: i32, work: &mut [T]) -> (&mut [T], &mut [T]) {
    let (weights, residual) = work.split_at_mut(work.len().min(n.max(0) as usize));
    (residual, weights)
}

macro_rules! expert {
    (@work $n:ident,$w:ident) => { split_real_work($n,$w) };
    (@work $n:ident,$w:ident,$rw:ident) => { ($w,$rw) };
    (@part) => { b' ' };
    (@part $u:ident) => { $u };
    (@call $name:ident,$u:expr,[],($($arg:ident),+),($fe:ident,$be:ident),$work:ident) => {
        ptrfs(stringify!($name).as_bytes(),$u,$($arg),+,$fe,$be,$work.0,$work.1)
    };
    (@call $name:ident,$f:expr,[$cond:ident],($n:ident,$nr:ident,$d:ident,$e:ident,$df:ident,$ef:ident,$b:ident,$lb:ident,$x:ident,$lx:ident),$errors:expr,$work:ident) => {
        ptsvx(stringify!($name).as_bytes(),$f,($n,$nr),($d,$e),($df,$ef),($b,$lb),($x,$lx),$cond,$errors,$work)
    };
    ($(pub fn $name:ident([$($param:ident)?],$n:ident,$nr:ident,$d:ident,$e:ident,$df:ident:$dfrole:ident,$ef:ident:$efrole:ident,
       $b:ident,$lb:ident,$x:ident,$lx:ident,[$($cond:ident)?],$fe:ident,$be:ident,$w:ident $(,$rw:ident)?)
       { $source:literal, $t:ident })+) => {
        $(#[doc=concat!("Reference LAPACK, SRC/",$source,".")]
        pub fn $name($($param:u8,)?$n:i32,$nr:i32,$d:&[lapack!(@kind $t)],$e:&[$t],
                    $df:lapack!(@type $t,$df,$dfrole),$ef:lapack!(@type $t,$ef,$efrole),
                    $b:&[$t],$lb:i32,$x:&mut[$t],$lx:i32,$($cond:&mut lapack!(@kind $t),)?
                    $fe:&mut [lapack!(@kind $t)],$be:&mut [lapack!(@kind $t)],$w:&mut[$t]$(,$rw:&mut[lapack!(@kind $t)])?)->Outcome<i32>{
            let work=expert!(@work $n,$w$(,$rw)?);
            expert!(@call $name,expert!(@part $($param)?),[$($cond)?],($n,$nr,$d,$e,$df,$ef,$b,$lb,$x,$lx),($fe,$be),work)
        })+
    };
}

lapack! {
    pub fn SPTSV(N, NRHS, D:scales, E:out, B:out, LDB) { "sptsv.f", f32, i32, sv }
    pub fn DPTSV(N, NRHS, D:scales, E:out, B:out, LDB) { "dptsv.f", f64, i32, sv }
    pub fn CPTSV(N, NRHS, D:scales, E:out, B:out, LDB) { "cptsv.f", Complex32, i32, sv }
    pub fn ZPTSV(N, NRHS, D:scales, E:out, B:out, LDB) { "zptsv.f", Complex64, i32, sv }
    pub fn SPTTRF(N, D:scales, E:out) { "spttrf.f", f32, i32, trf }
    pub fn DPTTRF(N, D:scales, E:out) { "dpttrf.f", f64, i32, trf }
    pub fn CPTTRF(N, D:scales, E:out) { "cpttrf.f", Complex32, i32, trf }
    pub fn ZPTTRF(N, D:scales, E:out) { "zpttrf.f", Complex64, i32, trf }
    pub fn SPTTRS(N, NRHS, D:factors, E:read, B:out, LDB) { "spttrs.f", f32, i32, trs(b' ') }
    pub fn DPTTRS(N, NRHS, D:factors, E:read, B:out, LDB) { "dpttrs.f", f64, i32, trs(b' ') }
    pub fn SPTTS2(N, NRHS, D:factors, E:read, B:out, LDB) { "sptts2.f", f32, (), ts2(0) }
    pub fn DPTTS2(N, NRHS, D:factors, E:read, B:out, LDB) { "dptts2.f", f64, (), ts2(0) }

    pub fn CPTTRS(UPLO, N, NRHS, D:factors, E:read, B:out, LDB) { "cpttrs.f", Complex32, i32, trs }
    pub fn ZPTTRS(UPLO, N, NRHS, D:factors, E:read, B:out, LDB) { "zpttrs.f", Complex64, i32, trs }
    pub fn CPTTS2(IUPLO, N, NRHS, D:factors, E:read, B:out, LDB) { "cptts2.f", Complex32, (), ts2 }
    pub fn ZPTTS2(IUPLO, N, NRHS, D:factors, E:read, B:out, LDB) { "zptts2.f", Complex64, (), ts2 }

}

expert! {
    pub fn SPTRFS([], N, NRHS, D, E, DF:factors, EF:read, B, LDB, X, LDX, [], FERR, BERR, WORK) { "sptrfs.f", f32 }
    pub fn DPTRFS([], N, NRHS, D, E, DF:factors, EF:read, B, LDB, X, LDX, [], FERR, BERR, WORK) { "dptrfs.f", f64 }
    pub fn SPTSVX([FACT], N, NRHS, D, E, DF:scales, EF:out, B, LDB, X, LDX, [RCOND], FERR, BERR, WORK) { "sptsvx.f", f32 }
    pub fn DPTSVX([FACT], N, NRHS, D, E, DF:scales, EF:out, B, LDB, X, LDX, [RCOND], FERR, BERR, WORK) { "dptsvx.f", f64 }
    pub fn CPTRFS([UPLO], N, NRHS, D, E, DF:factors, EF:read, B, LDB, X, LDX, [], FERR, BERR, WORK, RWORK) { "cptrfs.f", Complex32 }
    pub fn ZPTRFS([UPLO], N, NRHS, D, E, DF:factors, EF:read, B, LDB, X, LDX, [], FERR, BERR, WORK, RWORK) { "zptrfs.f", Complex64 }
    pub fn CPTSVX([FACT], N, NRHS, D, E, DF:scales, EF:out, B, LDB, X, LDX, [RCOND], FERR, BERR, WORK, RWORK) { "cptsvx.f", Complex32 }
    pub fn ZPTSVX([FACT], N, NRHS, D, E, DF:scales, EF:out, B, LDB, X, LDX, [RCOND], FERR, BERR, WORK, RWORK) { "zptsvx.f", Complex64 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_factors_use_two_ordered_real_subtractions() {
        let mut d = [4., 2.];
        let mut e = [Complex32 { re: 2., im: -2. }];
        assert_eq!(CPTTRF(2, &mut d, &mut e), Ok(2));
        assert_eq!(e, [Complex32 { re: 0.5, im: -0.5 }]);
        assert_eq!(d, [4., 0.]);
    }
}
