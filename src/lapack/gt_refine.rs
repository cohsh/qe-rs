// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! General tridiagonal condition estimation, iterative refinement and
//! the expert solve. Each inverse operation uses the recorded GTTRF factors.

#![allow(clippy::too_many_arguments, reason = "Keep the LAPACK interfaces")]

use super::aux_matrix::{Region, copy_matrix};
use super::estimates::{Estimate, estimate};
use super::linear::{Outcome, lapack, nonnegative, operation, width};
use super::lu::machine;
use super::positive_tridiagonal::{
    Bounds, estimates, normalize, refine_column, refine_dimensions, split_real_work,
};
use super::positive_tridiagonal::{columns, new_factors};
use super::triangle_solve::adjoint;
use super::tridiagonal::{diagonals, gttrf, gttrs, lagtm};
use super::{illegal, matrix_storage_for, storage};
use crate::blas::{Scalar, matrix::LSAME};
use crate::fortran::{Complex32, Complex64};
use crate::precision::Real;

type R<T> = <T as Scalar>::Kind;
pub(super) type Rhs<'a, T> = (&'a [T], i32);
pub(super) type Solution<'a, T> = (&'a mut [T], i32);

#[derive(Clone, Copy)]
struct Matrix<'a, T> {
    dl: &'a [T],
    d: &'a [T],
    du: &'a [T],
}
#[derive(Clone, Copy)]
struct Factors<'a, T> {
    matrix: Matrix<'a, T>,
    du2: &'a [T],
    ipiv: &'a [i32],
}

impl<T: Estimate> Factors<'_, T> {
    fn solve(
        self,
        name: &[u8],
        trans: u8,
        n: i32,
        nrhs: i32,
        x: &mut [T],
        ldx: i32,
    ) -> Outcome<()> {
        let a = self.matrix;
        let mut routine = *b"DGTTRS";
        routine[0] = name[0];
        gttrs(
            &routine, trans, n, nrhs, a.dl, a.d, a.du, self.du2, self.ipiv, x, ldx,
        )?;
        Ok(())
    }

    fn condition(
        self,
        name: &[u8],
        norm: u8,
        N: i32,
        anorm: R<T>,
        rcond: &mut R<T>,
        work: &mut [T],
        signs: &mut [i32],
    ) -> Outcome<i32> {
        let one = norm == b'1' || LSAME(norm, b'O');
        if !one && !LSAME(norm, b'I') {
            return Err(illegal(name, -1));
        }
        let n = nonnegative(name, N, 2)?;
        if anorm < R::<T>::ZERO {
            return Err(illegal(name, -8));
        }
        condition_estimate(
            n,
            anorm,
            rcond,
            work,
            signs,
            || {
                storage("D", self.matrix.d.len(), n)?;
                Ok(self.matrix.d[..n].contains(&T::default()))
            },
            |kase, x| {
                let trans = if (kase == 1) == one {
                    b'N'
                } else {
                    adjoint::<T>()
                };
                self.solve(name, trans, N, 1, x, N)
            },
        )
    }
}

pub(super) fn condition_estimate<T: Estimate>(
    n: usize,
    anorm: R<T>,
    rcond: &mut R<T>,
    work: &mut [T],
    signs: &mut [i32],
    singular: impl FnOnce() -> Outcome<bool>,
    apply: impl FnMut(i32, &mut [T]) -> Outcome<()>,
) -> Outcome<i32> {
    *rcond = R::<T>::ZERO;
    if n == 0 {
        *rcond = R::<T>::ONE;
        return Ok(0);
    }
    if anorm == R::<T>::ZERO {
        return Ok(0);
    }
    if singular()? {
        return Ok(0);
    }
    let inverse = estimate(n, work, signs, apply)?;
    if inverse != R::<T>::ZERO {
        *rcond = (R::<T>::ONE / inverse) / anorm;
    }
    Ok(0)
}

pub(super) struct Scratch<'a, T: Scalar> {
    pub(super) work: &'a mut [T],
    pub(super) weights: &'a mut [R<T>],
    pub(super) signs: &'a mut [i32],
}
impl<'a, T: Scalar> Scratch<'a, T> {
    pub(super) fn checked(self, n: usize) -> Outcome<Self> {
        storage("WORK", self.work.len(), 2 * n)?;
        storage("weights", self.weights.len(), n)?;
        Ok(Self {
            weights: &mut self.weights[..n],
            ..self
        })
    }
}
pub(super) trait Auxiliary<T: Estimate> {
    fn split_work<'a>(&'a mut self, n: i32, work: &'a mut [T]) -> Scratch<'a, T>;
    fn signs(&mut self) -> &mut [i32];
}
impl<T: Estimate + Real + Scalar<Kind = T>> Auxiliary<T> for [i32] {
    fn split_work<'a>(&'a mut self, n: i32, work: &'a mut [T]) -> Scratch<'a, T> {
        let (work, weights) = split_real_work(n, work);
        Scratch {
            work,
            weights,
            signs: self,
        }
    }
    fn signs(&mut self) -> &mut [i32] {
        self
    }
}
macro_rules! auxiliary {
    ($r:ty,$t:ty) => {
        impl Auxiliary<$t> for [$r] {
            fn split_work<'a>(&'a mut self, _: i32, work: &'a mut [$t]) -> Scratch<'a, $t> {
                Scratch {
                    work,
                    weights: self,
                    signs: &mut [],
                }
            }
            fn signs(&mut self) -> &mut [i32] {
                &mut []
            }
        }
    };
}
auxiliary!(f32, Complex32);
auxiliary!(f64, Complex64);

fn refine<T: Estimate>(
    name: &[u8],
    TRANS: u8,
    N: i32,
    NRHS: i32,
    a: Matrix<'_, T>,
    f: Factors<'_, T>,
    b: Rhs<'_, T>,
    x: Solution<'_, T>,
    ferr: &mut [R<T>],
    berr: &mut [R<T>],
    scratch: Scratch<'_, T>,
) -> Outcome<i32> {
    let normal = operation(name, TRANS, 1)? == b'N';
    let (B, LDB) = b;
    let (X, LDX) = x;
    let n = refine_dimensions(name, N, NRHS, LDB, LDX, 2, 13)?;
    if !estimates(n, NRHS as usize, ferr, berr)? {
        return Ok(0);
    }
    diagonals(n, a.dl, a.d, a.du)?;
    let (dl, du) = if normal { (a.dl, a.du) } else { (a.du, a.dl) };
    let term = |v: T, x: T| {
        if T::COMPLEX {
            v.abs1() * x.abs1()
        } else {
            v.times(x).abs1()
        }
    };

    weighted_refinement(
        N,
        NRHS,
        4,
        (B, LDB),
        (X, LDX),
        ferr,
        berr,
        scratch,
        |b, x, w, rw| {
            w.copy_from_slice(b);
            lagtm(
                name,
                TRANS,
                N,
                1,
                -R::<T>::ONE,
                a.dl,
                a.d,
                a.du,
                x,
                LDX,
                R::<T>::ONE,
                w,
                N,
            )?;
            for i in 0..n {
                let mut weight = b[i].abs1();
                if i > 0 {
                    weight += term(dl[i - 1], x[i - 1]);
                }
                weight += term(a.d[i], x[i]);
                if i + 1 < n {
                    weight += term(du[i], x[i + 1]);
                }
                rw[i] = weight;
            }
            Ok(())
        },
        |role, w| f.solve(name, solve_op::<T>(TRANS, role), N, 1, w, N),
    )
}

pub(super) fn weighted_error<T: Estimate>(
    work: &mut [T],
    signs: &mut [i32],
    weights: &[R<T>],
    x: &[T],
    solve: impl Fn(i32, &mut [T]) -> Outcome<()>,
) -> Outcome<R<T>> {
    let n = x.len();
    let mut result = estimate(n, work, signs, |kase, w| {
        if kase == 1 {
            solve(1, w)?;
        }
        for (v, &weight) in w.iter_mut().zip(weights.iter()) {
            *v = T::from_real(weight).times(*v);
        }
        if kase != 1 {
            solve(2, w)?;
        }
        Ok(())
    })?;
    normalize(&mut result, x, |v| v.abs1());
    Ok(result)
}

pub(super) fn solve_op<T: Estimate>(trans: u8, role: i32) -> u8 {
    if role == 0 {
        return trans;
    }
    if LSAME(trans, b'N') == (role == 1) {
        adjoint::<T>()
    } else {
        b'N'
    }
}

pub(super) fn weighted_refinement<T: Estimate>(
    N: i32,
    NRHS: i32,
    nz: i32,
    (B, LDB): Rhs<'_, T>,
    (X, LDX): Solution<'_, T>,
    ferr: &mut [R<T>],
    berr: &mut [R<T>],
    scratch: Scratch<'_, T>,
    residual: impl Fn(&[T], &[T], &mut [T], &mut [R<T>]) -> Outcome<()>,
    solve: impl Fn(i32, &mut [T]) -> Outcome<()>,
) -> Outcome<i32> {
    let n = N as usize;
    let bounds = Bounds::new(nz);
    matrix_storage_for("B", N, NRHS, LDB, B.len())?;
    matrix_storage_for("X", N, NRHS, LDX, X.len())?;
    let Scratch {
        work,
        weights,
        signs,
    } = scratch.checked(n)?;

    for (j, (b, x)) in columns(n, NRHS, B, LDB, X, LDX) {
        berr[j] = refine_column(
            &bounds,
            x,
            &mut work[..n],
            weights,
            |x, w, rw| residual(b, x, w, rw),
            |w| solve(0, w),
        )?;
        ferr[j] = weighted_error(work, signs, weights, x, &solve)?;
    }
    Ok(0)
}

fn expert<T: Estimate, U: Auxiliary<T> + ?Sized>(
    name: &[u8],
    fact: u8,
    trans: u8,
    n: i32,
    nrhs: i32,
    a: Matrix<'_, T>,
    factors: (&mut [T], &mut [T], &mut [T], &mut [T], &mut [i32]),
    b: Rhs<'_, T>,
    x: Solution<'_, T>,
    rcond: &mut R<T>,
    ferr: &mut [R<T>],
    berr: &mut [R<T>],
    work: &mut [T],
    aux: &mut U,
) -> Outcome<i32> {
    let nofact = new_factors(name, fact)?;
    let normal = operation(name, trans, 2)? == b'N';
    let count = refine_dimensions(name, n, nrhs, b.1, x.1, 3, 14)?;
    diagonals(count, a.dl, a.d, a.du)?;
    let (dl, d, du, du2, ipiv) = factors;
    if nofact {
        diagonals(count, dl, d, du)?;
        d[..count].copy_from_slice(&a.d[..count]);
        let edges = count.saturating_sub(1);
        dl[..edges].copy_from_slice(&a.dl[..edges]);
        du[..edges].copy_from_slice(&a.du[..edges]);
        let info = gttrf(name, n, dl, d, du, du2, ipiv)?;
        if info != 0 {
            *rcond = R::<T>::ZERO;
            return Ok(info);
        }
    }
    let f = Factors {
        matrix: Matrix { dl, d, du },
        du2,
        ipiv,
    };
    let norm = if normal { b'1' } else { b'I' };
    let anorm = super::norms::tridiagonal(norm, n, a.d, a.dl, Some(a.du))?;
    f.condition(name, norm, n, anorm, rcond, work, aux.signs())?;
    copy_matrix(Region::Full, n, nrhs, b.0, b.1, x.0, x.1, Some)?;
    f.solve(name, trans, n, nrhs, x.0, x.1)?;
    refine(
        name,
        trans,
        n,
        nrhs,
        a,
        f,
        b,
        x,
        ferr,
        berr,
        aux.split_work(n, work),
    )?;
    if *rcond < machine::<R<T>>(b'E') {
        return width(n);
    }
    Ok(0)
}

macro_rules! condition {
    (@signs) => { &mut [] };
    (@signs $i:ident) => { $i };
    ($(pub fn $name:ident($norm:ident,$n:ident,$dl:ident,$d:ident,$du:ident,$du2:ident,$p:ident,
       $a:ident,$r:ident,$w:ident $(,$i:ident)?) { $source:literal,$t:ident })+) => {
        $(#[doc=concat!("Reference LAPACK, SRC/",$source,".")]
        pub fn $name($norm:u8,$n:i32,$dl:&[$t],$d:&[$t],$du:&[$t],$du2:&[$t],$p:&[i32],
            $a:lapack!(@kind $t),$r:&mut lapack!(@kind $t),$w:&mut[$t]$(,$i:&mut[i32])?)->Outcome<i32>{
            let f=Factors{matrix:Matrix{dl:$dl,d:$d,du:$du},du2:$du2,ipiv:$p};
            f.condition(stringify!($name).as_bytes(),$norm,$n,$a,$r,$w,condition!(@signs $($i)?))
        })+
    };
}
condition! {
    pub fn SGTCON(NORM,N,DL,D,DU,DU2,IPIV,ANORM,RCOND,WORK,IWORK) { "sgtcon.f",f32 }
    pub fn DGTCON(NORM,N,DL,D,DU,DU2,IPIV,ANORM,RCOND,WORK,IWORK) { "dgtcon.f",f64 }
    pub fn CGTCON(NORM,N,DL,D,DU,DU2,IPIV,ANORM,RCOND,WORK) { "cgtcon.f",Complex32 }
    pub fn ZGTCON(NORM,N,DL,D,DU,DU2,IPIV,ANORM,RCOND,WORK) { "zgtcon.f",Complex64 }
}

macro_rules! drivers{
    (@slice $t:ty,read) => { &[$t] };
    (@slice $t:ty,write) => { &mut[$t] };
    (@run $name:ident, $a:expr,($dl:ident,$d:ident,$du:ident,$du2:ident,$p:ident),[],[],
        ($trans:ident,$n:ident,$nr:ident),$b:expr,$x:expr,$fe:ident,$be:ident,$w:ident,$extra:ident) => {{
        let f=Factors{matrix:Matrix{dl:$dl,d:$d,du:$du},du2:$du2,ipiv:$p};
        refine(stringify!($name).as_bytes(),$trans,$n,$nr,$a,f,$b,$x,$fe,$be,$extra.split_work($n,$w))
    }};
    (@run $name:ident, $a:expr,$factors:expr,[$fact:ident],[$cond:ident],
        ($trans:ident,$n:ident,$nr:ident),$b:expr,$x:expr,$fe:ident,$be:ident,$w:ident,$extra:ident) => {
        expert(stringify!($name).as_bytes(),$fact,$trans,$n,$nr,$a,$factors,$b,$x,$cond,$fe,$be,$w,$extra)
    };
    ($(pub fn $name:ident([$($fact:ident)?],$tr:ident,$n:ident,$nr:ident,$dl:ident,$d:ident,$du:ident,
        $lf:ident,$df:ident,$uf:ident,$u2:ident,$p:ident,$b:ident,$lb:ident,$x:ident,$lx:ident,
        [$($cond:ident)?],$fe:ident,$be:ident,$w:ident,$extra:ident) { $source:literal,$t:ident,$mode:ident,$aux:ty })+) => {
        $(#[doc=concat!("Reference LAPACK, SRC/",$source,".")]
        pub fn $name($($fact:u8,)?$tr:u8,$n:i32,$nr:i32,$dl:&[$t],$d:&[$t],$du:&[$t],
            $lf:drivers!(@slice $t,$mode),$df:drivers!(@slice $t,$mode),$uf:drivers!(@slice $t,$mode),
            $u2:drivers!(@slice $t,$mode),$p:drivers!(@slice i32,$mode),$b:&[$t],$lb:i32,$x:&mut[$t],$lx:i32,
            $($cond:&mut lapack!(@kind $t),)?$fe:&mut[lapack!(@kind $t)],$be:&mut[lapack!(@kind $t)],
            $w:&mut[$t],$extra:&mut[$aux])->Outcome<i32>{
            drivers!(@run $name,Matrix{dl:$dl,d:$d,du:$du},($lf,$df,$uf,$u2,$p),[$($fact)?],[$($cond)?],
                ($tr,$n,$nr),($b,$lb),($x,$lx),$fe,$be,$w,$extra)
        })+
    };
}
drivers! {
    pub fn SGTRFS([],TRANS,N,NRHS,DL,D,DU,DLF,DF,DUF,DU2,IPIV,B,LDB,X,LDX,[],FERR,BERR,WORK,IWORK) { "sgtrfs.f",f32,read,i32 }
    pub fn SGTSVX([FACT],TRANS,N,NRHS,DL,D,DU,DLF,DF,DUF,DU2,IPIV,B,LDB,X,LDX,[RCOND],FERR,BERR,WORK,IWORK) { "sgtsvx.f",f32,write,i32 }
    pub fn CGTRFS([],TRANS,N,NRHS,DL,D,DU,DLF,DF,DUF,DU2,IPIV,B,LDB,X,LDX,[],FERR,BERR,WORK,RWORK) { "cgtrfs.f",Complex32,read,f32 }
    pub fn CGTSVX([FACT],TRANS,N,NRHS,DL,D,DU,DLF,DF,DUF,DU2,IPIV,B,LDB,X,LDX,[RCOND],FERR,BERR,WORK,RWORK) { "cgtsvx.f",Complex32,write,f32 }
    pub fn DGTRFS([],TRANS,N,NRHS,DL,D,DU,DLF,DF,DUF,DU2,IPIV,B,LDB,X,LDX,[],FERR,BERR,WORK,IWORK) { "dgtrfs.f",f64,read,i32 }
    pub fn DGTSVX([FACT],TRANS,N,NRHS,DL,D,DU,DLF,DF,DUF,DU2,IPIV,B,LDB,X,LDX,[RCOND],FERR,BERR,WORK,IWORK) { "dgtsvx.f",f64,write,i32 }
    pub fn ZGTRFS([],TRANS,N,NRHS,DL,D,DU,DLF,DF,DUF,DU2,IPIV,B,LDB,X,LDX,[],FERR,BERR,WORK,RWORK) { "zgtrfs.f",Complex64,read,f64 }
    pub fn ZGTSVX([FACT],TRANS,N,NRHS,DL,D,DU,DLF,DF,DUF,DU2,IPIV,B,LDB,X,LDX,[RCOND],FERR,BERR,WORK,RWORK) { "zgtsvx.f",Complex64,write,f64 }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn singular_factor_returns_before_the_estimator_reads_workspace() {
        let mut rcond = 9.;
        assert_eq!(
            DGTCON(
                b'I',
                2,
                &[],
                &[1., 0.],
                &[],
                &[],
                &[],
                1.,
                &mut rcond,
                &mut [],
                &mut []
            ),
            Ok(0)
        );
        assert_eq!(rcond, 0.);
    }
}
