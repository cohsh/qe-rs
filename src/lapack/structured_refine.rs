// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Equilibrated error weights and inverse estimates for symmetric and
//! Hermitian systems. Dense and packed indefinite expert drivers share
//! their factorization, solve and refinement routines. The dense driver
//! supports the original nonblocked factorization path and workspace queries.

#![allow(clippy::too_many_arguments, reason = "Keep LAPACK calling conventions")]

use super::aux_matrix::{Region, copy_matrix};
use super::estimates::Estimate;
use super::gt_refine::{
    Auxiliary, Rhs, Scratch, Solution, condition_estimate, weighted_refinement,
};
use super::indefinite::{self, Pivoted, View};
use super::linear::{Outcome, Triangle, lapack, leading, upper, width};
use super::lu::machine;
use super::norms::stored_dense;
use super::positive_tridiagonal::{estimates, new_factors};
use super::storage_norms::{Stored, packed, packed_size};
use super::{ILAENV, LapackError, illegal, storage, triangle_solve};
use crate::blas::Scalar;
use crate::fortran::{Complex32, Complex64};
use crate::precision::Real;

type R<T> = <T as Scalar>::Kind;
pub(super) type ErrorPair<'a, T> = (&'a mut [R<T>], &'a mut [R<T>]);

fn condition<T: Pivoted + Estimate>(
    name: &[u8],
    UPLO: u8,
    N: i32,
    A: &[T],
    form: Triangle,
    IPIV: &[i32],
    ANORM: R<T>,
    RCOND: &mut R<T>,
    WORK: &mut [T],
    IWORK: &mut [i32],
) -> Outcome<i32> {
    let view = View::new(name, UPLO, N, form)?;
    if ANORM < R::<T>::ZERO {
        return Err(illegal(
            name,
            if matches!(form, Triangle::Packed) {
                -5
            } else {
                -6
            },
        ));
    }
    condition_estimate(
        view.n,
        ANORM,
        RCOND,
        WORK,
        IWORK,
        || Ok(view.singular(A, IPIV)? != 0),
        |_, x| view.solve(1, A, IPIV, x, view.n).map(|_| ()),
    )
}

// Both triangles add |A(i,k)|*|X(k)| to row i and accumulate the mirrored
// contribution separately. Hermitian diagonal entries use the real part.
fn weights<T: Pivoted>(view: View, a: &[T], b: &[T], x: &[T], work: &mut [R<T>]) {
    for (entry, &value) in work.iter_mut().zip(b) {
        *entry = value.abs1();
    }
    let kd = if let Triangle::Band(k, _) = view.form {
        k as usize
    } else {
        view.n - 1
    };
    for k in 0..view.n {
        let mut sum = R::<T>::ZERO;
        let xk = x[k].abs1();
        let diagonal = a[view.at(k, k)].real().abs() * xk;
        let indices = if view.upper {
            k.saturating_sub(kd)..k
        } else {
            k + 1..view.n.min(k + kd + 1)
        };
        if !view.upper {
            work[k] += diagonal;
        }
        for i in indices {
            let term = a[view.at(i, k)].abs1();
            work[i] += term * xk;
            sum += term * x[i].abs1();
        }
        if view.upper {
            work[k] += diagonal;
        }
        work[k] += sum;
    }
}

#[derive(Clone, Copy)]
struct Pair {
    original: View,
    factors: View,
}

impl Pair {
    fn checked(
        name: &[u8],
        uplo: u8,
        n: i32,
        nrhs: i32,
        a: Triangle,
        af: Triangle,
        ldb: i32,
        ldx: i32,
        pivoted: bool,
        expert: bool,
    ) -> Outcome<Self> {
        let order = if expert { 3 } else { 2 };
        let upper = upper(name, uplo, order - 1)?;
        let (size, rhs) = a.system_shape(name, n, nrhs, order)?;
        af.check(name, n, rhs + 4)?;
        let input = rhs + if matches!(a, Triangle::Packed) { 4 } else { 6 } + i32::from(pivoted);
        leading(name, ldb, n, input)?;
        leading(name, ldx, n, input + 2)?;
        let view = |form| View {
            n: size,
            upper,
            form,
        };
        Ok(Self {
            original: view(a),
            factors: view(af),
        })
    }

    fn refine<T: Estimate + Pivoted>(
        self,
        name: &[u8],
        NRHS: i32,
        A: &[T],
        AF: &[T],
        ipiv: Option<&[i32]>,
        B: Rhs<'_, T>,
        X: Solution<'_, T>,
        (FERR, BERR): ErrorPair<'_, T>,
        scratch: Scratch<'_, T>,
    ) -> Outcome<i32> {
        let view = self.original;
        let n = view.n as i32;
        if !estimates(view.n, NRHS as usize, FERR, BERR)? {
            return Ok(0);
        }
        view.form.extent(n, A.len())?;
        self.factors.form.extent(n, AF.len())?;
        let mut nz = width(n)?;
        if let Triangle::Band(kd, _) = view.form {
            let row = width(kd)?
                .checked_mul(2)
                .ok_or(LapackError::IntegerOverflow)?;
            nz = nz.min(row);
        }
        weighted_refinement(
            n,
            NRHS,
            nz,
            B,
            X,
            FERR,
            BERR,
            scratch,
            |b, x, w, rw| {
                w.copy_from_slice(b);
                T::product(view.form, view.part(), A, x, T::one(), w)?;
                weights(view, A, b, x, rw);
                Ok(())
            },
            |_, w| {
                if let Some(pivots) = ipiv {
                    self.factors.solve(1, AF, pivots, w, view.n)?;
                } else {
                    triangle_solve::solve(
                        name,
                        view.part(),
                        None,
                        n,
                        1,
                        self.factors.form,
                        AF,
                        w,
                        n,
                    )?;
                }
                Ok(())
            },
        )
    }
}

fn expert<T: Estimate + Pivoted, U: Auxiliary<T> + ?Sized>(
    name: &[u8],
    fact: u8,
    uplo: u8,
    n: i32,
    nrhs: i32,
    (a, form): (&[T], Triangle),
    (af, target): (&mut [T], Triangle),
    ipiv: &mut [i32],
    b: Rhs<'_, T>,
    x: Solution<'_, T>,
    rcond: &mut R<T>,
    errors: ErrorPair<'_, T>,
    work: &mut [T],
    lwork: Option<i32>,
    aux: &mut U,
) -> Outcome<i32> {
    let nofact = new_factors(name, fact)?;
    let matrices = Pair::checked(name, uplo, n, nrhs, form, target, b.1, x.1, true, true)?;
    let mut routine = if T::COMPLEX { *b"ZHETRF" } else { *b"DSYTRF" };
    routine[0] = name[0];
    let mut optimal = 0;
    if let Some(size) = lwork {
        let minimum = n
            .checked_mul(if T::COMPLEX { 2 } else { 3 })
            .ok_or(LapackError::IntegerOverflow)?
            .max(1);
        if size < minimum && size != -1 {
            return Err(illegal(name, -18));
        }
        optimal = minimum;
        if nofact {
            let nb = ILAENV(1, &routine, &[uplo], n, -1, -1, -1)?;
            optimal = optimal.max(n.checked_mul(nb).ok_or(LapackError::IntegerOverflow)?);
        }
        storage("WORK", work.len(), 1)?;
        work[0] = T::from_real(R::<T>::from_f64(optimal as f64));
        if size == -1 {
            return Ok(0);
        }
    }
    form.extent(n, a.len())?;
    target.extent(n, af.len())?;
    if nofact {
        let info = match (form, target, lwork) {
            (Triangle::Dense(ld), Triangle::Dense(ldf), Some(size)) => {
                copy_matrix(Region::triangle(uplo), n, n, a, ld, af, ldf, Some)?;
                indefinite::trf(&routine, uplo, n, af, ldf, ipiv, work, size)?
            }
            (Triangle::Packed, Triangle::Packed, None) => {
                let len = packed_size(n)?;
                af[..len].copy_from_slice(&a[..len]);
                matrices.factors.factor(af, ipiv)?
            }
            _ => unreachable!(),
        };
        if info != 0 {
            *rcond = R::<T>::ZERO;
            return Ok(info);
        }
    }
    let weights = aux.split_work(n, work).weights;
    let anorm = match form {
        Triangle::Dense(ld) => stored_dense(b'I', uplo, n, a, ld, weights, T::COMPLEX)?,
        Triangle::Packed => packed(
            b'I',
            uplo,
            n,
            a,
            weights,
            if T::COMPLEX {
                Stored::Hermitian
            } else {
                Stored::Symmetric
            },
        )?,
        Triangle::Band(..) => unreachable!(),
    };
    condition(
        name,
        uplo,
        n,
        af,
        target,
        ipiv,
        anorm,
        rcond,
        work,
        aux.signs(),
    )?;
    copy_matrix(Region::Full, n, nrhs, b.0, b.1, x.0, x.1, Some)?;
    matrices
        .factors
        .solve(nrhs as usize, af, ipiv, x.0, x.1 as usize)?;
    matrices.refine(
        name,
        nrhs,
        a,
        af,
        Some(ipiv),
        b,
        x,
        errors,
        aux.split_work(n, work),
    )?;
    if lwork.is_some() {
        work[0] = T::from_real(R::<T>::from_f64(optimal as f64));
    }
    if *rcond < machine::<R<T>>(b'E') {
        return width(n);
    }
    Ok(0)
}

macro_rules! layout {
    ([],[]) => {
        Triangle::Packed
    };
    ([],[$ld:ident]) => {
        Triangle::Dense($ld)
    };
    ([$k:ident],[$ld:ident]) => {
        Triangle::Band($k, $ld)
    };
    (@option []) => {
        None
    };
    (@option [$value:ident]) => {
        Some($value)
    };
    (@signs []) => {
        &mut []
    };
    (@signs [$i:ident]) => {
        $i
    };
}
macro_rules! conditions {
    ($(pub fn $name:ident($u:ident,$n:ident,$a:ident,[$($ld:ident)?],$p:ident,$an:ident,$r:ident,$w:ident,[$($i:ident)?]){$source:literal,$t:ident})+) => {
        $(#[doc=concat!("Reference LAPACK, SRC/",$source,".")]
        pub fn $name($u:u8,$n:i32,$a:&[$t],$($ld:i32,)? $p:&[i32],$an:lapack!(@kind $t),$r:&mut lapack!(@kind $t),
                     $w:&mut[$t]$(,$i:&mut[i32])?)->Outcome<i32>{
            condition(stringify!($name).as_bytes(),$u,$n,$a,layout!([],[$($ld)?]),$p,$an,$r,$w,layout!(@signs [$($i)?]))
        })+
    };
}
// Every RFS variant ends with the right-hand side, solution, error arrays
// and workspaces. Only the triangular error-only entries read X immutably.
macro_rules! refine_signature {
    ($name:ident,$source:literal,$kind:ident,$extra:ty,$n:ident,($($head:tt)*),($($mut:tt)?),
     [$b:ident,$lb:ident,$x:ident,$lx:ident,$fe:ident,$be:ident,$w:ident,$aux:ident],
     |$id:ident,$rhs:ident,$sol:ident,$errors:ident,$scratch:ident|$body:block) => {
        #[doc=concat!("Reference LAPACK, SRC/",$source,".")]
        pub fn $name($($head)*,$b:&[$kind],$lb:i32,$x:& $($mut)? [$kind],$lx:i32,
                     $fe:&mut[lapack!(@kind $kind)],$be:&mut[lapack!(@kind $kind)],
                     $w:&mut[$kind],$aux:&mut[$extra])->Outcome<i32>{
            let $id=stringify!($name).as_bytes();
            let ($rhs,$sol,$errors)=(($b,$lb),($x,$lx),($fe,$be));
            let $scratch=$aux.split_work($n,$w);
            $body
        }
    };
}
pub(super) use {layout, refine_signature};

macro_rules! refinements {
    ($(pub fn $name:ident($u:ident,$n:ident,[$($kd:ident)?],$nr:ident,$a:ident,[$($ld:ident)?],
        $f:ident,[$($lf:ident)?],[$($p:ident)?],$($tail:ident),+)
       {$source:literal,$t:ident,$r:ty})+) => {
        $(refine_signature!($name,$source,$t,$r,$n,
            ($u:u8,$n:i32,$($kd:i32,)?$nr:i32,$a:&[$t],$($ld:i32,)?$f:&[$t]$(,$lf:i32)?$(,$p:&[i32])?),
            (mut),[$($tail),+],|name,b,x,error,work|{
                let ipiv:Option<&[i32]>=layout!(@option [$($p)?]);
                let matrices=Pair::checked(name,$u,$n,$nr,layout!([$($kd)?],[$($ld)?]),layout!([$($kd)?],[$($lf)?]),
                    b.1,x.1,ipiv.is_some(),false)?;
                matrices.refine(name,$nr,$a,$f,ipiv,b,x,error,work)
            });)+
    };
}
macro_rules! drivers {
    ($(pub fn $name:ident($fact:ident,$u:ident,$n:ident,$nr:ident,$a:ident,[$($ld:ident)?],
        $f:ident,[$($lf:ident)?],$p:ident,$b:ident,$lb:ident,$x:ident,$lx:ident,$rcond:ident,$fe:ident,$be:ident,
        $w:ident,[$($size:ident)?],$aux:ident){$source:literal,$t:ident,$r:ty})+) => {
        $(#[doc=concat!("Reference LAPACK, SRC/",$source,".")]
        pub fn $name($fact:u8,$u:u8,$n:i32,$nr:i32,$a:&[$t],$($ld:i32,)?$f:&mut[$t],$($lf:i32,)?$p:&mut[i32],
                     $b:&[$t],$lb:i32,$x:&mut[$t],$lx:i32,$rcond:&mut lapack!(@kind $t),$fe:&mut[lapack!(@kind $t)],
                     $be:&mut[lapack!(@kind $t)],$w:&mut[$t],$($size:i32,)?$aux:&mut[$r])->Outcome<i32>{
            expert(stringify!($name).as_bytes(),$fact,$u,$n,$nr,($a,layout!([],[$($ld)?])),
                   ($f,layout!([],[$($lf)?])),$p,($b,$lb),($x,$lx),$rcond,($fe,$be),$w,layout!(@option [$($size)?]),$aux)
        })+
    };
}

conditions! {
    pub fn SSYCON(UPLO,N,A,[LDA],IPIV,ANORM,RCOND,WORK,[IWORK]) { "ssycon.f",f32 }
    pub fn SSPCON(UPLO,N,AP,[],IPIV,ANORM,RCOND,WORK,[IWORK]) { "sspcon.f",f32 }
    pub fn DSYCON(UPLO,N,A,[LDA],IPIV,ANORM,RCOND,WORK,[IWORK]) { "dsycon.f",f64 }
    pub fn DSPCON(UPLO,N,AP,[],IPIV,ANORM,RCOND,WORK,[IWORK]) { "dspcon.f",f64 }
    pub fn CHECON(UPLO,N,A,[LDA],IPIV,ANORM,RCOND,WORK,[]) { "checon.f",Complex32 }
    pub fn CHPCON(UPLO,N,AP,[],IPIV,ANORM,RCOND,WORK,[]) { "chpcon.f",Complex32 }
    pub fn ZHECON(UPLO,N,A,[LDA],IPIV,ANORM,RCOND,WORK,[]) { "zhecon.f",Complex64 }
    pub fn ZHPCON(UPLO,N,AP,[],IPIV,ANORM,RCOND,WORK,[]) { "zhpcon.f",Complex64 }
}

refinements! {
    pub fn SSYRFS(UPLO,N,[],NRHS,A,[LDA],AF,[LDAF],[IPIV],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "ssyrfs.f",f32,i32 }
    pub fn SSPRFS(UPLO,N,[],NRHS,AP,[],AFP,[],[IPIV],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "ssprfs.f",f32,i32 }
    pub fn SPORFS(UPLO,N,[],NRHS,A,[LDA],AF,[LDAF],[],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "sporfs.f",f32,i32 }
    pub fn SPPRFS(UPLO,N,[],NRHS,AP,[],AFP,[],[],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "spprfs.f",f32,i32 }
    pub fn SPBRFS(UPLO,N,[KD],NRHS,AB,[LDAB],AFB,[LDAFB],[],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "spbrfs.f",f32,i32 }
    pub fn DSYRFS(UPLO,N,[],NRHS,A,[LDA],AF,[LDAF],[IPIV],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "dsyrfs.f",f64,i32 }
    pub fn DSPRFS(UPLO,N,[],NRHS,AP,[],AFP,[],[IPIV],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "dsprfs.f",f64,i32 }
    pub fn DPORFS(UPLO,N,[],NRHS,A,[LDA],AF,[LDAF],[],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "dporfs.f",f64,i32 }
    pub fn DPPRFS(UPLO,N,[],NRHS,AP,[],AFP,[],[],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "dpprfs.f",f64,i32 }
    pub fn DPBRFS(UPLO,N,[KD],NRHS,AB,[LDAB],AFB,[LDAFB],[],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "dpbrfs.f",f64,i32 }
    pub fn CHERFS(UPLO,N,[],NRHS,A,[LDA],AF,[LDAF],[IPIV],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "cherfs.f",Complex32,f32 }
    pub fn CHPRFS(UPLO,N,[],NRHS,AP,[],AFP,[],[IPIV],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "chprfs.f",Complex32,f32 }
    pub fn CPORFS(UPLO,N,[],NRHS,A,[LDA],AF,[LDAF],[],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "cporfs.f",Complex32,f32 }
    pub fn CPPRFS(UPLO,N,[],NRHS,AP,[],AFP,[],[],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "cpprfs.f",Complex32,f32 }
    pub fn CPBRFS(UPLO,N,[KD],NRHS,AB,[LDAB],AFB,[LDAFB],[],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "cpbrfs.f",Complex32,f32 }
    pub fn ZHERFS(UPLO,N,[],NRHS,A,[LDA],AF,[LDAF],[IPIV],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "zherfs.f",Complex64,f64 }
    pub fn ZHPRFS(UPLO,N,[],NRHS,AP,[],AFP,[],[IPIV],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "zhprfs.f",Complex64,f64 }
    pub fn ZPORFS(UPLO,N,[],NRHS,A,[LDA],AF,[LDAF],[],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "zporfs.f",Complex64,f64 }
    pub fn ZPPRFS(UPLO,N,[],NRHS,AP,[],AFP,[],[],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "zpprfs.f",Complex64,f64 }
    pub fn ZPBRFS(UPLO,N,[KD],NRHS,AB,[LDAB],AFB,[LDAFB],[],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "zpbrfs.f",Complex64,f64 }
}

drivers! {
    pub fn SSYSVX(FACT,UPLO,N,NRHS,A,[LDA],AF,[LDAF],IPIV,B,LDB,X,LDX,RCOND,FERR,BERR,WORK,[LWORK],IWORK) { "ssysvx.f",f32,i32 }
    pub fn SSPSVX(FACT,UPLO,N,NRHS,AP,[],AFP,[],IPIV,B,LDB,X,LDX,RCOND,FERR,BERR,WORK,[],IWORK) { "sspsvx.f",f32,i32 }
    pub fn DSYSVX(FACT,UPLO,N,NRHS,A,[LDA],AF,[LDAF],IPIV,B,LDB,X,LDX,RCOND,FERR,BERR,WORK,[LWORK],IWORK) { "dsysvx.f",f64,i32 }
    pub fn DSPSVX(FACT,UPLO,N,NRHS,AP,[],AFP,[],IPIV,B,LDB,X,LDX,RCOND,FERR,BERR,WORK,[],IWORK) { "dspsvx.f",f64,i32 }
    pub fn CHESVX(FACT,UPLO,N,NRHS,A,[LDA],AF,[LDAF],IPIV,B,LDB,X,LDX,RCOND,FERR,BERR,WORK,[LWORK],RWORK) { "chesvx.f",Complex32,f32 }
    pub fn CHPSVX(FACT,UPLO,N,NRHS,AP,[],AFP,[],IPIV,B,LDB,X,LDX,RCOND,FERR,BERR,WORK,[],RWORK) { "chpsvx.f",Complex32,f32 }
    pub fn ZHESVX(FACT,UPLO,N,NRHS,A,[LDA],AF,[LDAF],IPIV,B,LDB,X,LDX,RCOND,FERR,BERR,WORK,[LWORK],RWORK) { "zhesvx.f",Complex64,f64 }
    pub fn ZHPSVX(FACT,UPLO,N,NRHS,AP,[],AFP,[],IPIV,B,LDB,X,LDX,RCOND,FERR,BERR,WORK,[],RWORK) { "zhpsvx.f",Complex64,f64 }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_condition_exits_before_solve_for_a_singular_diagonal() {
        let mut r = 4.;
        assert_eq!(
            DSPCON(
                b'U',
                2,
                &[2., 1., 0.],
                &[1, 2],
                4.,
                &mut r,
                &mut [],
                &mut []
            ),
            Ok(0)
        );
        assert_eq!(r, 0.);
    }
    #[test]
    fn empty_positive_refinement_zeros_only_the_requested_estimates() {
        let (mut f, mut b) = ([5.; 3], [7.; 3]);
        assert_eq!(
            SPPRFS(
                b'L',
                0,
                2,
                &[],
                &[],
                &[],
                1,
                &mut [],
                1,
                &mut f,
                &mut b,
                &mut [],
                &mut []
            ),
            Ok(0)
        );
        assert_eq!((f, b), ([0., 0., 5.], [0., 0., 7.]));
    }
}
