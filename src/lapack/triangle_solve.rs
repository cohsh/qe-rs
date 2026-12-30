// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Triangular, positive definite and packed Cholesky systems.
//! Each precision delegates substitution and rank updates to its BLAS kernel.

#![allow(clippy::too_many_arguments, reason = "Keep LAPACK argument order")]

use super::linear::{Field, Outcome, Triangle, adapter, lapack, leading, packed_factor, upper};

use super::{illegal, matrix_storage_for};
use crate::blas::{self, Scalar, matrix::LSAME};
use crate::fortran::{Complex, Complex32, Complex64};
use crate::precision::Real;
use std::cell::Cell;

type TriangularSolve<T> = fn(
    u8,
    u8,
    u8,
    u8,
    i32,
    i32,
    T,
    &[T],
    i32,
    &mut [T],
    i32,
) -> Result<(), crate::blas::matrix::MatrixError>;

pub(super) trait Factor: Field {
    const TRSM: TriangularSolve<Self>;
    fn substitute(
        layout: Triangle,
        uplo: u8,
        trans: u8,
        diag: u8,
        n: i32,
        nrhs: i32,
        a: &[Self],
        b: &mut [Self],
        ldb: i32,
    ) -> Outcome<()>;
    fn dot_stride(n: i32, x: &[Self], incx: i32, y: &[Self], incy: i32) -> Outcome<Self>;
    fn dot(x: &[Self], y: &[Self]) -> Outcome<Self> {
        Self::dot_stride(x.len() as i32, x, 1, y, 1)
    }
    fn square_norm(x: &[Self]) -> Outcome<Self::Kind> {
        Ok(Self::dot(x, x)?.real())
    }
    fn scale_stride(n: i32, x: &mut [Self], factor: Self::Kind, inc: i32) -> Outcome<()>;
    fn scale(x: &mut [Self], factor: Self::Kind) -> Outcome<()> {
        Self::scale_stride(x.len() as i32, x, factor, 1)
    }
    fn full_scale(x: &mut [Self], factor: Self) -> Outcome<()>;
    fn packed_rank(uplo: u8, x: &[Self], factor: Self::Kind, ap: &mut [Self]) -> Outcome<()>;
    fn packed_product(uplo: u8, trans: u8, diag: u8, ap: &[Self], x: &mut [Self]) -> Outcome<()>;
    fn trsm(
        side: u8,
        uplo: u8,
        trans: u8,
        diag: u8,
        m: i32,
        n: i32,
        a: &[Self],
        lda: i32,
        b: &mut [Self],
        ldb: i32,
    ) -> Outcome<()> {
        (Self::TRSM)(side, uplo, trans, diag, m, n, Self::one(), a, lda, b, ldb)?;
        Ok(())
    }
    fn conjugate(x: &mut [Self]) -> Outcome<()>;
    fn rank_one(uplo: u8, factor: Self::Kind, x: &[Self], a: &mut [Self], lda: i32) -> Outcome<()>;
    fn rank_k(
        factor: Self::Kind,
        orientation: (u8, u8),
        dimensions: (i32, i32),
        a: &[Self],
        lda: i32,
        c: &mut [Self],
        ldc: i32,
    ) -> Outcome<()>;
    fn gemm(
        ta: u8,
        tb: u8,
        m: i32,
        n: i32,
        k: i32,
        a: &[Self],
        lda: i32,
        b: &[Self],
        ldb: i32,
        c: &mut [Self],
        ldc: i32,
    ) -> Outcome<()>;
    fn gemv(
        trans: u8,
        m: i32,
        n: i32,
        a: &[Self],
        lda: i32,
        x: &[Self],
        y: &mut [Self],
    ) -> Outcome<()>;
}

macro_rules! factors {
    (@scale real,$scale:ident,$n:ident,$factor:ident,$x:ident,$inc:expr)=>{blas::$scale($n,$factor,$x,$inc)?};
    (@scale complex,$scale:ident,$n:ident,$factor:ident,$x:ident,$inc:expr)=>{
        blas::$scale($n,&Cell::new($factor),Cell::from_mut($x).as_slice_of_cells(),$inc)?
    };
    (@conj real,$x:ident)=>{Ok(())};
    (@conj complex,$x:ident)=>{super::aux_matrix::lacgv($x.len() as i32,$x,1)};
    ($ty:ty,$mode:ident,[$trsm:ident,$tpsv:ident,$tbsv:ident,$tpmv:ident],[$dot:ident,$scale:ident,$full:ident,$rank:ident],
        [$rank_one:ident,$rank_k:ident,$gemm:ident,$gemv:ident])=>{
        impl Factor for $ty {
            const TRSM:TriangularSolve<Self>=blas::$trsm;
            fn substitute(layout:Triangle,uplo:u8,trans:u8,diag:u8,n:i32,nrhs:i32,a:&[Self],b:&mut[Self],ldb:i32)->Outcome<()>{
                match layout{
                    Triangle::Dense(lda)=>Self::trsm(b'L',uplo,trans,diag,n,nrhs,a,lda,b,ldb)?,
                    Triangle::Packed=>blas::$tpsv(uplo,trans,diag,n,a,b,1)?,
                    Triangle::Band(k,ld)=>blas::$tbsv(uplo,trans,diag,n,k,a,ld,b,1)?,
                }
                Ok(())
            }
            fn dot_stride(n:i32,x:&[Self],incx:i32,y:&[Self],incy:i32)->Outcome<Self>{
                Ok(blas::$dot(n,x,incx,y,incy)?)
            }
            fn scale_stride(n:i32,x:&mut[Self],factor:Self::Kind,inc:i32)->Outcome<()>{
                factors!(@scale $mode,$scale,n,factor,x,inc);
                Ok(())
            }
            fn full_scale(x:&mut[Self],factor:Self)->Outcome<()>{
                let n=x.len() as i32;
                factors!(@scale $mode,$full,n,factor,x,1);
                Ok(())
            }
            fn packed_rank(uplo:u8,x:&[Self],factor:Self::Kind,ap:&mut[Self])->Outcome<()>{
                blas::$rank(uplo,x.len() as i32,factor,x,1,ap)?;
                Ok(())
            }
            fn packed_product(uplo:u8,trans:u8,diag:u8,ap:&[Self],x:&mut[Self])->Outcome<()>{
                blas::$tpmv(uplo,trans,diag,x.len() as i32,ap,x,1)?;
                Ok(())
            }
            fn conjugate(x:&mut[Self])->Outcome<()>{
                let _=&x;
                factors!(@conj $mode,x)
            }
            fn rank_one(uplo:u8,factor:Self::Kind,x:&[Self],a:&mut[Self],lda:i32)->Outcome<()>{
                blas::$rank_one(uplo,x.len() as i32,factor,x,1,a,lda)?;
                Ok(())
            }
            fn rank_k(factor:Self::Kind,(uplo,trans):(u8,u8),(n,k):(i32,i32),a:&[Self],lda:i32,c:&mut[Self],ldc:i32)->Outcome<()>{
                blas::$rank_k(uplo,trans,n,k,factor,a,lda,Self::Kind::ONE,c,ldc)?;
                Ok(())
            }
            fn gemm(ta:u8,tb:u8,m:i32,n:i32,k:i32,a:&[Self],lda:i32,b:&[Self],ldb:i32,c:&mut[Self],ldc:i32)->Outcome<()>{
                blas::$gemm(ta,tb,m,n,k,Self::one().negative(),a,lda,b,ldb,Self::one(),c,ldc)?;
                Ok(())
            }
            fn gemv(trans:u8,m:i32,n:i32,a:&[Self],lda:i32,x:&[Self],y:&mut[Self])->Outcome<()>{
                blas::$gemv(trans,m,n,Self::one().negative(),a,lda,x,1,Self::one(),y,1)?;
                Ok(())
            }
        }
    };
}
factors!(
    f32,
    real,
    [STRSM, STPSV, STBSV, STPMV],
    [SDOT, SSCAL, SSCAL, SSPR],
    [SSYR, SSYRK, SGEMM, SGEMV]
);
factors!(
    f64,
    real,
    [DTRSM, DTPSV, DTBSV, DTPMV],
    [DDOT, DSCAL, DSCAL, DSPR],
    [DSYR, DSYRK, DGEMM, DGEMV]
);
factors!(
    Complex<f32>,
    complex,
    [CTRSM, CTPSV, CTBSV, CTPMV],
    [CDOTC, CSSCAL, CSCAL, CHPR],
    [CHER, CHERK, CGEMM, CGEMV]
);
factors!(
    Complex<f64>,
    complex,
    [ZTRSM, ZTPSV, ZTBSV, ZTPMV],
    [ZDOTC, ZDSCAL, ZSCAL, ZHPR],
    [ZHER, ZHERK, ZGEMM, ZGEMV]
);

pub(super) fn adjoint<T: Scalar>() -> u8 {
    if T::COMPLEX { b'C' } else { b'T' }
}

fn pptrf<T: Factor>(upper: bool, n: usize, AP: &mut [T]) -> Outcome<i32> {
    let mut JJ = 0;
    for J in 0..n {
        let AJJ = if upper {
            let JC = JJ;
            JJ += J;
            let (factor, column) = AP.split_at_mut(JC);
            if J > 0 {
                T::substitute(
                    Triangle::Packed,
                    b'U',
                    adjoint::<T>(),
                    b'N',
                    J as i32,
                    1,
                    factor,
                    &mut column[..J],
                    1,
                )?;
            }
            column[J].real() - T::square_norm(&column[..J])?
        } else {
            AP[JJ].real()
        };
        if AJJ <= T::Kind::ZERO {
            AP[JJ] = T::from_real(AJJ);
            return Ok(J as i32 + 1);
        }
        let AJJ = AJJ.sqrt();
        AP[JJ] = T::from_real(AJJ);
        JJ += 1;
        if !upper && J + 1 < n {
            let count = n - J - 1;
            let (x, tail) = AP[JJ..].split_at_mut(count);
            T::scale(x, T::Kind::ONE / AJJ)?;
            T::packed_rank(b'L', x, -T::Kind::ONE, tail)?;
            JJ += count;
        }
    }
    Ok(0)
}

pub(super) fn system(
    name: &[u8],
    UPLO: u8,
    flags: Option<(u8, u8)>,
    N: i32,
    NRHS: i32,
    layout: Triangle,
    LDB: i32,
) -> Outcome<bool> {
    let upper = upper(name, UPLO, 1)?;
    let n_arg = if let Some((TRANS, DIAG)) = flags {
        super::linear::operation(name, TRANS, 2)?;
        if !LSAME(DIAG, b'N') && !LSAME(DIAG, b'U') {
            return Err(illegal(name, -3));
        }
        4
    } else {
        2
    };
    let (_, rhs_arg) = layout.system_shape(name, N, NRHS, n_arg)?;
    leading(
        name,
        LDB,
        N,
        rhs_arg
            + if matches!(layout, Triangle::Packed) {
                3
            } else {
                4
            },
    )?;
    Ok(upper)
}

pub(super) fn solve<T: Factor>(
    name: &[u8],
    UPLO: u8,
    flags: Option<(u8, u8)>,
    N: i32,
    NRHS: i32,
    layout: Triangle,
    A: &[T],
    B: &mut [T],
    LDB: i32,
) -> Outcome<i32> {
    let upper = system(name, UPLO, flags, N, NRHS, layout, LDB)?;
    if N == 0 || (NRHS == 0 && flags.is_none()) {
        return Ok(0);
    }
    if flags.is_some_and(|(_, d)| LSAME(d, b'N'))
        && let Some(info) = layout.singular(upper, N, A)?
    {
        return Ok(info);
    }
    if NRHS == 0 {
        return Ok(0);
    }
    matrix_storage_for("B", N, NRHS, LDB, B.len())?;
    let (TRANS, DIAG) = flags.unwrap_or((b'N', b'N'));
    let steps = if flags.is_some() {
        [TRANS, 0]
    } else if upper {
        [adjoint::<T>(), b'N']
    } else {
        [b'N', adjoint::<T>()]
    };
    // POTRS uses two TRSM calls for the entire panel. Packed and band
    // storage complete both solves of one right-hand side before advancing.
    let panel = if matches!(layout, Triangle::Dense(_)) {
        NRHS
    } else {
        1
    };
    for j in (0..NRHS as usize).step_by(panel as usize) {
        for trans in steps {
            if trans != 0 {
                T::substitute(
                    layout,
                    UPLO,
                    trans,
                    DIAG,
                    N,
                    panel,
                    A,
                    &mut B[j * LDB as usize..],
                    LDB,
                )?;
            }
        }
    }
    Ok(0)
}

fn ppsv<T: Factor>(
    name: &[u8],
    UPLO: u8,
    N: i32,
    NRHS: i32,
    AP: &mut [T],
    B: &mut [T],
    LDB: i32,
) -> Outcome<i32> {
    system(name, UPLO, None, N, NRHS, Triangle::Packed, LDB)?;
    let info = packed_factor(name, pptrf, UPLO, N, AP)?;
    if info != 0 {
        return Ok(info);
    }
    solve(name, UPLO, None, N, NRHS, Triangle::Packed, AP, B, LDB)
}

adapter!(trtrs<T:Factor>(UPLO:u8,TRANS:u8,DIAG:u8,N:i32,NRHS:i32,A:&[T],LDA:i32,B:&mut[T],LDB:i32) -> i32,
    solve(UPLO,Some((TRANS,DIAG)),N,NRHS,Triangle::Dense(LDA),A,B,LDB));

adapter!(tptrs<T:Factor>(UPLO:u8,TRANS:u8,DIAG:u8,N:i32,NRHS:i32,AP:&[T],B:&mut[T],LDB:i32) -> i32,
    solve(UPLO,Some((TRANS,DIAG)),N,NRHS,Triangle::Packed,AP,B,LDB));

adapter!(tbtrs<T:Factor>(UPLO:u8,TRANS:u8,DIAG:u8,N:i32,KD:i32,NRHS:i32,AB:&[T],LDAB:i32,B:&mut[T],LDB:i32) -> i32,
    solve(UPLO,Some((TRANS,DIAG)),N,NRHS,Triangle::Band(KD,LDAB),AB,B,LDB));

adapter!(potrs<T:Factor>(UPLO:u8,N:i32,NRHS:i32,A:&[T],LDA:i32,B:&mut[T],LDB:i32) -> i32,
    solve(UPLO,None,N,NRHS,Triangle::Dense(LDA),A,B,LDB));

adapter!(pptrs<T:Factor>(UPLO:u8,N:i32,NRHS:i32,AP:&[T],B:&mut[T],LDB:i32) -> i32,
    solve(UPLO,None,N,NRHS,Triangle::Packed,AP,B,LDB));

adapter!(pbtrs<T:Factor>(UPLO:u8,N:i32,KD:i32,NRHS:i32,AB:&[T],LDAB:i32,B:&mut[T],LDB:i32) -> i32,
    solve(UPLO,None,N,NRHS,Triangle::Band(KD,LDAB),AB,B,LDB));

lapack! {
    pub fn SPPTRF(UPLO, N, AP:out) { "spptrf.f", f32, i32, packed_factor(pptrf) }
    pub fn DPPTRF(UPLO, N, AP:out) { "dpptrf.f", f64, i32, packed_factor(pptrf) }
    pub fn CPPTRF(UPLO, N, AP:out) { "cpptrf.f", Complex32, i32, packed_factor(pptrf) }
    pub fn ZPPTRF(UPLO, N, AP:out) { "zpptrf.f", Complex64, i32, packed_factor(pptrf) }
    pub fn SPPSV(UPLO, N, NRHS, AP:out, B:out, LDB) { "sppsv.f", f32, i32, ppsv }
    pub fn DPPSV(UPLO, N, NRHS, AP:out, B:out, LDB) { "dppsv.f", f64, i32, ppsv }
    pub fn CPPSV(UPLO, N, NRHS, AP:out, B:out, LDB) { "cppsv.f", Complex32, i32, ppsv }
    pub fn ZPPSV(UPLO, N, NRHS, AP:out, B:out, LDB) { "zppsv.f", Complex64, i32, ppsv }
    pub fn STRTRS(UPLO, TRANS, DIAG, N, NRHS, A, LDA, B:out, LDB) { "strtrs.f", f32, i32, trtrs }
    pub fn DTRTRS(UPLO, TRANS, DIAG, N, NRHS, A, LDA, B:out, LDB) { "dtrtrs.f", f64, i32, trtrs }
    pub fn CTRTRS(UPLO, TRANS, DIAG, N, NRHS, A, LDA, B:out, LDB) { "ctrtrs.f", Complex32, i32, trtrs }
    pub fn ZTRTRS(UPLO, TRANS, DIAG, N, NRHS, A, LDA, B:out, LDB) { "ztrtrs.f", Complex64, i32, trtrs }
    pub fn STPTRS(UPLO, TRANS, DIAG, N, NRHS, AP, B:out, LDB) { "stptrs.f", f32, i32, tptrs }
    pub fn DTPTRS(UPLO, TRANS, DIAG, N, NRHS, AP, B:out, LDB) { "dtptrs.f", f64, i32, tptrs }
    pub fn CTPTRS(UPLO, TRANS, DIAG, N, NRHS, AP, B:out, LDB) { "ctptrs.f", Complex32, i32, tptrs }
    pub fn ZTPTRS(UPLO, TRANS, DIAG, N, NRHS, AP, B:out, LDB) { "ztptrs.f", Complex64, i32, tptrs }
    pub fn STBTRS(UPLO, TRANS, DIAG, N, KD, NRHS, AB:read, LDAB, B:out, LDB) { "stbtrs.f", f32, i32, tbtrs }
    pub fn DTBTRS(UPLO, TRANS, DIAG, N, KD, NRHS, AB:read, LDAB, B:out, LDB) { "dtbtrs.f", f64, i32, tbtrs }
    pub fn CTBTRS(UPLO, TRANS, DIAG, N, KD, NRHS, AB:read, LDAB, B:out, LDB) { "ctbtrs.f", Complex32, i32, tbtrs }
    pub fn ZTBTRS(UPLO, TRANS, DIAG, N, KD, NRHS, AB:read, LDAB, B:out, LDB) { "ztbtrs.f", Complex64, i32, tbtrs }
    pub fn SPOTRS(UPLO, N, NRHS, A, LDA, B:out, LDB) { "spotrs.f", f32, i32, potrs }
    pub fn DPOTRS(UPLO, N, NRHS, A, LDA, B:out, LDB) { "dpotrs.f", f64, i32, potrs }
    pub fn CPOTRS(UPLO, N, NRHS, A, LDA, B:out, LDB) { "cpotrs.f", Complex32, i32, potrs }
    pub fn ZPOTRS(UPLO, N, NRHS, A, LDA, B:out, LDB) { "zpotrs.f", Complex64, i32, potrs }
    pub fn SPPTRS(UPLO, N, NRHS, AP, B:out, LDB) { "spptrs.f", f32, i32, pptrs }
    pub fn DPPTRS(UPLO, N, NRHS, AP, B:out, LDB) { "dpptrs.f", f64, i32, pptrs }
    pub fn CPPTRS(UPLO, N, NRHS, AP, B:out, LDB) { "cpptrs.f", Complex32, i32, pptrs }
    pub fn ZPPTRS(UPLO, N, NRHS, AP, B:out, LDB) { "zpptrs.f", Complex64, i32, pptrs }
    pub fn SPBTRS(UPLO, N, KD, NRHS, AB:read, LDAB, B:out, LDB) { "spbtrs.f", f32, i32, pbtrs }
    pub fn DPBTRS(UPLO, N, KD, NRHS, AB:read, LDAB, B:out, LDB) { "dpbtrs.f", f64, i32, pbtrs }
    pub fn CPBTRS(UPLO, N, KD, NRHS, AB:read, LDAB, B:out, LDB) { "cpbtrs.f", Complex32, i32, pbtrs }
    pub fn ZPBTRS(UPLO, N, KD, NRHS, AB:read, LDAB, B:out, LDB) { "zpbtrs.f", Complex64, i32, pbtrs }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singular_diagonal_precedes_the_empty_rhs_return() {
        assert_eq!(
            DTPTRS(b'U', b'T', b'N', 2, 0, &[2., 3., 0.], &mut [], 2),
            Ok(2)
        );
        assert_eq!(
            CTBTRS(b'U', b'C', b'U', 2, -1, -1, &[], 0, &mut [], 0),
            Err(illegal(b"CTBTRS", -5))
        );
    }

    #[test]
    fn failed_cholesky_retains_the_partial_factor_and_rhs() {
        let mut ap = [4., 2., 0.];
        let mut b = [3., 9.];
        assert_eq!(SPPSV(b'L', 2, 1, &mut ap, &mut b, 2), Ok(2));
        assert_eq!(ap, [2., 1., -1.]);
        assert_eq!(b, [3., 9.]);
    }
}
