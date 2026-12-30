// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Refinement of general and general band systems and error estimation
//! for triangular storage. The triangular routines leave X unchanged.

#![allow(clippy::too_many_arguments, reason = "Retain the LAPACK interfaces")]
use super::equilibration::General;
use super::estimates::Estimate;
use super::gt_refine::{
    Auxiliary, Rhs, Scratch, Solution, solve_op, weighted_error, weighted_refinement,
};
use super::indefinite::Pivoted;
use super::linear::{Field, Outcome, Triangle, lapack, leading, nonnegative, operation, width};
use super::positive_tridiagonal::{Bounds, estimates};
use super::reflector::Householder;
use super::structured_refine::{ErrorPair, layout, refine_signature};
use super::{LapackError, band_lu, factor_ops, matrix_storage_for, triangle_solve};
use crate::blas::{self, Scalar, matrix::LSAME};
use crate::fortran::{Complex32, Complex64, workspace};
use crate::precision::Real;
use std::ops::Range;

type RealOf<T> = <T as Scalar>::Kind;

trait Residual: Estimate + Pivoted + Householder {
    fn band_product(
        trans: u8,
        n: i32,
        kl: i32,
        ku: i32,
        a: &[Self],
        ld: i32,
        x: &[Self],
        w: &mut [Self],
    ) -> Outcome<()>;
    fn triangular_action(
        solve: bool,
        form: Triangle,
        u: u8,
        t: u8,
        d: u8,
        n: i32,
        a: &[Self],
        w: &mut [Self],
    ) -> Outcome<()>;
}

macro_rules! products {
    ($t:ty,$gbmv:ident,$tbmv:ident,$trsv:ident) => {
        impl Residual for $t {
            fn band_product(
                trans: u8,
                n: i32,
                kl: i32,
                ku: i32,
                a: &[Self],
                ld: i32,
                x: &[Self],
                w: &mut [Self],
            ) -> Outcome<()> {
                blas::$gbmv(
                    trans,
                    n,
                    n,
                    kl,
                    ku,
                    Self::one().negative(),
                    a,
                    ld,
                    x,
                    1,
                    Self::one(),
                    w,
                    1,
                )?;
                Ok(())
            }
            fn triangular_action(
                solve: bool,
                form: Triangle,
                u: u8,
                t: u8,
                d: u8,
                n: i32,
                a: &[Self],
                w: &mut [Self],
            ) -> Outcome<()> {
                match (solve, form) {
                    (true, Triangle::Dense(ld)) => blas::$trsv(u, t, d, n, a, ld, w, 1)?,
                    (true, _) => <Self as super::triangle_solve::Factor>::substitute(
                        form, u, t, d, n, 1, a, w, n,
                    )?,
                    (false, Triangle::Band(k, ld)) => blas::$tbmv(u, t, d, n, k, a, ld, w, 1)?,
                    (false, _) => factor_ops::triangle_product(form, u, t, d, a, w)?,
                }
                Ok(())
            }
        }
    };
}
products!(f32, SGBMV, STBMV, STRSV);
products!(f64, DGBMV, DTBMV, DTRSV);
products!(Complex32, CGBMV, CTBMV, CTRSV);
products!(Complex64, ZGBMV, ZTBMV, ZTRSV);

// Accumulate |B| + |op(A)| |X|. The transposed unit-diagonal path
// initializes the column sum with |X(k)| before adding stored entries.
fn denominator<T: Estimate>(
    b: &[T],
    x: &[T],
    work: &mut [RealOf<T>],
    normal: bool,
    unit: bool,
    rows: impl Fn(usize) -> Range<usize>,
    entry: impl Fn(usize, usize) -> T,
) {
    for (v, &bi) in work.iter_mut().zip(b) {
        *v = bi.abs1();
    }
    for k in 0..x.len() {
        let xk = x[k].abs1();
        let mut sum = if unit { xk } else { RealOf::<T>::ZERO };
        for i in rows(k) {
            let value = entry(i, k).abs1();
            if normal {
                work[i] += value * xk;
            } else {
                sum += value * x[i].abs1();
            }
        }
        if !normal || unit {
            work[k] += sum;
        }
    }
}

fn general<T: Residual>(
    name: &[u8],
    trans: u8,
    n: i32,
    nrhs: i32,
    band: Option<(i32, i32)>,
    (a, ld): Rhs<'_, T>,
    (af, ldf): Rhs<'_, T>,
    ipiv: &[i32],
    b: Rhs<'_, T>,
    x: Solution<'_, T>,
    (ferr, berr): ErrorPair<'_, T>,
    scratch: Scratch<'_, T>,
) -> Outcome<i32> {
    let normal = operation(name, trans, 1)? == b'N';
    let size = nonnegative(name, n, 2)?;
    let (rhs, rows, frows) = if let Some((kl, ku)) = band {
        nonnegative(name, kl, 3)?;
        nonnegative(name, ku, 4)?;
        nonnegative(name, nrhs, 5)?;
        let rows = width(kl.checked_add(ku).ok_or(LapackError::IntegerOverflow)?)?;
        (
            5,
            rows,
            rows.checked_add(kl).ok_or(LapackError::IntegerOverflow)?,
        )
    } else {
        nonnegative(name, nrhs, 3)?;
        (3, n, n)
    };
    leading(name, ld, rows, rhs + 2)?;
    leading(name, ldf, frows, rhs + 4)?;
    leading(name, b.1, n, rhs + 7)?;
    leading(name, x.1, n, rhs + 9)?;
    if !estimates(size, nrhs as usize, ferr, berr)? {
        return Ok(0);
    }
    let form = General::new(name, n, n, band, ld)?;
    form.check(a.len())?;
    let nz = if band.is_some() {
        width(rows)?.min(width(n)?)
    } else {
        width(n)?
    };
    weighted_refinement(
        n,
        nrhs,
        nz,
        b,
        x,
        ferr,
        berr,
        scratch,
        |given, vector, w, rw| {
            w.copy_from_slice(given);
            if let Some((kl, ku)) = band {
                T::band_product(trans, n, kl, ku, a, ld, vector, w)?;
            } else {
                T::gemv(trans, n, n, a, ld, vector, w)?;
            }
            denominator(
                given,
                vector,
                rw,
                normal,
                false,
                |j| form.rows(j),
                |i, j| a[form.index(i, j)],
            );
            Ok(())
        },
        |role, w| {
            let op = solve_op::<T>(trans, role);
            if let Some((kl, ku)) = band {
                band_lu::factored(name, op, (n, kl, ku, 1), (af, ldf), ipiv, (w, n))?;
            } else {
                factor_ops::getrs(name, op, n, 1, af, ldf, ipiv, w, n)?;
            }
            Ok(())
        },
    )
}

fn triangular<T: Residual>(
    name: &[u8],
    UPLO: u8,
    TRANS: u8,
    DIAG: u8,
    N: i32,
    NRHS: i32,
    A: &[T],
    form: Triangle,
    (B, LDB): Rhs<'_, T>,
    (X, LDX): Rhs<'_, T>,
    (ferr, berr): ErrorPair<'_, T>,
    scratch: Scratch<'_, T>,
) -> Outcome<i32> {
    let upper = triangle_solve::system(name, UPLO, Some((TRANS, DIAG)), N, NRHS, form, LDB)?;
    leading(
        name,
        LDX,
        N,
        match form {
            Triangle::Dense(_) => 11,
            Triangle::Band(..) => 12,
            Triangle::Packed => 10,
        },
    )?;
    let n = N as usize;
    if !estimates(n, NRHS as usize, ferr, berr)? {
        return Ok(0);
    }
    form.extent(N, A.len())?;
    matrix_storage_for("B", N, NRHS, LDB, B.len())?;
    matrix_storage_for("X", N, NRHS, LDX, X.len())?;
    let normal = LSAME(TRANS, b'N');
    let unit = LSAME(DIAG, b'U');
    let (kd, nz) = if let Triangle::Band(k, _) = form {
        (k as usize, width(width(k)?)?)
    } else {
        (n - 1, width(N)?)
    };
    let bounds = Bounds::new(nz);
    let Scratch {
        work,
        weights,
        signs,
    } = scratch.checked(n)?;
    let rw = weights;
    let mut rhs = workspace(n, LapackError::AllocationFailure)?;
    for j in 0..NRHS as usize {
        let x = &X[j * LDX as usize..][..n];
        let b = &B[j * LDB as usize..][..n];
        let w = &mut work[..n];
        w.copy_from_slice(x);
        T::triangular_action(false, form, UPLO, TRANS, DIAG, N, A, w)?;
        rhs.copy_from_slice(b);
        T::axpy(T::one().negative(), &mut rhs, w)?;
        denominator(
            b,
            x,
            rw,
            normal,
            unit,
            |k| {
                if upper {
                    k.saturating_sub(kd)..k + usize::from(!unit)
                } else {
                    k + usize::from(unit)..n.min(k + kd + 1)
                }
            },
            |i, k| A[form.position(upper, n, i, k)],
        );
        berr[j] = bounds.backward(w, rw);
        bounds.forward(w, rw);
        ferr[j] = weighted_error(work, signs, rw, x, |role, v| {
            T::triangular_action(true, form, UPLO, solve_op::<T>(TRANS, role), DIAG, N, A, v)
        })?;
    }
    Ok(0)
}

macro_rules! entries {
    (@band [])=>{None};
    (@band [$l:ident,$u:ident])=>{Some(($l,$u))};
    ($(pub fn $name:ident($t:ident,$n:ident,[$($kl:ident,$ku:ident)?],$nr:ident,$a:ident,$ld:ident,$af:ident,$lf:ident,$p:ident,
        $($tail:ident),+) {$source:literal,$kind:ident,$extra:ty})+) => {
        $(refine_signature!($name,$source,$kind,$extra,$n,
             ($t:u8,$n:i32,$($kl:i32,$ku:i32,)? $nr:i32,$a:&[$kind],$ld:i32,$af:&[$kind],$lf:i32,$p:&[i32]),
             (mut),[$($tail),+],|name,b,x,error,work|{
                general(name,$t,$n,$nr,entries!(@band [$($kl,$ku)?]),($a,$ld),($af,$lf),$p,b,x,error,work)
             });)+
    };
}
macro_rules! triangular_entries {
    ($(pub fn $name:ident($u:ident,$t:ident,$d:ident,$n:ident,[$($kd:ident)?],$nr:ident,$a:ident,[$($ld:ident)?],
        $($tail:ident),+) {$source:literal,$kind:ident,$extra:ty})+) => {
        $(refine_signature!($name,$source,$kind,$extra,$n,
             ($u:u8,$t:u8,$d:u8,$n:i32,$($kd:i32,)?$nr:i32,$a:&[$kind]$(,$ld:i32)?),
             (),[$($tail),+],|name,b,x,error,work|{
                triangular(name,$u,$t,$d,$n,$nr,$a,layout!([$($kd)?],[$($ld)?]),b,x,error,work)
             });)+
    };
}

entries! {
    pub fn SGERFS(TRANS,N,[],NRHS,A,LDA,AF,LDAF,IPIV,B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "sgerfs.f", f32, i32 }
    pub fn SGBRFS(TRANS,N,[KL,KU],NRHS,AB,LDAB,AFB,LDAFB,IPIV,B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "sgbrfs.f", f32, i32 }
    pub fn DGERFS(TRANS,N,[],NRHS,A,LDA,AF,LDAF,IPIV,B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "dgerfs.f", f64, i32 }
    pub fn DGBRFS(TRANS,N,[KL,KU],NRHS,AB,LDAB,AFB,LDAFB,IPIV,B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "dgbrfs.f", f64, i32 }
    pub fn CGERFS(TRANS,N,[],NRHS,A,LDA,AF,LDAF,IPIV,B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "cgerfs.f", Complex32, f32 }
    pub fn CGBRFS(TRANS,N,[KL,KU],NRHS,AB,LDAB,AFB,LDAFB,IPIV,B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "cgbrfs.f", Complex32, f32 }
    pub fn ZGERFS(TRANS,N,[],NRHS,A,LDA,AF,LDAF,IPIV,B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "zgerfs.f", Complex64, f64 }
    pub fn ZGBRFS(TRANS,N,[KL,KU],NRHS,AB,LDAB,AFB,LDAFB,IPIV,B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "zgbrfs.f", Complex64, f64 }
}

triangular_entries! {
    pub fn STRRFS(UPLO,TRANS,DIAG,N,[],NRHS,A,[LDA],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "strrfs.f", f32, i32 }
    pub fn STPRFS(UPLO,TRANS,DIAG,N,[],NRHS,AP,[],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "stprfs.f", f32, i32 }
    pub fn STBRFS(UPLO,TRANS,DIAG,N,[KD],NRHS,AB,[LDAB],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "stbrfs.f", f32, i32 }
    pub fn DTRRFS(UPLO,TRANS,DIAG,N,[],NRHS,A,[LDA],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "dtrrfs.f", f64, i32 }
    pub fn DTPRFS(UPLO,TRANS,DIAG,N,[],NRHS,AP,[],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "dtprfs.f", f64, i32 }
    pub fn DTBRFS(UPLO,TRANS,DIAG,N,[KD],NRHS,AB,[LDAB],B,LDB,X,LDX,FERR,BERR,WORK,IWORK) { "dtbrfs.f", f64, i32 }
    pub fn CTRRFS(UPLO,TRANS,DIAG,N,[],NRHS,A,[LDA],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "ctrrfs.f", Complex32, f32 }
    pub fn CTPRFS(UPLO,TRANS,DIAG,N,[],NRHS,AP,[],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "ctprfs.f", Complex32, f32 }
    pub fn CTBRFS(UPLO,TRANS,DIAG,N,[KD],NRHS,AB,[LDAB],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "ctbrfs.f", Complex32, f32 }
    pub fn ZTRRFS(UPLO,TRANS,DIAG,N,[],NRHS,A,[LDA],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "ztrrfs.f", Complex64, f64 }
    pub fn ZTPRFS(UPLO,TRANS,DIAG,N,[],NRHS,AP,[],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "ztprfs.f", Complex64, f64 }
    pub fn ZTBRFS(UPLO,TRANS,DIAG,N,[KD],NRHS,AB,[LDAB],B,LDB,X,LDX,FERR,BERR,WORK,RWORK) { "ztbrfs.f", Complex64, f64 }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_rhs_still_checks_ldx() {
        let info = DTPRFS(
            b'U',
            b'N',
            b'U',
            3,
            0,
            &[],
            &[],
            3,
            &[],
            2,
            &mut [],
            &mut [],
            &mut [],
            &mut [],
        );
        assert_eq!(info, Err(super::super::illegal(b"DTPRFS", -10)));
    }
}
