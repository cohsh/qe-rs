// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Packed inverses, tridiagonal condition estimates and LU substitution.
//! Each routine consumes the factor representation produced by LAPACK.

#![allow(
    clippy::too_many_arguments,
    reason = "Preserve the original LAPACK interfaces"
)]

use super::linear::{
    Field, Outcome, Triangle, lapack, leading, nonnegative, operation, packed_factor, upper, width,
};
use super::lu::laswp;
use super::reflector::Householder;
use super::triangle_solve::{Factor, adjoint};
use super::{LapackError, illegal, matrix_storage_for, storage};
use crate::blas::{IDAMAX, ISAMAX, VectorError, matrix::LSAME};
use crate::fortran::{Complex32, Complex64};
use crate::precision::Real;

fn tptri<T: Householder>(name: &[u8], UPLO: u8, DIAG: u8, N: i32, AP: &mut [T]) -> Outcome<i32> {
    let (upper, nounit, n) = triangular_arguments(name, UPLO, DIAG, N)?;
    invert_triangle(upper, n, nounit, AP)
}

pub(super) fn triangular_arguments(
    name: &[u8],
    UPLO: u8,
    DIAG: u8,
    N: i32,
) -> Outcome<(bool, bool, usize)> {
    let upper = upper(name, UPLO, 1)?;
    let nounit = LSAME(DIAG, b'N');
    if !nounit && !LSAME(DIAG, b'U') {
        return Err(illegal(name, -2));
    }
    Ok((upper, nounit, nonnegative(name, N, 3)?))
}

fn invert_triangle<T: Householder>(
    upper: bool,
    n: usize,
    nounit: bool,
    AP: &mut [T],
) -> Outcome<i32> {
    let N = n as i32;
    if nounit && let Some(info) = Triangle::Packed.singular(upper, N, AP)? {
        return Ok(info);
    }
    if !upper {
        N.checked_mul(width(N)?)
            .ok_or(LapackError::IntegerOverflow)?;
    }
    inverse_columns(Triangle::Packed, upper, n, nounit, AP)
}

pub(super) fn triangle_product<T: Householder>(
    form: Triangle,
    uplo: u8,
    trans: u8,
    diag: u8,
    matrix: &[T],
    column: &mut [T],
) -> Outcome<()> {
    match form {
        Triangle::Dense(ld) => (T::TRMV)(
            uplo,
            trans,
            diag,
            column.len() as i32,
            matrix,
            ld,
            column,
            1,
        )?,
        Triangle::Packed => T::packed_product(uplo, trans, diag, matrix, column)?,
        Triangle::Band(..) => unreachable!(),
    }
    Ok(())
}

// TRTI2 and TPTRI apply the same column recurrence. Full storage takes
// the next triangular view at the leading dimension instead of the column end.
pub(super) fn inverse_columns<T: Householder>(
    form: Triangle,
    upper: bool,
    n: usize,
    nounit: bool,
    AP: &mut [T],
) -> Outcome<i32> {
    let UPLO = if upper { b'U' } else { b'L' };
    let DIAG = if nounit { b'N' } else { b'U' };
    form.extent(n as i32, AP.len())?;
    for k in 0..n {
        let j = if upper { k } else { n - 1 - k };
        let d = form.position(upper, n, j, j);
        let ajj = if nounit {
            AP[d] = T::one().over(AP[d]);
            AP[d].negative()
        } else {
            T::one().negative()
        };
        if k != 0 {
            let (matrix, column) = if upper {
                let (matrix, tail) = AP.split_at_mut(d - k);
                (&*matrix, &mut tail[..k])
            } else {
                let next = form.position(upper, n, j + 1, j + 1);
                let (head, matrix) = AP.split_at_mut(next);
                (&*matrix, &mut head[d + 1..d + 1 + k])
            };
            triangle_product(form, UPLO, b'N', DIAG, matrix, column)?;
            T::full_scale(column, ajj)?;
        }
    }
    Ok(0)
}

fn pptri<T: Householder>(upper: bool, n: usize, AP: &mut [T]) -> Outcome<i32> {
    let info = invert_triangle(upper, n, true, AP)?;
    if info != 0 {
        return Ok(info);
    }
    let mut jj = 0;
    for j in 0..n {
        if upper {
            let (leading, column) = AP.split_at_mut(jj);
            if j > 0 {
                T::packed_rank(b'U', &column[..j], T::Kind::ONE, leading)?;
            }
            let ajj = column[j].real();
            T::scale(&mut column[..=j], ajj)?;
            jj += j + 1;
        } else {
            let (column, trailing) = AP[jj..].split_at_mut(n - j);
            column[0] = T::from_real(T::square_norm(column)?);
            if j + 1 < n {
                T::packed_product(b'L', adjoint::<T>(), b'N', trailing, &mut column[1..])?;
            }
            jj += n - j;
        }
    }
    Ok(0)
}

pub(super) type MaxIndex<R> = fn(i32, &[R], i32) -> Result<i32, VectorError>;

pub(super) fn ptcon<T: Field>(
    name: &[u8],
    iamax: MaxIndex<T::Kind>,
    N: i32,
    D: &[T::Kind],
    E: &[T],
    ANORM: T::Kind,
    RCOND: &mut T::Kind,
    WORK: &mut [T::Kind],
) -> Outcome<i32> {
    let n = nonnegative(name, N, 1)?;
    if ANORM < T::Kind::ZERO {
        return Err(illegal(name, -4));
    }
    *RCOND = T::Kind::ZERO;
    if n == 0 {
        *RCOND = T::Kind::ONE;
        return Ok(0);
    }
    if ANORM == T::Kind::ZERO {
        return Ok(0);
    }
    storage("D", D.len(), n)?;
    if D[..n].iter().any(|&d| d <= T::Kind::ZERO) {
        return Ok(0);
    }
    storage("E", E.len(), n - 1)?;
    storage(if T::COMPLEX { "RWORK" } else { "WORK" }, WORK.len(), n)?;
    let ainvnm = inverse_norm(iamax, N, D, E, WORK)?;
    if ainvnm != T::Kind::ZERO {
        *RCOND = (T::Kind::ONE / ainvnm) / ANORM;
    }
    Ok(0)
}

pub(super) fn inverse_norm<T: Field>(
    iamax: MaxIndex<T::Kind>,
    N: i32,
    D: &[T::Kind],
    E: &[T],
    WORK: &mut [T::Kind],
) -> Outcome<T::Kind> {
    let n = N as usize;
    WORK[0] = T::Kind::ONE;
    for i in 1..n {
        WORK[i] = T::Kind::ONE + WORK[i - 1] * E[i - 1].magnitude();
    }
    WORK[n - 1] /= D[n - 1];
    for i in (0..n - 1).rev() {
        WORK[i] = WORK[i] / D[i] + WORK[i + 1] * E[i].magnitude();
    }
    let ix = iamax(N, WORK, 1)? as usize;
    let ainvnm = WORK[ix - 1].abs();
    Ok(ainvnm)
}

pub(super) fn getrs<T: Factor>(
    name: &[u8],
    TRANS: u8,
    N: i32,
    NRHS: i32,
    A: &[T],
    LDA: i32,
    IPIV: &[i32],
    B: &mut [T],
    LDB: i32,
) -> Outcome<i32> {
    let trans = operation(name, TRANS, 1)?;
    let n = nonnegative(name, N, 2)?;
    nonnegative(name, NRHS, 3)?;
    leading(name, LDA, N, 5)?;
    leading(name, LDB, N, 8)?;
    if n == 0 || NRHS == 0 {
        return Ok(0);
    }
    storage("IPIV", IPIV.len(), n)?;
    matrix_storage_for("A", N, N, LDA, A.len())?;
    matrix_storage_for("B", N, NRHS, LDB, B.len())?;
    let normal = trans == b'N';
    if normal {
        laswp(NRHS, B, LDB, 1, N, IPIV, 1)?;
    }
    let lower = (b'L', b'U');
    let upper = (b'U', b'N');
    for (uplo, diag) in if normal {
        [lower, upper]
    } else {
        [upper, lower]
    } {
        T::trsm(b'L', uplo, trans, diag, N, NRHS, A, LDA, B, LDB)?;
    }
    if !normal {
        laswp(NRHS, B, LDB, 1, N, IPIV, -1)?;
    }
    Ok(0)
}

lapack! {
    pub fn STPTRI(UPLO, DIAG, N, AP:out) { "stptri.f", f32, i32, tptri }
    pub fn DTPTRI(UPLO, DIAG, N, AP:out) { "dtptri.f", f64, i32, tptri }
    pub fn CTPTRI(UPLO, DIAG, N, AP:out) { "ctptri.f", Complex32, i32, tptri }
    pub fn ZTPTRI(UPLO, DIAG, N, AP:out) { "ztptri.f", Complex64, i32, tptri }
    pub fn SPPTRI(UPLO, N, AP:out) { "spptri.f", f32, i32, packed_factor(pptri) }
    pub fn DPPTRI(UPLO, N, AP:out) { "dpptri.f", f64, i32, packed_factor(pptri) }
    pub fn CPPTRI(UPLO, N, AP:out) { "cpptri.f", Complex32, i32, packed_factor(pptri) }
    pub fn ZPPTRI(UPLO, N, AP:out) { "zpptri.f", Complex64, i32, packed_factor(pptri) }
    pub fn SPTCON(N, D:factors, E:read, ANORM:real, RCOND:value, WORK:scales) { "sptcon.f", f32, i32, ptcon(ISAMAX) }
    pub fn CPTCON(N, D:factors, E:read, ANORM:real, RCOND:value, RWORK:scales) { "cptcon.f", Complex32, i32, ptcon(ISAMAX) }
    pub fn DPTCON(N, D:factors, E:read, ANORM:real, RCOND:value, WORK:scales) { "dptcon.f", f64, i32, ptcon(IDAMAX) }
    pub fn ZPTCON(N, D:factors, E:read, ANORM:real, RCOND:value, RWORK:scales) { "zptcon.f", Complex64, i32, ptcon(IDAMAX) }
    pub fn SGETRS(TRANS, N, NRHS, A, LDA, IPIV:indices, B:out, LDB) { "sgetrs.f", f32, i32, getrs }
    pub fn DGETRS(TRANS, N, NRHS, A, LDA, IPIV:indices, B:out, LDB) { "dgetrs.f", f64, i32, getrs }
    pub fn CGETRS(TRANS, N, NRHS, A, LDA, IPIV:indices, B:out, LDB) { "cgetrs.f", Complex32, i32, getrs }
    pub fn ZGETRS(TRANS, N, NRHS, A, LDA, IPIV:indices, B:out, LDB) { "zgetrs.f", Complex64, i32, getrs }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn singular_packed_diagonal_is_reported_before_inverse_stores() {
        let mut a = [1., -2., 0.];
        assert_eq!(DTPTRI(b'L', b'N', 2, &mut a), Ok(2));
        assert_eq!(a, [1., -2., 0.]);
    }
    #[test]
    fn zero_norm_keeps_the_condition_workspace() {
        let (mut r, mut work) = (7., [-1.; 3]);
        assert_eq!(CPTCON(3, &[], &[], 0., &mut r, &mut work), Ok(0));
        assert_eq!((r, work), (0., [-1.; 3]));
    }
}
