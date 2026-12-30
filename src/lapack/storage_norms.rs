// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Matrix norms for general band, triangular, triangular band and packed
//! triangular storage. Each column adapter selects the same ordered rows
//! as LAPACK and maps their first logical row to the infinity-norm workspace.

#![allow(
    non_snake_case,
    clippy::too_many_arguments,
    reason = "Keep LAPACK interfaces"
)]

use super::aux_matrix::{Region, matrix};
use super::norms::{Diagonal, Entry, Layout, NormResult, column_norm, dense_norm, triangle};
use super::{LapackError, storage};
use crate::blas::matrix::LSAME;
use crate::fortran::Complex;
use crate::precision::Real;

fn diagonal(DIAG: u8) -> NormResult<Diagonal> {
    if LSAME(DIAG, b'U') {
        Ok(Diagonal::Unit)
    } else if LSAME(DIAG, b'N') {
        Ok(Diagonal::Explicit)
    } else {
        Err(LapackError::InvalidArgument("DIAG"))
    }
}

pub(super) enum Stored {
    Triangular(u8),
    Symmetric,
    Hermitian,
}

impl Stored {
    fn mode(self, upper: bool, layout: Layout) -> NormResult<Diagonal> {
        match self {
            Self::Triangular(DIAG) => diagonal(DIAG),
            Self::Symmetric | Self::Hermitian => Ok(Diagonal::Mirrored {
                upper,
                hermitian: matches!(self, Self::Hermitian),
                layout,
            }),
        }
    }
}

fn lantr<R: Real, T: Entry<R>>(
    NORM: u8,
    UPLO: u8,
    DIAG: u8,
    M: i32,
    N: i32,
    A: &[T],
    LDA: i32,
    WORK: &mut [R],
) -> NormResult<R> {
    if M.min(N) == 0 {
        return Ok(R::ZERO);
    }
    let side = triangle(UPLO)?;
    if (matches!(side, Region::Upper) && M > N) || (matches!(side, Region::Lower) && N > M) {
        return Err(LapackError::InvalidArgument("trapezoidal dimensions"));
    }
    dense_norm(NORM, M, N, A, LDA, WORK, side, diagonal(DIAG)?)
}

fn lantp<R: Real, T: Entry<R>>(
    NORM: u8,
    UPLO: u8,
    DIAG: u8,
    N: i32,
    AP: &[T],
    WORK: &mut [R],
) -> NormResult<R> {
    packed(NORM, UPLO, N, AP, WORK, Stored::Triangular(DIAG))
}

pub(super) fn packed_size(N: i32) -> NormResult<usize> {
    if N < 0 {
        return Err(LapackError::InvalidArgument("N"));
    }
    // The original advances a one-based packed cursor after each column.
    // Its extent must fit even when the diagonal entries are skipped.
    let required = i64::from(N) * (i64::from(N) + 1) / 2;
    if required >= i64::from(i32::MAX) {
        return Err(LapackError::IntegerOverflow);
    }
    Ok(required as usize)
}

pub(super) fn packed<R: Real, T: Entry<R>>(
    NORM: u8,
    UPLO: u8,
    N: i32,
    AP: &[T],
    WORK: &mut [R],
    kind: Stored,
) -> NormResult<R> {
    if N == 0 {
        return Ok(R::ZERO);
    }
    let required = packed_size(N)?;
    let side = triangle(UPLO)?;
    storage("ap", AP.len(), required)?;
    let n = N as usize;
    let upper = matches!(side, Region::Upper);
    column_norm(
        NORM,
        n,
        n,
        WORK,
        kind.mode(upper, Layout::Packed)?,
        |J, strict| {
            // The Frobenius reduction revisits the diagonal after the strict
            // triangle. Compute the start of either packed column directly.
            let K = if upper {
                J * (J + 1) / 2
            } else {
                J * n - J * J.saturating_sub(1) / 2
            };
            let full = side.rows(J, n, n, false);
            let rows = side.rows(J, n, n, strict);
            let first = K + (rows.start - full.start);
            (rows.start, &AP[first..first + rows.len()])
        },
    )
}

fn langb<R: Real, T: Entry<R>>(
    NORM: u8,
    N: i32,
    KL: i32,
    KU: i32,
    AB: &[T],
    LDAB: i32,
    WORK: &mut [R],
) -> NormResult<R> {
    band(NORM, N, KL, KU, AB, LDAB, WORK, Diagonal::Explicit)
}

fn lantb<T: Entry<R>, R: Real>(
    NORM: u8,
    UPLO: u8,
    DIAG: u8,
    N: i32,
    K: i32,
    AB: &[T],
    LDAB: i32,
    WORK: &mut [R],
) -> NormResult<R> {
    stored_band(NORM, UPLO, N, K, AB, LDAB, WORK, Stored::Triangular(DIAG))
}

pub(super) fn stored_band<R: Real, T: Entry<R>>(
    NORM: u8,
    UPLO: u8,
    N: i32,
    K: i32,
    AB: &[T],
    LDAB: i32,
    WORK: &mut [R],
    kind: Stored,
) -> NormResult<R> {
    if N == 0 {
        return Ok(R::ZERO);
    }
    let upper = matches!(triangle(UPLO)?, Region::Upper);
    let (KL, KU) = if upper { (0, K) } else { (K, 0) };
    band(
        NORM,
        N,
        KL,
        KU,
        AB,
        LDAB,
        WORK,
        kind.mode(upper, Layout::Band(K, LDAB))?,
    )
}

fn band<R: Real, T: Entry<R>>(
    NORM: u8,
    N: i32,
    KL: i32,
    KU: i32,
    AB: &[T],
    LDAB: i32,
    WORK: &mut [R],
    mode: Diagonal,
) -> NormResult<R> {
    if N == 0 {
        return Ok(R::ZERO);
    }
    if N < 0 || KL < 0 || KU < 0 {
        return Err(LapackError::InvalidArgument("band dimensions"));
    }
    let height = KL
        .checked_add(KU)
        .and_then(|v| v.checked_add(1))
        .ok_or(LapackError::IntegerOverflow)?;
    matrix("ab", height, N, LDAB, AB.len())?;
    let n = N as usize;
    let (kl, ku) = (KL as usize, KU as usize);
    column_norm(NORM, n, n, WORK, mode, |J, strict| {
        // A(i,j) is AB(KU+1+i-j,j). An implicit unit diagonal removes
        // the last upper-band element or the first lower-band element.
        let L = J.saturating_sub(ku);
        let mut rows = L..n.min(J + kl + 1);
        if strict {
            if kl == 0 {
                rows.end = J;
            } else {
                rows.start = J + 1;
            }
        }
        let first = J * LDAB as usize + (ku + rows.start - J);
        (rows.start, &AB[first..first + rows.len()])
    })
}

// The bracketed groups specify character arguments, dimensions, band widths
// and optional leading dimensions in the original declaration order.
macro_rules! storage_entries {
    ($(pub fn $name:ident([$($c:ident),+],[$($d:ident),+],[$($band:ident),*],$a:ident,[$($ld:ident)?],$w:ident)
        { $kernel:ident, $t:ty, $r:ty $(, $kind:expr)? })+) => {
        $(pub fn $name($($c:u8,)+ $($d:i32,)+ $($band:i32,)* $a:&[$t], $($ld:i32,)? $w:&mut [$r]) -> NormResult<$r> {
            $kernel($($c,)+ $($d,)+ $($band,)* $a, $($ld,)? $w $(, $kind)?)
        })+
    };
}
pub(super) use storage_entries;
storage_entries! {
    pub fn SLANGB([NORM],[N],[KL,KU],AB,[LDAB],WORK) {langb, f32, f32}
    pub fn DLANGB([NORM],[N],[KL,KU],AB,[LDAB],WORK) {langb, f64, f64}
    pub fn CLANGB([NORM],[N],[KL,KU],AB,[LDAB],WORK) {langb, Complex<f32>, f32}
    pub fn ZLANGB([NORM],[N],[KL,KU],AB,[LDAB],WORK) {langb, Complex<f64>, f64}
    pub fn SLANTR([NORM,UPLO,DIAG],[M,N],[],A,[LDA],WORK) {lantr, f32, f32}
    pub fn DLANTR([NORM,UPLO,DIAG],[M,N],[],A,[LDA],WORK) {lantr, f64, f64}
    pub fn CLANTR([NORM,UPLO,DIAG],[M,N],[],A,[LDA],WORK) {lantr, Complex<f32>, f32}
    pub fn ZLANTR([NORM,UPLO,DIAG],[M,N],[],A,[LDA],WORK) {lantr, Complex<f64>, f64}
    pub fn SLANTB([NORM,UPLO,DIAG],[N],[K],AB,[LDAB],WORK) {lantb, f32, f32}
    pub fn DLANTB([NORM,UPLO,DIAG],[N],[K],AB,[LDAB],WORK) {lantb, f64, f64}
    pub fn CLANTB([NORM,UPLO,DIAG],[N],[K],AB,[LDAB],WORK) {lantb, Complex<f32>, f32}
    pub fn ZLANTB([NORM,UPLO,DIAG],[N],[K],AB,[LDAB],WORK) {lantb, Complex<f64>, f64}
    pub fn SLANTP([NORM,UPLO,DIAG],[N],[],AP,[],WORK) {lantp, f32, f32}
    pub fn DLANTP([NORM,UPLO,DIAG],[N],[],AP,[],WORK) {lantp, f64, f64}
    pub fn CLANTP([NORM,UPLO,DIAG],[N],[],AP,[],WORK) {lantp, Complex<f32>, f32}
    pub fn ZLANTP([NORM,UPLO,DIAG],[N],[],AP,[],WORK) {lantp, Complex<f64>, f64}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_unit_diagonal_does_not_extend_past_the_square() {
        let unused = f64::NAN;
        let upper = [unused, unused, 3.0, unused, 4.0, -2.0];
        let lower = [unused, 3.0, 4.0, unused, unused, -2.0];
        let mut work = [-3.0; 3];
        assert_eq!(DLANTR(b'O', b'U', b'U', 2, 3, &upper, 2, &mut []), Ok(6.0));
        assert_eq!(
            DLANTR(b'I', b'L', b'U', 3, 2, &lower, 3, &mut work),
            Ok(6.0)
        );
        assert_eq!(work, [1.0, 4.0, 6.0]);
    }

    #[test]
    fn lower_packed_skips_the_first_entry_of_each_column() {
        let data = [f32::NAN, 2.0, -5.0, f32::NAN, 1.0, f32::NAN];
        let mut work = [0.0; 3];
        assert_eq!(SLANTP(b'i', b'l', b'u', 3, &data, &mut work), Ok(7.0));
        assert_eq!(work, [1.0, 3.0, 7.0]);
        assert_eq!(
            SLANTB(b'1', b'L', b'U', 3, 0, &[f32::NAN; 3], 1, &mut []),
            Ok(1.0)
        );
    }
}
