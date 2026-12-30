// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Scaled real and complex norms from the LAPACK revision pinned by QE 7.6.
//! Matrices are column major. For the one and infinity norms the observable
//! workspace depends on the original storage and traversal order.
//! Invalid dimensions, selectors and storage produce Rust precondition errors.

#![allow(non_snake_case, reason = "Retain LAPACK declarations")]

use super::aux_matrix::{Region, matrix};
use super::{LapackError, storage};
use crate::blas::matrix::LSAME;
use crate::fortran::Complex;
use crate::precision::{Real, lassq_step, lassq_step_if, positive_extent, square};

pub(super) type NormResult<T> = Result<T, LapackError>;

pub fn SLAISNAN(SIN1: f32, SIN2: f32) -> bool {
    SIN1 != SIN2
}
pub fn DLAISNAN(DIN1: f64, DIN2: f64) -> bool {
    DIN1 != DIN2
}

pub fn SISNAN(SIN: f32) -> bool {
    SLAISNAN(SIN, SIN)
}
pub fn DISNAN(DIN: f64) -> bool {
    DLAISNAN(DIN, DIN)
}

pub(crate) fn lapy2<R: Real>(X: R, Y: R) -> R {
    let X_IS_NAN = X.is_nan();
    let Y_IS_NAN = Y.is_nan();
    // If both are NaN, the second assignment in LAPACK takes precedence.
    if Y_IS_NAN {
        return Y;
    }
    if X_IS_NAN {
        return X;
    }
    let XABS = X.abs();
    let YABS = Y.abs();
    let (W, Z) = if XABS >= YABS {
        (XABS, YABS)
    } else {
        (YABS, XABS)
    };
    if Z == R::ZERO {
        W
    } else {
        W * (R::ONE + square(Z / W)).sqrt()
    }
}

pub fn SLAPY2(X: f32, Y: f32) -> f32 {
    lapy2(X, Y)
}
pub fn DLAPY2(X: f64, Y: f64) -> f64 {
    lapy2(X, Y)
}

pub(crate) fn lapy3<R: Real>(X: R, Y: R, Z: R) -> R {
    let XABS = X.abs();
    let YABS = Y.abs();
    let ZABS = Z.abs();
    let mut W = XABS;
    if W < YABS {
        W = YABS;
    }
    if W < ZABS {
        W = ZABS;
    }
    if W == R::ZERO {
        XABS + YABS + ZABS
    } else {
        W * (square(XABS / W) + square(YABS / W) + square(ZABS / W)).sqrt()
    }
}

pub fn SLAPY3(X: f32, Y: f32, Z: f32) -> f32 {
    lapy3(X, Y, Z)
}
pub fn DLAPY3(X: f64, Y: f64, Z: f64) -> f64 {
    lapy3(X, Y, Z)
}

// A scaled sum of squares is represented as [scale, sumsq].
fn combssq<R: Real>(V1: &mut [R; 2], V2: &[R; 2]) {
    if V1[0] >= V2[0] {
        if V1[0] != R::ZERO {
            V1[1] += square(V2[0] / V1[0]) * V2[1];
        }
    } else {
        V1[1] = V2[1] + square(V1[0] / V2[0]) * V1[1];
        V1[0] = V2[0];
    }
}

pub fn SCOMBSSQ(V1: &mut [f32; 2], V2: &[f32; 2]) {
    combssq(V1, V2)
}
pub fn DCOMBSSQ(V1: &mut [f64; 2], V2: &[f64; 2]) {
    combssq(V1, V2)
}

pub(super) trait Entry<R: Real>: Copy {
    fn magnitude(self) -> R;
    fn real(self) -> R;
    fn accumulate(self, SCALE: &mut R, SUMSQ: &mut R, via_lassq: bool);
}

impl<R: Real> Entry<R> for R {
    fn magnitude(self) -> R {
        self.abs()
    }
    fn real(self) -> R {
        self
    }
    fn accumulate(self, SCALE: &mut R, SUMSQ: &mut R, _: bool) {
        let ABSXI = self.abs();
        if ABSXI > R::ZERO || ABSXI.is_nan() {
            lassq_step(ABSXI, SCALE, SUMSQ);
        }
    }
}

impl<R: Real> Entry<R> for Complex<R> {
    fn magnitude(self) -> R {
        self.re.hypot(self.im)
    }
    fn real(self) -> R {
        self.re
    }
    fn accumulate(self, SCALE: &mut R, SUMSQ: &mut R, via_lassq: bool) {
        self.re.accumulate(SCALE, SUMSQ, via_lassq);
        let TEMP1 = self.im.abs();
        if TEMP1 > R::ZERO || TEMP1.is_nan() {
            // In this release only CLASSQ's imaginary step forces a new
            // scale for NaN. ZLASSQ follows the real-component comparison.
            let force = via_lassq && size_of::<R>() == size_of::<f32>() && TEMP1.is_nan();
            lassq_step_if(TEMP1, SCALE, SUMSQ, force);
        }
    }
}

fn lassq<R: Real, T: Entry<R>>(
    N: i32,
    X: &[T],
    INCX: i32,
    SCALE: &mut R,
    SUMSQ: &mut R,
) -> NormResult<()> {
    if N <= 0 {
        return Ok(());
    }
    if INCX <= 0 {
        return Err(LapackError::InvalidArgument("INCX"));
    }
    let end = positive_extent(N, INCX).ok_or(LapackError::IntegerOverflow)?;
    storage("x", X.len(), end)?;
    accumulate_slice(&X[..end], INCX as usize, SCALE, SUMSQ);
    Ok(())
}

pub(super) fn accumulate_slice<R: Real, T: Entry<R>>(
    X: &[T],
    stride: usize,
    SCALE: &mut R,
    SUMSQ: &mut R,
) {
    for IX in (0..X.len()).step_by(stride) {
        X[IX].accumulate(SCALE, SUMSQ, true);
    }
}

pub fn SLASSQ(N: i32, X: &[f32], INCX: i32, SCALE: &mut f32, SUMSQ: &mut f32) -> NormResult<()> {
    lassq(N, X, INCX, SCALE, SUMSQ)
}

pub fn DLASSQ(N: i32, X: &[f64], INCX: i32, SCALE: &mut f64, SUMSQ: &mut f64) -> NormResult<()> {
    lassq(N, X, INCX, SCALE, SUMSQ)
}

pub fn CLASSQ(
    N: i32,
    X: &[Complex<f32>],
    INCX: i32,
    SCALE: &mut f32,
    SUMSQ: &mut f32,
) -> NormResult<()> {
    lassq(N, X, INCX, SCALE, SUMSQ)
}

pub fn ZLASSQ(
    N: i32,
    X: &[Complex<f64>],
    INCX: i32,
    SCALE: &mut f64,
    SUMSQ: &mut f64,
) -> NormResult<()> {
    lassq(N, X, INCX, SCALE, SUMSQ)
}

pub(super) enum Norm {
    Max,
    One,
    Inf,
    Frobenius,
}

pub(super) fn selector(NORM: u8) -> NormResult<Norm> {
    if LSAME(NORM, b'M') {
        Ok(Norm::Max)
    } else if LSAME(NORM, b'O') || NORM == b'1' {
        Ok(Norm::One)
    } else if LSAME(NORM, b'I') {
        Ok(Norm::Inf)
    } else if LSAME(NORM, b'F') || LSAME(NORM, b'E') {
        Ok(Norm::Frobenius)
    } else {
        Err(LapackError::InvalidArgument("NORM"))
    }
}

pub(super) fn maximum<R: Real>(VALUE: &mut R, TEMP: R) {
    if *VALUE < TEMP || TEMP.is_nan() {
        *VALUE = TEMP;
    }
}

fn combine_column<R: Real, T: Entry<R>>(SSQ: &mut [R; 2], column: &[T], stride: usize) {
    let mut COLSSQ = [R::ZERO, R::ONE];
    let [scale, sumsq] = &mut COLSSQ;
    accumulate_slice(column, stride, scale, sumsq);
    combssq(SSQ, &COLSSQ);
}

pub(super) fn triangle(UPLO: u8) -> NormResult<Region> {
    match Region::triangle(UPLO) {
        Region::Full => Err(LapackError::InvalidArgument("UPLO")),
        side => Ok(side),
    }
}

#[derive(Clone, Copy)]
pub(super) enum Layout {
    Dense(i32),
    Band(i32, i32),
    Packed,
}

pub(super) enum Diagonal {
    Explicit,
    Unit,
    Mirrored {
        upper: bool,
        hermitian: bool,
        layout: Layout,
    },
}

// The storage adapter supplies a logical starting row and a contiguous
// slice for each column, excluding the diagonal when requested.
pub(super) fn column_norm<'a, R: Real, T: Entry<R> + 'a>(
    NORM: u8,
    M: usize,
    N: usize,
    WORK: &mut [R],
    mode: Diagonal,
    column: impl Fn(usize, bool) -> (usize, &'a [T]),
) -> NormResult<R> {
    let unit = matches!(mode, Diagonal::Unit);
    let mirrored = matches!(mode, Diagonal::Mirrored { .. });
    let upper = matches!(mode, Diagonal::Mirrored { upper: true, .. });
    let hermitian = matches!(
        mode,
        Diagonal::Mirrored {
            hermitian: true,
            ..
        }
    );
    let diagonal = |value: T| {
        if hermitian {
            value.real().abs()
        } else {
            value.magnitude()
        }
    };
    let mut VALUE = R::ZERO;
    match selector(NORM)? {
        Norm::Max => {
            if unit {
                VALUE = R::ONE;
            }
            for J in 0..N {
                let (start, entries) = column(J, unit);
                for (I, &value) in entries.iter().enumerate() {
                    let TEMP = if hermitian && start + I == J {
                        diagonal(value)
                    } else {
                        value.magnitude()
                    };
                    maximum(&mut VALUE, TEMP);
                }
            }
        }
        Norm::One if !mirrored => {
            for J in 0..N {
                let mut SUM = if unit && J < M { R::ONE } else { R::ZERO };
                for &value in column(J, unit).1 {
                    SUM += value.magnitude();
                }
                maximum(&mut VALUE, SUM);
            }
        }
        Norm::One | Norm::Inf => {
            storage("work", WORK.len(), M)?;
            let WORK = &mut WORK[..M];
            if !upper {
                let seed = if unit { M.min(N) } else { 0 };
                WORK[..seed].fill(R::ONE);
                WORK[seed..].fill(R::ZERO);
            }
            for J in 0..N {
                let (start, entries) = column(J, unit);
                let mut SUM = if mirrored && !upper {
                    WORK[J] + diagonal(entries[0])
                } else {
                    R::ZERO
                };
                let first = usize::from(mirrored && !upper);
                let end = entries.len() - usize::from(upper);
                for I in first..end {
                    let value = entries[I];
                    let ABSA = value.magnitude();
                    if mirrored {
                        SUM += ABSA;
                    }
                    WORK[start + I] += ABSA;
                }
                if upper {
                    WORK[J] = SUM + diagonal(entries[end]);
                } else if mirrored {
                    maximum(&mut VALUE, SUM);
                }
            }
            if !mirrored || upper {
                for &TEMP in WORK.iter() {
                    maximum(&mut VALUE, TEMP);
                }
            }
        }
        Norm::Frobenius => {
            let mut SSQ = if unit {
                [R::ONE, R::from_f64(M.min(N) as f64)]
            } else {
                [R::ZERO, R::ONE]
            };
            for J in 0..N {
                let entries = column(J, mirrored || unit).1;
                if !entries.is_empty() {
                    combine_column(&mut SSQ, entries, 1);
                }
            }
            if let Diagonal::Mirrored { layout, .. } = mode {
                if !matches!(layout, Layout::Band(0, _)) {
                    SSQ[1] = (R::ONE + R::ONE) * SSQ[1];
                }
                let via_lassq = !hermitian && !matches!(layout, Layout::Packed);
                if via_lassq {
                    let step = match layout {
                        Layout::Dense(LDA) => {
                            LDA.checked_add(1).ok_or(LapackError::IntegerOverflow)?
                        }
                        Layout::Band(_, LDAB) => LDAB,
                        Layout::Packed => unreachable!(),
                    };
                    positive_extent(N as i32, step).ok_or(LapackError::IntegerOverflow)?;
                }
                // Only LANHE extends the off-diagonal reduction directly.
                // The packed diagonal loop in LANSP never forces a NaN rescale.
                let direct = hermitian && matches!(layout, Layout::Dense(_));
                let mut COLSSQ = if direct { SSQ } else { [R::ZERO, R::ONE] };
                let [scale, sumsq] = &mut COLSSQ;
                for I in 0..N {
                    let (start, entries) = column(I, false);
                    let value = entries[I - start];
                    if hermitian {
                        value.real().accumulate(scale, sumsq, false);
                    } else {
                        value.accumulate(scale, sumsq, via_lassq);
                    }
                }
                if direct {
                    SSQ = COLSSQ;
                } else {
                    combssq(&mut SSQ, &COLSSQ);
                }
            }
            VALUE = SSQ[0] * SSQ[1].sqrt();
        }
    }
    Ok(VALUE)
}

pub(super) fn dense_norm<R: Real, T: Entry<R>>(
    NORM: u8,
    M: i32,
    N: i32,
    A: &[T],
    LDA: i32,
    WORK: &mut [R],
    region: Region,
    mode: Diagonal,
) -> NormResult<R> {
    if M.min(N) == 0 {
        return Ok(R::ZERO);
    }
    if M < 0 || N < 0 {
        return Err(LapackError::InvalidArgument("matrix dimensions"));
    }
    matrix("a", M, N, LDA, A.len())?;
    let (m, n, ld) = (M as usize, N as usize, LDA as usize);
    column_norm(NORM, m, n, WORK, mode, |J, strict| {
        let rows = region.rows(J, m, n, strict);
        let base = J * ld;
        (rows.start, &A[base + rows.start..base + rows.end])
    })
}

pub fn SLANGE(NORM: u8, M: i32, N: i32, A: &[f32], LDA: i32, WORK: &mut [f32]) -> NormResult<f32> {
    dense_norm(NORM, M, N, A, LDA, WORK, Region::Full, Diagonal::Explicit)
}

pub fn DLANGE(NORM: u8, M: i32, N: i32, A: &[f64], LDA: i32, WORK: &mut [f64]) -> NormResult<f64> {
    dense_norm(NORM, M, N, A, LDA, WORK, Region::Full, Diagonal::Explicit)
}

pub fn CLANGE(
    NORM: u8,
    M: i32,
    N: i32,
    A: &[Complex<f32>],
    LDA: i32,
    WORK: &mut [f32],
) -> NormResult<f32> {
    dense_norm(NORM, M, N, A, LDA, WORK, Region::Full, Diagonal::Explicit)
}

pub fn ZLANGE(
    NORM: u8,
    M: i32,
    N: i32,
    A: &[Complex<f64>],
    LDA: i32,
    WORK: &mut [f64],
) -> NormResult<f64> {
    dense_norm(NORM, M, N, A, LDA, WORK, Region::Full, Diagonal::Explicit)
}

// The six stored-triangle entries differ in their element and result
// types and in whether the imaginary part of a diagonal entry is read.
pub(super) fn stored_dense<R: Real, T: Entry<R>>(
    norm: u8,
    uplo: u8,
    n: i32,
    a: &[T],
    lda: i32,
    work: &mut [R],
    hermitian: bool,
) -> NormResult<R> {
    if n == 0 {
        return Ok(R::ZERO);
    }
    let region = triangle(uplo)?;
    let mode = Diagonal::Mirrored {
        upper: matches!(region, Region::Upper),
        hermitian,
        layout: Layout::Dense(lda),
    };
    dense_norm(norm, n, n, a, lda, work, region, mode)
}

macro_rules! stored_norms {
    ($(pub fn $name:ident($norm:ident,$uplo:ident,$n:ident,$a:ident,$lda:ident,$work:ident) {$t:ty,$r:ty,$hermitian:literal})+) => {
        $(pub fn $name($norm:u8,$uplo:u8,$n:i32,$a:&[$t],$lda:i32,$work:&mut [$r]) -> NormResult<$r> {
            stored_dense($norm,$uplo,$n,$a,$lda,$work,$hermitian)
        })+
    };
}
stored_norms! {
    pub fn SLANSY(NORM,UPLO,N,A,LDA,WORK) {f32,f32,false}
    pub fn DLANSY(NORM,UPLO,N,A,LDA,WORK) {f64,f64,false}
    pub fn CLANSY(NORM,UPLO,N,A,LDA,WORK) {Complex<f32>,f32,false}
    pub fn ZLANSY(NORM,UPLO,N,A,LDA,WORK) {Complex<f64>,f64,false}
    pub fn CLANHE(NORM,UPLO,N,A,LDA,WORK) {Complex<f32>,f32,true}
    pub fn ZLANHE(NORM,UPLO,N,A,LDA,WORK) {Complex<f64>,f64,true}
}

// GT has independent lower and upper bands. ST and HT supply a single
// off-diagonal and follow their own scaled Frobenius reduction order.
pub(super) fn tridiagonal<R: Real, T: Entry<R>, B: Entry<R>>(
    NORM: u8,
    N: i32,
    D: &[T],
    DL: &[B],
    DU: Option<&[B]>,
) -> NormResult<R> {
    if N <= 0 {
        return Ok(R::ZERO);
    }
    let n = N as usize;
    let symmetric = DU.is_none();
    storage("d", D.len(), n)?;
    storage(if symmetric { "e" } else { "dl" }, DL.len(), n - 1)?;
    if let Some(upper) = DU {
        storage("du", upper.len(), n - 1)?;
    }
    let DU = DU.unwrap_or(DL);
    let mut ANORM;
    match selector(NORM)? {
        Norm::Max => {
            ANORM = D[n - 1].magnitude();
            for I in 0..n - 1 {
                if !symmetric {
                    maximum(&mut ANORM, DL[I].magnitude());
                }
                maximum(&mut ANORM, D[I].magnitude());
                maximum(&mut ANORM, DU[I].magnitude());
            }
        }
        kind @ (Norm::One | Norm::Inf) => {
            ANORM = D[0].magnitude();
            if n > 1 {
                let (next, prev) = if matches!(kind, Norm::One) {
                    (DL, DU)
                } else {
                    (DU, DL)
                };
                ANORM += next[0].magnitude();
                let last = D[n - 1].magnitude();
                let edge = prev[n - 2].magnitude();
                maximum(
                    &mut ANORM,
                    if symmetric { edge + last } else { last + edge },
                );
                for I in 1..n - 1 {
                    let TEMP = D[I].magnitude() + next[I].magnitude() + prev[I - 1].magnitude();
                    maximum(&mut ANORM, TEMP);
                }
            }
        }
        Norm::Frobenius => {
            let mut SCALE = R::ZERO;
            let mut SUM = R::ONE;
            if symmetric && n > 1 {
                lassq(N - 1, DL, 1, &mut SCALE, &mut SUM)?;
                SUM = (R::ONE + R::ONE) * SUM;
            }
            lassq(N, D, 1, &mut SCALE, &mut SUM)?;
            if !symmetric && n > 1 {
                for band in [DL, DU] {
                    lassq(N - 1, band, 1, &mut SCALE, &mut SUM)?;
                }
            }
            ANORM = SCALE * SUM.sqrt();
        }
    }
    Ok(ANORM)
}

pub fn SLANGT(NORM: u8, N: i32, DL: &[f32], D: &[f32], DU: &[f32]) -> NormResult<f32> {
    tridiagonal(NORM, N, D, DL, Some(DU))
}

pub fn DLANGT(NORM: u8, N: i32, DL: &[f64], D: &[f64], DU: &[f64]) -> NormResult<f64> {
    tridiagonal(NORM, N, D, DL, Some(DU))
}

pub fn CLANGT(
    NORM: u8,
    N: i32,
    DL: &[Complex<f32>],
    D: &[Complex<f32>],
    DU: &[Complex<f32>],
) -> NormResult<f32> {
    tridiagonal(NORM, N, D, DL, Some(DU))
}

pub fn ZLANGT(
    NORM: u8,
    N: i32,
    DL: &[Complex<f64>],
    D: &[Complex<f64>],
    DU: &[Complex<f64>],
) -> NormResult<f64> {
    tridiagonal(NORM, N, D, DL, Some(DU))
}

pub fn SLANST(NORM: u8, N: i32, D: &[f32], E: &[f32]) -> NormResult<f32> {
    tridiagonal(NORM, N, D, E, None)
}

pub fn DLANST(NORM: u8, N: i32, D: &[f64], E: &[f64]) -> NormResult<f64> {
    tridiagonal(NORM, N, D, E, None)
}

pub fn CLANHT(NORM: u8, N: i32, D: &[f32], E: &[Complex<f32>]) -> NormResult<f32> {
    tridiagonal(NORM, N, D, E, None)
}

pub fn ZLANHT(NORM: u8, N: i32, D: &[f64], E: &[Complex<f64>]) -> NormResult<f64> {
    tridiagonal(NORM, N, D, E, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_scaling_and_original_nan_assignments() {
        let huge = f64::MAX / 4.0;
        assert_eq!(DLAPY2(3.0 * huge, 0.0), 3.0 * huge);
        assert!(DLAPY3(huge, huge, huge).is_finite());
        let second = f32::from_bits(0x7fc00003);
        assert_eq!(SLAPY2(f32::NAN, second).to_bits(), second.to_bits());
        let (mut scale, mut sumsq) = (1.0, 1.0);
        CLASSQ(
            1,
            &[Complex {
                re: 2.0,
                im: second,
            }],
            1,
            &mut scale,
            &mut sumsq,
        )
        .unwrap();
        assert!(scale.is_nan() && sumsq.is_nan());
        let (mut scale, mut sumsq) = (1.0, 1.0);
        ZLASSQ(
            1,
            &[Complex {
                re: 2.0,
                im: f64::NAN,
            }],
            1,
            &mut scale,
            &mut sumsq,
        )
        .unwrap();
        assert_eq!(scale, 2.0);
        assert!(sumsq.is_nan());
    }

    #[test]
    fn bounds_before_mutation_and_unreferenced_workspace() {
        let (mut scale, mut sumsq) = (2.0, 3.0);
        assert!(DLASSQ(3, &[1.0, 2.0], 2, &mut scale, &mut sumsq).is_err());
        assert_eq!((scale, sumsq), (2.0, 3.0));
        assert_eq!(SLANGE(b'1', 2, 1, &[-3.0, 4.0], 2, &mut []), Ok(7.0));
        assert!(SLANGE(b'I', 2, 1, &[-3.0, 4.0], 2, &mut []).is_err());
        assert_eq!(ZLANHE(b'M', b'L', 0, &[], 1, &mut []), Ok(0.0));
    }

    #[test]
    fn hermitian_diagonal_and_ignored_triangle() {
        let spare = Complex {
            re: f64::NAN,
            im: f64::NAN,
        };
        let a = [
            Complex {
                re: -3.0,
                im: f64::NAN,
            },
            spare,
            spare,
            Complex { re: 0.0, im: -4.0 },
            Complex { re: 2.0, im: 9.0 },
        ];
        let mut work = [-1.0; 3];
        assert_eq!(ZLANHE(b'i', b'u', 2, &a, 3, &mut work), Ok(7.0));
        assert_eq!(work, [7.0, 6.0, -1.0]);
        assert!(ZLANSY(b'M', b'U', 2, &a, 3, &mut []).unwrap().is_nan());
    }
}
