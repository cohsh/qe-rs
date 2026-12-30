// Translated 2026-12-30 from external/lapack/SRC at
// 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. See licenses/lapack-LICENSE.

//! LAPACK matrix initialization, copying, scaling, permutation and conversion.
//! Matrices have Fortran column-major storage. Pivots remain one-based.
//! Routines with an INFO argument return its value on normal completion.
#![allow(
    non_snake_case,
    clippy::too_many_arguments,
    reason = "Retain the LAPACK interfaces"
)]

use super::lu::{DLAMCH, SLAMCH, laswp};
use super::{LapackError, illegal, matrix_storage_for, storage};
use crate::blas::matrix::LSAME;
use crate::dense::vector_layout;
use crate::fortran::{Complex, Complex32, Complex64};
use crate::precision::{Real, complex_real_product};
use std::ops::Mul;

#[derive(Clone, Copy)]
pub(super) enum Region {
    Full,
    Lower,
    Upper,
    Hessenberg,
    LowerBand(usize),
    UpperBand(usize),
    GeneralBand(usize, usize),
}

impl Region {
    pub(super) fn triangle(UPLO: u8) -> Self {
        if LSAME(UPLO, b'U') {
            Self::Upper
        } else if LSAME(UPLO, b'L') {
            Self::Lower
        } else {
            Self::Full
        }
    }

    // Convert the inclusive row bounds to zero-based half-open ranges.
    // LASET omits the diagonal in triangular mode until its final pass.
    pub(super) fn rows(self, J: usize, M: usize, N: usize, strict: bool) -> std::ops::Range<usize> {
        match self {
            Self::Full => 0..M,
            Self::Lower => J + usize::from(strict)..M,
            Self::Upper => 0..M.min(J + usize::from(!strict)),
            Self::Hessenberg => 0..M.min(J + 2),
            Self::LowerBand(KL) => 0..(KL + 1).min(N - J),
            Self::UpperBand(KU) => KU.saturating_sub(J)..KU + 1,
            Self::GeneralBand(KL, KU) => {
                let K1 = KL + KU;
                let K2 = KL;
                let K3 = 2 * KL + KU + 1;
                let K4 = K1 + M;
                K1.saturating_sub(J).max(K2)..K3.min(K4.saturating_sub(J))
            }
        }
    }

    fn entries(self, M: usize, N: usize, strict: bool) -> impl Iterator<Item = (usize, usize)> {
        let columns = if matches!(self, Self::Lower) {
            N.min(M)
        } else {
            N
        };
        (0..columns).flat_map(move |J| self.rows(J, M, N, strict).map(move |I| (I, J)))
    }
}

pub(super) fn matrix(
    array: &'static str,
    M: i32,
    N: i32,
    LD: i32,
    actual: usize,
) -> Result<(), LapackError> {
    if M > 0 && N > 0 && LD < M {
        return Err(LapackError::InvalidArgument("leading dimension"));
    }
    matrix_storage_for(array, M, N, LD, actual)
}

fn laset<T: Copy>(
    UPLO: u8,
    M: i32,
    N: i32,
    ALPHA: T,
    BETA: T,
    A: &mut [T],
    LDA: i32,
) -> Result<(), LapackError> {
    if M <= 0 || N <= 0 {
        return Ok(());
    }
    matrix("a", M, N, LDA, A.len())?;
    for (I, J) in Region::triangle(UPLO).entries(M as usize, N as usize, true) {
        A[I + J * LDA as usize] = ALPHA;
    }
    for I in 0..M.min(N) as usize {
        A[I + I * LDA as usize] = BETA;
    }
    Ok(())
}

// Each declaration fixes the array element type and selects a single shared
// kernel. Keep the original operand names in both the signature and the call.
macro_rules! setters {
    ($(pub fn $name:ident($u:ident,$m:ident,$n:ident,$alpha:ident,$beta:ident,$a:ident:&mut [$t:ty],$ld:ident) {$kernel:ident})+) => {
        $(pub fn $name($u:u8,$m:i32,$n:i32,$alpha:$t,$beta:$t,$a:&mut [$t],$ld:i32) -> Result<(),LapackError> {
            $kernel($u,$m,$n,$alpha,$beta,$a,$ld)
        })+
    };
}
setters! {
    pub fn SLASET(UPLO,M,N,ALPHA,BETA,A:&mut [f32],LDA) {laset}
    pub fn DLASET(UPLO,M,N,ALPHA,BETA,A:&mut [f64],LDA) {laset}
    pub fn CLASET(UPLO,M,N,ALPHA,BETA,A:&mut [Complex32],LDA) {laset}
    pub fn ZLASET(UPLO,M,N,ALPHA,BETA,A:&mut [Complex64],LDA) {laset}
}

// LACPY and the precision conversions visit the same column-major entries.
// A narrowing failure returns INFO=1 before storing the offending entry.
pub(super) fn copy_matrix<T: Copy, U>(
    part: Region,
    M: i32,
    N: i32,
    A: &[T],
    LDA: i32,
    B: &mut [U],
    LDB: i32,
    convert: impl Fn(T) -> Option<U>,
) -> Result<i32, LapackError> {
    if M <= 0 || N <= 0 {
        return Ok(0);
    }
    matrix("a", M, N, LDA, A.len())?;
    matrix("b", M, N, LDB, B.len())?;
    for (I, J) in part.entries(M as usize, N as usize, false) {
        let Some(value) = convert(A[I + J * LDA as usize]) else {
            return Ok(1);
        };
        B[I + J * LDB as usize] = value;
    }
    Ok(0)
}

fn lacpy<T: Copy>(
    UPLO: u8,
    M: i32,
    N: i32,
    A: &[T],
    LDA: i32,
    B: &mut [T],
    LDB: i32,
) -> Result<(), LapackError> {
    copy_matrix(Region::triangle(UPLO), M, N, A, LDA, B, LDB, Some)?;
    Ok(())
}

macro_rules! copies {
    ($(pub fn $name:ident($u:ident,$m:ident,$n:ident,$a:ident:&[$t:ty],$la:ident,$b:ident,$lb:ident) {$kernel:ident})+) => {
        $(pub fn $name($u:u8,$m:i32,$n:i32,$a:&[$t],$la:i32,$b:&mut [$t],$lb:i32) -> Result<(),LapackError> {
            $kernel($u,$m,$n,$a,$la,$b,$lb)
        })+
    };
}
copies! {
    pub fn SLACPY(UPLO,M,N,A:&[f32],LDA,B,LDB) {lacpy}
    pub fn DLACPY(UPLO,M,N,A:&[f64],LDA,B,LDB) {lacpy}
    pub fn CLACPY(UPLO,M,N,A:&[Complex32],LDA,B,LDB) {lacpy}
    pub fn ZLACPY(UPLO,M,N,A:&[Complex64],LDA,B,LDB) {lacpy}
}

pub fn SLAG2D(
    M: i32,
    N: i32,
    SA: &[f32],
    LDSA: i32,
    A: &mut [f64],
    LDA: i32,
) -> Result<i32, LapackError> {
    copy_matrix(Region::Full, M, N, SA, LDSA, A, LDA, |x| Some(f64::from(x)))
}
pub fn CLAG2Z(
    M: i32,
    N: i32,
    SA: &[Complex32],
    LDSA: i32,
    A: &mut [Complex64],
    LDA: i32,
) -> Result<i32, LapackError> {
    copy_matrix(Region::Full, M, N, SA, LDSA, A, LDA, |x| {
        Some(Complex64 {
            re: x.re.into(),
            im: x.im.into(),
        })
    })
}

fn narrow(value: f64, RMAX: f64) -> Option<f32> {
    // Both source comparisons are false for a NaN.
    if value < -RMAX || value > RMAX {
        None
    } else {
        Some(value as f32)
    }
}
pub fn DLAG2S(
    M: i32,
    N: i32,
    A: &[f64],
    LDA: i32,
    SA: &mut [f32],
    LDSA: i32,
) -> Result<i32, LapackError> {
    let RMAX = f64::from(SLAMCH(b'O'));
    copy_matrix(Region::Full, M, N, A, LDA, SA, LDSA, |x| narrow(x, RMAX))
}
pub fn ZLAG2C(
    M: i32,
    N: i32,
    A: &[Complex64],
    LDA: i32,
    SA: &mut [Complex32],
    LDSA: i32,
) -> Result<i32, LapackError> {
    let RMAX = f64::from(SLAMCH(b'O'));
    copy_matrix(Region::Full, M, N, A, LDA, SA, LDSA, |x| {
        Some(Complex32 {
            re: narrow(x.re, RMAX)?,
            im: narrow(x.im, RMAX)?,
        })
    })
}

macro_rules! permutations {
    ($(pub fn $name:ident($n:ident,$a:ident:&mut [$t:ty],$ld:ident,$k1:ident,$k2:ident,$ip:ident,$inc:ident) {$kernel:ident})+) => {
        $(pub fn $name($n:i32,$a:&mut [$t],$ld:i32,$k1:i32,$k2:i32,$ip:&[i32],$inc:i32) -> Result<(),LapackError> {
            $kernel($n,$a,$ld,$k1,$k2,$ip,$inc)
        })+
    };
}
permutations! {
    pub fn SLASWP(N,A:&mut [f32],LDA,K1,K2,IPIV,INCX) {laswp}
    pub fn CLASWP(N,A:&mut [Complex32],LDA,K1,K2,IPIV,INCX) {laswp}
    pub fn ZLASWP(N,A:&mut [Complex64],LDA,K1,K2,IPIV,INCX) {laswp}
}

pub(super) fn lacgv<R: Real>(N: i32, X: &mut [Complex<R>], INCX: i32) -> Result<(), LapackError> {
    if N <= 0 {
        return Ok(());
    }
    let (mut IOFF, step) = vector_layout(N, INCX)?;
    let last = IOFF + i64::from(N - 1) * step;
    storage("x", X.len(), IOFF.max(last) as usize + 1)?;
    for _ in 0..N {
        X[IOFF as usize] = X[IOFF as usize].conj();
        IOFF += step;
    }
    Ok(())
}
pub fn CLACGV(N: i32, X: &mut [Complex32], INCX: i32) -> Result<(), LapackError> {
    lacgv(N, X, INCX)
}
pub fn ZLACGV(N: i32, X: &mut [Complex64], INCX: i32) -> Result<(), LapackError> {
    lacgv(N, X, INCX)
}

pub(super) fn lascl2<R: Real, T: Copy>(
    M: i32,
    N: i32,
    D: &[R],
    X: &mut [T],
    LDX: i32,
    scale: impl Fn(T, R) -> T,
) -> Result<(), LapackError> {
    if M <= 0 || N <= 0 {
        return Ok(());
    }
    storage("d", D.len(), M as usize)?;
    matrix("x", M, N, LDX, X.len())?;
    for (I, J) in Region::Full.entries(M as usize, N as usize, false) {
        let p = I + J * LDX as usize;
        X[p] = scale(X[p], D[I]);
    }
    Ok(())
}
pub fn SLASCL2(M: i32, N: i32, D: &[f32], X: &mut [f32], LDX: i32) -> Result<(), LapackError> {
    lascl2(M, N, D, X, LDX, Mul::mul)
}
pub fn DLASCL2(M: i32, N: i32, D: &[f64], X: &mut [f64], LDX: i32) -> Result<(), LapackError> {
    lascl2(M, N, D, X, LDX, Mul::mul)
}
pub fn CLASCL2(
    M: i32,
    N: i32,
    D: &[f32],
    X: &mut [Complex32],
    LDX: i32,
) -> Result<(), LapackError> {
    lascl2(M, N, D, X, LDX, complex_real_product)
}
pub fn ZLASCL2(
    M: i32,
    N: i32,
    D: &[f64],
    X: &mut [Complex64],
    LDX: i32,
) -> Result<(), LapackError> {
    lascl2(M, N, D, X, LDX, complex_real_product)
}

fn lascl<R: Real, T: Copy>(
    routine: &[u8],
    TYPE: u8,
    KL: i32,
    KU: i32,
    CFROM: R,
    CTO: R,
    M: i32,
    N: i32,
    A: &mut [T],
    LDA: i32,
    lamch: fn(u8) -> R,
    scale: impl Fn(T, R) -> T,
) -> Result<i32, LapackError> {
    let ITYPE = b"GLUHBQZ"
        .iter()
        .position(|&code| LSAME(TYPE, code))
        .ok_or_else(|| illegal(routine, -1))?;
    if CFROM == R::ZERO || CFROM.is_nan() {
        return Err(illegal(routine, -4));
    }
    if CTO.is_nan() {
        return Err(illegal(routine, -5));
    }
    if M < 0 {
        return Err(illegal(routine, -6));
    }
    if N < 0 || (matches!(ITYPE, 4 | 5) && N != M) {
        return Err(illegal(routine, -7));
    }
    if ITYPE >= 4 {
        if KL < 0 || KL > (M - 1).max(0) {
            return Err(illegal(routine, -2));
        }
        if KU < 0 || KU > (N - 1).max(0) || (matches!(ITYPE, 4 | 5) && KL != KU) {
            return Err(illegal(routine, -3));
        }
    }
    let (part, rows) = match ITYPE {
        0..=2 => (Region::triangle(TYPE), M),
        3 => (Region::Hessenberg, M),
        4 => (Region::LowerBand(KL as usize), KL + 1),
        5 => (Region::UpperBand(KU as usize), KU + 1),
        _ => {
            let rows = 2 * i64::from(KL) + i64::from(KU) + 1;
            (
                Region::GeneralBand(KL as usize, KU as usize),
                i32::try_from(rows).map_err(|_| LapackError::IntegerOverflow)?,
            )
        }
    };
    if LDA < rows.max(1) {
        return Err(illegal(routine, -9));
    }
    if N == 0 || M == 0 {
        return Ok(0);
    }
    matrix_storage_for("a", rows, N, LDA, A.len())?;
    let SMLNUM = lamch(b'S');
    let BIGNUM = R::ONE / SMLNUM;
    scale_ratio(CFROM, CTO, SMLNUM, BIGNUM, true, |mul| {
        for (I, J) in part.entries(M as usize, N as usize, false) {
            let p = I + J * LDA as usize;
            A[p] = scale(A[p], mul);
        }
        Ok(())
    })?;
    Ok(0)
}

// LASCL has extra fixed-point exits for infinities and zero numerators.
// RSCL starts with one and applies each selected multiplier through BLAS.
pub(super) fn scale_ratio<R: Real>(
    CFROM: R,
    CTO: R,
    SMLNUM: R,
    BIGNUM: R,
    matrix: bool,
    mut apply: impl FnMut(R) -> Result<(), LapackError>,
) -> Result<(), LapackError> {
    let mut CFROMC = CFROM;
    let mut CTOC = CTO;
    loop {
        let CFROM1 = CFROMC * SMLNUM;
        let (MUL, DONE) = if matrix && CFROM1 == CFROMC {
            (CTOC / CFROMC, true)
        } else {
            let CTO1 = CTOC / BIGNUM;
            if matrix && CTO1 == CTOC {
                (CTOC, true)
            } else if CFROM1.abs() > CTOC.abs() && CTOC != R::ZERO {
                CFROMC = CFROM1;
                (SMLNUM, false)
            } else if CTO1.abs() > CFROMC.abs() {
                CTOC = CTO1;
                (BIGNUM, false)
            } else {
                (CTOC / CFROMC, true)
            }
        };
        apply(MUL)?;
        if DONE {
            return Ok(());
        }
    }
}

pub fn SLASCL(
    TYPE: u8,
    KL: i32,
    KU: i32,
    CFROM: f32,
    CTO: f32,
    M: i32,
    N: i32,
    A: &mut [f32],
    LDA: i32,
) -> Result<i32, LapackError> {
    lascl(
        b"SLASCL",
        TYPE,
        KL,
        KU,
        CFROM,
        CTO,
        M,
        N,
        A,
        LDA,
        SLAMCH,
        Mul::mul,
    )
}
pub fn DLASCL(
    TYPE: u8,
    KL: i32,
    KU: i32,
    CFROM: f64,
    CTO: f64,
    M: i32,
    N: i32,
    A: &mut [f64],
    LDA: i32,
) -> Result<i32, LapackError> {
    lascl(
        b"DLASCL",
        TYPE,
        KL,
        KU,
        CFROM,
        CTO,
        M,
        N,
        A,
        LDA,
        DLAMCH,
        Mul::mul,
    )
}
pub fn CLASCL(
    TYPE: u8,
    KL: i32,
    KU: i32,
    CFROM: f32,
    CTO: f32,
    M: i32,
    N: i32,
    A: &mut [Complex32],
    LDA: i32,
) -> Result<i32, LapackError> {
    lascl(
        b"CLASCL",
        TYPE,
        KL,
        KU,
        CFROM,
        CTO,
        M,
        N,
        A,
        LDA,
        SLAMCH,
        complex_real_product,
    )
}
pub fn ZLASCL(
    TYPE: u8,
    KL: i32,
    KU: i32,
    CFROM: f64,
    CTO: f64,
    M: i32,
    N: i32,
    A: &mut [Complex64],
    LDA: i32,
) -> Result<i32, LapackError> {
    lascl(
        b"ZLASCL",
        TYPE,
        KL,
        KU,
        CFROM,
        CTO,
        M,
        N,
        A,
        LDA,
        DLAMCH,
        complex_real_product,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangular_writes_preserve_other_entries_and_padding() {
        let mut a = [-4.0; 8];
        SLASET(b'u', 3, 2, 2., 1., &mut a, 4).unwrap();
        assert_eq!(a, [1., -4., -4., -4., 2., 1., -4., -4.]);
        let mut b = [8.0; 6];
        SLACPY(b'L', 3, 2, &a, 4, &mut b, 3).unwrap();
        assert_eq!(b, [1., -4., -4., 8., 1., -4.]);
    }

    #[test]
    fn precision_errors_stop_before_storing_the_failing_entry() {
        let mut sa = [9.; 3];
        assert_eq!(DLAG2S(3, 1, &[1., f64::MAX, 3.], 3, &mut sa, 3), Ok(1));
        assert_eq!(sa, [1., 9., 9.]);
        let mut z = [Complex32::default()];
        assert_eq!(
            ZLAG2C(
                1,
                1,
                &[Complex64 {
                    re: 2.,
                    im: f64::MAX
                }],
                1,
                &mut z,
                1
            ),
            Ok(1)
        );
        assert_eq!(z, [Complex32::default()]);
    }

    #[test]
    fn conjugation_visits_the_same_element_for_zero_stride() {
        let mut x = [Complex32 { re: 2., im: 0. }];
        CLACGV(3, &mut x, 0).unwrap();
        assert_eq!(x[0].im.to_bits(), (-0_f32).to_bits());
        assert!(CLACGV(3, &mut x, -1).is_err());
    }

    #[test]
    fn scaling_keeps_the_original_argument_error_order_and_no_stores() {
        for (kind, kl, ku, from, to, m, n, ld, expected) in [
            (b'?', 0, 0, 0., 1., 1, 1, 1, -1),
            (b'G', 0, 0, 0., f64::NAN, 1, 1, 1, -4),
            (b'G', 0, 0, 1., f64::NAN, -1, 1, 1, -5),
            (b'H', 0, 0, 1., 2., -1, 1, 1, -6),
            (b'B', -1, 0, 1., 2., 2, 1, 1, -7),
            (b'Q', -1, 0, 1., 2., 2, 2, 1, -2),
            (b'B', 0, 1, 1., 2., 2, 2, 1, -3),
            (b'Z', 1, 1, 1., 2., 2, 2, 3, -9),
        ] {
            let mut a = [3.; 8];
            assert_eq!(
                DLASCL(kind, kl, ku, from, to, m, n, &mut a, ld),
                Err(illegal(b"DLASCL", expected))
            );
            assert_eq!(a, [3.; 8]);
        }
    }

    #[test]
    fn extreme_ratios_can_have_finite_results() {
        let mut a = [f64::MIN_POSITIVE];
        DLASCL(b'G', 0, 0, f64::MIN_POSITIVE, 2., 1, 1, &mut a, 1).unwrap();
        assert_eq!(a, [2.]);
        let mut b = [f32::MAX];
        SLASCL(b'G', 0, 0, f32::MAX, 0.5, 1, 1, &mut b, 1).unwrap();
        assert_eq!(b, [0.5]);
    }
}
