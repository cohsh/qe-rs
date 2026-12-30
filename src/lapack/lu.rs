// Direct port of LAPACK 3.7.0 at 12d825396fcef1e0a1b27be9f119f9e554621e55:
// INSTALL/{s,d}lamch.f, SRC/dlaswp.f and all precisions of GETF2,
// GETRF2, GETRF and GESV. Additional Rust translations, 2026-12-30.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation; 2000-2017 University of California Berkeley; 2006-2017
// University of Colorado Denver. See licenses/lapack-LICENSE.

//! Recursive and blocked LU. Pivot indices retain Fortran's one-based values.
//! Safe storage/integer errors are distinct from original XERBLA and INFO.
#![allow(
    non_snake_case,
    clippy::too_many_arguments,
    reason = "Keep LAPACK argument order"
)]

use super::LapackError;
use super::aux_matrix::{Region, copy_matrix};
use super::indefinite::{Pivoted, swap_rows};
use super::linear::{Outcome, lapack, leading, nonnegative};
use crate::dense::{Buffer, DenseError, Mat, Storage};
use crate::fortran::{Complex32, Complex64, workspace};

use crate::precision::Real;

/// Machine parameters for LAPACK INSTALL/{s,d}lamch.f.
pub fn DLAMCH(CMACH: u8) -> f64 {
    machine(CMACH)
}
pub fn SLAMCH(CMACH: u8) -> f32 {
    machine(CMACH)
}

pub(super) fn machine<R: Real>(CMACH: u8) -> R {
    use crate::blas::matrix::LSAME;
    let EPS = R::EPSILON * R::from_f64(0.5);
    if LSAME(CMACH, b'E') {
        EPS
    } else if LSAME(CMACH, b'S') {
        let mut SFMIN = R::MIN_POSITIVE;
        let SMALL = R::ONE / R::MAX;
        if SMALL >= SFMIN {
            SFMIN = SMALL * (R::ONE + EPS);
        }
        SFMIN
    } else if LSAME(CMACH, b'B') {
        R::RADIX
    } else if LSAME(CMACH, b'P') {
        EPS * R::RADIX
    } else if LSAME(CMACH, b'N') {
        R::DIGITS
    } else if LSAME(CMACH, b'R') {
        R::ONE
    } else if LSAME(CMACH, b'M') {
        R::MIN_EXP
    } else if LSAME(CMACH, b'U') {
        R::MIN_POSITIVE
    } else if LSAME(CMACH, b'L') {
        R::MAX_EXP
    } else if LSAME(CMACH, b'O') {
        R::MAX
    } else {
        R::ZERO
    }
}

// Keep the source's separate stored-operand addition in the selected precision.
#[inline(never)]
fn stored_sum<R: Real>(A: R, B: R) -> R {
    A + B
}
pub fn DLAMC3(A: f64, B: f64) -> f64 {
    stored_sum(A, B)
}
pub fn SLAMC3(A: f32, B: f32) -> f32 {
    stored_sum(A, B)
}

fn integer(value: i32) -> Result<usize, LapackError> {
    usize::try_from(value).map_err(|_| LapackError::IntegerOverflow)
}
fn plus(a: i32, b: i32) -> Result<i32, LapackError> {
    a.checked_add(b).ok_or(LapackError::IntegerOverflow)
}
fn pivot(ipiv: &[i32], index: i32) -> Result<i32, LapackError> {
    let index = integer(index.checked_sub(1).ok_or(LapackError::IntegerOverflow)?)?;
    ipiv.get(index)
        .copied()
        .ok_or(LapackError::InsufficientStorage {
            array: "ipiv",
            required: index.checked_add(1).ok_or(LapackError::IntegerOverflow)?,
            actual: ipiv.len(),
        })
}
fn check(m: i32, n: i32, lda: i32, name: &[u8]) -> Result<(), LapackError> {
    if m < 0 {
        return Err(super::illegal(name, -1));
    }
    if n < 0 {
        return Err(super::illegal(name, -2));
    }
    if lda < 1.max(m) {
        return Err(super::illegal(name, -4));
    }
    Ok(())
}

pub fn DLASWP(
    N: i32,
    A: &mut [f64],
    LDA: i32,
    K1: i32,
    K2: i32,
    IPIV: &[i32],
    INCX: i32,
) -> Result<(), LapackError> {
    laswp(N, A, LDA, K1, K2, IPIV, INCX)
}

pub(super) fn laswp<T: Copy>(
    N: i32,
    A: &mut [T],
    LDA: i32,
    K1: i32,
    K2: i32,
    IPIV: &[i32],
    INCX: i32,
) -> Result<(), LapackError> {
    let mut storage = Storage::new(vec![Buffer::Write(A)]);
    dlaswp_in(
        &mut storage,
        N,
        Mat::new(0, 0, "a"),
        LDA,
        K1,
        K2,
        IPIV,
        INCX,
    )
}

/// Row interchange, including the source's 32-column blocks and reverse stride.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dlaswp_in<T: Copy>(
    storage: &mut Storage<'_, T>,
    N: i32,
    A: Mat,
    LDA: i32,
    K1: i32,
    K2: i32,
    IPIV: &[i32],
    INCX: i32,
) -> Result<(), LapackError> {
    let (IX0, I1, I2, INC) = if INCX > 0 {
        (K1, K1, K2, 1)
    } else if INCX < 0 {
        let delta = K1
            .checked_sub(K2)
            .and_then(|v| v.checked_mul(INCX))
            .ok_or(LapackError::IntegerOverflow)?;
        (plus(K1, delta)?, K2, K1, -1)
    } else {
        return Ok(());
    };
    let mut N32 = (N / 32) * 32;
    if N32 != 0 {
        let mut J = 1;
        while J <= N32 {
            interchange(
                storage,
                A,
                LDA,
                I1,
                I2,
                INC,
                IPIV,
                IX0,
                INCX,
                J,
                plus(J, 31)?,
            )?;
            J = plus(J, 32)?;
        }
    }
    if N32 != N {
        N32 = plus(N32, 1)?;
        interchange(storage, A, LDA, I1, I2, INC, IPIV, IX0, INCX, N32, N)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn interchange<T: Copy>(
    storage: &mut Storage<'_, T>,
    A: Mat,
    LDA: i32,
    mut I: i32,
    I2: i32,
    INC: i32,
    IPIV: &[i32],
    mut IX: i32,
    INCX: i32,
    J: i32,
    last: i32,
) -> Result<(), LapackError> {
    while if INC > 0 { I <= I2 } else { I >= I2 } {
        let IP = pivot(IPIV, IX)?;
        if IP != I {
            let mut K = J;
            while K <= last {
                let row = integer(I.checked_sub(1).ok_or(LapackError::IntegerOverflow)?)?;
                let prow = integer(IP.checked_sub(1).ok_or(LapackError::IntegerOverflow)?)?;
                let col = integer(K.checked_sub(1).ok_or(LapackError::IntegerOverflow)?)?;
                let ld = integer(LDA)?;
                let TEMP = storage.get(A, row, col, ld)?;
                let value = storage.get(A, prow, col, ld)?;
                storage.set(A, row, col, ld, value)?;
                storage.set(A, prow, col, ld, TEMP)?;
                K = plus(K, 1)?;
            }
        }
        IX = plus(IX, INCX)?;
        I = plus(I, INC)?;
    }
    Ok(())
}

// Use the reference's safe minimum rule for dense LU. General band
// factorization always forms a reciprocal before scaling.
pub(super) fn multipliers<T: Pivoted>(diagonal: T, column: &mut [T], dense: bool) -> Outcome<()> {
    if !dense || diagonal.magnitude() >= machine::<T::Kind>(b'S') {
        T::full_scale(column, T::one().over(diagonal))
    } else {
        for value in column {
            *value = value.over(diagonal);
        }
        Ok(())
    }
}

fn factor_column<T: Pivoted>(
    j: usize,
    m: usize,
    n: usize,
    a: &mut [T],
    ld: usize,
    pivot: &mut i32,
) -> Outcome<bool> {
    let start = j * ld + j;
    let jp = T::iamax(&a[start..start + m - j])? + j;
    *pivot = jp as i32 + 1;
    if a[jp + j * ld] == T::default() {
        return Ok(false);
    }
    swap_rows(a, j, jp, n, ld);
    if j + 1 < m {
        multipliers(a[start], &mut a[start + 1..start + m - j], true)?;
    }
    Ok(true)
}

fn level_two<T: Pivoted>(
    m: usize,
    n: usize,
    a: &mut [T],
    ld: usize,
    ipiv: &mut [i32],
) -> Outcome<i32> {
    let mut info = 0;
    let mut row = workspace(n, LapackError::AllocationFailure)?;
    for j in 0..m.min(n) {
        let start = j * ld + j;
        if !factor_column(j, m, n, a, ld, &mut ipiv[j])? && info == 0 {
            info = j as i32 + 1;
        }
        if j + 1 < m.min(n) {
            let (left, right) = a.split_at_mut((j + 1) * ld);
            super::indefinite::row_update(
                b'N',
                &left[start + 1..start + m - j],
                j,
                j + 1,
                right,
                ld,
                &mut row[..n - j - 1],
            )?;
        }
    }
    Ok(info)
}

// TRSM consumes the left factor and updates the top panel in the next
// columns. Copy the solved panel before the trailing GEMM, as the two
// views overlap in their column-major bounding ranges.
fn trailing<T: Pivoted>(m: usize, n: usize, k: usize, a: &mut [T], ld: usize) -> Outcome<()> {
    let (left, right) = a.split_at_mut(k * ld);
    T::trsm(
        b'L', b'L', b'N', b'U', k as i32, n as i32, left, ld as i32, right, ld as i32,
    )?;
    if m > k {
        let mut top = workspace(k * n, LapackError::AllocationFailure)?;
        copy_matrix(
            Region::Full,
            k as i32,
            n as i32,
            right,
            ld as i32,
            &mut top,
            k as i32,
            Some,
        )?;
        T::gemm(
            b'N',
            b'N',
            (m - k) as i32,
            n as i32,
            k as i32,
            &left[k..],
            ld as i32,
            &top,
            k as i32,
            &mut right[k..],
            ld as i32,
        )?;
    }
    Ok(())
}

fn recursive<T: Pivoted>(
    m: usize,
    n: usize,
    a: &mut [T],
    ld: usize,
    ipiv: &mut [i32],
) -> Outcome<i32> {
    let order = m.min(n);
    if order == 0 {
        return Ok(0);
    }
    if m == 1 {
        ipiv[0] = 1;
        return Ok(i32::from(a[0] == T::default()));
    }
    if n == 1 {
        let active = factor_column(0, m, 1, a, ld, &mut ipiv[0])?;
        return Ok(i32::from(!active));
    }
    let n1 = order / 2;
    let n2 = n - n1;
    let first = recursive(m, n1, a, ld, ipiv)?;
    laswp(
        n2 as i32,
        &mut a[n1 * ld..],
        ld as i32,
        1,
        n1 as i32,
        ipiv,
        1,
    )?;
    trailing(m, n2, n1, a, ld)?;
    let second = recursive(m - n1, n2, &mut a[n1 * ld + n1..], ld, &mut ipiv[n1..])?;
    for p in &mut ipiv[n1..order] {
        *p = plus(*p, n1 as i32)?;
    }
    laswp(
        n1 as i32,
        a,
        ld as i32,
        n1 as i32 + 1,
        order as i32,
        ipiv,
        1,
    )?;
    Ok(if first == 0 && second > 0 {
        plus(second, n1 as i32)?
    } else {
        first
    })
}

fn blocked<T: Pivoted>(
    m: usize,
    n: usize,
    a: &mut [T],
    ld: usize,
    ipiv: &mut [i32],
    nb: usize,
) -> Outcome<i32> {
    if nb <= 1 || nb >= m.min(n) {
        return recursive(m, n, a, ld, ipiv);
    }
    let mut info = 0;
    for j in (0..m.min(n)).step_by(nb) {
        let jb = nb.min(m.min(n) - j);
        let start = j * ld + j;
        let inner = recursive(m - j, jb, &mut a[start..], ld, &mut ipiv[j..])?;
        if info == 0 && inner > 0 {
            info = plus(inner, j as i32)?;
        }
        let after = j + jb;
        for p in &mut ipiv[j..after] {
            *p = plus(*p, j as i32)?;
        }
        laswp(j as i32, a, ld as i32, j as i32 + 1, after as i32, ipiv, 1)?;
        if after < n {
            laswp(
                (n - after) as i32,
                &mut a[after * ld..],
                ld as i32,
                j as i32 + 1,
                after as i32,
                ipiv,
                1,
            )?;
            trailing(m - j, n - after, jb, &mut a[start..], ld)?;
        }
        plus(j as i32 + 1, nb as i32)?;
    }
    Ok(info)
}

enum Algorithm {
    LevelTwo,
    Recursive,
    Blocked,
}

fn factor<T: Pivoted>(
    name: &[u8],
    algorithm: Algorithm,
    M: i32,
    N: i32,
    A: &mut [T],
    LDA: i32,
    IPIV: &mut [i32],
) -> Outcome<i32> {
    check(M, N, LDA, name)?;
    if M == 0 || N == 0 {
        return Ok(0);
    }
    let (m, n, ld) = (M as usize, N as usize, LDA as usize);
    super::storage("ipiv", IPIV.len(), m.min(n))?;
    let required = Mat::new(0, 0, "a").sub(m - 1, n - 1, ld)?.base + 1;
    if A.len() < required {
        return Err(DenseError::InsufficientStorage {
            array: "a",
            required,
            actual: A.len(),
        }
        .into());
    }
    match algorithm {
        Algorithm::LevelTwo => level_two(m, n, A, ld, IPIV),
        Algorithm::Recursive => recursive(m, n, A, ld, IPIV),
        Algorithm::Blocked => {
            let mut routine = *b"DGETRF";
            routine[0] = name[0];
            let nb = super::ILAENV(1, &routine, b" ", M, N, -1, -1)?;
            blocked(m, n, A, ld, IPIV, nb as usize)
        }
    }
}

fn gesv<T: Pivoted>(
    name: &[u8],
    N: i32,
    NRHS: i32,
    A: &mut [T],
    LDA: i32,
    IPIV: &mut [i32],
    B: &mut [T],
    LDB: i32,
) -> Outcome<i32> {
    nonnegative(name, N, 1)?;
    nonnegative(name, NRHS, 2)?;
    leading(name, LDA, N, 4)?;
    leading(name, LDB, N, 7)?;
    let info = factor(name, Algorithm::Blocked, N, N, A, LDA, IPIV)?;
    if info != 0 {
        return Ok(info);
    }
    super::factor_ops::getrs(name, b'N', N, NRHS, A, LDA, IPIV, B, LDB)
}

lapack! {
    pub fn SGETF2(M, N, A:out, LDA, IPIV:pivots) { "sgetf2.f", f32, i32, factor(Algorithm::LevelTwo) }
    pub fn DGETF2(M, N, A:out, LDA, IPIV:pivots) { "dgetf2.f", f64, i32, factor(Algorithm::LevelTwo) }
    pub fn CGETF2(M, N, A:out, LDA, IPIV:pivots) { "cgetf2.f", Complex32, i32, factor(Algorithm::LevelTwo) }
    pub fn ZGETF2(M, N, A:out, LDA, IPIV:pivots) { "zgetf2.f", Complex64, i32, factor(Algorithm::LevelTwo) }
    pub fn SGETRF2(M, N, A:out, LDA, IPIV:pivots) { "sgetrf2.f", f32, i32, factor(Algorithm::Recursive) }
    pub fn DGETRF2(M, N, A:out, LDA, IPIV:pivots) { "dgetrf2.f", f64, i32, factor(Algorithm::Recursive) }
    pub fn CGETRF2(M, N, A:out, LDA, IPIV:pivots) { "cgetrf2.f", Complex32, i32, factor(Algorithm::Recursive) }
    pub fn ZGETRF2(M, N, A:out, LDA, IPIV:pivots) { "zgetrf2.f", Complex64, i32, factor(Algorithm::Recursive) }
    pub fn SGETRF(M, N, A:out, LDA, IPIV:pivots) { "sgetrf.f", f32, i32, factor(Algorithm::Blocked) }
    pub fn DGETRF(M, N, A:out, LDA, IPIV:pivots) { "dgetrf.f", f64, i32, factor(Algorithm::Blocked) }
    pub fn CGETRF(M, N, A:out, LDA, IPIV:pivots) { "cgetrf.f", Complex32, i32, factor(Algorithm::Blocked) }
    pub fn ZGETRF(M, N, A:out, LDA, IPIV:pivots) { "zgetrf.f", Complex64, i32, factor(Algorithm::Blocked) }
    pub fn SGESV(N, NRHS, A:out, LDA, IPIV:pivots, B:out, LDB) { "sgesv.f", f32, i32, gesv }
    pub fn DGESV(N, NRHS, A:out, LDA, IPIV:pivots, B:out, LDB) { "dgesv.f", f64, i32, gesv }
    pub fn CGESV(N, NRHS, A:out, LDA, IPIV:pivots, B:out, LDB) { "cgesv.f", Complex32, i32, gesv }
    pub fn ZGESV(N, NRHS, A:out, LDA, IPIV:pivots, B:out, LDB) { "zgesv.f", Complex64, i32, gesv }
}
