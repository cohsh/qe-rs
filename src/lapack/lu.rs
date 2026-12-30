// Direct port of LAPACK 3.7.0 at 12d825396fcef1e0a1b27be9f119f9e554621e55:
// INSTALL/{s,d}lamch.f and SRC/{dlaswp,dgetrf2,dgetrf}.f.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation; 2000-2017 University of California Berkeley; 2006-2017
// University of Colorado Denver. See licenses/lapack-LICENSE.

//! Recursive and blocked LU. Pivot indices retain Fortran's one-based values.
//! Safe storage/integer errors are distinct from original XERBLA and INFO.
#![allow(non_snake_case)]

use super::LapackError;
use crate::dense::{Buffer, Mat, Storage, VecView};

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

pub fn DGETRF2(
    M: i32,
    N: i32,
    A: &mut [f64],
    LDA: i32,
    IPIV: &mut [i32],
) -> Result<i32, LapackError> {
    let mut storage = Storage::new(vec![Buffer::Write(A)]);
    dgetrf2_in(&mut storage, M, N, Mat::new(0, 0, "a"), LDA, IPIV)
}

pub(crate) fn dgetrf2_in(
    storage: &mut Storage<'_>,
    M: i32,
    N: i32,
    A: Mat,
    LDA: i32,
    IPIV: &mut [i32],
) -> Result<i32, LapackError> {
    check(M, N, LDA, b"DGETRF2")?;
    if M == 0 || N == 0 {
        return Ok(0);
    }
    super::storage("ipiv", IPIV.len(), M.min(N) as usize)?;
    let ld = LDA as usize;
    let mut INFO = 0;
    if M == 1 {
        IPIV[0] = 1;
        if storage.get(A, 0, 0, ld)? == 0.0 {
            INFO = 1;
        }
    } else if N == 1 {
        let SFMIN = DLAMCH(b'S');
        let column = VecView::new(A.buffer, A.base, "a");
        let I = crate::blas::vector::IDAMAX(M, storage.slice(column)?, 1)?;
        IPIV[0] = I;
        if storage.get(A, (I - 1) as usize, 0, ld)? != 0.0 {
            if I != 1 {
                let TEMP = storage.get(A, 0, 0, ld)?;
                let value = storage.get(A, (I - 1) as usize, 0, ld)?;
                storage.set(A, 0, 0, ld, value)?;
                storage.set(A, (I - 1) as usize, 0, ld, TEMP)?;
            }
            if storage.get(A, 0, 0, ld)?.abs() >= SFMIN {
                let factor = 1.0 / storage.get(A, 0, 0, ld)?;
                crate::blas::vector::DSCAL(
                    M - 1,
                    factor,
                    storage.slice_mut(VecView::new(
                        A.buffer,
                        A.base.checked_add(1).ok_or(LapackError::IntegerOverflow)?,
                        "a",
                    ))?,
                    1,
                )?;
            } else {
                for I in 1..M as usize {
                    let value = storage.get(A, I, 0, ld)? / storage.get(A, 0, 0, ld)?;
                    storage.set(A, I, 0, ld, value)?;
                }
            }
        } else {
            INFO = 1;
        }
    } else {
        let N1 = M.min(N) / 2;
        let N2 = N - N1;
        let IINFO = dgetrf2_in(storage, M, N1, A, LDA, IPIV)?;
        if INFO == 0 && IINFO > 0 {
            INFO = IINFO;
        }
        let right = A.sub(0, N1 as usize, ld)?;
        dlaswp_in(storage, N2, right, LDA, 1, N1, IPIV, 1)?;
        crate::blas::triangular::dtrsm_in(
            storage, b'L', b'L', b'N', b'U', N1, N2, 1.0, A, LDA, right, LDA,
        )?;
        let bottom = A.sub(N1 as usize, 0, ld)?;
        let corner = A.sub(N1 as usize, N1 as usize, ld)?;
        crate::blas::matrix_in::dgemm_in(
            storage,
            b'N',
            b'N',
            M - N1,
            N2,
            N1,
            -1.0,
            bottom,
            LDA,
            right,
            LDA,
            1.0,
            corner,
            LDA,
        )?;
        let IINFO = dgetrf2_in(storage, M - N1, N2, corner, LDA, &mut IPIV[N1 as usize..])?;
        if INFO == 0 && IINFO > 0 {
            INFO = plus(IINFO, N1)?;
        }
        for entry in &mut IPIV[N1 as usize..M.min(N) as usize] {
            *entry = plus(*entry, N1)?;
        }
        dlaswp_in(storage, N1, A, LDA, plus(N1, 1)?, M.min(N), IPIV, 1)?;
    }
    Ok(INFO)
}

pub fn DGETRF(
    M: i32,
    N: i32,
    A: &mut [f64],
    LDA: i32,
    IPIV: &mut [i32],
) -> Result<i32, LapackError> {
    let mut storage = Storage::new(vec![Buffer::Write(A)]);
    dgetrf_in(&mut storage, M, N, Mat::new(0, 0, "a"), LDA, IPIV)
}

pub(crate) fn dgetrf_in(
    storage: &mut Storage<'_>,
    M: i32,
    N: i32,
    A: Mat,
    LDA: i32,
    IPIV: &mut [i32],
) -> Result<i32, LapackError> {
    check(M, N, LDA, b"DGETRF")?;
    if M == 0 || N == 0 {
        return Ok(0);
    }
    let NB = super::ILAENV(1, b"DGETRF", b" ", M, N, -1, -1)?;
    if NB <= 1 || NB >= M.min(N) {
        return dgetrf2_in(storage, M, N, A, LDA, IPIV);
    }
    let mut INFO = 0;
    let mut J = 1;
    let ld = LDA as usize;
    while J <= M.min(N) {
        let JB = (M.min(N) - J + 1).min(NB);
        let a11 = A.sub((J - 1) as usize, (J - 1) as usize, ld)?;
        let start = (J - 1) as usize;
        super::storage("ipiv", IPIV.len(), start)?;
        let IINFO = dgetrf2_in(storage, M - J + 1, JB, a11, LDA, &mut IPIV[start..])?;
        if INFO == 0 && IINFO > 0 {
            INFO = plus(IINFO, J - 1)?;
        }
        let after = plus(J, JB)?;
        for I in J..=M.min(after - 1) {
            IPIV[(I - 1) as usize] = plus(J - 1, IPIV[(I - 1) as usize])?;
        }
        dlaswp_in(storage, J - 1, A, LDA, J, after - 1, IPIV, 1)?;
        if after <= N {
            let a12 = A.sub((J - 1) as usize, (after - 1) as usize, ld)?;
            dlaswp_in(
                storage,
                N - after + 1,
                A.sub(0, (after - 1) as usize, ld)?,
                LDA,
                J,
                after - 1,
                IPIV,
                1,
            )?;
            crate::blas::triangular::dtrsm_in(
                storage,
                b'L',
                b'L',
                b'N',
                b'U',
                JB,
                N - after + 1,
                1.0,
                a11,
                LDA,
                a12,
                LDA,
            )?;
            if after <= M {
                crate::blas::matrix_in::dgemm_in(
                    storage,
                    b'N',
                    b'N',
                    M - after + 1,
                    N - after + 1,
                    JB,
                    -1.0,
                    A.sub((after - 1) as usize, (J - 1) as usize, ld)?,
                    LDA,
                    a12,
                    LDA,
                    1.0,
                    A.sub((after - 1) as usize, (after - 1) as usize, ld)?,
                    LDA,
                )?;
            }
        }
        J = plus(J, NB)?;
    }
    Ok(INFO)
}
