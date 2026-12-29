// Direct port of LAPACK DTRTI2/DTRTRI/DGETRI at
// 12d825396fcef1e0a1b27be9f119f9e554621e55, version 3.7.0.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation; 2000-2017 University of California Berkeley; 2006-2017
// University of Colorado Denver. See licenses/lapack-LICENSE.

//! In-place triangular and LU-factor inverse kernels. Source argument checks,
//! WORK(1) updates, traversal and partial mutations are retained. Safe storage
//! and default-INTEGER overflow errors are separate from original INFO/STOP.
//! Unit diagonals and the opposite triangle are not read or changed.
#![allow(non_snake_case)]

use crate::blas::matrix::LSAME;
use crate::blas::matrix_in::{dgemm_in, dgemv_in};
use crate::blas::triangular::{dtrmm_in, dtrmv_in, dtrsm_in};
use crate::dense::{Buffer, Mat, Storage, VecView, dscal_in, dswap_in};
use crate::lapack::{ILAENV, LapackError, illegal};

fn add(a: i32, b: i32) -> Result<i32, LapackError> {
    a.checked_add(b).ok_or(LapackError::IntegerOverflow)
}
fn mul(a: i32, b: i32) -> Result<i32, LapackError> {
    a.checked_mul(b).ok_or(LapackError::IntegerOverflow)
}
fn u(value: i32) -> Result<usize, LapackError> {
    usize::try_from(value).map_err(|_| LapackError::IntegerOverflow)
}
fn triangular_arguments(
    name: &[u8],
    UPLO: u8,
    DIAG: u8,
    N: i32,
    LDA: i32,
) -> Result<(bool, bool), LapackError> {
    let UPPER = LSAME(UPLO, b'U');
    let NOUNIT = LSAME(DIAG, b'N');
    if !UPPER && !LSAME(UPLO, b'L') {
        return Err(illegal(name, -1));
    }
    if !NOUNIT && !LSAME(DIAG, b'U') {
        return Err(illegal(name, -2));
    }
    if N < 0 {
        return Err(illegal(name, -3));
    }
    if LDA < 1.max(N) {
        return Err(illegal(name, -5));
    }
    Ok((UPPER, NOUNIT))
}

/// Level-2 triangular inverse. Unlike DTRTRI this does not pre-scan zero
/// diagonal entries: the source divisions by zero are performed.
pub fn DTRTI2(UPLO: u8, DIAG: u8, N: i32, A: &mut [f64], LDA: i32) -> Result<i32, LapackError> {
    let mut storage = Storage::new(vec![Buffer::Write(A)]);
    dtrti2_in(&mut storage, UPLO, DIAG, N, Mat::new(0, 0, "a"), LDA)
}

pub(crate) fn dtrti2_in(
    storage: &mut Storage<'_>,
    UPLO: u8,
    DIAG: u8,
    N: i32,
    A: Mat,
    LDA: i32,
) -> Result<i32, LapackError> {
    let (UPPER, NOUNIT) = triangular_arguments(b"DTRTI2", UPLO, DIAG, N, LDA)?;
    let ld = u(LDA)?;
    if UPPER {
        for J in 0..N {
            let AJJ = if NOUNIT {
                let inverse = 1.0 / storage.get(A, u(J)?, u(J)?, ld)?;
                storage.set(A, u(J)?, u(J)?, ld, inverse)?;
                -storage.get(A, u(J)?, u(J)?, ld)?
            } else {
                -1.0
            };
            let column = A.sub(0, u(J)?, ld)?.vector();
            dtrmv_in(storage, b'U', b'N', DIAG, J, A, LDA, column, 1)?;
            dscal_in(storage, J, AJJ, column, 1)?;
        }
    } else {
        for J in (0..N).rev() {
            let AJJ = if NOUNIT {
                let inverse = 1.0 / storage.get(A, u(J)?, u(J)?, ld)?;
                storage.set(A, u(J)?, u(J)?, ld, inverse)?;
                -storage.get(A, u(J)?, u(J)?, ld)?
            } else {
                -1.0
            };
            if J < N - 1 {
                let below = add(J, 1)?;
                let column = A.sub(u(below)?, u(J)?, ld)?.vector();
                dtrmv_in(
                    storage,
                    b'L',
                    b'N',
                    DIAG,
                    N - below,
                    A.sub(u(below)?, u(below)?, ld)?,
                    LDA,
                    column,
                    1,
                )?;
                dscal_in(storage, N - below, AJJ, column, 1)?;
            }
        }
    }
    Ok(0)
}

/// Blocked triangular inverse. A zero non-unit diagonal returns positive INFO
/// before any matrix element is changed; NaN is not equal to zero.
pub fn DTRTRI(UPLO: u8, DIAG: u8, N: i32, A: &mut [f64], LDA: i32) -> Result<i32, LapackError> {
    let mut storage = Storage::new(vec![Buffer::Write(A)]);
    dtrtri_in(&mut storage, UPLO, DIAG, N, Mat::new(0, 0, "a"), LDA)
}

pub(crate) fn dtrtri_in(
    storage: &mut Storage<'_>,
    UPLO: u8,
    DIAG: u8,
    N: i32,
    A: Mat,
    LDA: i32,
) -> Result<i32, LapackError> {
    let (UPPER, NOUNIT) = triangular_arguments(b"DTRTRI", UPLO, DIAG, N, LDA)?;
    if N == 0 {
        return Ok(0);
    }
    let ld = u(LDA)?;
    if NOUNIT {
        for INFO in 0..N {
            if storage.get(A, u(INFO)?, u(INFO)?, ld)? == 0.0 {
                return add(INFO, 1);
            }
        }
    }
    let NB = ILAENV(1, b"DTRTRI", &[UPLO, DIAG], N, -1, -1, -1)?;
    if NB <= 1 || NB >= N {
        return dtrti2_in(storage, UPLO, DIAG, N, A, LDA);
    }
    if UPPER {
        let mut J = 0;
        while J < N {
            let JB = NB.min(N - J);
            let column = A.sub(0, u(J)?, ld)?;
            dtrmm_in(
                storage, b'L', b'U', b'N', DIAG, J, JB, 1.0, A, LDA, column, LDA,
            )?;
            dtrsm_in(
                storage,
                b'R',
                b'U',
                b'N',
                DIAG,
                J,
                JB,
                -1.0,
                A.sub(u(J)?, u(J)?, ld)?,
                LDA,
                column,
                LDA,
            )?;
            dtrti2_in(storage, b'U', DIAG, JB, A.sub(u(J)?, u(J)?, ld)?, LDA)?;
            J = add(J, NB)?;
        }
    } else {
        let NN = mul((N - 1) / NB, NB)?;
        let mut J = NN;
        loop {
            let JB = NB.min(N - J);
            let below = add(J, JB)?;
            if below < N {
                let column = A.sub(u(below)?, u(J)?, ld)?;
                dtrmm_in(
                    storage,
                    b'L',
                    b'L',
                    b'N',
                    DIAG,
                    N - below,
                    JB,
                    1.0,
                    A.sub(u(below)?, u(below)?, ld)?,
                    LDA,
                    column,
                    LDA,
                )?;
                dtrsm_in(
                    storage,
                    b'R',
                    b'L',
                    b'N',
                    DIAG,
                    N - below,
                    JB,
                    -1.0,
                    A.sub(u(J)?, u(J)?, ld)?,
                    LDA,
                    column,
                    LDA,
                )?;
            }
            dtrti2_in(storage, b'L', DIAG, JB, A.sub(u(J)?, u(J)?, ld)?, LDA)?;
            if J < NB {
                break;
            }
            J -= NB;
        }
    }
    Ok(0)
}

/// Invert the factors from DGETRF. WORK(1) is assigned before validating N,
/// LDA and LWORK, also on query, original STOP and singular-return paths.
/// Actual accesses are checked safely; the source requires nonaliasing arrays
/// and valid 1-based IPIV entries. The last pivot is never referenced.
pub fn DGETRI(
    N: i32,
    A: &mut [f64],
    LDA: i32,
    IPIV: &[i32],
    WORK: &mut [f64],
    LWORK: i32,
) -> Result<i32, LapackError> {
    let mut storage = Storage::new(vec![Buffer::Write(A), Buffer::Write(WORK)]);
    dgetri_in(
        &mut storage,
        N,
        Mat::new(0, 0, "a"),
        LDA,
        IPIV,
        VecView::new(1, 0, "work"),
        LWORK,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dgetri_in(
    storage: &mut Storage<'_>,
    N: i32,
    A: Mat,
    LDA: i32,
    IPIV: &[i32],
    WORK: VecView,
    LWORK: i32,
) -> Result<i32, LapackError> {
    let mut NB = ILAENV(1, b"DGETRI", b" ", N, -1, -1, -1)?;
    let LWKOPT = mul(N, NB)?;
    storage.vset(WORK, 0, f64::from(LWKOPT))?;
    let LQUERY = LWORK == -1;
    if N < 0 {
        return Err(illegal(b"DGETRI", -1));
    }
    if LDA < 1.max(N) {
        return Err(illegal(b"DGETRI", -3));
    }
    if LWORK < 1.max(N) && !LQUERY {
        return Err(illegal(b"DGETRI", -6));
    }
    if LQUERY || N == 0 {
        return Ok(0);
    }
    let INFO = dtrtri_in(storage, b'U', b'N', N, A, LDA)?;
    if INFO > 0 {
        return Ok(INFO);
    }
    let mut NBMIN = 2;
    let LDWORK = N;
    let IWS;
    if NB > 1 && NB < N {
        IWS = mul(LDWORK, NB)?.max(1);
        if LWORK < IWS {
            NB = LWORK / LDWORK;
            NBMIN = 2.max(ILAENV(2, b"DGETRI", b" ", N, -1, -1, -1)?);
        }
    } else {
        IWS = N;
    }
    let ld = u(LDA)?;
    if NB < NBMIN || NB >= N {
        for J in (0..N).rev() {
            for I in add(J, 1)?..N {
                let value = storage.get(A, u(I)?, u(J)?, ld)?;
                storage.vset(WORK, u(I)?, value)?;
                storage.set(A, u(I)?, u(J)?, ld, 0.0)?;
            }
            if J < N - 1 {
                let next = add(J, 1)?;
                dgemv_in(
                    storage,
                    b'N',
                    N,
                    N - next,
                    -1.0,
                    A.sub(0, u(next)?, ld)?,
                    LDA,
                    WORK.sub(u(next)?)?,
                    1,
                    1.0,
                    A.sub(0, u(J)?, ld)?.vector(),
                    1,
                )?;
            }
        }
    } else {
        let NN = mul((N - 1) / NB, NB)?;
        let mut J = NN;
        loop {
            let JB = NB.min(N - J);
            for JJ in J..add(J, JB)? {
                for I in add(JJ, 1)?..N {
                    // WORK(I+(JJ-J)*LDWORK) is an explicit default-INTEGER
                    // expression, unlike A's native-size column addresses.
                    let index1 = add(add(I, 1)?, mul(JJ - J, LDWORK)?)?;
                    let value = storage.get(A, u(I)?, u(JJ)?, ld)?;
                    storage.vset(WORK, u(index1 - 1)?, value)?;
                    storage.set(A, u(I)?, u(JJ)?, ld, 0.0)?;
                }
            }
            let below = add(J, JB)?;
            if below < N {
                dgemm_in(
                    storage,
                    b'N',
                    b'N',
                    N,
                    JB,
                    N - below,
                    -1.0,
                    A.sub(0, u(below)?, ld)?,
                    LDA,
                    WORK.sub(u(below)?)?.matrix(),
                    LDWORK,
                    1.0,
                    A.sub(0, u(J)?, ld)?,
                    LDA,
                )?;
            }
            dtrsm_in(
                storage,
                b'R',
                b'L',
                b'N',
                b'U',
                N,
                JB,
                1.0,
                WORK.sub(u(J)?)?.matrix(),
                LDWORK,
                A.sub(0, u(J)?, ld)?,
                LDA,
            )?;
            if J < NB {
                break;
            }
            J -= NB;
        }
    }
    for J in (0..N - 1).rev() {
        let JP = *IPIV.get(u(J)?).ok_or(LapackError::InsufficientStorage {
            array: "ipiv",
            required: u(J)? + 1,
            actual: IPIV.len(),
        })?;
        if JP != add(J, 1)? {
            let column = JP.checked_sub(1).ok_or(LapackError::IntegerOverflow)?;
            dswap_in(
                storage,
                N,
                A.sub(0, u(J)?, ld)?.vector(),
                1,
                A.sub(0, u(column)?, ld)?.vector(),
                1,
            )?;
        }
    }
    storage.vset(WORK, 0, f64::from(IWS))?;
    Ok(0)
}
