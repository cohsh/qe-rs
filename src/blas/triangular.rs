// Direct translations of BLAS/SRC/{dtrmv,dtrmm,dtrsm}.f at LAPACK commit
// 12d825396fcef1e0a1b27be9f119f9e554621e55, Reference BLAS 3.7.0.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver, and NAG Ltd. See licenses/lapack-LICENSE.

//! Triangular BLAS with original argument validation and indexed operation
//! order. Internal descriptors permit logically disjoint submatrices in one
//! owner without constructing overlapping Rust references. Unit diagonals and
//! unused triangles are never read. IEEE exception flags/traps are not modeled.
#![allow(non_snake_case)]
// Indexed accumulation and multiplication operand order follow the Fortran.
#![allow(clippy::too_many_arguments, clippy::assign_op_pattern)]

use super::matrix::{LSAME, MatrixError};
use crate::dense::{Buffer, Mat, Storage, VecView};
use crate::lapack::XERBLA;

fn illegal(routine: &[u8], argument: i32) -> MatrixError {
    MatrixError::Xerbla {
        event: XERBLA(routine, argument),
    }
}

/// x := op(A)*x. Transpose and conjugate transpose are identical for real A.
pub fn DTRMV(
    UPLO: u8,
    TRANS: u8,
    DIAG: u8,
    N: i32,
    A: &[f64],
    LDA: i32,
    X: &mut [f64],
    INCX: i32,
) -> Result<(), MatrixError> {
    let mut storage = Storage::new(vec![Buffer::Read(A), Buffer::Write(X)]);
    dtrmv_in(
        &mut storage,
        UPLO,
        TRANS,
        DIAG,
        N,
        Mat::new(0, 0, "a"),
        LDA,
        VecView::new(1, 0, "x"),
        INCX,
    )
}

/// B := alpha*op(A)*B or alpha*B*op(A), retaining the reference loop nests.
pub fn DTRMM(
    SIDE: u8,
    UPLO: u8,
    TRANSA: u8,
    DIAG: u8,
    M: i32,
    N: i32,
    ALPHA: f64,
    A: &[f64],
    LDA: i32,
    B: &mut [f64],
    LDB: i32,
) -> Result<(), MatrixError> {
    let mut storage = Storage::new(vec![Buffer::Read(A), Buffer::Write(B)]);
    dtrmm_in(
        &mut storage,
        SIDE,
        UPLO,
        TRANSA,
        DIAG,
        M,
        N,
        ALPHA,
        Mat::new(0, 0, "a"),
        LDA,
        Mat::new(1, 0, "b"),
        LDB,
    )
}

/// Solve op(A)*B=alpha*B or B*op(A)=alpha*B. Singular diagonals are not
/// diagnosed by BLAS: the original branch-dependent IEEE arithmetic remains.
pub fn DTRSM(
    SIDE: u8,
    UPLO: u8,
    TRANSA: u8,
    DIAG: u8,
    M: i32,
    N: i32,
    ALPHA: f64,
    A: &[f64],
    LDA: i32,
    B: &mut [f64],
    LDB: i32,
) -> Result<(), MatrixError> {
    let mut storage = Storage::new(vec![Buffer::Read(A), Buffer::Write(B)]);
    dtrsm_in(
        &mut storage,
        SIDE,
        UPLO,
        TRANSA,
        DIAG,
        M,
        N,
        ALPHA,
        Mat::new(0, 0, "a"),
        LDA,
        Mat::new(1, 0, "b"),
        LDB,
    )
}

pub(crate) fn dtrmv_in(
    storage: &mut Storage<'_>,
    UPLO: u8,
    TRANS: u8,
    DIAG: u8,
    N: i32,
    A: Mat,
    LDA: i32,
    X: VecView,
    INCX: i32,
) -> Result<(), MatrixError> {
    let upper = LSAME(UPLO, b'U');
    let nota = LSAME(TRANS, b'N');
    let NOUNIT = LSAME(DIAG, b'N');
    let INFO = if !upper && !LSAME(UPLO, b'L') {
        1
    } else if !nota && !LSAME(TRANS, b'T') && !LSAME(TRANS, b'C') {
        2
    } else if !NOUNIT && !LSAME(DIAG, b'U') {
        3
    } else if N < 0 {
        4
    } else if LDA < 1.max(N) {
        6
    } else if INCX == 0 {
        8
    } else {
        0
    };
    if INFO != 0 {
        return Err(illegal(b"DTRMV ", INFO));
    }
    if N == 0 {
        return Ok(());
    }
    let KX = if INCX <= 0 {
        (N - 1)
            .checked_mul(INCX)
            .and_then(|v| 1_i32.checked_sub(v))
            .ok_or(MatrixError::IntegerOverflow)?
    } else {
        1
    };
    let end = i64::from(KX) + i64::from(N - 1) * i64::from(INCX);
    let end = i32::try_from(end).map_err(|_| MatrixError::IntegerOverflow)?;
    if INCX != 1 {
        // Every non-unit-stride nest explicitly updates JX after the last use.
        if (nota && upper) || (!nota && !upper) {
            end.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
        } else {
            KX.checked_sub(INCX).ok_or(MatrixError::IntegerOverflow)?;
        }
    }
    let (N, LDA) = (N as usize, LDA as usize);
    let xi = |J: usize| -> usize { (i64::from(KX) - 1 + J as i64 * i64::from(INCX)) as usize };
    macro_rules! ar {
        ($I:expr,$J:expr) => {
            storage.get(A, $I, $J, LDA)?
        };
    }
    macro_rules! xr {
        ($I:expr) => {
            storage.vget(X, xi($I))?
        };
    }
    macro_rules! xw {
        ($I:expr,$v:expr) => {{
            let value = $v;
            storage.vset(X, xi($I), value)?;
        }};
    }
    // Unit and non-unit stride branches have identical arithmetic sequences;
    // xi reproduces their already-checked explicit INTEGER index updates.
    if nota {
        if upper {
            for J in 0..N {
                if xr!(J) != 0.0 {
                    let TEMP = xr!(J);
                    for I in 0..J {
                        xw!(I, xr!(I) + TEMP * ar!(I, J));
                    }
                    if NOUNIT {
                        xw!(J, xr!(J) * ar!(J, J));
                    }
                }
            }
        } else {
            for J in (0..N).rev() {
                if xr!(J) != 0.0 {
                    let TEMP = xr!(J);
                    for I in (J + 1..N).rev() {
                        xw!(I, xr!(I) + TEMP * ar!(I, J));
                    }
                    if NOUNIT {
                        xw!(J, xr!(J) * ar!(J, J));
                    }
                }
            }
        }
    } else if upper {
        for J in (0..N).rev() {
            let mut TEMP = xr!(J);
            if NOUNIT {
                TEMP = TEMP * ar!(J, J);
            }
            for I in (0..J).rev() {
                TEMP += ar!(I, J) * xr!(I);
            }
            xw!(J, TEMP);
        }
    } else {
        for J in 0..N {
            let mut TEMP = xr!(J);
            if NOUNIT {
                TEMP = TEMP * ar!(J, J);
            }
            for I in J + 1..N {
                TEMP += ar!(I, J) * xr!(I);
            }
            xw!(J, TEMP);
        }
    }
    Ok(())
}

fn matrix_arguments(
    routine: &[u8],
    SIDE: u8,
    UPLO: u8,
    TRANSA: u8,
    DIAG: u8,
    M: i32,
    N: i32,
    LDA: i32,
    LDB: i32,
) -> Result<(), MatrixError> {
    let LSIDE = LSAME(SIDE, b'L');
    let NROWA = if LSIDE { M } else { N };
    let INFO = if !LSIDE && !LSAME(SIDE, b'R') {
        1
    } else if !LSAME(UPLO, b'U') && !LSAME(UPLO, b'L') {
        2
    } else if !LSAME(TRANSA, b'N') && !LSAME(TRANSA, b'T') && !LSAME(TRANSA, b'C') {
        3
    } else if !LSAME(DIAG, b'U') && !LSAME(DIAG, b'N') {
        4
    } else if M < 0 {
        5
    } else if N < 0 {
        6
    } else if LDA < 1.max(NROWA) {
        9
    } else if LDB < 1.max(M) {
        11
    } else {
        0
    };
    if INFO == 0 {
        Ok(())
    } else {
        Err(illegal(routine, INFO))
    }
}

pub(crate) fn dtrmm_in(
    storage: &mut Storage<'_>,
    SIDE: u8,
    UPLO: u8,
    TRANSA: u8,
    DIAG: u8,
    M: i32,
    N: i32,
    ALPHA: f64,
    A: Mat,
    LDA: i32,
    B: Mat,
    LDB: i32,
) -> Result<(), MatrixError> {
    matrix_arguments(b"DTRMM ", SIDE, UPLO, TRANSA, DIAG, M, N, LDA, LDB)?;
    if M == 0 || N == 0 {
        return Ok(());
    }
    let (M, N, LDA, LDB) = (M as usize, N as usize, LDA as usize, LDB as usize);
    macro_rules! ar {
        ($I:expr,$J:expr) => {
            storage.get(A, $I, $J, LDA)?
        };
    }
    macro_rules! br {
        ($I:expr,$J:expr) => {
            storage.get(B, $I, $J, LDB)?
        };
    }
    macro_rules! bw {
        ($I:expr,$J:expr,$v:expr) => {{
            let value = $v;
            storage.set(B, $I, $J, LDB, value)?;
        }};
    }
    if ALPHA == 0.0 {
        for J in 0..N {
            for I in 0..M {
                bw!(I, J, 0.0);
            }
        }
        return Ok(());
    }
    let LSIDE = LSAME(SIDE, b'L');
    let UPPER = LSAME(UPLO, b'U');
    let nota = LSAME(TRANSA, b'N');
    let NOUNIT = LSAME(DIAG, b'N');
    if LSIDE {
        if nota {
            if UPPER {
                for J in 0..N {
                    for K in 0..M {
                        if br!(K, J) != 0.0 {
                            let mut TEMP = ALPHA * br!(K, J);
                            for I in 0..K {
                                bw!(I, J, br!(I, J) + TEMP * ar!(I, K));
                            }
                            if NOUNIT {
                                TEMP = TEMP * ar!(K, K);
                            }
                            bw!(K, J, TEMP);
                        }
                    }
                }
            } else {
                for J in 0..N {
                    for K in (0..M).rev() {
                        if br!(K, J) != 0.0 {
                            let TEMP = ALPHA * br!(K, J);
                            bw!(K, J, TEMP);
                            if NOUNIT {
                                bw!(K, J, br!(K, J) * ar!(K, K));
                            }
                            for I in K + 1..M {
                                bw!(I, J, br!(I, J) + TEMP * ar!(I, K));
                            }
                        }
                    }
                }
            }
        } else if UPPER {
            for J in 0..N {
                for I in (0..M).rev() {
                    let mut TEMP = br!(I, J);
                    if NOUNIT {
                        TEMP = TEMP * ar!(I, I);
                    }
                    for K in 0..I {
                        TEMP += ar!(K, I) * br!(K, J);
                    }
                    bw!(I, J, ALPHA * TEMP);
                }
            }
        } else {
            for J in 0..N {
                for I in 0..M {
                    let mut TEMP = br!(I, J);
                    if NOUNIT {
                        TEMP = TEMP * ar!(I, I);
                    }
                    for K in I + 1..M {
                        TEMP += ar!(K, I) * br!(K, J);
                    }
                    bw!(I, J, ALPHA * TEMP);
                }
            }
        }
    } else if nota {
        if UPPER {
            for J in (0..N).rev() {
                let mut TEMP = ALPHA;
                if NOUNIT {
                    TEMP = TEMP * ar!(J, J);
                }
                for I in 0..M {
                    bw!(I, J, TEMP * br!(I, J));
                }
                for K in 0..J {
                    if ar!(K, J) != 0.0 {
                        TEMP = ALPHA * ar!(K, J);
                        for I in 0..M {
                            bw!(I, J, br!(I, J) + TEMP * br!(I, K));
                        }
                    }
                }
            }
        } else {
            for J in 0..N {
                let mut TEMP = ALPHA;
                if NOUNIT {
                    TEMP = TEMP * ar!(J, J);
                }
                for I in 0..M {
                    bw!(I, J, TEMP * br!(I, J));
                }
                for K in J + 1..N {
                    if ar!(K, J) != 0.0 {
                        TEMP = ALPHA * ar!(K, J);
                        for I in 0..M {
                            bw!(I, J, br!(I, J) + TEMP * br!(I, K));
                        }
                    }
                }
            }
        }
    } else if UPPER {
        for K in 0..N {
            for J in 0..K {
                if ar!(J, K) != 0.0 {
                    let TEMP = ALPHA * ar!(J, K);
                    for I in 0..M {
                        bw!(I, J, br!(I, J) + TEMP * br!(I, K));
                    }
                }
            }
            let mut TEMP = ALPHA;
            if NOUNIT {
                TEMP = TEMP * ar!(K, K);
            }
            if TEMP != 1.0 {
                for I in 0..M {
                    bw!(I, K, TEMP * br!(I, K));
                }
            }
        }
    } else {
        for K in (0..N).rev() {
            for J in K + 1..N {
                if ar!(J, K) != 0.0 {
                    let TEMP = ALPHA * ar!(J, K);
                    for I in 0..M {
                        bw!(I, J, br!(I, J) + TEMP * br!(I, K));
                    }
                }
            }
            let mut TEMP = ALPHA;
            if NOUNIT {
                TEMP = TEMP * ar!(K, K);
            }
            if TEMP != 1.0 {
                for I in 0..M {
                    bw!(I, K, TEMP * br!(I, K));
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn dtrsm_in(
    storage: &mut Storage<'_>,
    SIDE: u8,
    UPLO: u8,
    TRANSA: u8,
    DIAG: u8,
    M: i32,
    N: i32,
    ALPHA: f64,
    A: Mat,
    LDA: i32,
    B: Mat,
    LDB: i32,
) -> Result<(), MatrixError> {
    matrix_arguments(b"DTRSM ", SIDE, UPLO, TRANSA, DIAG, M, N, LDA, LDB)?;
    if M == 0 || N == 0 {
        return Ok(());
    }
    let (M, N, LDA, LDB) = (M as usize, N as usize, LDA as usize, LDB as usize);
    macro_rules! ar {
        ($I:expr,$J:expr) => {
            storage.get(A, $I, $J, LDA)?
        };
    }
    macro_rules! br {
        ($I:expr,$J:expr) => {
            storage.get(B, $I, $J, LDB)?
        };
    }
    macro_rules! bw {
        ($I:expr,$J:expr,$v:expr) => {{
            let value = $v;
            storage.set(B, $I, $J, LDB, value)?;
        }};
    }
    if ALPHA == 0.0 {
        for J in 0..N {
            for I in 0..M {
                bw!(I, J, 0.0);
            }
        }
        return Ok(());
    }
    let LSIDE = LSAME(SIDE, b'L');
    let UPPER = LSAME(UPLO, b'U');
    let nota = LSAME(TRANSA, b'N');
    let NOUNIT = LSAME(DIAG, b'N');
    if LSIDE {
        if nota {
            if UPPER {
                for J in 0..N {
                    if ALPHA != 1.0 {
                        for I in 0..M {
                            bw!(I, J, ALPHA * br!(I, J));
                        }
                    }
                    for K in (0..M).rev() {
                        if br!(K, J) != 0.0 {
                            if NOUNIT {
                                bw!(K, J, br!(K, J) / ar!(K, K));
                            }
                            for I in 0..K {
                                bw!(I, J, br!(I, J) - br!(K, J) * ar!(I, K));
                            }
                        }
                    }
                }
            } else {
                for J in 0..N {
                    if ALPHA != 1.0 {
                        for I in 0..M {
                            bw!(I, J, ALPHA * br!(I, J));
                        }
                    }
                    for K in 0..M {
                        if br!(K, J) != 0.0 {
                            if NOUNIT {
                                bw!(K, J, br!(K, J) / ar!(K, K));
                            }
                            for I in K + 1..M {
                                bw!(I, J, br!(I, J) - br!(K, J) * ar!(I, K));
                            }
                        }
                    }
                }
            }
        } else if UPPER {
            for J in 0..N {
                for I in 0..M {
                    let mut TEMP = ALPHA * br!(I, J);
                    for K in 0..I {
                        TEMP -= ar!(K, I) * br!(K, J);
                    }
                    if NOUNIT {
                        TEMP = TEMP / ar!(I, I);
                    }
                    bw!(I, J, TEMP);
                }
            }
        } else {
            for J in 0..N {
                for I in (0..M).rev() {
                    let mut TEMP = ALPHA * br!(I, J);
                    for K in I + 1..M {
                        TEMP -= ar!(K, I) * br!(K, J);
                    }
                    if NOUNIT {
                        TEMP = TEMP / ar!(I, I);
                    }
                    bw!(I, J, TEMP);
                }
            }
        }
    } else if nota {
        if UPPER {
            for J in 0..N {
                if ALPHA != 1.0 {
                    for I in 0..M {
                        bw!(I, J, ALPHA * br!(I, J));
                    }
                }
                for K in 0..J {
                    if ar!(K, J) != 0.0 {
                        for I in 0..M {
                            bw!(I, J, br!(I, J) - ar!(K, J) * br!(I, K));
                        }
                    }
                }
                if NOUNIT {
                    let TEMP = 1.0 / ar!(J, J);
                    for I in 0..M {
                        bw!(I, J, TEMP * br!(I, J));
                    }
                }
            }
        } else {
            for J in (0..N).rev() {
                if ALPHA != 1.0 {
                    for I in 0..M {
                        bw!(I, J, ALPHA * br!(I, J));
                    }
                }
                for K in J + 1..N {
                    if ar!(K, J) != 0.0 {
                        for I in 0..M {
                            bw!(I, J, br!(I, J) - ar!(K, J) * br!(I, K));
                        }
                    }
                }
                if NOUNIT {
                    let TEMP = 1.0 / ar!(J, J);
                    for I in 0..M {
                        bw!(I, J, TEMP * br!(I, J));
                    }
                }
            }
        }
    } else if UPPER {
        for K in (0..N).rev() {
            if NOUNIT {
                let TEMP = 1.0 / ar!(K, K);
                for I in 0..M {
                    bw!(I, K, TEMP * br!(I, K));
                }
            }
            for J in 0..K {
                if ar!(J, K) != 0.0 {
                    let TEMP = ar!(J, K);
                    for I in 0..M {
                        bw!(I, J, br!(I, J) - TEMP * br!(I, K));
                    }
                }
            }
            if ALPHA != 1.0 {
                for I in 0..M {
                    bw!(I, K, ALPHA * br!(I, K));
                }
            }
        }
    } else {
        for K in 0..N {
            if NOUNIT {
                let TEMP = 1.0 / ar!(K, K);
                for I in 0..M {
                    bw!(I, K, TEMP * br!(I, K));
                }
            }
            for J in K + 1..N {
                if ar!(J, K) != 0.0 {
                    let TEMP = ar!(J, K);
                    for I in 0..M {
                        bw!(I, J, br!(I, J) - TEMP * br!(I, K));
                    }
                }
            }
            if ALPHA != 1.0 {
                for I in 0..M {
                    bw!(I, K, ALPHA * br!(I, K));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod shared_owner_tests {
    use super::*;

    #[test]
    fn submatrices_with_overlapping_bounds_use_disjoint_logical_elements() {
        // A's top two rows and B's bottom two rows occupy the same columns.
        // Their enclosing slice ranges overlap, but no active element aliases.
        let poison = f64::from_bits(0x7ff0000000000042);
        let mut values = [2., poison, 1., 3., 3., 4., 2., 4.];
        let mut storage = Storage::new(vec![Buffer::Write(&mut values)]);
        let a = Mat::new(0, 0, "a");
        let b = a.sub(2, 0, 4).unwrap();
        dtrmm_in(&mut storage, b'L', b'U', b'N', b'N', 2, 2, 1., a, 4, b, 4).unwrap();
        assert_eq!(storage.get(b, 0, 0, 4).unwrap(), 11.);
        assert_eq!(storage.get(b, 1, 0, 4).unwrap(), 12.);
        assert_eq!(storage.get(b, 0, 1, 4).unwrap(), 16.);
        assert_eq!(storage.get(b, 1, 1, 4).unwrap(), 16.);
        dtrsm_in(&mut storage, b'L', b'U', b'N', b'N', 2, 2, 1., a, 4, b, 4).unwrap();
        assert_eq!(storage.get(b, 0, 0, 4).unwrap(), 1.);
        assert_eq!(storage.get(b, 1, 0, 4).unwrap(), 3.);
        assert_eq!(storage.get(b, 0, 1, 4).unwrap(), 2.);
        assert_eq!(storage.get(b, 1, 1, 4).unwrap(), 4.);
        dtrmv_in(&mut storage, b'U', b'N', b'N', 2, a, 4, b.vector(), 4).unwrap();
        assert_eq!(storage.vget(b.vector(), 0).unwrap(), 8.);
        assert_eq!(storage.vget(b.vector(), 4).unwrap(), 8.);
        assert_eq!(storage.get(a, 1, 0, 4).unwrap().to_bits(), poison.to_bits());
        assert_eq!(storage.get(a, 0, 0, 4).unwrap(), 2.);
    }

    #[test]
    fn unused_descriptor_is_not_validated_or_read() {
        let mut b = [3.];
        let mut storage = Storage::new(vec![Buffer::Write(&mut b)]);
        let missing = Mat::new(usize::MAX, usize::MAX, "unit diagonal");
        dtrsm_in(
            &mut storage,
            b'L',
            b'U',
            b'N',
            b'U',
            1,
            1,
            1.,
            missing,
            1,
            Mat::new(0, 0, "b"),
            1,
        )
        .unwrap();
        dtrmm_in(
            &mut storage,
            b'R',
            b'L',
            b'T',
            b'N',
            1,
            1,
            0.,
            missing,
            1,
            Mat::new(0, 0, "b"),
            1,
        )
        .unwrap();
        assert_eq!(b[0].to_bits(), 0);
    }
}
