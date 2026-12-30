// STRMV, STRMM, STRSM, CTRSM, ZTRSM added from the same BLAS/SRC revision, 2026-12-30.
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

use super::access::{Complex32, Complex64, Real, Scalar};
use super::access::{
    LSAME, MatrixError, offset, source_add, source_sub, vector_last, vector_start,
};
use crate::dense::{Buffer, Mat, Storage, VecView};

// x := op(A)*x. Transpose and conjugate transpose are identical for real A.
super::access::matrix_kernel! {
fn dtrmv_kernel<R:Real>(UPLO, TRANS, DIAG, N, A, LDA, X:out, INCX) [R] {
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
}

// Both matrix operations bind disjoint buffers to the same descriptor API.
fn triangular_public<R: Scalar>(
    solve: bool,
    SIDE: u8,
    UPLO: u8,
    TRANSA: u8,
    DIAG: u8,
    M: i32,
    N: i32,
    ALPHA: R,
    A: &[R],
    LDA: i32,
    B: &mut [R],
    LDB: i32,
) -> Result<(), MatrixError> {
    let mut storage = Storage::new(vec![Buffer::Read(A), Buffer::Write(B)]);
    triangular_matrix(
        &mut storage,
        solve,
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

pub(crate) fn dtrmv_in<R: Real>(
    storage: &mut Storage<'_, R>,
    UPLO: u8,
    TRANS: u8,
    DIAG: u8,
    N: i32,
    A: Mat,
    LDA: i32,
    X: VecView,
    INCX: i32,
) -> Result<(), MatrixError> {
    let zero = R::ZERO;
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
        return Err(super::access::illegal_kind::<R>(b"DTRMV ", INFO));
    }
    if N == 0 {
        return Ok(());
    }
    let KX = vector_start(N, INCX)?;
    let end = vector_last(N, INCX, KX)?;
    if INCX != 1 {
        // Every non-unit-stride nest explicitly updates JX after the last use.
        if (nota && upper) || (!nota && !upper) {
            source_add(end, INCX)?;
        } else {
            source_sub(KX, INCX)?;
        }
    }
    let (N, LDA) = (N as usize, LDA as usize);
    let xi = |J| offset(KX, J, INCX);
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
                if xr!(J) != zero {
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
                if xr!(J) != zero {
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

fn matrix_arguments<R: Real>(
    routine: &[u8; 6],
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
        Err(super::access::illegal_kind::<R>(routine, INFO))
    }
}

// Keep LAPACK's shared-owner entry points independent of the public slice API.
#[cfg(test)]
macro_rules! real_matrix_entry {
    ($name:ident, $solve:literal) => {
        pub(crate) fn $name(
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
            triangular_matrix(
                storage, $solve, SIDE, UPLO, TRANSA, DIAG, M, N, ALPHA, A, LDA, B, LDB,
            )
        }
    };
}
#[cfg(test)]
real_matrix_entry!(dtrmm_in, false);
#[cfg(test)]
real_matrix_entry!(dtrsm_in, true);

fn order(length: usize, reverse: bool) -> impl Iterator<Item = usize> {
    (0..length).map(move |index| if reverse { length - 1 - index } else { index })
}

fn triangular_matrix<R: Scalar>(
    storage: &mut Storage<'_, R>,
    solve: bool,
    SIDE: u8,
    UPLO: u8,
    TRANSA: u8,
    DIAG: u8,
    M: i32,
    N: i32,
    ALPHA: R,
    A: Mat,
    LDA: i32,
    B: Mat,
    LDB: i32,
) -> Result<(), MatrixError> {
    let zero = R::default();
    let one = R::one();
    let name = if !solve {
        b"DTRMM "
    } else if R::COMPLEX {
        b"ZTRSM "
    } else {
        b"DTRSM "
    };
    matrix_arguments::<R::Kind>(name, SIDE, UPLO, TRANSA, DIAG, M, N, LDA, LDB)?;
    if M == 0 || N == 0 {
        return Ok(());
    }
    let (M, N, LDA, LDB) = (M as usize, N as usize, LDA as usize, LDB as usize);
    let conjugate = LSAME(TRANSA, b'C');
    macro_rules! ar {
        ($I:expr,$J:expr) => {
            storage.get(A, $I, $J, LDA)?.conjugated(conjugate)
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
    if ALPHA == zero {
        for J in 0..N {
            for I in 0..M {
                bw!(I, J, zero);
            }
        }
        return Ok(());
    }
    let LSIDE = LSAME(SIDE, b'L');
    let UPPER = LSAME(UPLO, b'U');
    let nota = LSAME(TRANSA, b'N');
    let NOUNIT = LSAME(DIAG, b'N');
    // All inner sums traverse indices in increasing order. The outer
    // direction preserves the in-place dependence of the selected operation.
    let off_diagonal = |index: usize, size: usize| if UPPER { 0..index } else { index + 1..size };
    if LSIDE && nota {
        for J in 0..N {
            if solve && ALPHA != one {
                for I in 0..M {
                    bw!(I, J, ALPHA.times(br!(I, J)));
                }
            }
            for K in order(M, UPPER == solve) {
                if br!(K, J) == zero {
                    continue;
                }
                if solve {
                    if NOUNIT {
                        bw!(K, J, br!(K, J).over(ar!(K, K)));
                    }
                    for I in off_diagonal(K, M) {
                        bw!(I, J, br!(I, J).minus(br!(K, J).times(ar!(I, K))));
                    }
                } else {
                    let mut TEMP = ALPHA.times(br!(K, J));
                    if !UPPER {
                        bw!(K, J, TEMP);
                        if NOUNIT {
                            bw!(K, J, br!(K, J).times(ar!(K, K)));
                        }
                    }
                    for I in off_diagonal(K, M) {
                        bw!(I, J, br!(I, J).plus(TEMP.times(ar!(I, K))));
                    }
                    if UPPER {
                        if NOUNIT {
                            TEMP = TEMP.times(ar!(K, K));
                        }
                        bw!(K, J, TEMP);
                    }
                }
            }
        }
    } else if LSIDE {
        for J in 0..N {
            for I in order(M, UPPER != solve) {
                let mut TEMP = br!(I, J);
                if solve {
                    TEMP = ALPHA.times(TEMP);
                } else if NOUNIT {
                    TEMP = TEMP.times(ar!(I, I));
                }
                for K in off_diagonal(I, M) {
                    let product = ar!(K, I).times(br!(K, J));
                    TEMP = if solve {
                        TEMP.minus(product)
                    } else {
                        TEMP.plus(product)
                    };
                }
                if solve {
                    if NOUNIT {
                        TEMP = TEMP.over(ar!(I, I));
                    }
                    bw!(I, J, TEMP);
                } else {
                    bw!(I, J, ALPHA.times(TEMP));
                }
            }
        }
    } else if nota {
        for J in order(N, UPPER != solve) {
            let mut TEMP = ALPHA;
            if !solve && NOUNIT {
                TEMP = TEMP.times(ar!(J, J));
            }
            if !solve || ALPHA != one {
                for I in 0..M {
                    bw!(I, J, TEMP.times(br!(I, J)));
                }
            }
            for K in off_diagonal(J, N) {
                if ar!(K, J) != zero {
                    if !solve {
                        TEMP = ALPHA.times(ar!(K, J));
                    }
                    for I in 0..M {
                        let prior = br!(I, J);
                        let coefficient = if solve { ar!(K, J) } else { TEMP };
                        let product = coefficient.times(br!(I, K));
                        bw!(
                            I,
                            J,
                            if solve {
                                prior.minus(product)
                            } else {
                                prior.plus(product)
                            }
                        );
                    }
                }
            }
            if solve && NOUNIT {
                TEMP = one.over(ar!(J, J));
                for I in 0..M {
                    bw!(I, J, TEMP.times(br!(I, J)));
                }
            }
        }
    } else {
        for K in order(N, UPPER == solve) {
            if solve && NOUNIT {
                let TEMP = one.over(ar!(K, K));
                for I in 0..M {
                    bw!(I, K, TEMP.times(br!(I, K)));
                }
            }
            for J in off_diagonal(K, N) {
                if storage.get(A, J, K, LDA)? != zero {
                    let TEMP = if solve {
                        ar!(J, K)
                    } else {
                        ALPHA.times(ar!(J, K))
                    };
                    for I in 0..M {
                        let prior = br!(I, J);
                        let product = TEMP.times(br!(I, K));
                        bw!(
                            I,
                            J,
                            if solve {
                                prior.minus(product)
                            } else {
                                prior.plus(product)
                            }
                        );
                    }
                }
            }
            let mut TEMP = ALPHA;
            if !solve && NOUNIT {
                TEMP = TEMP.times(ar!(K, K));
            }
            if TEMP != one {
                for I in 0..M {
                    bw!(I, K, TEMP.times(br!(I, K)));
                }
            }
        }
    }
    Ok(())
}

super::access::matrix_entries! {
    pub fn DTRMV(UPLO, TRANS, DIAG, N, A, LDA, X:out, INCX) { "dtrmv.f", f64, dtrmv_kernel }
    pub fn STRMV(UPLO, TRANS, DIAG, N, A, LDA, X:out, INCX) { "strmv.f", f32, dtrmv_kernel }
    pub fn DTRMM(SIDE, UPLO, TRANSA, DIAG, M, N, ALPHA, A, LDA, B:out, LDB) { "dtrmm.f", f64, triangular_public(false) }
    pub fn STRMM(SIDE, UPLO, TRANSA, DIAG, M, N, ALPHA, A, LDA, B:out, LDB) { "strmm.f", f32, triangular_public(false) }
    pub fn DTRSM(SIDE, UPLO, TRANSA, DIAG, M, N, ALPHA, A, LDA, B:out, LDB) { "dtrsm.f", f64, triangular_public(true) }
    pub fn ZTRSM(SIDE, UPLO, TRANSA, DIAG, M, N, ALPHA, A, LDA, B:out, LDB) { "ztrsm.f", Complex64, triangular_public(true) }
    pub fn CTRSM(SIDE, UPLO, TRANSA, DIAG, M, N, ALPHA, A, LDA, B:out, LDB) { "ctrsm.f", Complex32, triangular_public(true) }
    pub fn STRSM(SIDE, UPLO, TRANSA, DIAG, M, N, ALPHA, A, LDA, B:out, LDB) { "strsm.f", f32, triangular_public(true) }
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
