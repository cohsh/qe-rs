// DNRM2 translated from LAPACK BLAS/SRC/dnrm2.f, commit
// 12d825396fcef1e0a1b27be9f119f9e554621e55 (reference BLAS 3.8.0).
// Copyright the University of Tennessee, University of California Berkeley,
// University of Colorado Denver, and NAG Ltd. See NOTICE for BSD attribution.

//! Rust implementations of the pinned numerical dependencies, without FFI.
#![allow(non_snake_case)]

mod access;

pub mod complex_dot;
pub mod complex_hermitian_band_mv;
pub mod complex_hermitian_mm;
pub mod complex_hermitian_mv;
pub mod complex_hermitian_packed_mv;
pub mod complex_hermitian_packed_rank;
pub mod complex_hermitian_rank;
pub mod complex_hermitian_rank2k;
pub mod complex_hermitian_rankk;
pub mod complex_matrix;
pub mod complex_mv;
pub mod complex_rank1;
pub mod complex_symmetric_mm;
pub mod complex_symmetric_rank2k;
pub mod complex_symmetric_rankk;
pub mod complex_triangular_band_mv;
pub mod complex_triangular_mm;
pub mod complex_triangular_mv;
pub mod complex_triangular_packed_mv;
pub mod complex_update;
pub mod complex_vector;
pub mod matrix;
pub(crate) mod matrix_in;
pub mod rotations;
pub mod symmetric_mm;
pub mod symmetric_mv;
pub mod symmetric_packed_rank;
pub mod symmetric_rank;
pub mod symmetric_rank2k;
pub mod symmetric_rankk;
pub mod symmetric_storage_mv;
pub mod triangular;
pub mod triangular_band_mv;
pub mod triangular_band_solve_mv;
pub mod triangular_packed_mv;
pub mod triangular_packed_solve_mv;
pub mod triangular_solve_mv;
pub mod vector;
pub use complex_dot::{ZDOTC, ZDOTU, ZSWAP};
pub use complex_hermitian_band_mv::ZHBMV;
pub use complex_hermitian_mm::ZHEMM;
pub use complex_hermitian_mv::ZHEMV;
pub use complex_hermitian_packed_mv::ZHPMV;
pub use complex_hermitian_packed_rank::{ZHPR, ZHPR2};
pub use complex_hermitian_rank::{ZHER, ZHER2};
pub use complex_hermitian_rank2k::ZHER2K;
pub use complex_hermitian_rankk::ZHERK;
pub use complex_matrix::ZGEMM;
pub use complex_mv::ZGEMV;
pub use complex_rank1::{ZGERC, ZGERU};
pub use complex_symmetric_mm::ZSYMM;
pub use complex_symmetric_rank2k::ZSYR2K;
pub use complex_symmetric_rankk::ZSYRK;
pub use complex_triangular_band_mv::ZTBMV;
pub use complex_triangular_mm::ZTRMM;
pub use complex_triangular_mv::ZTRMV;
pub use complex_triangular_packed_mv::ZTPMV;
pub use complex_update::{ZAXPY, ZCOPY, ZDSCAL, ZSCAL};
pub use complex_vector::{DCABS1, DZASUM, DZNRM2, IZAMAX};
pub use rotations::{
    CROTG, CSROT, DROT, DROTG, DROTM, DROTMG, RotmgError, SROT, SROTG, SROTM, SROTMG, ZDROT, ZROTG,
};
pub use symmetric_mm::DSYMM;
pub use symmetric_mv::DSYMV;
pub use symmetric_packed_rank::{DSPR, DSPR2};
pub use symmetric_rank::{DSYR, DSYR2};
pub use symmetric_rank2k::DSYR2K;
pub use symmetric_rankk::DSYRK;
pub use symmetric_storage_mv::{DSBMV, DSPMV};
pub use triangular_band_mv::DTBMV;
pub use triangular_band_solve_mv::DTBSV;
pub use triangular_packed_mv::DTPMV;
pub use triangular_packed_solve_mv::DTPSV;
pub use triangular_solve_mv::DTRSV;
pub use vector::{
    DASUM, DAXPY, DCOPY, DDOT, DSCAL, DSDOT, DSWAP, IDAMAX, ISAMAX, SASUM, SAXPY, SCOPY, SDOT,
    SDSDOT, SSCAL, SSWAP, VectorError,
};

use std::error::Error;
use std::fmt;

/// Unit increments use the loop variable and leave the original KX unassigned.
fn nonunit_start(length: i32, increment: i32) -> Result<Option<i32>, matrix::MatrixError> {
    (increment != 1)
        .then(|| access::vector_start(length, increment))
        .transpose()
}

/// A caller exceeded the reference routine's valid integer/array bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dnrm2Error {
    IndexOverflow { n: i32, incx: i32 },
    Bounds { required: usize, actual: usize },
}

impl fmt::Display for Dnrm2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DNRM2 calling precondition: {self:?}")
    }
}

impl Error for Dnrm2Error {}

/// Reference BLAS's scaled sum-of-squares Euclidean norm.
///
/// `n < 1` or `incx < 1` returns zero without reading `x`; `n == 1` uses only
/// `x[0]`. Other calls require `1 + (n-1)*incx` to fit the reference signed
/// 32-bit index and the supplied slice. Invalid bounds are safe API errors,
/// outside the original routine's valid calling preconditions. IEEE infinity
/// and NaN propagation follows the original algorithm, including NaN for two
/// infinite entries. Floating-point exception flags/traps are not reproduced.
pub fn DNRM2(N: i32, X: &[f64], INCX: i32) -> Result<f64, Dnrm2Error> {
    nrm2(N, X, INCX)
}

/// Single precision counterpart from BLAS/SRC/snrm2.f, translated 2026-12-30.
/// Both precisions share the checked indexing and scaled recurrence.
pub fn SNRM2(N: i32, X: &[f32], INCX: i32) -> Result<f32, Dnrm2Error> {
    nrm2(N, X, INCX)
}

fn nrm2<R: crate::precision::Real>(N: i32, X: &[R], INCX: i32) -> Result<R, Dnrm2Error> {
    if N < 1 || INCX < 1 {
        return Ok(R::ZERO);
    }
    let required = crate::precision::positive_extent(N, INCX)
        .ok_or(Dnrm2Error::IndexOverflow { n: N, incx: INCX })?;
    if X.len() < required {
        return Err(Dnrm2Error::Bounds {
            required,
            actual: X.len(),
        });
    }
    if N == 1 {
        return Ok(X[0].abs());
    }
    let mut SCALE = R::ZERO;
    let mut SSQ = R::ONE;
    for IX in (0..required).step_by(usize::try_from(INCX).expect("positive stride")) {
        if X[IX] != R::ZERO {
            let ABSXI = X[IX].abs();
            crate::precision::lassq_step(ABSXI, &mut SCALE, &mut SSQ);
        }
    }
    Ok(SCALE * SSQ.sqrt())
}
