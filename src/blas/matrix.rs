// Direct translations of BLAS/SRC/{dgemm,dgemv,dger,lsame}.f at LAPACK commit
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Reference BLAS 3.7.0 / LSAME 3.1.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver, and NAG Ltd. See licenses/lapack-LICENSE.

//! Reference BLAS matrix operations. Storage is column major and arrays must
//! not alias. Original argument errors invoke the existing structured XERBLA;
//! bounds and explicit default-INTEGER overflow are separate safe API errors.
//! Character arguments use the original ASCII execution-character-set branch.
//! IEEE flags/traps and non-ASCII native character sets are not reproduced.
#![allow(non_snake_case)]
// Preserve original argument order and indexed accumulation/loop order.
// In particular beta*C must not become C*=beta, which reverses NaN operands.
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::assign_op_pattern
)]

use super::access::{MatrixResult, matrix_end, matrix_update, offset, span, storage, vector_start};
use super::matrix_in::{Disjoint, dgemm_in, dgemv_in};
use crate::lapack::{XERBLA, XerblaOutput};
use std::fmt;

#[cfg(feature = "oracle-probe")]
#[doc(hidden)]
pub use super::matrix_in::{probe_dgemm_shared, probe_dgemv_shared};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MatrixError {
    Dense(crate::dense::DenseError),
    Xerbla {
        event: XerblaOutput,
    },
    InsufficientStorage {
        array: &'static str,
        required: usize,
        actual: usize,
    },
    IntegerOverflow,
}
impl fmt::Display for MatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BLAS matrix: {self:?}")
    }
}
impl std::error::Error for MatrixError {}
impl From<crate::dense::DenseError> for MatrixError {
    fn from(value: crate::dense::DenseError) -> Self {
        Self::Dense(value)
    }
}

/// LSAME's complete branch for ASCII execution characters, including all byte
/// values outside the alphabet. EBCDIC/Prime-native targets are not validated.
pub fn LSAME(CA: u8, CB: u8) -> bool {
    if CA == CB {
        return true;
    }
    CA.eq_ignore_ascii_case(&CB)
}

pub(super) fn illegal(routine: &[u8], argument: i32) -> MatrixError {
    MatrixError::Xerbla {
        event: XERBLA(routine, argument),
    }
}

matrix_update! {
/// C = alpha*op(A)*op(B) + beta*C. B's transpose changes its indexing only.
/// M/N=0 and alpha/K quick returns follow argument validation. In particular,
/// K=0 with transposed A still evaluates alpha*0 when beta!=1; it is not
/// replaced by a generic beta scaling. beta=0 does not read initial C.
pub fn DGEMM(TRANSA, TRANSB, M, N, [K], ALPHA: f64, A, LDA, B, LDB, BETA: f64, C, LDC) {
    let (mut data, A, B, C) = Disjoint::bind(A, B, C, ["b", "c"]);
    dgemm_in(
        &mut data, TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, B, LDB, BETA, C, LDC,
    )
}
}

/// y = alpha*op(A)*x + beta*y. Negative strides retain the original start
/// index. Explicit start/update i32 overflow is rejected, including a final
/// unused update; those calls are outside the source's defined integer domain.
pub fn DGEMV(
    TRANS: u8,
    M: i32,
    N: i32,
    ALPHA: f64,
    A: &[f64],
    LDA: i32,
    X: &[f64],
    INCX: i32,
    BETA: f64,
    Y: &mut [f64],
    INCY: i32,
) -> MatrixResult {
    let (mut data, A, X, Y) = Disjoint::bind(A, X, Y, ["x", "y"]);
    dgemv_in(
        &mut data,
        TRANS,
        M,
        N,
        ALPHA,
        A,
        LDA,
        X.vector(),
        INCX,
        BETA,
        Y.vector(),
        INCY,
    )
}

/// A = alpha*x*y**T + A. A column with y==+0 or -0 is not read or written,
/// even when alpha or x is NaN/Inf. Stride gaps and matrix padding are retained.
pub fn DGER(
    M: i32,
    N: i32,
    ALPHA: f64,
    X: &[f64],
    INCX: i32,
    Y: &[f64],
    INCY: i32,
    A: &mut [f64],
    LDA: i32,
) -> Result<(), MatrixError> {
    let INFO = if M < 0 {
        1
    } else if N < 0 {
        2
    } else if INCX == 0 {
        5
    } else if INCY == 0 {
        7
    } else if LDA < 1.max(M) {
        9
    } else {
        0
    };
    if INFO != 0 {
        return Err(illegal(b"DGER  ", INFO));
    }
    if M == 0 || N == 0 || ALPHA == 0.0 {
        return Ok(());
    }
    let JY = vector_start(N, INCY)?;
    let KX = if INCX == 1 { 1 } else { vector_start(M, INCX)? };
    storage("y", Y.len(), span(N, INCY, JY, true)?)?;
    let (M, N, LDA) = (M as usize, N as usize, LDA as usize);
    for J in 0..N {
        let value = Y[offset(JY, J, INCY)];
        if value != 0.0 {
            storage("x", X.len(), span(M as i32, INCX, KX, INCX != 1)?)?;
            storage("a", A.len(), matrix_end(M, J + 1, LDA)?)?;
            let TEMP = ALPHA * value;
            if INCX == 1 {
                for I in 0..M {
                    A[I + J * LDA] = A[I + J * LDA] + X[I] * TEMP;
                }
            } else {
                for I in 0..M {
                    A[I + J * LDA] = A[I + J * LDA] + X[offset(KX, I, INCX)] * TEMP;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod addressing_tests {
    use super::*;
    #[test]
    fn native_matrix_offsets_are_not_default_integer_products() {
        if usize::BITS > 32 {
            assert_eq!(matrix_end(2, 100_000, 100_000), Ok(9_999_900_002));
        }
        assert_eq!(
            matrix_end(2, 2, usize::MAX),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(vector_start(2, i32::MIN), Err(MatrixError::IntegerOverflow));
    }
}
