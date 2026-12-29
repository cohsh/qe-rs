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

fn illegal(routine: &[u8], argument: i32) -> MatrixError {
    MatrixError::Xerbla {
        event: XERBLA(routine, argument),
    }
}
fn storage(array: &'static str, actual: usize, required: usize) -> Result<(), MatrixError> {
    if actual < required {
        Err(MatrixError::InsufficientStorage {
            array,
            required,
            actual,
        })
    } else {
        Ok(())
    }
}
fn matrix_end(rows: usize, columns: usize, leading: usize) -> Result<usize, MatrixError> {
    if rows == 0 || columns == 0 {
        return Ok(0);
    }
    // Fortran A(i,j) addressing is native-sized; it is not an explicit i32
    // multiplication in the source. Do not impose a 2^31 address ceiling.
    (columns - 1)
        .checked_mul(leading)
        .and_then(|x| x.checked_add(rows))
        .ok_or(MatrixError::IntegerOverflow)
}
fn start(length: i32, increment: i32) -> Result<i32, MatrixError> {
    if increment > 0 {
        return Ok(1);
    }
    (length - 1)
        .checked_mul(increment)
        .and_then(|x| 1_i32.checked_sub(x))
        .ok_or(MatrixError::IntegerOverflow)
}
fn span(
    length: i32,
    increment: i32,
    first: i32,
    advance_after_last: bool,
) -> Result<usize, MatrixError> {
    let last = i64::from(first) + i64::from(length - 1) * i64::from(increment);
    let last = i32::try_from(last).map_err(|_| MatrixError::IntegerOverflow)?;
    if advance_after_last {
        last.checked_add(increment)
            .ok_or(MatrixError::IntegerOverflow)?;
    }
    Ok(first.max(last) as usize)
}
fn offset(first: i32, index: usize, increment: i32) -> usize {
    // The source's start and all explicit updates have already been checked.
    (i64::from(first) - 1 + index as i64 * i64::from(increment)) as usize
}

/// C = alpha*op(A)*op(B) + beta*C, preserving all four reference loop nests.
/// M/N=0 and alpha/K quick returns follow argument validation. In particular,
/// K=0 with transposed A still evaluates alpha*0 when beta!=1; it is not
/// replaced by a generic beta scaling. beta=0 does not read initial C.
pub fn DGEMM(
    TRANSA: u8,
    TRANSB: u8,
    M: i32,
    N: i32,
    K: i32,
    ALPHA: f64,
    A: &[f64],
    LDA: i32,
    B: &[f64],
    LDB: i32,
    BETA: f64,
    C: &mut [f64],
    LDC: i32,
) -> Result<(), MatrixError> {
    let NOTA = LSAME(TRANSA, b'N');
    let NOTB = LSAME(TRANSB, b'N');
    let (NROWA, NCOLA) = if NOTA { (M, K) } else { (K, M) };
    let NROWB = if NOTB { K } else { N };
    let INFO = if !NOTA && !LSAME(TRANSA, b'C') && !LSAME(TRANSA, b'T') {
        1
    } else if !NOTB && !LSAME(TRANSB, b'C') && !LSAME(TRANSB, b'T') {
        2
    } else if M < 0 {
        3
    } else if N < 0 {
        4
    } else if K < 0 {
        5
    } else if LDA < 1.max(NROWA) {
        8
    } else if LDB < 1.max(NROWB) {
        10
    } else if LDC < 1.max(M) {
        13
    } else {
        0
    };
    if INFO != 0 {
        return Err(illegal(b"DGEMM ", INFO));
    }
    if M == 0 || N == 0 || ((ALPHA == 0.0 || K == 0) && BETA == 1.0) {
        return Ok(());
    }
    let (M, N, K, LDA, LDB, LDC) = (
        M as usize,
        N as usize,
        K as usize,
        LDA as usize,
        LDB as usize,
        LDC as usize,
    );
    storage("c", C.len(), matrix_end(M, N, LDC)?)?;
    if ALPHA == 0.0 {
        if BETA == 0.0 {
            for J in 0..N {
                for I in 0..M {
                    C[I + J * LDC] = 0.0;
                }
            }
        } else {
            for J in 0..N {
                for I in 0..M {
                    C[I + J * LDC] = BETA * C[I + J * LDC];
                }
            }
        }
        return Ok(());
    }
    storage(
        "a",
        A.len(),
        matrix_end(NROWA as usize, NCOLA as usize, LDA)?,
    )?;
    storage(
        "b",
        B.len(),
        matrix_end(NROWB as usize, if NOTB { N } else { K }, LDB)?,
    )?;
    if NOTB {
        if NOTA {
            for J in 0..N {
                if BETA == 0.0 {
                    for I in 0..M {
                        C[I + J * LDC] = 0.0;
                    }
                } else if BETA != 1.0 {
                    for I in 0..M {
                        C[I + J * LDC] = BETA * C[I + J * LDC];
                    }
                }
                for L in 0..K {
                    let TEMP = ALPHA * B[L + J * LDB];
                    for I in 0..M {
                        C[I + J * LDC] = C[I + J * LDC] + TEMP * A[I + L * LDA];
                    }
                }
            }
        } else {
            for J in 0..N {
                for I in 0..M {
                    let mut TEMP = 0.0;
                    for L in 0..K {
                        TEMP += A[L + I * LDA] * B[L + J * LDB];
                    }
                    C[I + J * LDC] = if BETA == 0.0 {
                        ALPHA * TEMP
                    } else {
                        ALPHA * TEMP + BETA * C[I + J * LDC]
                    };
                }
            }
        }
    } else if NOTA {
        for J in 0..N {
            if BETA == 0.0 {
                for I in 0..M {
                    C[I + J * LDC] = 0.0;
                }
            } else if BETA != 1.0 {
                for I in 0..M {
                    C[I + J * LDC] = BETA * C[I + J * LDC];
                }
            }
            for L in 0..K {
                let TEMP = ALPHA * B[J + L * LDB];
                for I in 0..M {
                    C[I + J * LDC] = C[I + J * LDC] + TEMP * A[I + L * LDA];
                }
            }
        }
    } else {
        for J in 0..N {
            for I in 0..M {
                let mut TEMP = 0.0;
                for L in 0..K {
                    TEMP += A[L + I * LDA] * B[J + L * LDB];
                }
                C[I + J * LDC] = if BETA == 0.0 {
                    ALPHA * TEMP
                } else {
                    ALPHA * TEMP + BETA * C[I + J * LDC]
                };
            }
        }
    }
    Ok(())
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
) -> Result<(), MatrixError> {
    let nota = LSAME(TRANS, b'N');
    let INFO = if !nota && !LSAME(TRANS, b'T') && !LSAME(TRANS, b'C') {
        1
    } else if M < 0 {
        2
    } else if N < 0 {
        3
    } else if LDA < 1.max(M) {
        6
    } else if INCX == 0 {
        8
    } else if INCY == 0 {
        11
    } else {
        0
    };
    if INFO != 0 {
        return Err(illegal(b"DGEMV ", INFO));
    }
    if M == 0 || N == 0 || (ALPHA == 0.0 && BETA == 1.0) {
        return Ok(());
    }
    let (LENX, LENY) = if nota { (N, M) } else { (M, N) };
    let KX = start(LENX, INCX)?;
    let KY = start(LENY, INCY)?;
    if BETA != 1.0 {
        storage("y", Y.len(), span(LENY, INCY, KY, INCY != 1)?)?;
        if INCY == 1 {
            if BETA == 0.0 {
                for I in 0..LENY as usize {
                    Y[I] = 0.0;
                }
            } else {
                for I in 0..LENY as usize {
                    Y[I] = BETA * Y[I];
                }
            }
        } else if BETA == 0.0 {
            for I in 0..LENY as usize {
                Y[offset(KY, I, INCY)] = 0.0;
            }
        } else {
            for I in 0..LENY as usize {
                let IY = offset(KY, I, INCY);
                Y[IY] = BETA * Y[IY];
            }
        }
    }
    if ALPHA == 0.0 {
        return Ok(());
    }
    storage(
        "a",
        A.len(),
        matrix_end(M as usize, N as usize, LDA as usize)?,
    )?;
    storage("x", X.len(), span(LENX, INCX, KX, nota || INCX != 1)?)?;
    storage("y", Y.len(), span(LENY, INCY, KY, !nota || INCY != 1)?)?;
    let (M, N, LDA) = (M as usize, N as usize, LDA as usize);
    if nota {
        if INCY == 1 {
            for J in 0..N {
                let TEMP = ALPHA * X[offset(KX, J, INCX)];
                for I in 0..M {
                    Y[I] = Y[I] + TEMP * A[I + J * LDA];
                }
            }
        } else {
            for J in 0..N {
                let TEMP = ALPHA * X[offset(KX, J, INCX)];
                for I in 0..M {
                    let IY = offset(KY, I, INCY);
                    Y[IY] = Y[IY] + TEMP * A[I + J * LDA];
                }
            }
        }
    } else if INCX == 1 {
        for J in 0..N {
            let mut TEMP = 0.0;
            for I in 0..M {
                TEMP += A[I + J * LDA] * X[I];
            }
            let JY = offset(KY, J, INCY);
            Y[JY] = Y[JY] + ALPHA * TEMP;
        }
    } else {
        for J in 0..N {
            let mut TEMP = 0.0;
            for I in 0..M {
                TEMP += A[I + J * LDA] * X[offset(KX, I, INCX)];
            }
            let JY = offset(KY, J, INCY);
            Y[JY] = Y[JY] + ALPHA * TEMP;
        }
    }
    Ok(())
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
    let JY = start(N, INCY)?;
    let KX = if INCX == 1 { 1 } else { start(M, INCX)? };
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
        assert_eq!(start(2, i32::MIN), Err(MatrixError::IntegerOverflow));
    }
}
