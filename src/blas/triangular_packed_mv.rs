// Derived from Reference BLAS3.7.0 BLAS/SRC/dtpmv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Original packed triangular matrix-vector multiplication, without FFI.
//!
//! Preserve current-X zero skips, scalar product order, all sixteen DO sites
//! and their reached empty/final index steps. AP is readonly and disjoint
//! from mutable X. Only lower-N and upper-T/C reach the original N*(N+1)/2;
//! unit diagonals are never read. Safe errors preserve earlier X stores.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    clippy::collapsible_else_if,
    reason = "Preserve the original declarations, branches and reached statements"
)]

use super::matrix::{LSAME, MatrixError};
use crate::lapack::XERBLA;

fn source_add(left: i32, right: i32) -> Result<i32, MatrixError> {
    left.checked_add(right).ok_or(MatrixError::IntegerOverflow)
}

fn source_sub(left: i32, right: i32) -> Result<i32, MatrixError> {
    left.checked_sub(right).ok_or(MatrixError::IntegerOverflow)
}

fn source_mul(left: i32, right: i32) -> Result<i32, MatrixError> {
    left.checked_mul(right).ok_or(MatrixError::IntegerOverflow)
}

fn vector_index(index: i32) -> Result<usize, MatrixError> {
    usize::try_from(source_sub(index, 1)?).map_err(|_| MatrixError::IntegerOverflow)
}

fn vector_get(values: &[f64], index: i32) -> Result<f64, MatrixError> {
    let index = vector_index(index)?;
    values
        .get(index)
        .copied()
        .ok_or(MatrixError::InsufficientStorage {
            array: "X",
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual: values.len(),
        })
}

fn vector_set(values: &mut [f64], index: i32, value: f64) -> Result<(), MatrixError> {
    let index = vector_index(index)?;
    let actual = values.len();
    let target = values
        .get_mut(index)
        .ok_or(MatrixError::InsufficientStorage {
            array: "X",
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual,
        })?;
    *target = value;
    Ok(())
}

fn packed_get(values: &[f64], index: i32) -> Result<f64, MatrixError> {
    let index = vector_index(index)?;
    values
        .get(index)
        .copied()
        .ok_or(MatrixError::InsufficientStorage {
            array: "AP",
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual: values.len(),
        })
}

fn source_packed_last(N: i32) -> Result<i32, MatrixError> {
    Ok(source_mul(N, source_add(N, 1)?)? / 2)
}

fn source_assigned(value: Option<i32>) -> i32 {
    value.expect("the original KX is assigned before every reached nonunit use")
}

fn illegal(INFO: i32) -> MatrixError {
    MatrixError::Xerbla {
        event: XERBLA(b"DTPMV ", INFO),
    }
}

macro_rules! source_do {
    ($index:ident, $first:expr, $last:expr, $step:expr, $body:block) => {{
        let source_first = $first;
        let source_last = $last;
        let source_step = $step;
        $index = source_first;
        while if source_step > 0 { $index <= source_last } else { $index >= source_last } {
            $body
            $index = source_add($index, source_step)?;
        }
    }};
}

/// Replace X by op(A)*X using the original in-place packed triangular loops.
pub fn DTPMV(
    UPLO: u8,
    TRANS: u8,
    DIAG: u8,
    N: i32,
    AP: &[f64],
    X: &mut [f64],
    INCX: i32,
) -> Result<(), MatrixError> {
    const ZERO: f64 = 0.0;
    let mut TEMP;
    let mut I;
    let mut INFO;
    let mut IX;
    let mut J;
    let mut JX;
    let mut K;
    let mut KK;
    let mut KX;
    let NOUNIT;

    INFO = 0;
    if !LSAME(UPLO, b'U') && !LSAME(UPLO, b'L') {
        INFO = 1;
    } else if !LSAME(TRANS, b'N') && !LSAME(TRANS, b'T') && !LSAME(TRANS, b'C') {
        INFO = 2;
    } else if !LSAME(DIAG, b'U') && !LSAME(DIAG, b'N') {
        INFO = 3;
    } else if N < 0 {
        INFO = 4;
    } else if INCX == 0 {
        INFO = 7;
    }
    if INFO != 0 {
        return Err(illegal(INFO));
    }
    if N == 0 {
        return Ok(());
    }
    NOUNIT = LSAME(DIAG, b'N');
    if INCX <= 0 {
        KX = Some(source_sub(1, source_mul(source_sub(N, 1)?, INCX)?)?);
    } else if INCX != 1 {
        KX = Some(1);
    } else {
        KX = None;
    }

    if LSAME(TRANS, b'N') {
        if LSAME(UPLO, b'U') {
            KK = 1;
            if INCX == 1 {
                source_do!(J, 1, N, 1, {
                    if vector_get(X, J)? != ZERO {
                        TEMP = vector_get(X, J)?;
                        K = KK;
                        source_do!(I, 1, source_sub(J, 1)?, 1, {
                            let rust_value = vector_get(X, I)? + TEMP * packed_get(AP, K)?;
                            vector_set(X, I, rust_value)?;
                            K = source_add(K, 1)?;
                        });
                        if NOUNIT {
                            let rust_value = vector_get(X, J)?
                                * packed_get(AP, source_sub(source_add(KK, J)?, 1)?)?;
                            vector_set(X, J, rust_value)?;
                        }
                    }
                    KK = source_add(KK, J)?;
                });
            } else {
                JX = source_assigned(KX);
                source_do!(J, 1, N, 1, {
                    if vector_get(X, JX)? != ZERO {
                        TEMP = vector_get(X, JX)?;
                        IX = source_assigned(KX);
                        source_do!(K, KK, source_sub(source_add(KK, J)?, 2)?, 1, {
                            let rust_value = vector_get(X, IX)? + TEMP * packed_get(AP, K)?;
                            vector_set(X, IX, rust_value)?;
                            IX = source_add(IX, INCX)?;
                        });
                        if NOUNIT {
                            let rust_value = vector_get(X, JX)?
                                * packed_get(AP, source_sub(source_add(KK, J)?, 1)?)?;
                            vector_set(X, JX, rust_value)?;
                        }
                    }
                    JX = source_add(JX, INCX)?;
                    KK = source_add(KK, J)?;
                });
            }
        } else {
            KK = source_packed_last(N)?;
            if INCX == 1 {
                source_do!(J, N, 1, -1, {
                    if vector_get(X, J)? != ZERO {
                        TEMP = vector_get(X, J)?;
                        K = KK;
                        source_do!(I, N, source_add(J, 1)?, -1, {
                            let rust_value = vector_get(X, I)? + TEMP * packed_get(AP, K)?;
                            vector_set(X, I, rust_value)?;
                            K = source_sub(K, 1)?;
                        });
                        if NOUNIT {
                            let rust_value = vector_get(X, J)?
                                * packed_get(AP, source_add(source_sub(KK, N)?, J)?)?;
                            vector_set(X, J, rust_value)?;
                        }
                    }
                    KK = source_sub(KK, source_add(source_sub(N, J)?, 1)?)?;
                });
            } else {
                KX = Some(source_add(
                    source_assigned(KX),
                    source_mul(source_sub(N, 1)?, INCX)?,
                )?);
                JX = source_assigned(KX);
                source_do!(J, N, 1, -1, {
                    if vector_get(X, JX)? != ZERO {
                        TEMP = vector_get(X, JX)?;
                        IX = source_assigned(KX);
                        source_do!(
                            K,
                            KK,
                            source_sub(KK, source_sub(N, source_add(J, 1)?)?)?,
                            -1,
                            {
                                let rust_value = vector_get(X, IX)? + TEMP * packed_get(AP, K)?;
                                vector_set(X, IX, rust_value)?;
                                IX = source_sub(IX, INCX)?;
                            }
                        );
                        if NOUNIT {
                            let rust_value = vector_get(X, JX)?
                                * packed_get(AP, source_add(source_sub(KK, N)?, J)?)?;
                            vector_set(X, JX, rust_value)?;
                        }
                    }
                    JX = source_sub(JX, INCX)?;
                    KK = source_sub(KK, source_add(source_sub(N, J)?, 1)?)?;
                });
            }
        }
    } else {
        if LSAME(UPLO, b'U') {
            KK = source_packed_last(N)?;
            if INCX == 1 {
                source_do!(J, N, 1, -1, {
                    TEMP = vector_get(X, J)?;
                    if NOUNIT {
                        TEMP = TEMP * packed_get(AP, KK)?;
                    }
                    K = source_sub(KK, 1)?;
                    source_do!(I, source_sub(J, 1)?, 1, -1, {
                        TEMP = TEMP + packed_get(AP, K)? * vector_get(X, I)?;
                        K = source_sub(K, 1)?;
                    });
                    vector_set(X, J, TEMP)?;
                    KK = source_sub(KK, J)?;
                });
            } else {
                JX = source_add(source_assigned(KX), source_mul(source_sub(N, 1)?, INCX)?)?;
                source_do!(J, N, 1, -1, {
                    TEMP = vector_get(X, JX)?;
                    IX = JX;
                    if NOUNIT {
                        TEMP = TEMP * packed_get(AP, KK)?;
                    }
                    source_do!(
                        K,
                        source_sub(KK, 1)?,
                        source_add(source_sub(KK, J)?, 1)?,
                        -1,
                        {
                            IX = source_sub(IX, INCX)?;
                            TEMP = TEMP + packed_get(AP, K)? * vector_get(X, IX)?;
                        }
                    );
                    vector_set(X, JX, TEMP)?;
                    JX = source_sub(JX, INCX)?;
                    KK = source_sub(KK, J)?;
                });
            }
        } else {
            KK = 1;
            if INCX == 1 {
                source_do!(J, 1, N, 1, {
                    TEMP = vector_get(X, J)?;
                    if NOUNIT {
                        TEMP = TEMP * packed_get(AP, KK)?;
                    }
                    K = source_add(KK, 1)?;
                    source_do!(I, source_add(J, 1)?, N, 1, {
                        TEMP = TEMP + packed_get(AP, K)? * vector_get(X, I)?;
                        K = source_add(K, 1)?;
                    });
                    vector_set(X, J, TEMP)?;
                    KK = source_add(KK, source_add(source_sub(N, J)?, 1)?)?;
                });
            } else {
                JX = source_assigned(KX);
                source_do!(J, 1, N, 1, {
                    TEMP = vector_get(X, JX)?;
                    IX = JX;
                    if NOUNIT {
                        TEMP = TEMP * packed_get(AP, KK)?;
                    }
                    source_do!(
                        K,
                        source_add(KK, 1)?,
                        source_sub(source_add(KK, N)?, J)?,
                        1,
                        {
                            IX = source_add(IX, INCX)?;
                            TEMP = TEMP + packed_get(AP, K)? * vector_get(X, IX)?;
                        }
                    );
                    vector_set(X, JX, TEMP)?;
                    JX = source_add(JX, INCX)?;
                    KK = source_add(KK, source_add(source_sub(N, J)?, 1)?)?;
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_triangles_operations_diagonals_and_signed_strides() {
        for UPLO in *b"ul" {
            for TRANS in *b"ntc" {
                for DIAG in *b"un" {
                    // Hand-derived two-by-two products, not a second BLAS implementation.
                    let upper_product = (UPLO == b'u') == (TRANS == b'n');
                    let expected = match (DIAG == b'u', upper_product) {
                        (false, true) => [47.0_f64, 55.0],
                        (false, false) => [14.0_f64, 76.0],
                        (true, true) => [40.0_f64, 11.0],
                        (true, false) => [7.0_f64, 32.0],
                    };
                    for INCX in [1_i32, 2, -1, -3] {
                        let last = INCX.unsigned_abs() as usize;
                        let (first, second) = if INCX > 0 { (0, last) } else { (last, 0) };
                        let guard = f64::from_bits(0x7ff0_0000_0000_02a5);
                        let mut X = vec![guard; last + 3];
                        X[first] = 7.0;
                        X[second] = 11.0;
                        let before: Vec<_> = X.iter().map(|v| v.to_bits()).collect();
                        DTPMV(UPLO, TRANS, DIAG, 2, &[2.0, 3.0, 5.0], &mut X, INCX).unwrap();
                        assert_eq!(X[first].to_bits(), expected[0].to_bits());
                        assert_eq!(X[second].to_bits(), expected[1].to_bits());
                        for (index, value) in X.iter().enumerate() {
                            if index != first && index != second {
                                assert_eq!(value.to_bits(), before[index]);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn info_order_precedes_quick_return_and_storage() {
        for (UPLO, TRANS, DIAG, N, INCX, INFO) in [
            (b'?', b'?', b'?', -1, 0, 1),
            (b'U', b'?', b'?', -1, 0, 2),
            (b'U', b'N', b'?', -1, 0, 3),
            (b'U', b'N', b'U', -1, 0, 4),
            (b'U', b'N', b'U', 0, 0, 7),
        ] {
            assert_eq!(
                DTPMV(UPLO, TRANS, DIAG, N, &[], &mut [], INCX),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"DTPMV ", INFO)
                })
            );
        }
        for INCX in [1, i32::MIN, i32::MAX] {
            DTPMV(b'U', b'T', b'U', 0, &[], &mut [], INCX).unwrap();
        }
    }

    #[test]
    fn unit_singleton_transports_exact_bits_without_reading_diagonal() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1, 2, -1, -3] {
                    for bits in [
                        0x8000_0000_0000_0000,
                        0x7ff8_0000_0000_00a5,
                        0x7ff0_0000_0000_00a5,
                    ] {
                        let mut X = [f64::from_bits(bits)];
                        DTPMV(UPLO, TRANS, b'U', 1, &[], &mut X, INCX).unwrap();
                        assert_eq!(X[0].to_bits(), bits);
                    }
                }
            }
        }
    }

    #[test]
    fn nontranspose_zero_columns_skip_all_packed_reads() {
        for UPLO in *b"UL" {
            for INCX in [1_i32, 2, -1, -3] {
                let len = 1 + 2 * INCX.unsigned_abs() as usize;
                let mut X = vec![-0.0_f64; len];
                let before: Vec<_> = X.iter().map(|v| v.to_bits()).collect();
                DTPMV(UPLO, b'N', b'N', 3, &[], &mut X, INCX).unwrap();
                assert_eq!(X.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), before);
            }
        }
    }

    #[test]
    fn transpose_zero_does_not_skip_diagonal_access() {
        for UPLO in *b"UL" {
            let mut X = [-0.0_f64];
            assert_eq!(
                DTPMV(UPLO, b'T', b'N', 1, &[], &mut X, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "AP",
                    required: 1,
                    actual: 0
                })
            );
            assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
        }
    }

    #[test]
    fn reached_missing_diagonal_retains_earlier_offdiagonal_store() {
        let mut X = [3.0_f64, 2.0];
        assert_eq!(
            DTPMV(b'U', b'N', b'N', 2, &[1.0, 5.0], &mut X, 1),
            Err(MatrixError::InsufficientStorage {
                array: "AP",
                required: 3,
                actual: 2
            })
        );
        assert_eq!(X, [13.0, 2.0]);
    }

    #[test]
    fn packed_extent_multiplication_is_checked_only_in_reached_branches() {
        assert_eq!(source_packed_last(46_340), Ok(1_073_720_970));
        assert_eq!(
            source_packed_last(46_341),
            Err(MatrixError::IntegerOverflow)
        );
        for (UPLO, TRANS) in [(b'L', b'N'), (b'U', b'T')] {
            assert_eq!(
                DTPMV(UPLO, TRANS, b'U', 46_341, &[], &mut [], 1),
                Err(MatrixError::IntegerOverflow)
            );
        }
        for (UPLO, TRANS) in [(b'U', b'N'), (b'L', b'T')] {
            assert_eq!(
                DTPMV(UPLO, TRANS, b'U', 46_341, &[], &mut [], 1),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 1,
                    actual: 0
                })
            );
        }
    }

    #[test]
    fn terminal_general_stride_overflow_occurs_after_diagonal_store() {
        let mut X = [3.0_f64];
        assert_eq!(
            DTPMV(b'U', b'N', b'N', 1, &[2.0], &mut X, i32::MAX),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(X, [6.0]);
    }
}
