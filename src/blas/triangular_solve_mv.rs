// Derived from Reference BLAS3.7.0 BLAS/SRC/dtrsv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Unregistered full DTRSV source candidate. Native/type/numerical checks pending.
//!
//! Preserve all sixteen DO sites, dynamic current-X zero tests, division and
//! subtraction order, unit-diagonal no-read paths and checked reached INTEGER
//! steps. A is readonly and disjoint from mutable X. KX=None records that the
//! original unit-stride path has no KX value; it supplies no numeric value.
//! Bounds errors retain earlier X stores. No singularity check is invented.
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

fn vector_index(index: i32) -> Result<usize, MatrixError> {
    usize::try_from(index.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)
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

fn matrix_get(values: &[f64], row: i32, column: i32, leading: i32) -> Result<f64, MatrixError> {
    let row = vector_index(row)?;
    let column = vector_index(column)?;
    let leading = usize::try_from(leading).map_err(|_| MatrixError::IntegerOverflow)?;
    let index = column
        .checked_mul(leading)
        .and_then(|value| value.checked_add(row))
        .ok_or(MatrixError::IntegerOverflow)?;
    values
        .get(index)
        .copied()
        .ok_or(MatrixError::InsufficientStorage {
            array: "A",
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual: values.len(),
        })
}

fn source_assigned(value: Option<i32>) -> i32 {
    value.expect("the original KX is assigned before every reached nonunit use")
}

fn illegal(INFO: i32) -> MatrixError {
    MatrixError::Xerbla {
        event: XERBLA(b"DTRSV ", INFO),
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
            $index = $index.checked_add(source_step).ok_or(MatrixError::IntegerOverflow)?;
        }
    }};
}

/// Solve op(A)*X=X in place using the original triangular scalar algorithm.
pub fn DTRSV(
    UPLO: u8,
    TRANS: u8,
    DIAG: u8,
    N: i32,
    A: &[f64],
    LDA: i32,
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
    } else if LDA < 1.max(N) {
        INFO = 6;
    } else if INCX == 0 {
        INFO = 8;
    }
    if INFO != 0 {
        return Err(illegal(INFO));
    }
    if N == 0 {
        return Ok(());
    }
    NOUNIT = LSAME(DIAG, b'N');
    if INCX <= 0 {
        KX = Some(
            1_i32
                .checked_sub(
                    N.checked_sub(1)
                        .and_then(|value| value.checked_mul(INCX))
                        .ok_or(MatrixError::IntegerOverflow)?,
                )
                .ok_or(MatrixError::IntegerOverflow)?,
        );
    } else if INCX != 1 {
        KX = Some(1);
    } else {
        KX = None;
    }
    if LSAME(TRANS, b'N') {
        if LSAME(UPLO, b'U') {
            if INCX == 1 {
                source_do!(J, N, 1, -1, {
                    if vector_get(X, J)? != ZERO {
                        if NOUNIT {
                            let rust_value = vector_get(X, J)? / matrix_get(A, J, J, LDA)?;
                            vector_set(X, J, rust_value)?;
                        }
                        TEMP = vector_get(X, J)?;
                        source_do!(
                            I,
                            J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                            1,
                            -1,
                            {
                                let rust_value =
                                    vector_get(X, I)? - TEMP * matrix_get(A, I, J, LDA)?;
                                vector_set(X, I, rust_value)?;
                            }
                        );
                    }
                });
            } else {
                JX = source_assigned(KX)
                    .checked_add(
                        N.checked_sub(1)
                            .and_then(|value| value.checked_mul(INCX))
                            .ok_or(MatrixError::IntegerOverflow)?,
                    )
                    .ok_or(MatrixError::IntegerOverflow)?;
                source_do!(J, N, 1, -1, {
                    if vector_get(X, JX)? != ZERO {
                        if NOUNIT {
                            let rust_value = vector_get(X, JX)? / matrix_get(A, J, J, LDA)?;
                            vector_set(X, JX, rust_value)?;
                        }
                        TEMP = vector_get(X, JX)?;
                        IX = JX;
                        source_do!(
                            I,
                            J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                            1,
                            -1,
                            {
                                IX = IX.checked_sub(INCX).ok_or(MatrixError::IntegerOverflow)?;
                                let rust_value =
                                    vector_get(X, IX)? - TEMP * matrix_get(A, I, J, LDA)?;
                                vector_set(X, IX, rust_value)?;
                            }
                        );
                    }
                    JX = JX.checked_sub(INCX).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
        } else {
            if INCX == 1 {
                source_do!(J, 1, N, 1, {
                    if vector_get(X, J)? != ZERO {
                        if NOUNIT {
                            let rust_value = vector_get(X, J)? / matrix_get(A, J, J, LDA)?;
                            vector_set(X, J, rust_value)?;
                        }
                        TEMP = vector_get(X, J)?;
                        source_do!(
                            I,
                            J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                            N,
                            1,
                            {
                                let rust_value =
                                    vector_get(X, I)? - TEMP * matrix_get(A, I, J, LDA)?;
                                vector_set(X, I, rust_value)?;
                            }
                        );
                    }
                });
            } else {
                JX = source_assigned(KX);
                source_do!(J, 1, N, 1, {
                    if vector_get(X, JX)? != ZERO {
                        if NOUNIT {
                            let rust_value = vector_get(X, JX)? / matrix_get(A, J, J, LDA)?;
                            vector_set(X, JX, rust_value)?;
                        }
                        TEMP = vector_get(X, JX)?;
                        IX = JX;
                        source_do!(
                            I,
                            J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                            N,
                            1,
                            {
                                IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                                let rust_value =
                                    vector_get(X, IX)? - TEMP * matrix_get(A, I, J, LDA)?;
                                vector_set(X, IX, rust_value)?;
                            }
                        );
                    }
                    JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
        }
    } else {
        if LSAME(UPLO, b'U') {
            if INCX == 1 {
                source_do!(J, 1, N, 1, {
                    TEMP = vector_get(X, J)?;
                    source_do!(
                        I,
                        1,
                        J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        1,
                        {
                            TEMP = TEMP - matrix_get(A, I, J, LDA)? * vector_get(X, I)?;
                        }
                    );
                    if NOUNIT {
                        TEMP = TEMP / matrix_get(A, J, J, LDA)?;
                    }
                    let rust_value = TEMP;
                    vector_set(X, J, rust_value)?;
                });
            } else {
                JX = source_assigned(KX);
                source_do!(J, 1, N, 1, {
                    TEMP = vector_get(X, JX)?;
                    IX = source_assigned(KX);
                    source_do!(
                        I,
                        1,
                        J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        1,
                        {
                            TEMP = TEMP - matrix_get(A, I, J, LDA)? * vector_get(X, IX)?;
                            IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        }
                    );
                    if NOUNIT {
                        TEMP = TEMP / matrix_get(A, J, J, LDA)?;
                    }
                    let rust_value = TEMP;
                    vector_set(X, JX, rust_value)?;
                    JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
        } else {
            if INCX == 1 {
                source_do!(J, N, 1, -1, {
                    TEMP = vector_get(X, J)?;
                    source_do!(
                        I,
                        N,
                        J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                        -1,
                        {
                            TEMP = TEMP - matrix_get(A, I, J, LDA)? * vector_get(X, I)?;
                        }
                    );
                    if NOUNIT {
                        TEMP = TEMP / matrix_get(A, J, J, LDA)?;
                    }
                    let rust_value = TEMP;
                    vector_set(X, J, rust_value)?;
                });
            } else {
                KX = Some(
                    source_assigned(KX)
                        .checked_add(
                            N.checked_sub(1)
                                .and_then(|value| value.checked_mul(INCX))
                                .ok_or(MatrixError::IntegerOverflow)?,
                        )
                        .ok_or(MatrixError::IntegerOverflow)?,
                );
                JX = source_assigned(KX);
                source_do!(J, N, 1, -1, {
                    TEMP = vector_get(X, JX)?;
                    IX = source_assigned(KX);
                    source_do!(
                        I,
                        N,
                        J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                        -1,
                        {
                            TEMP = TEMP - matrix_get(A, I, J, LDA)? * vector_get(X, IX)?;
                            IX = IX.checked_sub(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        }
                    );
                    if NOUNIT {
                        TEMP = TEMP / matrix_get(A, J, J, LDA)?;
                    }
                    let rust_value = TEMP;
                    vector_set(X, JX, rust_value)?;
                    JX = JX.checked_sub(INCX).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poison() -> f64 {
        f64::from_bits(0xFFF8_0000_0000_002A)
    }

    #[test]
    fn original_argument_priority_precedes_empty_return() {
        for (UPLO, TRANS, DIAG, N, LDA, INCX, INFO) in [
            (b'?', b'?', b'?', -1, 0, 0, 1),
            (b'U', b'?', b'?', -1, 0, 0, 2),
            (b'U', b'N', b'?', -1, 0, 0, 3),
            (b'U', b'N', b'U', -1, 0, 0, 4),
            (b'U', b'N', b'U', 0, 0, 0, 6),
            (b'U', b'N', b'U', 0, 1, 0, 8),
        ] {
            assert_eq!(
                DTRSV(UPLO, TRANS, DIAG, N, &[], LDA, &mut [], INCX),
                Err(illegal(INFO))
            );
        }
    }

    #[test]
    fn empty_return_preserves_raw_storage_without_start_arithmetic() {
        let mut X = [poison(), -0.0];
        let before = X.map(f64::to_bits);
        for UPLO in *b"Ul" {
            for TRANS in *b"NtC" {
                for DIAG in *b"Un" {
                    DTRSV(UPLO, TRANS, DIAG, 0, &[], 1, &mut X, i32::MIN).unwrap();
                    assert_eq!(X.map(f64::to_bits), before);
                }
            }
        }
    }

    #[test]
    fn unit_singletons_skip_diagonal_and_preserve_raw_words() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1, 2, -2] {
                    for value in [poison(), -0.0, f64::INFINITY] {
                        let mut X = [poison(), value, poison()];
                        let before = X.map(f64::to_bits);
                        DTRSV(UPLO, TRANS, b'U', 1, &[], 1, &mut X[1..], INCX).unwrap();
                        assert_eq!(X.map(f64::to_bits), before);
                    }
                }
            }
        }
    }

    #[test]
    fn six_operations_diag_and_signed_stride_paths_keep_guards() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for DIAG in *b"UN" {
                    let mut A = [poison(); 8];
                    if DIAG == b'N' {
                        A[0] = 2.0;
                        A[4] = 4.0;
                    }
                    A[if UPLO == b'U' { 3 } else { 1 }] = 2.0;
                    let before_A = A.map(f64::to_bits);
                    let upper_n_or_lower_t = (UPLO == b'U') == (TRANS == b'N');
                    let rhs = match (DIAG, upper_n_or_lower_t) {
                        (b'N', true) => [6.0, 8.0],
                        (b'N', false) => [2.0, 10.0],
                        (_, true) => [5.0, 2.0],
                        (_, false) => [1.0, 4.0],
                    };
                    for INCX in [1_i32, 2, -1, -2, 3, -3] {
                        let step = INCX.unsigned_abs() as usize;
                        let positions = if INCX > 0 {
                            [1, 1 + step]
                        } else {
                            [1 + step, 1]
                        };
                        let mut X = [poison(); 7];
                        X[positions[0]] = rhs[0];
                        X[positions[1]] = rhs[1];
                        let before = X.map(f64::to_bits);
                        DTRSV(UPLO, TRANS, DIAG, 2, &A, 3, &mut X[1..], INCX).unwrap();
                        assert_eq!(
                            [X[positions[0]].to_bits(), X[positions[1]].to_bits()],
                            [1.0_f64.to_bits(), 2.0_f64.to_bits()]
                        );
                        for (index, value) in X.into_iter().enumerate() {
                            if !positions.contains(&index) {
                                assert_eq!(value.to_bits(), before[index]);
                            }
                        }
                        assert_eq!(A.map(f64::to_bits), before_A);
                    }
                }
            }
        }
    }

    #[test]
    fn no_transpose_zero_skip_is_not_a_transpose_shortcut() {
        for UPLO in *b"UL" {
            for INCX in [1, 2, -2] {
                let mut X = [-0.0_f64];
                DTRSV(UPLO, b'N', b'N', 1, &[], 1, &mut X, INCX).unwrap();
                assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
                for TRANS in *b"TC" {
                    assert!(matches!(
                        DTRSV(UPLO, TRANS, b'N', 1, &[], 1, &mut X, INCX),
                        Err(MatrixError::InsufficientStorage { array: "A", .. })
                    ));
                    assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
                }
            }
        }
    }

    #[test]
    fn reached_missing_diagonal_retains_source_specific_store_prefix() {
        let mut X = [2.0, 6.0];
        assert!(matches!(
            DTRSV(b'L', b'N', b'N', 2, &[2.0, 2.0], 2, &mut X, 1),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 2
            })
        ));
        assert_eq!(X, [1.0, 4.0]);
        let mut X = [2.0, 6.0];
        assert!(matches!(
            DTRSV(b'U', b'T', b'N', 2, &[2.0, poison(), 2.0], 2, &mut X, 1),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        ));
        assert_eq!(X, [1.0, 6.0]);
    }

    #[test]
    fn reached_start_and_post_store_steps_keep_integer_semantics() {
        let mut X = [2.0, 6.0];
        let before = X.map(f64::to_bits);
        assert_eq!(
            DTRSV(b'U', b'N', b'U', 2, &[], 2, &mut X, i32::MIN),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(X.map(f64::to_bits), before);
        for (UPLO, TRANS, INCX) in [
            (b'L', b'N', i32::MAX),
            (b'U', b'N', i32::MIN),
            (b'U', b'T', i32::MAX),
            (b'L', b'T', i32::MIN),
        ] {
            let mut X = [2.0];
            assert_eq!(
                DTRSV(UPLO, TRANS, b'N', 1, &[2.0], 1, &mut X, INCX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(X, [1.0]);
        }
    }

    #[test]
    fn singular_diagonal_keeps_reference_skip_and_ieee_division() {
        let mut X = [-0.0_f64];
        DTRSV(b'U', b'N', b'N', 1, &[0.0], 1, &mut X, 1).unwrap();
        assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
        DTRSV(b'U', b'T', b'N', 1, &[0.0], 1, &mut X, 1).unwrap();
        assert!(X[0].is_nan());
        let mut X = [1.0];
        DTRSV(b'U', b'C', b'N', 1, &[0.0], 1, &mut X, 1).unwrap();
        assert_eq!(X[0], f64::INFINITY);
    }
}
