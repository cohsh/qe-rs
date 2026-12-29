// Derived from Reference BLAS3.7.0 BLAS/SRC/dtbsv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Unregistered full DTBSV source candidate. Native/type/numerical checks pending.
//!
//! Preserve all sixteen DO sites, dynamic current-X zero tests, division and
//! subtraction order, moving band windows and checked reached INTEGER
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
        event: XERBLA(b"DTBSV ", INFO),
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

fn source_add(left: i32, right: i32) -> Result<i32, MatrixError> {
    left.checked_add(right).ok_or(MatrixError::IntegerOverflow)
}

fn source_sub(left: i32, right: i32) -> Result<i32, MatrixError> {
    left.checked_sub(right).ok_or(MatrixError::IntegerOverflow)
}

fn source_mul(left: i32, right: i32) -> Result<i32, MatrixError> {
    left.checked_mul(right).ok_or(MatrixError::IntegerOverflow)
}

/// Solve op(A)*X=X with the original scalar triangular band algorithm.
pub fn DTBSV(
    UPLO: u8,
    TRANS: u8,
    DIAG: u8,
    N: i32,
    K: i32,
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
    let KPLUS1;
    let mut KX;
    let mut L;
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
    } else if K < 0 {
        INFO = 5;
    } else if LDA < source_add(K, 1)? {
        INFO = 7;
    } else if INCX == 0 {
        INFO = 9;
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
            KPLUS1 = source_add(K, 1)?;
            if INCX == 1 {
                source_do!(J, N, 1, -1, {
                    if vector_get(X, J)? != ZERO {
                        L = source_sub(KPLUS1, J)?;
                        if NOUNIT {
                            let rust_value = vector_get(X, J)? / matrix_get(A, KPLUS1, J, LDA)?;
                            vector_set(X, J, rust_value)?;
                        }
                        TEMP = vector_get(X, J)?;
                        source_do!(I, source_sub(J, 1)?, 1.max(source_sub(J, K)?), -1, {
                            let rust_value = vector_get(X, I)?
                                - TEMP * matrix_get(A, source_add(L, I)?, J, LDA)?;
                            vector_set(X, I, rust_value)?;
                        });
                    }
                });
            } else {
                KX = Some(source_add(
                    source_assigned(KX),
                    source_mul(source_sub(N, 1)?, INCX)?,
                )?);
                JX = source_assigned(KX);
                source_do!(J, N, 1, -1, {
                    KX = Some(source_sub(source_assigned(KX), INCX)?);
                    if vector_get(X, JX)? != ZERO {
                        IX = source_assigned(KX);
                        L = source_sub(KPLUS1, J)?;
                        if NOUNIT {
                            let rust_value = vector_get(X, JX)? / matrix_get(A, KPLUS1, J, LDA)?;
                            vector_set(X, JX, rust_value)?;
                        }
                        TEMP = vector_get(X, JX)?;
                        source_do!(I, source_sub(J, 1)?, 1.max(source_sub(J, K)?), -1, {
                            let rust_value = vector_get(X, IX)?
                                - TEMP * matrix_get(A, source_add(L, I)?, J, LDA)?;
                            vector_set(X, IX, rust_value)?;
                            IX = source_sub(IX, INCX)?;
                        });
                    }
                    JX = source_sub(JX, INCX)?;
                });
            }
        } else {
            if INCX == 1 {
                source_do!(J, 1, N, 1, {
                    if vector_get(X, J)? != ZERO {
                        L = source_sub(1, J)?;
                        if NOUNIT {
                            let rust_value = vector_get(X, J)? / matrix_get(A, 1, J, LDA)?;
                            vector_set(X, J, rust_value)?;
                        }
                        TEMP = vector_get(X, J)?;
                        source_do!(I, source_add(J, 1)?, N.min(source_add(J, K)?), 1, {
                            let rust_value = vector_get(X, I)?
                                - TEMP * matrix_get(A, source_add(L, I)?, J, LDA)?;
                            vector_set(X, I, rust_value)?;
                        });
                    }
                });
            } else {
                JX = source_assigned(KX);
                source_do!(J, 1, N, 1, {
                    KX = Some(source_add(source_assigned(KX), INCX)?);
                    if vector_get(X, JX)? != ZERO {
                        IX = source_assigned(KX);
                        L = source_sub(1, J)?;
                        if NOUNIT {
                            let rust_value = vector_get(X, JX)? / matrix_get(A, 1, J, LDA)?;
                            vector_set(X, JX, rust_value)?;
                        }
                        TEMP = vector_get(X, JX)?;
                        source_do!(I, source_add(J, 1)?, N.min(source_add(J, K)?), 1, {
                            let rust_value = vector_get(X, IX)?
                                - TEMP * matrix_get(A, source_add(L, I)?, J, LDA)?;
                            vector_set(X, IX, rust_value)?;
                            IX = source_add(IX, INCX)?;
                        });
                    }
                    JX = source_add(JX, INCX)?;
                });
            }
        }
    } else {
        if LSAME(UPLO, b'U') {
            KPLUS1 = source_add(K, 1)?;
            if INCX == 1 {
                source_do!(J, 1, N, 1, {
                    TEMP = vector_get(X, J)?;
                    L = source_sub(KPLUS1, J)?;
                    source_do!(I, 1.max(source_sub(J, K)?), source_sub(J, 1)?, 1, {
                        TEMP = TEMP - matrix_get(A, source_add(L, I)?, J, LDA)? * vector_get(X, I)?;
                    });
                    if NOUNIT {
                        TEMP = TEMP / matrix_get(A, KPLUS1, J, LDA)?;
                    }
                    vector_set(X, J, TEMP)?;
                });
            } else {
                JX = source_assigned(KX);
                source_do!(J, 1, N, 1, {
                    TEMP = vector_get(X, JX)?;
                    IX = source_assigned(KX);
                    L = source_sub(KPLUS1, J)?;
                    source_do!(I, 1.max(source_sub(J, K)?), source_sub(J, 1)?, 1, {
                        TEMP =
                            TEMP - matrix_get(A, source_add(L, I)?, J, LDA)? * vector_get(X, IX)?;
                        IX = source_add(IX, INCX)?;
                    });
                    if NOUNIT {
                        TEMP = TEMP / matrix_get(A, KPLUS1, J, LDA)?;
                    }
                    vector_set(X, JX, TEMP)?;
                    JX = source_add(JX, INCX)?;
                    if J > K {
                        KX = Some(source_add(source_assigned(KX), INCX)?);
                    }
                });
            }
        } else {
            if INCX == 1 {
                source_do!(J, N, 1, -1, {
                    TEMP = vector_get(X, J)?;
                    L = source_sub(1, J)?;
                    source_do!(I, N.min(source_add(J, K)?), source_add(J, 1)?, -1, {
                        TEMP = TEMP - matrix_get(A, source_add(L, I)?, J, LDA)? * vector_get(X, I)?;
                    });
                    if NOUNIT {
                        TEMP = TEMP / matrix_get(A, 1, J, LDA)?;
                    }
                    vector_set(X, J, TEMP)?;
                });
            } else {
                KX = Some(source_add(
                    source_assigned(KX),
                    source_mul(source_sub(N, 1)?, INCX)?,
                )?);
                JX = source_assigned(KX);
                source_do!(J, N, 1, -1, {
                    TEMP = vector_get(X, JX)?;
                    IX = source_assigned(KX);
                    L = source_sub(1, J)?;
                    source_do!(I, N.min(source_add(J, K)?), source_add(J, 1)?, -1, {
                        TEMP =
                            TEMP - matrix_get(A, source_add(L, I)?, J, LDA)? * vector_get(X, IX)?;
                        IX = source_sub(IX, INCX)?;
                    });
                    if NOUNIT {
                        TEMP = TEMP / matrix_get(A, 1, J, LDA)?;
                    }
                    vector_set(X, JX, TEMP)?;
                    JX = source_sub(JX, INCX)?;
                    if source_sub(N, J)? >= K {
                        KX = Some(source_sub(source_assigned(KX), INCX)?);
                    }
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
        f64::from_bits(0xFFF8_0000_0000_004B)
    }

    #[test]
    fn original_argument_priority_and_k_plus_one_precede_quick_return() {
        for (UPLO, TRANS, DIAG, N, K, LDA, INCX, INFO) in [
            (b'?', b'?', b'?', -1, -1, 0, 0, 1),
            (b'U', b'?', b'?', -1, -1, 0, 0, 2),
            (b'U', b'N', b'?', -1, -1, 0, 0, 3),
            (b'U', b'N', b'U', -1, -1, 0, 0, 4),
            (b'U', b'N', b'U', 0, -1, 0, 0, 5),
            (b'U', b'N', b'U', 0, 1, 1, 0, 7),
            (b'U', b'N', b'U', 0, 1, 2, 0, 9),
        ] {
            assert_eq!(
                DTBSV(UPLO, TRANS, DIAG, N, K, &[], LDA, &mut [], INCX),
                Err(illegal(INFO))
            );
        }
        assert_eq!(
            DTBSV(b'L', b'N', b'U', 0, i32::MAX, &[], i32::MAX, &mut [], 0),
            Err(MatrixError::IntegerOverflow)
        );
    }

    #[test]
    fn empty_return_skips_unreached_starts_and_band_arithmetic() {
        let mut X = [poison(), -0.0];
        let before = X.map(f64::to_bits);
        for UPLO in *b"Ul" {
            for TRANS in *b"NtC" {
                DTBSV(
                    UPLO,
                    TRANS,
                    b'U',
                    0,
                    i32::MAX - 1,
                    &[],
                    i32::MAX,
                    &mut X,
                    i32::MIN,
                )
                .unwrap();
                assert_eq!(X.map(f64::to_bits), before);
            }
        }
    }

    #[test]
    fn unit_singletons_skip_diagonal_and_keep_all_raw_words() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for K in [0, 1, 4] {
                    for INCX in [1, 2, -2] {
                        for value in [poison(), -0.0, f64::INFINITY] {
                            let mut X = [poison(), value, poison()];
                            let before = X.map(f64::to_bits);
                            DTBSV(UPLO, TRANS, b'U', 1, K, &[], K + 1, &mut X[1..], INCX).unwrap();
                            assert_eq!(X.map(f64::to_bits), before);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn six_operations_diag_signed_strides_and_band_edges_keep_guards() {
        let full = [[2.0, 1.0, 4.0], [1.0, 4.0, -2.0], [4.0, -2.0, 8.0]];
        for UPLO in *b"Ul" {
            let upper = UPLO == b'U';
            for TRANS in *b"NtC" {
                for DIAG in *b"Un" {
                    let unit = DIAG == b'U';
                    for K in [0_i32, 1, 2, 4] {
                        let LDA = K + 3;
                        let mut A = vec![poison(); LDA as usize * 3];
                        for (i, row) in full.iter().enumerate() {
                            for (j, &value) in row.iter().enumerate() {
                                if (upper && i <= j || !upper && i >= j)
                                    && i.abs_diff(j) <= K as usize
                                    && !(unit && i == j)
                                {
                                    let band = if upper { K as usize + i - j } else { i - j };
                                    A[j * LDA as usize + band] = value;
                                }
                            }
                        }
                        let A_before: Vec<_> = A.iter().copied().map(f64::to_bits).collect();
                        let forward = upper == (TRANS == b'N');
                        let rhs = match (K, unit, forward) {
                            (0, true, _) => [1.0, 2.0, 3.0],
                            (0, false, _) => [2.0, 8.0, 24.0],
                            (1, true, true) => [3.0, -4.0, 3.0],
                            (1, true, false) => [1.0, 3.0, -1.0],
                            (1, false, true) => [4.0, 2.0, 24.0],
                            (1, false, false) => [2.0, 9.0, 20.0],
                            (_, true, true) => [15.0, -4.0, 3.0],
                            (_, true, false) => [1.0, 3.0, 3.0],
                            (_, false, true) => [16.0, 2.0, 24.0],
                            (_, false, false) => [2.0, 9.0, 24.0],
                        };
                        for INCX in [1_i32, 2, 3, -1, -2, -3] {
                            let span = 1 + 2 * INCX.unsigned_abs() as usize;
                            let start = if INCX > 0 { 0 } else { span - 1 };
                            let positions =
                                [0_i32, 1, 2].map(|i| 2 + (start as i32 + i * INCX) as usize);
                            let mut X = vec![poison(); span + 4];
                            for (index, value) in positions.into_iter().zip(rhs) {
                                X[index] = value;
                            }
                            let before: Vec<_> = X.iter().copied().map(f64::to_bits).collect();
                            DTBSV(UPLO, TRANS, DIAG, 3, K, &A, LDA, &mut X[2..], INCX).unwrap();
                            for (index, value) in positions.into_iter().zip([1.0_f64, 2.0, 3.0]) {
                                assert_eq!(X[index].to_bits(), value.to_bits());
                            }
                            for (index, &word) in before.iter().enumerate() {
                                if !positions.contains(&index) {
                                    assert_eq!(X[index].to_bits(), word);
                                }
                            }
                            assert_eq!(
                                A.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
                                A_before
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn current_x_zero_skips_do_not_become_transpose_shortcuts() {
        let mut upper = [1.0, 1.0];
        DTBSV(
            b'U',
            b'N',
            b'N',
            2,
            1,
            &[poison(), poison(), 1.0, 1.0],
            2,
            &mut upper,
            1,
        )
        .unwrap();
        assert_eq!(upper, [0.0, 1.0]);
        let mut lower = [1.0, 1.0];
        DTBSV(
            b'L',
            b'N',
            b'N',
            2,
            1,
            &[1.0, 1.0, poison(), poison()],
            2,
            &mut lower,
            1,
        )
        .unwrap();
        assert_eq!(lower, [1.0, 0.0]);
        for UPLO in *b"UL" {
            let mut X = [0.0, -0.0, 0.0];
            let before = X.map(f64::to_bits);
            DTBSV(UPLO, b'N', b'N', 3, 1, &[], 2, &mut X, 1).unwrap();
            assert_eq!(X.map(f64::to_bits), before);
            assert!(matches!(
                DTBSV(UPLO, b'T', b'N', 3, 1, &[], 2, &mut X, 1),
                Err(MatrixError::InsufficientStorage { array: "A", .. })
            ));
        }
    }

    #[test]
    fn reached_missing_band_storage_retains_distinct_store_prefixes() {
        let mut X = [2.0, 6.0];
        assert!(matches!(
            DTBSV(b'L', b'N', b'N', 2, 1, &[2.0], 2, &mut X, 1),
            Err(MatrixError::InsufficientStorage { array: "A", .. })
        ));
        assert_eq!(X, [1.0, 6.0]);
        let mut X = [2.0, 6.0];
        assert!(matches!(
            DTBSV(b'L', b'T', b'N', 2, 1, &[2.0], 2, &mut X, 1),
            Err(MatrixError::InsufficientStorage { array: "A", .. })
        ));
        assert_eq!(X, [2.0, 6.0]);
        let mut X = [2.0, 6.0];
        assert!(matches!(
            DTBSV(b'U', b'T', b'N', 2, 1, &[poison(), 2.0, 4.0], 2, &mut X, 1),
            Err(MatrixError::InsufficientStorage { array: "A", .. })
        ));
        assert_eq!(X, [1.0, 6.0]);
    }

    #[test]
    fn pre_column_kx_updates_and_post_store_steps_keep_source_order() {
        for (UPLO, INCX) in [(b'L', i32::MAX), (b'U', i32::MIN)] {
            let mut X = [2.0];
            assert_eq!(
                DTBSV(UPLO, b'N', b'N', 1, 0, &[2.0], 1, &mut X, INCX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(X, [2.0]);
        }
        for (UPLO, INCX) in [(b'U', i32::MAX), (b'L', i32::MIN)] {
            let mut X = [2.0];
            assert_eq!(
                DTBSV(UPLO, b'T', b'N', 1, 0, &[2.0], 1, &mut X, INCX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(X, [1.0]);
        }
    }

    #[test]
    fn reached_j_plus_k_is_checked_before_clipping_the_band_window() {
        let mut X = [0.0, 1.0];
        assert_eq!(
            DTBSV(b'L', b'N', b'U', 2, i32::MAX - 1, &[], i32::MAX, &mut X, 1),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(X, [0.0, 1.0]);
    }

    #[test]
    fn singular_band_diagonal_retains_skip_and_ieee_division() {
        for UPLO in *b"UL" {
            let mut X = [-0.0];
            DTBSV(UPLO, b'N', b'N', 1, 0, &[0.0], 1, &mut X, 1).unwrap();
            assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
            DTBSV(UPLO, b'T', b'N', 1, 0, &[0.0], 1, &mut X, 1).unwrap();
            assert!(X[0].is_nan());
            let mut X = [1.0];
            DTBSV(UPLO, b'N', b'N', 1, 0, &[0.0], 1, &mut X, 1).unwrap();
            assert_eq!(X[0].to_bits(), f64::INFINITY.to_bits());
        }
    }
}
