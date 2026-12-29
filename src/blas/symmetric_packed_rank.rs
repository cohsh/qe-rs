// Derived from Reference BLAS3.7.0 BLAS/SRC/{dspr,dspr2}.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Unregistered complete DSPR/DSPR2 source candidates.
//!
//! Read-only X/Y may overlap each other; mutable packed AP is disjoint.
//! Original declarations retain their spelling. Private reached-storage/start/
//! source-assignment/DO helpers are Rust safety adaptations, not upstream names.
//! INFO and N0/ALPHA0 quicks precede starts and every packed expression.
//! Zero columns skip AP entirely; the real sources contain no conjugation,
//! diagonal projection or invented full packed-size calculation.
//!
//! Preserve each current AP read/store, left-associated scalar expression,
//! checked default-INTEGER start, packed KK bound/progression and postincrement.
//! Reached errors keep the preceding stores. Original unit-path unassigned
//! locals use Option rather than an invented numeric value.
//! Native type/build/QA, FP flags/traps/ABI and numerical equivalence are pending.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Retain original arguments, locals, branch and statement order"
)]

use super::matrix::{LSAME, MatrixError};
use crate::lapack::XERBLA;

fn vector_get(values: &[f64], index: i32, array: &'static str) -> Result<f64, MatrixError> {
    let index = usize::try_from(index.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)?;
    values
        .get(index)
        .copied()
        .ok_or(MatrixError::InsufficientStorage {
            array,
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual: values.len(),
        })
}
fn packed_get(values: &[f64], index: i32) -> Result<f64, MatrixError> {
    vector_get(values, index, "AP")
}
fn packed_set(values: &mut [f64], index: i32, value: f64) -> Result<(), MatrixError> {
    let index = usize::try_from(index.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)?;
    let actual = values.len();
    let target = values
        .get_mut(index)
        .ok_or(MatrixError::InsufficientStorage {
            array: "AP",
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual,
        })?;
    *target = value;
    Ok(())
}
fn negative_start(length: i32, increment: i32) -> Result<i32, MatrixError> {
    length
        .checked_sub(1)
        .and_then(|n| n.checked_mul(increment))
        .and_then(|n| 1_i32.checked_sub(n))
        .ok_or(MatrixError::IntegerOverflow)
}
fn source_assigned(value: Option<i32>) -> i32 {
    value.expect("original nonunit-stride local was assigned before its reached read")
}
fn illegal(routine: &[u8], INFO: i32) -> MatrixError {
    MatrixError::Xerbla {
        event: XERBLA(routine, INFO),
    }
}

// Evaluate the original start/bound even for an empty DO, preserve its named
// control and check the default-INTEGER final increment after the last body.
macro_rules! source_do {
    ($index:ident, $first:expr, $upper:expr, $body:block) => {{
        let source_first = $first;
        let source_upper = $upper;
        $index = source_first;
        while $index <= source_upper {
            $body
            $index = $index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
        }
    }};
}

/// AP := ALPHA*X*X**T+AP in original upper/lower packed-column order.
pub fn DSPR(
    UPLO: u8,
    N: i32,
    ALPHA: f64,
    X: &[f64],
    INCX: i32,
    AP: &mut [f64],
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
    let KX;

    INFO = 0;
    if !LSAME(UPLO, b'U') && !LSAME(UPLO, b'L') {
        INFO = 1;
    } else if N < 0 {
        INFO = 2;
    } else if INCX == 0 {
        INFO = 5;
    }
    if INFO != 0 {
        return Err(illegal(b"DSPR  ", INFO));
    }
    if N == 0 || ALPHA == ZERO {
        return Ok(());
    }
    if INCX <= 0 {
        KX = Some(negative_start(N, INCX)?);
    } else if INCX != 1 {
        KX = Some(1_i32);
    } else {
        KX = None;
    }

    KK = 1_i32;
    if LSAME(UPLO, b'U') {
        if INCX == 1 {
            source_do!(J, 1_i32, N, {
                if vector_get(X, J, "X")? != ZERO {
                    TEMP = ALPHA * vector_get(X, J, "X")?;
                    K = KK;
                    source_do!(I, 1_i32, J, {
                        let value = packed_get(AP, K)? + vector_get(X, I, "X")? * TEMP;
                        packed_set(AP, K, value)?;
                        K = K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                    });
                }
                KK = KK.checked_add(J).ok_or(MatrixError::IntegerOverflow)?;
            });
        } else {
            JX = source_assigned(KX);
            source_do!(J, 1_i32, N, {
                if vector_get(X, JX, "X")? != ZERO {
                    TEMP = ALPHA * vector_get(X, JX, "X")?;
                    IX = source_assigned(KX);
                    source_do!(
                        K,
                        KK,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                        {
                            let value = packed_get(AP, K)? + vector_get(X, IX, "X")? * TEMP;
                            packed_set(AP, K, value)?;
                            IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        }
                    );
                }
                JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                KK = KK.checked_add(J).ok_or(MatrixError::IntegerOverflow)?;
            });
        }
    } else if INCX == 1 {
        source_do!(J, 1_i32, N, {
            if vector_get(X, J, "X")? != ZERO {
                TEMP = ALPHA * vector_get(X, J, "X")?;
                K = KK;
                source_do!(I, J, N, {
                    let value = packed_get(AP, K)? + vector_get(X, I, "X")? * TEMP;
                    packed_set(AP, K, value)?;
                    K = K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
            KK = KK
                .checked_add(N)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_sub(J)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?;
        });
    } else {
        JX = source_assigned(KX);
        source_do!(J, 1_i32, N, {
            if vector_get(X, JX, "X")? != ZERO {
                TEMP = ALPHA * vector_get(X, JX, "X")?;
                IX = JX;
                source_do!(
                    K,
                    KK,
                    KK.checked_add(N)
                        .ok_or(MatrixError::IntegerOverflow)?
                        .checked_sub(J)
                        .ok_or(MatrixError::IntegerOverflow)?,
                    {
                        let value = packed_get(AP, K)? + vector_get(X, IX, "X")? * TEMP;
                        packed_set(AP, K, value)?;
                        IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                    }
                );
            }
            JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
            KK = KK
                .checked_add(N)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_sub(J)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?;
        });
    }
    Ok(())
}

/// AP := ALPHA*X*Y**T+ALPHA*Y*X**T+AP, preserving each left-associated store.
pub fn DSPR2(
    UPLO: u8,
    N: i32,
    ALPHA: f64,
    X: &[f64],
    INCX: i32,
    Y: &[f64],
    INCY: i32,
    AP: &mut [f64],
) -> Result<(), MatrixError> {
    const ZERO: f64 = 0.0;
    let mut TEMP1;
    let mut TEMP2;
    let mut I;
    let mut INFO;
    let mut IX;
    let mut IY;
    let mut J;
    let mut JX;
    let mut JY;
    let mut K;
    let mut KK;
    let KX;
    let KY;

    INFO = 0;
    if !LSAME(UPLO, b'U') && !LSAME(UPLO, b'L') {
        INFO = 1;
    } else if N < 0 {
        INFO = 2;
    } else if INCX == 0 {
        INFO = 5;
    } else if INCY == 0 {
        INFO = 7;
    }
    if INFO != 0 {
        return Err(illegal(b"DSPR2 ", INFO));
    }
    if N == 0 || ALPHA == ZERO {
        return Ok(());
    }
    if INCX != 1 || INCY != 1 {
        if INCX > 0 {
            KX = Some(1_i32);
        } else {
            KX = Some(negative_start(N, INCX)?);
        }
        if INCY > 0 {
            KY = Some(1_i32);
        } else {
            KY = Some(negative_start(N, INCY)?);
        }
        JX = KX;
        JY = KY;
    } else {
        KX = None;
        KY = None;
        JX = None;
        JY = None;
    }

    KK = 1_i32;
    if LSAME(UPLO, b'U') {
        if INCX == 1 && INCY == 1 {
            source_do!(J, 1_i32, N, {
                if vector_get(X, J, "X")? != ZERO || vector_get(Y, J, "Y")? != ZERO {
                    TEMP1 = ALPHA * vector_get(Y, J, "Y")?;
                    TEMP2 = ALPHA * vector_get(X, J, "X")?;
                    K = KK;
                    source_do!(I, 1_i32, J, {
                        let value = packed_get(AP, K)?
                            + vector_get(X, I, "X")? * TEMP1
                            + vector_get(Y, I, "Y")? * TEMP2;
                        packed_set(AP, K, value)?;
                        K = K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                    });
                }
                KK = KK.checked_add(J).ok_or(MatrixError::IntegerOverflow)?;
            });
        } else {
            source_do!(J, 1_i32, N, {
                if vector_get(X, source_assigned(JX), "X")? != ZERO
                    || vector_get(Y, source_assigned(JY), "Y")? != ZERO
                {
                    TEMP1 = ALPHA * vector_get(Y, source_assigned(JY), "Y")?;
                    TEMP2 = ALPHA * vector_get(X, source_assigned(JX), "X")?;
                    IX = source_assigned(KX);
                    IY = source_assigned(KY);
                    source_do!(
                        K,
                        KK,
                        KK.checked_add(J)
                            .ok_or(MatrixError::IntegerOverflow)?
                            .checked_sub(1)
                            .ok_or(MatrixError::IntegerOverflow)?,
                        {
                            let value = packed_get(AP, K)?
                                + vector_get(X, IX, "X")? * TEMP1
                                + vector_get(Y, IY, "Y")? * TEMP2;
                            packed_set(AP, K, value)?;
                            IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                            IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                        }
                    );
                }
                JX = Some(
                    source_assigned(JX)
                        .checked_add(INCX)
                        .ok_or(MatrixError::IntegerOverflow)?,
                );
                JY = Some(
                    source_assigned(JY)
                        .checked_add(INCY)
                        .ok_or(MatrixError::IntegerOverflow)?,
                );
                KK = KK.checked_add(J).ok_or(MatrixError::IntegerOverflow)?;
            });
        }
    } else if INCX == 1 && INCY == 1 {
        source_do!(J, 1_i32, N, {
            if vector_get(X, J, "X")? != ZERO || vector_get(Y, J, "Y")? != ZERO {
                TEMP1 = ALPHA * vector_get(Y, J, "Y")?;
                TEMP2 = ALPHA * vector_get(X, J, "X")?;
                K = KK;
                source_do!(I, J, N, {
                    let value = packed_get(AP, K)?
                        + vector_get(X, I, "X")? * TEMP1
                        + vector_get(Y, I, "Y")? * TEMP2;
                    packed_set(AP, K, value)?;
                    K = K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
            KK = KK
                .checked_add(N)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_sub(J)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?;
        });
    } else {
        source_do!(J, 1_i32, N, {
            if vector_get(X, source_assigned(JX), "X")? != ZERO
                || vector_get(Y, source_assigned(JY), "Y")? != ZERO
            {
                TEMP1 = ALPHA * vector_get(Y, source_assigned(JY), "Y")?;
                TEMP2 = ALPHA * vector_get(X, source_assigned(JX), "X")?;
                IX = source_assigned(JX);
                IY = source_assigned(JY);
                source_do!(
                    K,
                    KK,
                    KK.checked_add(N)
                        .ok_or(MatrixError::IntegerOverflow)?
                        .checked_sub(J)
                        .ok_or(MatrixError::IntegerOverflow)?,
                    {
                        let value = packed_get(AP, K)?
                            + vector_get(X, IX, "X")? * TEMP1
                            + vector_get(Y, IY, "Y")? * TEMP2;
                        packed_set(AP, K, value)?;
                        IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                    }
                );
            }
            JX = Some(
                source_assigned(JX)
                    .checked_add(INCX)
                    .ok_or(MatrixError::IntegerOverflow)?,
            );
            JY = Some(
                source_assigned(JY)
                    .checked_add(INCY)
                    .ok_or(MatrixError::IntegerOverflow)?,
            );
            KK = KK
                .checked_add(N)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_sub(J)
                .ok_or(MatrixError::IntegerOverflow)?
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?;
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poison() -> f64 {
        f64::from_bits(0x7ff0_0000_0000_0051)
    }

    #[test]
    fn original_argument_priority_precedes_quick_returns() {
        for (UPLO, N, INCX, INFO) in [(b'?', -1, 0, 1), (b'U', -1, 0, 2), (b'L', 0, 0, 5)] {
            assert_eq!(
                DSPR(UPLO, N, 0.0, &[], INCX, &mut []),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"DSPR  ", INFO)
                })
            );
        }
        for (UPLO, N, INCX, INCY, INFO) in [
            (b'?', -1, 0, 0, 1),
            (b'U', -1, 0, 0, 2),
            (b'L', 0, 0, 0, 5),
            (b'U', 0, 1, 0, 7),
        ] {
            assert_eq!(
                DSPR2(UPLO, N, 0.0, &[], INCX, &[], INCY, &mut []),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"DSPR2 ", INFO)
                })
            );
        }
    }

    #[test]
    fn global_quicks_skip_starts_and_any_packed_size() {
        for UPLO in *b"Ul" {
            let mut AP = [poison(), -0.0];
            let before = AP.map(f64::to_bits);
            DSPR(UPLO, 0, poison(), &[], i32::MIN, &mut AP).unwrap();
            DSPR(UPLO, i32::MAX, -0.0, &[], i32::MIN, &mut AP).unwrap();
            DSPR2(UPLO, 0, poison(), &[], i32::MIN, &[], i32::MAX, &mut AP).unwrap();
            DSPR2(UPLO, i32::MAX, -0.0, &[], i32::MIN, &[], i32::MAX, &mut AP).unwrap();
            assert_eq!(AP.map(f64::to_bits), before);
        }
    }

    #[test]
    fn zero_columns_skip_every_packed_word_without_diagonal_projection() {
        for UPLO in *b"UL" {
            for ALPHA in [f64::INFINITY, poison()] {
                DSPR(UPLO, 3, ALPHA, &[0.0, -0.0, 0.0], 1, &mut []).unwrap();
                DSPR2(
                    UPLO,
                    3,
                    ALPHA,
                    &[0.0, -0.0, 0.0],
                    1,
                    &[-0.0, 0.0, -0.0],
                    1,
                    &mut [],
                )
                .unwrap();
                let X = [0.0, poison(), -0.0, poison(), 0.0];
                let Y = [-0.0, poison(), 0.0, poison(), -0.0];
                let mut AP = [poison(), -0.0];
                let before = AP.map(f64::to_bits);
                DSPR(UPLO, 3, ALPHA, &X, -2, &mut AP).unwrap();
                DSPR2(UPLO, 3, ALPHA, &X, -2, &Y, 2, &mut AP).unwrap();
                assert_eq!(AP.map(f64::to_bits), before);
            }
        }
    }

    #[test]
    fn rank_one_packed_order_all_stride_paths_and_tail_are_preserved() {
        for (UPLO, expected) in [
            (b'U', [12.0, 24.0, 38.0, 46.0, 62.0, 78.0]),
            (b'L', [12.0, 24.0, 36.0, 48.0, 62.0, 78.0]),
        ] {
            for (X, INCX) in [
                (vec![1.0, 2.0, 3.0], 1),
                (vec![1.0, poison(), 2.0, poison(), 3.0], 2),
                (vec![3.0, poison(), 2.0, poison(), 1.0], -2),
            ] {
                let input: Vec<_> = X.iter().copied().map(f64::to_bits).collect();
                let mut AP = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, poison()];
                DSPR(UPLO, 3, 2.0, &X, INCX, &mut AP).unwrap();
                assert_eq!(AP[..6], expected);
                assert_eq!(AP[6].to_bits(), poison().to_bits());
                assert_eq!(
                    X.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
                    input
                );
            }
        }
    }

    #[test]
    fn rank_two_mixed_strides_and_readonly_overlap_keep_packed_order() {
        for (UPLO, expected) in [
            (b'U', [18.0, 33.0, 50.0, 58.0, 77.0, 96.0]),
            (b'L', [18.0, 33.0, 48.0, 60.0, 77.0, 96.0]),
        ] {
            for (X, INCX, Y, INCY) in [
                (vec![1.0, 2.0, 3.0], 1, vec![4.0, 5.0, 6.0], 1),
                (
                    vec![3.0, poison(), 2.0, poison(), 1.0],
                    -2,
                    vec![4.0, poison(), poison(), 5.0, poison(), poison(), 6.0],
                    3,
                ),
                (
                    vec![1.0, poison(), 2.0, poison(), 3.0],
                    2,
                    vec![6.0, 5.0, 4.0],
                    -1,
                ),
            ] {
                let mut AP = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, poison()];
                DSPR2(UPLO, 3, 1.0, &X, INCX, &Y, INCY, &mut AP).unwrap();
                assert_eq!(AP[..6], expected);
                assert_eq!(AP[6].to_bits(), poison().to_bits());
            }
            let input = [1.0, 2.0, 3.0, 4.0];
            let mut AP = [0.0; 6];
            DSPR2(UPLO, 3, 1.0, &input[..3], 1, &input[1..], 1, &mut AP).unwrap();
            let overlap = if UPLO == b'U' {
                [4.0, 7.0, 12.0, 10.0, 17.0, 24.0]
            } else {
                [4.0, 7.0, 10.0, 12.0, 17.0, 24.0]
            };
            assert_eq!(AP, overlap);
        }
    }

    #[test]
    fn reached_short_packed_storage_retains_exact_prior_store_prefix() {
        for (UPLO, rank1, rank2) in [
            (b'U', [1.0, 2.0, 4.0, 3.0], [8.0, 13.0, 20.0, 18.0]),
            (b'L', [1.0, 2.0, 3.0, 4.0], [8.0, 13.0, 18.0, 20.0]),
        ] {
            let mut AP = [0.0; 4];
            assert_eq!(
                DSPR(UPLO, 3, 1.0, &[1.0, 2.0, 3.0], 1, &mut AP),
                Err(MatrixError::InsufficientStorage {
                    array: "AP",
                    required: 5,
                    actual: 4
                })
            );
            assert_eq!(AP, rank1);
            let mut AP = [0.0; 4];
            assert_eq!(
                DSPR2(
                    UPLO,
                    3,
                    1.0,
                    &[1.0, 2.0, 3.0],
                    1,
                    &[4.0, 5.0, 6.0],
                    1,
                    &mut AP
                ),
                Err(MatrixError::InsufficientStorage {
                    array: "AP",
                    required: 5,
                    actual: 4
                })
            );
            assert_eq!(AP, rank2);
        }
    }

    #[test]
    fn reached_short_vectors_keep_triangle_specific_completed_updates() {
        for (UPLO, expected1, expected2) in [
            (
                b'U',
                [1.0, 2.0, 4.0, 0.0, 0.0, 0.0],
                [8.0, 13.0, 20.0, 0.0, 0.0, 0.0],
            ),
            (
                b'L',
                [1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
                [8.0, 13.0, 0.0, 0.0, 0.0, 0.0],
            ),
        ] {
            let mut AP = [0.0; 6];
            assert_eq!(
                DSPR(UPLO, 3, 1.0, &[1.0, 2.0], 1, &mut AP),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 3,
                    actual: 2
                })
            );
            assert_eq!(AP, expected1);
            let mut AP = [0.0; 6];
            assert_eq!(
                DSPR2(UPLO, 3, 1.0, &[1.0, 2.0, 3.0], 1, &[4.0, 5.0], 1, &mut AP),
                Err(MatrixError::InsufficientStorage {
                    array: "Y",
                    required: 3,
                    actual: 2
                })
            );
            assert_eq!(AP, expected2);
        }
    }

    #[test]
    fn source_start_and_final_stride_overflow_are_checked_when_reached() {
        for UPLO in *b"UL" {
            assert_eq!(
                DSPR(UPLO, 2, 1.0, &[], i32::MIN, &mut []),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(
                DSPR2(UPLO, 2, 1.0, &[], i32::MIN, &[], 1, &mut []),
                Err(MatrixError::IntegerOverflow)
            );
            let mut AP = [2.0];
            assert_eq!(
                DSPR(UPLO, 1, 1.0, &[1.0], i32::MAX, &mut AP),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(AP, [3.0]);
            let mut AP = [3.0];
            assert_eq!(
                DSPR2(UPLO, 1, 1.0, &[1.0], 1, &[2.0], i32::MAX, &mut AP),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(AP, [7.0]);
            let mut AP = [2.0];
            DSPR(UPLO, 1, 1.0, &[1.0], i32::MAX - 1, &mut AP).unwrap();
            assert_eq!(AP, [3.0]);
            let mut AP = [3.0];
            DSPR2(UPLO, 1, 1.0, &[1.0], i32::MIN, &[2.0], 1, &mut AP).unwrap();
            assert_eq!(AP, [7.0]);
        }
    }

    #[test]
    fn skipped_columns_still_reach_original_packed_progression_order() {
        assert_eq!(
            DSPR(b'U', i32::MAX, 1.0, &[0.0], 1, &mut []),
            Err(MatrixError::InsufficientStorage {
                array: "X",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(
            DSPR(b'L', i32::MAX, 1.0, &[0.0], 1, &mut []),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(
            DSPR2(b'U', i32::MAX, 1.0, &[0.0], 1, &[0.0], 1, &mut []),
            Err(MatrixError::InsufficientStorage {
                array: "X",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(
            DSPR2(b'L', i32::MAX, 1.0, &[0.0], 1, &[0.0], 1, &mut []),
            Err(MatrixError::IntegerOverflow)
        );
    }

    #[test]
    fn upper_zero_columns_need_no_packed_product_and_lower_keeps_intermediate_overflow() {
        let X = vec![0.0; 65535];
        DSPR(b'U', 65535, 1.0, &X, 1, &mut []).unwrap();
        DSPR2(b'U', 65535, 1.0, &X, 1, &X, 1, &mut []).unwrap();
        assert_eq!(
            DSPR(b'L', 65535, 1.0, &X, 1, &mut []),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(
            DSPR2(b'L', 65535, 1.0, &X, 1, &X, 1, &mut []),
            Err(MatrixError::IntegerOverflow)
        );
    }

    #[test]
    fn zero_rows_do_not_become_an_extra_source_shortcut() {
        let mut AP = [poison(), 0.0, 0.0];
        let first = AP[0].to_bits();
        DSPR(b'U', 2, f64::INFINITY, &[0.0, 1.0], 1, &mut AP).unwrap();
        assert_eq!(AP[0].to_bits(), first);
        assert!(AP[1].is_nan());
        assert_eq!(AP[2], f64::INFINITY);
        let mut AP = [0.0];
        DSPR2(b'U', 1, f64::INFINITY, &[0.0], 1, &[1.0], 1, &mut AP).unwrap();
        assert!(AP[0].is_nan());
    }

    #[test]
    fn source_product_grouping_and_left_associated_rank_two_sums_remain() {
        let tiny = f64::from_bits(0x3ca0_0000_0000_0000);
        let huge = f64::from_bits(0x4340_0000_0000_0000);
        let alpha = f64::from_bits(0x0010_0000_0000_0000);
        for (UPLO, X) in [(b'U', [tiny, huge]), (b'L', [huge, tiny])] {
            let mut AP = [0.0; 3];
            DSPR(UPLO, 2, alpha, &X, 1, &mut AP).unwrap();
            assert_eq!(AP[1].to_bits(), 0x0010_0000_0000_0000);
        }
        for UPLO in *b"UL" {
            for INCX in [1, 2] {
                let mut AP = [1.0];
                DSPR2(
                    UPLO,
                    1,
                    f64::from_bits(0x3c90_0000_0000_0000),
                    &[1.0],
                    INCX,
                    &[2.0],
                    1,
                    &mut AP,
                )
                .unwrap();
                assert_eq!(AP[0].to_bits(), 1.0_f64.to_bits());
            }
        }
    }
}
