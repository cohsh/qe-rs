// Derived from Reference BLAS 3.7.0 BLAS/SRC/{dsyr,dsyr2}.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Complete unregistered source candidates for DSYR and DSYR2.
//!
//! A is column major and disjoint from readonly X/Y; readonly X/Y may overlap
//! and ALPHA is copied. Original INFO priority, global quicks, zero-column
//! skips, four source paths, operand grouping and reached storage order are
//! retained. Real symmetric diagonals use the same real assignments as the
//! rest of the selected triangle; there is no conjugation or projection.
//!
//! Explicit source INTEGER32 expressions and each DO/stride post-final step
//! are checked where reached. Completed A stores survive subsequent errors.
//! Option<i32> retains the definedness of original locals not assigned in
//! unit-stride branches. Private storage/start/error/source_do helpers and
//! source_assigned are additional Rust names, not extra BLAS procedures.
//! Native type/Clippy/tests, numerical comparison, flags/traps, Fortran ABI,
//! non-ASCII character sets and configurations remain pending. No eager
//! extent checks, snapshots, unsafe, FFI or reference delegates are used.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    reason = "Retain original declarations, branches, operands and statement order"
)]

use super::matrix::{LSAME, MatrixError};
use crate::lapack::XERBLA;

fn matrix_index(row: i32, column: i32, leading: i32) -> Result<usize, MatrixError> {
    let row = usize::try_from(row.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)?;
    let column = usize::try_from(column.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)?;
    let leading = usize::try_from(leading).map_err(|_| MatrixError::IntegerOverflow)?;
    // Original array addressing is native-sized, not an explicit i32 product.
    column
        .checked_mul(leading)
        .and_then(|offset| offset.checked_add(row))
        .ok_or(MatrixError::IntegerOverflow)
}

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

fn matrix_get(values: &[f64], row: i32, column: i32, leading: i32) -> Result<f64, MatrixError> {
    let index = matrix_index(row, column, leading)?;
    values
        .get(index)
        .copied()
        .ok_or(MatrixError::InsufficientStorage {
            array: "A",
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual: values.len(),
        })
}

fn matrix_set(
    values: &mut [f64],
    row: i32,
    column: i32,
    leading: i32,
    value: f64,
) -> Result<(), MatrixError> {
    let index = matrix_index(row, column, leading)?;
    let actual = values.len();
    let target = values
        .get_mut(index)
        .ok_or(MatrixError::InsufficientStorage {
            array: "A",
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual,
        })?;
    *target = value;
    Ok(())
}

fn negative_start(length: i32, increment: i32) -> Result<i32, MatrixError> {
    length
        .checked_sub(1)
        .and_then(|value| value.checked_mul(increment))
        .and_then(|value| 1_i32.checked_sub(value))
        .ok_or(MatrixError::IntegerOverflow)
}

fn illegal(routine: &[u8], INFO: i32) -> MatrixError {
    MatrixError::Xerbla {
        event: XERBLA(routine, INFO),
    }
}

fn source_assigned(value: Option<i32>) -> i32 {
    value.expect("original nonunit-stride local was assigned before its reached read")
}

// Unit-step original DO: evaluate its bounds once, retain the original local
// at an empty start, and check the increment after every completed body.
macro_rules! source_do {
    ($index:ident, $first:expr, $upper:expr, $body:block) => {{
        let source_first = $first;
        let source_upper = $upper;
        $index = source_first;
        while $index <= source_upper {
            $body
            $index = $index
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?;
        }
    }};
}

/// Original real symmetric rank-one update, with reached safe API errors.
pub fn DSYR(
    UPLO: u8,
    N: i32,
    ALPHA: f64,
    X: &[f64],
    INCX: i32,
    A: &mut [f64],
    LDA: i32,
) -> Result<(), MatrixError> {
    const ZERO: f64 = 0.0;
    let mut TEMP;
    let mut I;
    let mut INFO;
    let mut IX;
    let mut J;
    let mut JX;
    let KX;

    INFO = 0;
    if !LSAME(UPLO, b'U') && !LSAME(UPLO, b'L') {
        INFO = 1;
    } else if N < 0 {
        INFO = 2;
    } else if INCX == 0 {
        INFO = 5;
    } else if LDA < 1.max(N) {
        INFO = 7;
    }
    if INFO != 0 {
        return Err(illegal(b"DSYR  ", INFO));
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

    if LSAME(UPLO, b'U') {
        if INCX == 1 {
            source_do!(J, 1_i32, N, {
                if vector_get(X, J, "X")? != ZERO {
                    TEMP = ALPHA * vector_get(X, J, "X")?;
                    source_do!(I, 1_i32, J, {
                        let value = matrix_get(A, I, J, LDA)? + vector_get(X, I, "X")? * TEMP;
                        matrix_set(A, I, J, LDA, value)?;
                    });
                }
            });
        } else {
            JX = source_assigned(KX);
            source_do!(J, 1_i32, N, {
                if vector_get(X, JX, "X")? != ZERO {
                    TEMP = ALPHA * vector_get(X, JX, "X")?;
                    IX = source_assigned(KX);
                    source_do!(I, 1_i32, J, {
                        let value = matrix_get(A, I, J, LDA)? + vector_get(X, IX, "X")? * TEMP;
                        matrix_set(A, I, J, LDA, value)?;
                        IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                    });
                }
                JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
            });
        }
    } else if INCX == 1 {
        source_do!(J, 1_i32, N, {
            if vector_get(X, J, "X")? != ZERO {
                TEMP = ALPHA * vector_get(X, J, "X")?;
                source_do!(I, J, N, {
                    let value = matrix_get(A, I, J, LDA)? + vector_get(X, I, "X")? * TEMP;
                    matrix_set(A, I, J, LDA, value)?;
                });
            }
        });
    } else {
        JX = source_assigned(KX);
        source_do!(J, 1_i32, N, {
            if vector_get(X, JX, "X")? != ZERO {
                TEMP = ALPHA * vector_get(X, JX, "X")?;
                IX = JX;
                source_do!(I, J, N, {
                    let value = matrix_get(A, I, J, LDA)? + vector_get(X, IX, "X")? * TEMP;
                    matrix_set(A, I, J, LDA, value)?;
                    IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
            JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
        });
    }
    Ok(())
}

/// Original real symmetric rank-two update. X/Y may share readonly storage.
pub fn DSYR2(
    UPLO: u8,
    N: i32,
    ALPHA: f64,
    X: &[f64],
    INCX: i32,
    Y: &[f64],
    INCY: i32,
    A: &mut [f64],
    LDA: i32,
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
    } else if LDA < 1.max(N) {
        INFO = 9;
    }
    if INFO != 0 {
        return Err(illegal(b"DSYR2 ", INFO));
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

    if LSAME(UPLO, b'U') {
        if INCX == 1 && INCY == 1 {
            source_do!(J, 1_i32, N, {
                if vector_get(X, J, "X")? != ZERO || vector_get(Y, J, "Y")? != ZERO {
                    TEMP1 = ALPHA * vector_get(Y, J, "Y")?;
                    TEMP2 = ALPHA * vector_get(X, J, "X")?;
                    source_do!(I, 1_i32, J, {
                        let value = matrix_get(A, I, J, LDA)?
                            + vector_get(X, I, "X")? * TEMP1
                            + vector_get(Y, I, "Y")? * TEMP2;
                        matrix_set(A, I, J, LDA, value)?;
                    });
                }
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
                    source_do!(I, 1_i32, J, {
                        let value = matrix_get(A, I, J, LDA)?
                            + vector_get(X, IX, "X")? * TEMP1
                            + vector_get(Y, IY, "Y")? * TEMP2;
                        matrix_set(A, I, J, LDA, value)?;
                        IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                    });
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
            });
        }
    } else if INCX == 1 && INCY == 1 {
        source_do!(J, 1_i32, N, {
            if vector_get(X, J, "X")? != ZERO || vector_get(Y, J, "Y")? != ZERO {
                TEMP1 = ALPHA * vector_get(Y, J, "Y")?;
                TEMP2 = ALPHA * vector_get(X, J, "X")?;
                source_do!(I, J, N, {
                    let value = matrix_get(A, I, J, LDA)?
                        + vector_get(X, I, "X")? * TEMP1
                        + vector_get(Y, I, "Y")? * TEMP2;
                    matrix_set(A, I, J, LDA, value)?;
                });
            }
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
                source_do!(I, J, N, {
                    let value = matrix_get(A, I, J, LDA)?
                        + vector_get(X, IX, "X")? * TEMP1
                        + vector_get(Y, IY, "Y")? * TEMP2;
                    matrix_set(A, I, J, LDA, value)?;
                    IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                    IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                });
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
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poison() -> f64 {
        f64::from_bits(0x7ff8_0000_0000_0042)
    }

    #[test]
    fn argument_priority_precedes_global_quick_returns() {
        for (UPLO, N, INCX, LDA, INFO) in [
            (b'?', -1, 0, 0, 1),
            (b'U', -1, 0, 0, 2),
            (b'U', 0, 0, 0, 5),
            (b'L', 0, 1, 0, 7),
        ] {
            assert_eq!(
                DSYR(UPLO, N, 0.0, &[], INCX, &mut [], LDA),
                Err(illegal(b"DSYR  ", INFO))
            );
        }
        for (UPLO, N, INCX, INCY, LDA, INFO) in [
            (b'?', -1, 0, 0, 0, 1),
            (b'U', -1, 0, 0, 0, 2),
            (b'U', 0, 0, 0, 0, 5),
            (b'L', 0, 1, 0, 0, 7),
            (b'L', 0, 1, 1, 0, 9),
        ] {
            assert_eq!(
                DSYR2(UPLO, N, 0.0, &[], INCX, &[], INCY, &mut [], LDA),
                Err(illegal(b"DSYR2 ", INFO))
            );
        }
    }

    #[test]
    fn global_quicks_preserve_raw_words_and_skip_start_arithmetic() {
        for UPLO in *b"Ul" {
            let mut A = [poison(), -0.0];
            let before = A.map(f64::to_bits);
            DSYR(UPLO, 0, poison(), &[], i32::MIN, &mut A, 1).unwrap();
            DSYR(UPLO, i32::MAX, -0.0, &[], i32::MIN, &mut A, i32::MAX).unwrap();
            DSYR2(UPLO, 0, poison(), &[], i32::MIN, &[], i32::MAX, &mut A, 1).unwrap();
            DSYR2(
                UPLO,
                i32::MAX,
                -0.0,
                &[],
                i32::MIN,
                &[],
                i32::MIN,
                &mut A,
                i32::MAX,
            )
            .unwrap();
            assert_eq!(A.map(f64::to_bits), before);
        }
    }

    #[test]
    fn rank_one_all_triangle_and_stride_paths_keep_guards() {
        for UPLO in *b"Ul" {
            for INCX in [1_i32, 2, 3, -1, -2, -3] {
                let positions = if INCX > 0 {
                    [0, INCX as usize]
                } else {
                    [INCX.unsigned_abs() as usize, 0]
                };
                let mut X = [poison(); 5];
                X[positions[0]] = 1.0;
                X[positions[1]] = 2.0;
                let before = X.map(f64::to_bits);
                let selected = if UPLO == b'U' { [0, 3, 4] } else { [0, 1, 4] };
                let mut A = [poison(); 7];
                for i in selected {
                    A[i] = 3.0;
                }
                DSYR(UPLO, 2, 2.0, &X, INCX, &mut A, 3).unwrap();
                for (i, expected) in selected.into_iter().zip([5.0, 7.0, 11.0]) {
                    assert_eq!(A[i], expected);
                }
                for (i, value) in A.into_iter().enumerate() {
                    if !selected.contains(&i) {
                        assert_eq!(value.to_bits(), poison().to_bits());
                    }
                }
                assert_eq!(X.map(f64::to_bits), before);
            }
        }
    }

    #[test]
    fn rank_two_all_triangle_and_mixed_stride_paths_keep_guards() {
        for UPLO in *b"UL" {
            for (INCX, INCY) in [(1_i32, 1_i32), (-2, 3), (2, -1), (-2, -3), (1, 2), (2, 1)] {
                let px = if INCX > 0 {
                    [0, INCX as usize]
                } else {
                    [INCX.unsigned_abs() as usize, 0]
                };
                let py = if INCY > 0 {
                    [0, INCY as usize]
                } else {
                    [INCY.unsigned_abs() as usize, 0]
                };
                let mut X = [poison(); 5];
                let mut Y = [poison(); 5];
                X[px[0]] = 1.0;
                X[px[1]] = 2.0;
                Y[py[0]] = 3.0;
                Y[py[1]] = 4.0;
                let before_X = X.map(f64::to_bits);
                let before_Y = Y.map(f64::to_bits);
                let selected = if UPLO == b'U' { [0, 3, 4] } else { [0, 1, 4] };
                let mut A = [poison(); 7];
                for i in selected {
                    A[i] = 3.0;
                }
                DSYR2(UPLO, 2, 2.0, &X, INCX, &Y, INCY, &mut A, 3).unwrap();
                for (i, expected) in selected.into_iter().zip([15.0, 23.0, 35.0]) {
                    assert_eq!(A[i], expected);
                }
                for (i, value) in A.into_iter().enumerate() {
                    if !selected.contains(&i) {
                        assert_eq!(value.to_bits(), poison().to_bits());
                    }
                }
                assert_eq!(X.map(f64::to_bits), before_X);
                assert_eq!(Y.map(f64::to_bits), before_Y);
            }
        }
    }

    #[test]
    fn zero_columns_skip_even_diagonal_storage_but_one_nonzero_reaches_arithmetic() {
        for UPLO in *b"UL" {
            for INCX in [1_i32, -2, 3] {
                let positions = if INCX > 0 {
                    [0, INCX as usize]
                } else {
                    [INCX.unsigned_abs() as usize, 0]
                };
                let mut X = [poison(); 4];
                X[positions[0]] = 0.0;
                X[positions[1]] = -0.0;
                DSYR(UPLO, 2, f64::INFINITY, &X, INCX, &mut [], 2).unwrap();
            }
            for (INCX, INCY) in [(1_i32, 1_i32), (-2, 3)] {
                DSYR2(
                    UPLO,
                    2,
                    f64::INFINITY,
                    &[0.0; 4],
                    INCX,
                    &[-0.0; 4],
                    INCY,
                    &mut [],
                    2,
                )
                .unwrap();
            }
            let mut A = [2.0];
            DSYR2(UPLO, 1, f64::INFINITY, &[0.0], 1, &[1.0], 1, &mut A, 1).unwrap();
            assert!(A[0].is_nan());
        }
    }

    #[test]
    fn readonly_vectors_may_overlap_without_snapshotting() {
        let XY = [1.0, 2.0, 3.0];
        let before = XY.map(f64::to_bits);
        for UPLO in *b"UL" {
            let selected = if UPLO == b'U' { [0, 2, 3] } else { [0, 1, 3] };
            let mut A = [poison(); 4];
            for i in selected {
                A[i] = 0.0;
            }
            DSYR2(UPLO, 2, 1.0, &XY[..2], 1, &XY[1..], 1, &mut A, 2).unwrap();
            for (i, expected) in selected.into_iter().zip([4.0, 7.0, 12.0]) {
                assert_eq!(A[i], expected);
            }
            assert_eq!(XY.map(f64::to_bits), before);
        }
    }

    #[test]
    fn reached_errors_preserve_prior_stores_and_operand_read_order() {
        for UPLO in *b"UL" {
            let required = if UPLO == b'U' { 3 } else { 2 };
            let mut A = [0.0];
            assert_eq!(
                DSYR(UPLO, 2, 1.0, &[1.0, 2.0], 1, &mut A, 2),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required,
                    actual: 1
                })
            );
            assert_eq!(A[0], 1.0);
            let mut A = [0.0];
            assert_eq!(
                DSYR2(UPLO, 2, 1.0, &[1.0, 2.0], 1, &[3.0, 4.0], 1, &mut A, 2),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required,
                    actual: 1
                })
            );
            assert_eq!(A[0], 6.0);
            let mut A = [0.0; 4];
            assert_eq!(
                DSYR2(UPLO, 2, 1.0, &[1.0, 2.0], 1, &[3.0], 1, &mut A, 2),
                Err(MatrixError::InsufficientStorage {
                    array: "Y",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(A[0], 6.0);
            let mut A = [poison()];
            assert_eq!(
                DSYR2(UPLO, 1, 1.0, &[1.0], 1, &[], 1, &mut A, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "Y",
                    required: 1,
                    actual: 0
                })
            );
            assert_eq!(A[0].to_bits(), poison().to_bits());
        }
    }

    #[test]
    fn reached_start_and_post_store_stride_errors_keep_prefixes() {
        for UPLO in *b"UL" {
            let mut A = [poison()];
            assert_eq!(
                DSYR(UPLO, 2, 1.0, &[], i32::MIN, &mut A, 2),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(
                DSYR2(UPLO, 2, 1.0, &[], i32::MIN, &[], i32::MIN, &mut A, 2),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(A[0].to_bits(), poison().to_bits());
            let mut A = [0.0];
            assert_eq!(
                DSYR(UPLO, 1, 1.0, &[2.0], i32::MAX, &mut A, 1),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(A[0], 4.0);
            for (INCX, INCY) in [(i32::MAX, 1), (1, i32::MAX)] {
                let mut A = [0.0];
                assert_eq!(
                    DSYR2(UPLO, 1, 1.0, &[2.0], INCX, &[3.0], INCY, &mut A, 1),
                    Err(MatrixError::IntegerOverflow)
                );
                assert_eq!(A[0], 12.0);
            }
            let mut A = [poison()];
            assert_eq!(
                DSYR(UPLO, 1, 1.0, &[-0.0], i32::MAX, &mut A, 1),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(A[0].to_bits(), poison().to_bits());
        }
    }

    #[test]
    fn source_do_empty_and_post_final_values_are_checked() {
        fn empty() -> Result<(), MatrixError> {
            let mut I;
            let mut visits = 0;
            source_do!(I, 1_i32, 0_i32, {
                visits += 1;
            });
            assert_eq!(I, 1);
            assert_eq!(visits, 0);
            Ok(())
        }
        fn final_step(stores: &mut usize) -> Result<(), MatrixError> {
            let mut J;
            source_do!(J, i32::MAX, i32::MAX, {
                *stores += 1;
            });
            Ok(())
        }
        empty().unwrap();
        let mut stores = 0;
        assert_eq!(final_step(&mut stores), Err(MatrixError::IntegerOverflow));
        assert_eq!(stores, 1);
    }
}
