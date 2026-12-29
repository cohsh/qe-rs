// Derived from Reference BLAS 3.7.0 BLAS/SRC/dsymv.f at QE7.6 LAPACK
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Original 9397 B, SHA256
// c8775181bd3e9b0df8f8feb2c0bd05975ee332d229ac1dc0a7088545e8317666.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Complete unregistered source candidate for the original DSYMV body.
//!
//! A/X are readonly and may overlap; mutable Y is disjoint and coefficients
//! are copied. Original INFO/global quicks precede KX/KY starts; starts precede
//! BETA scaling and the late ALPHA=ZERO return. All upper/lower unit/general
//! stride statements retain their operand grouping and reached access order.
//! Upper's final three-term sum remains distinct from lower's separate
//! diagonal store and final Y reload. There is no zero-X shortcut.
//!
//! Original DSYMV, ten arguments, eleven locals and real ONE/ZERO keep their
//! declaration spelling. Matrix/vector/start/error/source_do helpers are
//! Rust additions. Explicit source INTEGER32 arithmetic and post-final steps
//! are checked at their source point; completed Y stores survive errors.
//! No eager extent check, snapshot, unsafe, FFI, model or oracle call is used.
//! Original aliases outside the ordinary safe API, native type/Clippy/tests,
//! FP flags/traps, numerical profiles and ABI/configuration support remain
//! pending. This candidate is unregistered and grants no full-QE credit.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    reason = "Retain original arguments, locals, branches and statement/index order"
)]

use super::matrix::{LSAME, MatrixError};
use crate::lapack::{XERBLA, XerblaOutput};

fn vector_index(index: i32) -> Result<usize, MatrixError> {
    usize::try_from(index.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)
}

fn vector_get(values: &[f64], index: i32, array: &'static str) -> Result<f64, MatrixError> {
    let position = vector_index(index)?;
    values
        .get(position)
        .copied()
        .ok_or(MatrixError::InsufficientStorage {
            array,
            required: position
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?,
            actual: values.len(),
        })
}

fn vector_set(
    values: &mut [f64],
    index: i32,
    array: &'static str,
    value: f64,
) -> Result<(), MatrixError> {
    let position = vector_index(index)?;
    let actual = values.len();
    let target = values
        .get_mut(position)
        .ok_or(MatrixError::InsufficientStorage {
            array,
            required: position
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?,
            actual,
        })?;
    *target = value;
    Ok(())
}

fn matrix_get(values: &[f64], row: i32, column: i32, leading: i32) -> Result<f64, MatrixError> {
    let row = vector_index(row)?;
    let column = vector_index(column)?;
    let leading = usize::try_from(leading).map_err(|_| MatrixError::IntegerOverflow)?;
    // Original array addressing is native-sized, not explicit i32 source math.
    let position = column
        .checked_mul(leading)
        .and_then(|value| value.checked_add(row))
        .ok_or(MatrixError::IntegerOverflow)?;
    values
        .get(position)
        .copied()
        .ok_or(MatrixError::InsufficientStorage {
            array: "A",
            required: position
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?,
            actual: values.len(),
        })
}

fn vector_start(length: i32, increment: i32) -> Result<i32, MatrixError> {
    if increment > 0 {
        Ok(1)
    } else {
        length
            .checked_sub(1)
            .and_then(|value| value.checked_mul(increment))
            .and_then(|value| 1_i32.checked_sub(value))
            .ok_or(MatrixError::IntegerOverflow)
    }
}

fn illegal(INFO: i32) -> MatrixError {
    let event: XerblaOutput = XERBLA(b"DSYMV ", INFO);
    MatrixError::Xerbla { event }
}

// Original unit-step DO: retain named control variables, the evaluated start
// even for an empty loop, and the final checked default-INTEGER increment.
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

/// Original Y := ALPHA*A*X+BETA*Y, reading only UPLO's real symmetric A.
/// Invalid arguments return the existing structured XERBLA event.
pub fn DSYMV(
    UPLO: u8,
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
    const ONE: f64 = 1.0;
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
    } else if LDA < 1.max(N) {
        INFO = 5;
    } else if INCX == 0 {
        INFO = 7;
    } else if INCY == 0 {
        INFO = 10;
    }
    if INFO != 0 {
        return Err(illegal(INFO));
    }
    if N == 0 || (ALPHA == ZERO && BETA == ONE) {
        return Ok(());
    }

    if INCX > 0 {
        KX = 1_i32;
    } else {
        KX = vector_start(N, INCX)?;
    }
    if INCY > 0 {
        KY = 1_i32;
    } else {
        KY = vector_start(N, INCY)?;
    }

    if BETA != ONE {
        if INCY == 1 {
            if BETA == ZERO {
                source_do!(I, 1_i32, N, {
                    vector_set(Y, I, "Y", ZERO)?;
                });
            } else {
                source_do!(I, 1_i32, N, {
                    let value = BETA * vector_get(Y, I, "Y")?;
                    vector_set(Y, I, "Y", value)?;
                });
            }
        } else {
            IY = KY;
            if BETA == ZERO {
                source_do!(I, 1_i32, N, {
                    vector_set(Y, IY, "Y", ZERO)?;
                    IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                });
            } else {
                source_do!(I, 1_i32, N, {
                    let value = BETA * vector_get(Y, IY, "Y")?;
                    vector_set(Y, IY, "Y", value)?;
                    IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
        }
    }
    if ALPHA == ZERO {
        return Ok(());
    }
    if LSAME(UPLO, b'U') {
        if INCX == 1 && INCY == 1 {
            source_do!(J, 1_i32, N, {
                TEMP1 = ALPHA * vector_get(X, J, "X")?;
                TEMP2 = ZERO;
                source_do!(
                    I,
                    1_i32,
                    J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                    {
                        let value = vector_get(Y, I, "Y")? + TEMP1 * matrix_get(A, I, J, LDA)?;
                        vector_set(Y, I, "Y", value)?;
                        TEMP2 = TEMP2 + matrix_get(A, I, J, LDA)? * vector_get(X, I, "X")?;
                    }
                );
                let value =
                    vector_get(Y, J, "Y")? + TEMP1 * matrix_get(A, J, J, LDA)? + ALPHA * TEMP2;
                vector_set(Y, J, "Y", value)?;
            });
        } else {
            JX = KX;
            JY = KY;
            source_do!(J, 1_i32, N, {
                TEMP1 = ALPHA * vector_get(X, JX, "X")?;
                TEMP2 = ZERO;
                IX = KX;
                IY = KY;
                source_do!(
                    I,
                    1_i32,
                    J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                    {
                        let value = vector_get(Y, IY, "Y")? + TEMP1 * matrix_get(A, I, J, LDA)?;
                        vector_set(Y, IY, "Y", value)?;
                        TEMP2 = TEMP2 + matrix_get(A, I, J, LDA)? * vector_get(X, IX, "X")?;
                        IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                    }
                );
                let value =
                    vector_get(Y, JY, "Y")? + TEMP1 * matrix_get(A, J, J, LDA)? + ALPHA * TEMP2;
                vector_set(Y, JY, "Y", value)?;
                JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                JY = JY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
            });
        }
    } else if INCX == 1 && INCY == 1 {
        source_do!(J, 1_i32, N, {
            TEMP1 = ALPHA * vector_get(X, J, "X")?;
            TEMP2 = ZERO;
            let value = vector_get(Y, J, "Y")? + TEMP1 * matrix_get(A, J, J, LDA)?;
            vector_set(Y, J, "Y", value)?;
            source_do!(
                I,
                J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                N,
                {
                    let value = vector_get(Y, I, "Y")? + TEMP1 * matrix_get(A, I, J, LDA)?;
                    vector_set(Y, I, "Y", value)?;
                    TEMP2 = TEMP2 + matrix_get(A, I, J, LDA)? * vector_get(X, I, "X")?;
                }
            );
            let value = vector_get(Y, J, "Y")? + ALPHA * TEMP2;
            vector_set(Y, J, "Y", value)?;
        });
    } else {
        JX = KX;
        JY = KY;
        source_do!(J, 1_i32, N, {
            TEMP1 = ALPHA * vector_get(X, JX, "X")?;
            TEMP2 = ZERO;
            let value = vector_get(Y, JY, "Y")? + TEMP1 * matrix_get(A, J, J, LDA)?;
            vector_set(Y, JY, "Y", value)?;
            IX = JX;
            IY = JY;
            source_do!(
                I,
                J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                N,
                {
                    IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                    IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                    let value = vector_get(Y, IY, "Y")? + TEMP1 * matrix_get(A, I, J, LDA)?;
                    vector_set(Y, IY, "Y", value)?;
                    TEMP2 = TEMP2 + matrix_get(A, I, J, LDA)? * vector_get(X, IX, "X")?;
                }
            );
            let value = vector_get(Y, JY, "Y")? + ALPHA * TEMP2;
            vector_set(Y, JY, "Y", value)?;
            JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
            JY = JY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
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
    fn argument_priority_precedes_every_quick_return() {
        for (UPLO, N, LDA, INCX, INCY, INFO) in [
            (b'?', -1, 0, 0, 0, 1),
            (b'U', -1, 0, 0, 0, 2),
            (b'U', 0, 0, 0, 0, 5),
            (b'L', 0, 1, 0, 0, 7),
            (b'L', 0, 1, 1, 0, 10),
        ] {
            assert_eq!(
                DSYMV(UPLO, N, 0.0, &[], LDA, &[], INCX, 1.0, &mut [], INCY),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"DSYMV ", INFO),
                })
            );
        }
    }

    #[test]
    fn global_quicks_preserve_raw_storage_and_skip_start_arithmetic() {
        for UPLO in *b"Ul" {
            let mut Y = [poison(), -0.0];
            let before = Y.map(f64::to_bits);
            DSYMV(
                UPLO,
                0,
                poison(),
                &[],
                1,
                &[],
                i32::MIN,
                poison(),
                &mut Y,
                i32::MAX,
            )
            .unwrap();
            assert_eq!(Y.map(f64::to_bits), before);
            DSYMV(
                UPLO,
                i32::MAX,
                -0.0,
                &[],
                i32::MAX,
                &[],
                i32::MIN,
                1.0,
                &mut Y,
                i32::MAX,
            )
            .unwrap();
            assert_eq!(Y.map(f64::to_bits), before);
        }
    }

    #[test]
    fn alpha_zero_scales_only_y_and_zero_beta_does_not_read_old_values() {
        for UPLO in *b"UL" {
            for (INCY, active) in [(1, [0, 1, 2]), (-2, [4, 2, 0])] {
                for (BETA, expected) in [(-0.0, 0.0_f64), (-2.0, -6.0_f64)] {
                    let mut Y = [poison(); 7];
                    if BETA != 0.0 {
                        for i in active {
                            Y[i] = 3.0;
                        }
                    }
                    DSYMV(UPLO, 3, 0.0, &[], 3, &[], 2, BETA, &mut Y, INCY).unwrap();
                    for (i, value) in Y.into_iter().enumerate() {
                        assert_eq!(
                            value.to_bits(),
                            if active.contains(&i) {
                                expected.to_bits()
                            } else {
                                poison().to_bits()
                            }
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn upper_lower_unit_and_signed_general_strides_preserve_guards() {
        for UPLO in *b"Ul" {
            let mut A = [poison(); 7];
            A[0] = 2.0;
            A[4] = 3.0;
            A[if UPLO == b'U' { 3 } else { 1 }] = 1.0;
            let before_A = A.map(f64::to_bits);
            for (INCX, INCY) in [(1_i32, 1_i32), (-2, 3), (2, -1), (-2, -3), (1, 2), (2, 1)] {
                let positions_X = if INCX > 0 {
                    [0, INCX as usize]
                } else {
                    [INCX.unsigned_abs() as usize, 0]
                };
                let positions_Y = if INCY > 0 {
                    [0, INCY as usize]
                } else {
                    [INCY.unsigned_abs() as usize, 0]
                };
                let mut X = [poison(); 5];
                X[positions_X[0]] = 1.0;
                X[positions_X[1]] = 2.0;
                let before_X = X.map(f64::to_bits);
                for (ALPHA, BETA, expected) in [(1.0, 0.0, [4.0, 7.0]), (2.0, -1.0, [5.0, 11.0])] {
                    let mut Y = [poison(); 7];
                    if BETA != 0.0 {
                        for i in positions_Y {
                            Y[i] = 3.0;
                        }
                    }
                    DSYMV(UPLO, 2, ALPHA, &A, 3, &X, INCX, BETA, &mut Y, INCY).unwrap();
                    for (i, wanted) in positions_Y.into_iter().zip(expected) {
                        assert_eq!(Y[i], wanted);
                    }
                    for (i, value) in Y.into_iter().enumerate() {
                        if !positions_Y.contains(&i) {
                            assert_eq!(value.to_bits(), poison().to_bits());
                        }
                    }
                    assert_eq!(A.map(f64::to_bits), before_A);
                    assert_eq!(X.map(f64::to_bits), before_X);
                }
            }
        }
    }

    #[test]
    fn readonly_a_and_x_may_share_storage() {
        let AX = [2.0, 1.0, 1.0, 3.0];
        let before = AX.map(f64::to_bits);
        for UPLO in *b"UL" {
            let mut Y = [poison(); 2];
            DSYMV(UPLO, 2, 1.0, &AX, 2, &AX[..2], 1, 0.0, &mut Y, 1).unwrap();
            assert_eq!(Y, [5.0, 5.0]);
            assert_eq!(AX.map(f64::to_bits), before);
        }
    }

    #[test]
    fn reached_storage_errors_keep_scaling_and_earlier_arithmetic_stores() {
        for UPLO in *b"UL" {
            let mut Y = [1.0, 2.0];
            assert_eq!(
                DSYMV(UPLO, 2, 1.0, &[], 2, &[1.0, 1.0], 1, 2.0, &mut Y, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required: 1,
                    actual: 0
                })
            );
            assert_eq!(Y, [2.0, 4.0]);
        }
        let A = [2.0];
        let mut Y = [0.0; 2];
        assert_eq!(
            DSYMV(b'U', 2, 1.0, &A, 2, &[1.0], 1, 1.0, &mut Y, 1),
            Err(MatrixError::InsufficientStorage {
                array: "X",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(Y, [2.0, 0.0]);
        let mut Y = [0.0; 2];
        assert_eq!(
            DSYMV(b'L', 2, 1.0, &A, 2, &[1.0, 1.0], 1, 1.0, &mut Y, 1),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(Y, [2.0, 0.0]);
    }

    #[test]
    fn reached_start_and_final_stride_errors_preserve_source_prefixes() {
        for UPLO in *b"UL" {
            for (INCX, INCY) in [(i32::MIN, 1), (1, i32::MIN)] {
                let mut Y = [poison(); 2];
                assert_eq!(
                    DSYMV(UPLO, 2, 0.0, &[], 2, &[], INCX, 0.0, &mut Y, INCY),
                    Err(MatrixError::IntegerOverflow)
                );
                assert_eq!(Y.map(f64::to_bits), [poison().to_bits(); 2]);
            }
            let mut Y = [poison()];
            assert_eq!(
                DSYMV(UPLO, 1, 0.0, &[], 1, &[], 1, 0.0, &mut Y, i32::MAX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(Y[0].to_bits(), 0.0_f64.to_bits());
            let mut Y = [0.0];
            assert_eq!(
                DSYMV(UPLO, 1, 1.0, &[2.0], 1, &[1.0], i32::MAX, 1.0, &mut Y, 1),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(Y[0], 2.0);
            let mut Y = [poison()];
            DSYMV(UPLO, 1, 0.0, &[], 1, &[], i32::MAX, 0.0, &mut Y, 1).unwrap();
            assert_eq!(Y[0].to_bits(), 0.0_f64.to_bits());
            let mut Y = [0.0];
            assert_eq!(
                DSYMV(UPLO, 1, 1.0, &[2.0], 1, &[1.0], 1, 1.0, &mut Y, i32::MAX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(Y[0], 2.0);
        }
    }

    #[test]
    fn zero_x_does_not_skip_matrix_products_and_x_read_priority() {
        for UPLO in *b"UL" {
            for (INCX, INCY) in [(1, 1), (-2, 3)] {
                let mut Y = [poison(); 3];
                DSYMV(
                    UPLO,
                    1,
                    1.0,
                    &[f64::INFINITY],
                    1,
                    &[0.0],
                    INCX,
                    0.0,
                    &mut Y,
                    INCY,
                )
                .unwrap();
                assert!(Y[0].is_nan());
                assert_eq!(Y[1].to_bits(), poison().to_bits());
                assert_eq!(Y[2].to_bits(), poison().to_bits());
            }
            let mut Y = [poison()];
            assert_eq!(
                DSYMV(UPLO, 1, 1.0, &[], 1, &[], 1, 1.0, &mut Y, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 1,
                    actual: 0
                })
            );
            assert_eq!(Y[0].to_bits(), poison().to_bits());
        }
    }

    #[test]
    fn source_do_empty_and_post_final_integer_values_are_preserved() {
        fn last_step(updates: &mut usize) -> Result<(), MatrixError> {
            let mut I;
            source_do!(I, i32::MAX, i32::MAX, {
                *updates += 1;
            });
            Ok(())
        }
        fn empty(updates: &mut usize) -> Result<(), MatrixError> {
            let mut I;
            source_do!(I, 1_i32, 0_i32, {
                *updates += 1;
            });
            assert_eq!(I, 1);
            Ok(())
        }
        let mut updates = 0;
        assert_eq!(last_step(&mut updates), Err(MatrixError::IntegerOverflow));
        assert_eq!(updates, 1);
        updates = 0;
        empty(&mut updates).unwrap();
        assert_eq!(updates, 0);
    }
}
