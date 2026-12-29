// Derived from Reference BLAS 3.7.0 BLAS/SRC/{zgeru,zgerc}.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Unregistered complete source candidates for ZGERU and ZGERC.
//!
//! Column-major A is disjoint from read-only X/Y; X/Y may overlap read-only.
//! ALPHA is copied. Original names, INFO priority, stride branches, zero-Y
//! skipping and source-order assignment/index updates are retained. ZGERC
//! conjugates only Y. Reached checked storage/INTEGER errors retain preceding
//! stores, without imposing eager whole-array storage requirements.
//!
//! Each original body has nine dummies, seven locals TEMP/I/INFO/IX/J/JY/KX,
//! local parameter ZERO and external XERBLA. DCONJG and MAX are original
//! intrinsics. Existing Complex64/MatrixError and all private storage, index,
//! arithmetic and source_do helpers are Rust adaptations, not original types,
//! procedures or modules. Four-product complex arithmetic has not received
//! native GNU special-value/overflow or numerical qualification. Fixed-profile
//! comparisons may diagnose that behavior without a separate backend theorem.
//! Exported Fortran ABI, exception control and parallel/device use are pending.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Retain original arguments, declarations, branches and index order"
)]

use super::matrix::MatrixError;
use crate::fortran::Complex64;
use crate::lapack::XERBLA;

// Additional Rust helpers for reached one-based storage. Fortran array
// addressing is native-sized rather than an explicit default-INTEGER product.
fn matrix_index(row: i32, column: i32, leading: i32) -> Result<usize, MatrixError> {
    let row = usize::try_from(row.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)?;
    let column = usize::try_from(column.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)?;
    let leading = usize::try_from(leading).map_err(|_| MatrixError::IntegerOverflow)?;
    column
        .checked_mul(leading)
        .and_then(|offset| offset.checked_add(row))
        .ok_or(MatrixError::IntegerOverflow)
}

fn vector_get(
    values: &[Complex64],
    index: i32,
    array: &'static str,
) -> Result<Complex64, MatrixError> {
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

fn matrix_get(
    values: &[Complex64],
    row: i32,
    column: i32,
    leading: i32,
) -> Result<Complex64, MatrixError> {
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
    values: &mut [Complex64],
    row: i32,
    column: i32,
    leading: i32,
    value: Complex64,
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

// Additional helper for the exact 1-(length-1)*increment start expression.
fn negative_start(length: i32, increment: i32) -> Result<i32, MatrixError> {
    length
        .checked_sub(1)
        .and_then(|value| value.checked_mul(increment))
        .and_then(|value| 1_i32.checked_sub(value))
        .ok_or(MatrixError::IntegerOverflow)
}

fn complex_product(left: Complex64, right: Complex64) -> Complex64 {
    Complex64 {
        re: left.re * right.re - left.im * right.im,
        im: left.re * right.im + left.im * right.re,
    }
}

fn complex_sum(left: Complex64, right: Complex64) -> Complex64 {
    Complex64 {
        re: left.re + right.re,
        im: left.im + right.im,
    }
}

// Preserve original intrinsic spelling, without adding a BLAS procedure/ABI.
fn DCONJG(value: Complex64) -> Complex64 {
    Complex64 {
        re: value.re,
        im: -value.im,
    }
}

fn illegal(routine: &[u8], INFO: i32) -> MatrixError {
    MatrixError::Xerbla {
        event: XERBLA(routine, INFO),
    }
}

// Original DO start/step are both one. Preserve each named i32 control and
// its final post-increment, including when a zero-Y column skips the I loop.
macro_rules! source_do {
    ($index:ident, $upper:expr, $body:block) => {{
        let source_upper = $upper;
        $index = 1_i32;
        while $index <= source_upper {
            $body
            $index = $index
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?;
        }
    }};
}

/// Original unconjugated rank-one update, retaining both stride branches.
pub fn ZGERU(
    M: i32,
    N: i32,
    ALPHA: Complex64,
    X: &[Complex64],
    INCX: i32,
    Y: &[Complex64],
    INCY: i32,
    A: &mut [Complex64],
    LDA: i32,
) -> Result<(), MatrixError> {
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };
    let mut TEMP;
    let mut I;
    let mut INFO;
    let mut IX;
    let mut J;
    let mut JY;
    let KX;

    INFO = 0;
    if M < 0 {
        INFO = 1;
    } else if N < 0 {
        INFO = 2;
    } else if INCX == 0 {
        INFO = 5;
    } else if INCY == 0 {
        INFO = 7;
    } else if LDA < 1.max(M) {
        INFO = 9;
    }
    if INFO != 0 {
        return Err(illegal(b"ZGERU ", INFO));
    }
    if M == 0 || N == 0 || ALPHA == ZERO {
        return Ok(());
    }

    if INCY > 0 {
        JY = 1_i32;
    } else {
        JY = negative_start(N, INCY)?;
    }
    if INCX == 1 {
        source_do!(J, N, {
            if vector_get(Y, JY, "Y")? != ZERO {
                TEMP = complex_product(ALPHA, vector_get(Y, JY, "Y")?);
                source_do!(I, M, {
                    let value = complex_sum(
                        matrix_get(A, I, J, LDA)?,
                        complex_product(vector_get(X, I, "X")?, TEMP),
                    );
                    matrix_set(A, I, J, LDA, value)?;
                });
            }
            JY = JY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
        });
    } else {
        if INCX > 0 {
            KX = 1_i32;
        } else {
            KX = negative_start(M, INCX)?;
        }
        source_do!(J, N, {
            if vector_get(Y, JY, "Y")? != ZERO {
                TEMP = complex_product(ALPHA, vector_get(Y, JY, "Y")?);
                IX = KX;
                source_do!(I, M, {
                    let value = complex_sum(
                        matrix_get(A, I, J, LDA)?,
                        complex_product(vector_get(X, IX, "X")?, TEMP),
                    );
                    matrix_set(A, I, J, LDA, value)?;
                    IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
            JY = JY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
        });
    }
    Ok(())
}

/// Original rank-one update with only Y conjugated, in source operand order.
pub fn ZGERC(
    M: i32,
    N: i32,
    ALPHA: Complex64,
    X: &[Complex64],
    INCX: i32,
    Y: &[Complex64],
    INCY: i32,
    A: &mut [Complex64],
    LDA: i32,
) -> Result<(), MatrixError> {
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };
    let mut TEMP;
    let mut I;
    let mut INFO;
    let mut IX;
    let mut J;
    let mut JY;
    let KX;

    INFO = 0;
    if M < 0 {
        INFO = 1;
    } else if N < 0 {
        INFO = 2;
    } else if INCX == 0 {
        INFO = 5;
    } else if INCY == 0 {
        INFO = 7;
    } else if LDA < 1.max(M) {
        INFO = 9;
    }
    if INFO != 0 {
        return Err(illegal(b"ZGERC ", INFO));
    }
    if M == 0 || N == 0 || ALPHA == ZERO {
        return Ok(());
    }

    if INCY > 0 {
        JY = 1_i32;
    } else {
        JY = negative_start(N, INCY)?;
    }
    if INCX == 1 {
        source_do!(J, N, {
            if vector_get(Y, JY, "Y")? != ZERO {
                TEMP = complex_product(ALPHA, DCONJG(vector_get(Y, JY, "Y")?));
                source_do!(I, M, {
                    let value = complex_sum(
                        matrix_get(A, I, J, LDA)?,
                        complex_product(vector_get(X, I, "X")?, TEMP),
                    );
                    matrix_set(A, I, J, LDA, value)?;
                });
            }
            JY = JY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
        });
    } else {
        if INCX > 0 {
            KX = 1_i32;
        } else {
            KX = negative_start(M, INCX)?;
        }
        source_do!(J, N, {
            if vector_get(Y, JY, "Y")? != ZERO {
                TEMP = complex_product(ALPHA, DCONJG(vector_get(Y, JY, "Y")?));
                IX = KX;
                source_do!(I, M, {
                    let value = complex_sum(
                        matrix_get(A, I, J, LDA)?,
                        complex_product(vector_get(X, IX, "X")?, TEMP),
                    );
                    matrix_set(A, I, J, LDA, value)?;
                    IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
            JY = JY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };
    const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };
    type RankOne = fn(
        i32,
        i32,
        Complex64,
        &[Complex64],
        i32,
        &[Complex64],
        i32,
        &mut [Complex64],
        i32,
    ) -> Result<(), MatrixError>;

    fn bits(value: Complex64) -> (u64, u64) {
        (value.re.to_bits(), value.im.to_bits())
    }

    #[test]
    fn argument_priority_precedes_empty_and_zero_alpha_returns() {
        for (operation, name) in [(ZGERU as RankOne, b"ZGERU "), (ZGERC, b"ZGERC ")] {
            for (m, n, incx, incy, lda, info) in [
                (-1, -1, 0, 0, 0, 1),
                (0, -1, 0, 0, 0, 2),
                (0, 0, 0, 0, 0, 5),
                (0, 0, 1, 0, 0, 7),
                (0, 0, 1, 1, 0, 9),
            ] {
                match operation(m, n, ZERO, &[], incx, &[], incy, &mut [], lda) {
                    Err(MatrixError::Xerbla { event }) => {
                        assert_eq!(event, XERBLA(name, info));
                        assert!(event.stop);
                    }
                    other => panic!("expected original XERBLA {info}, got {other:?}"),
                }
            }
            assert_eq!(
                operation(0, i32::MAX, ONE, &[], i32::MIN, &[], i32::MAX, &mut [], 1),
                Ok(())
            );
            assert_eq!(
                operation(
                    i32::MAX,
                    0,
                    ONE,
                    &[],
                    i32::MIN,
                    &[],
                    i32::MIN,
                    &mut [],
                    i32::MAX
                ),
                Ok(())
            );
            assert_eq!(operation(2, 3, ZERO, &[], -2, &[], -3, &mut [], 2), Ok(()));
        }
    }

    #[test]
    fn zero_y_columns_skip_input_and_matrix_accesses() {
        let signed_zero = Complex64 { re: -0.0, im: -0.0 };
        let alpha = Complex64 {
            re: f64::NAN,
            im: f64::INFINITY,
        };
        let poison = Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0042),
            im: -0.0,
        };
        for operation in [ZGERU as RankOne, ZGERC] {
            for incx in [1, 2, -2] {
                assert_eq!(
                    operation(3, 2, alpha, &[], incx, &[ZERO, signed_zero], 1, &mut [], 3),
                    Ok(())
                );
                let mut A = [poison; 8];
                operation(3, 2, alpha, &[], incx, &[ZERO, signed_zero], 1, &mut A, 4).unwrap();
                assert!(A.into_iter().all(|value| bits(value) == bits(poison)));
            }
        }
    }

    #[test]
    fn conjugation_negative_strides_and_padding_follow_source() {
        let pad = Complex64 {
            re: f64::NAN,
            im: f64::INFINITY,
        };
        let x0 = Complex64 { re: 1.0, im: 2.0 };
        let x1 = Complex64 { re: 2.0, im: -1.0 };
        let y0 = Complex64 { re: 3.0, im: -1.0 };
        let y1 = Complex64 { re: -2.0, im: 1.0 };
        let unconjugated = [
            Complex64 { re: 5.0, im: 5.0 },
            Complex64 { re: 5.0, im: -5.0 },
            Complex64 { re: -4.0, im: -3.0 },
            Complex64 { re: -3.0, im: 4.0 },
        ];
        let conjugated = [
            Complex64 { re: 1.0, im: 7.0 },
            Complex64 { re: 7.0, im: -1.0 },
            Complex64 { re: 0.0, im: -5.0 },
            Complex64 { re: -5.0, im: 0.0 },
        ];
        for (operation, expected) in [(ZGERU as RankOne, unconjugated), (ZGERC, conjugated)] {
            for (X, INCX, Y, INCY) in [
                (vec![x0, x1], 1, vec![y0, y1], 1),
                (vec![x1, pad, x0], -2, vec![y1, pad, y0], -2),
            ] {
                let mut A = [pad; 7];
                for index in [0, 1, 3, 4] {
                    A[index] = ZERO;
                }
                operation(2, 2, ONE, &X, INCX, &Y, INCY, &mut A, 3).unwrap();
                for (index, value) in [0, 1, 3, 4].into_iter().zip(expected) {
                    assert_eq!(bits(A[index]), bits(value));
                }
                for index in [2, 5, 6] {
                    assert_eq!(bits(A[index]), bits(pad));
                }
            }
        }
    }

    #[test]
    fn reached_missing_storage_retains_completed_updates() {
        let value = Complex64 { re: 2.0, im: -1.0 };
        for operation in [ZGERU as RankOne, ZGERC] {
            let mut A = [ZERO; 2];
            assert_eq!(
                operation(2, 1, ONE, &[value], 1, &[ONE], 1, &mut A, 2),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(bits(A[0]), bits(value));
            assert_eq!(bits(A[1]), bits(ZERO));
            let mut A = [ZERO; 2];
            assert_eq!(
                operation(1, 2, ONE, &[value], 1, &[ONE], 1, &mut A, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "Y",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(bits(A[0]), bits(value));
            assert_eq!(bits(A[1]), bits(ZERO));
        }
    }

    #[test]
    fn source_start_and_final_updates_are_checked_when_reached() {
        for operation in [ZGERU as RankOne, ZGERC] {
            for (INCX, INCY) in [(i32::MAX, 1), (1, i32::MAX)] {
                let mut A = [ZERO];
                assert_eq!(
                    operation(1, 1, ONE, &[ONE], INCX, &[ONE], INCY, &mut A, 1),
                    Err(MatrixError::IntegerOverflow)
                );
                assert_eq!(bits(A[0]), bits(ONE));
            }
            let mut A = [ONE];
            assert_eq!(
                operation(2, 1, ONE, &[], i32::MIN, &[ZERO], 1, &mut A, 2),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(bits(A[0]), bits(ONE));
            assert_eq!(
                operation(1, 1, ONE, &[ONE], i32::MIN, &[ONE], 1, &mut A, i32::MAX),
                Ok(())
            );
            assert_eq!(bits(A[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
        }
    }
}
