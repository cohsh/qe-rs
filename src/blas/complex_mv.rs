// Derived from Reference BLAS 3.7.0 BLAS/SRC/zgemv.f at QE7.6 LAPACK gitlink
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Original9376B SHA256
// 18a6f823cb8afa14a59a9083cfda8c526ae61bd16e5358e00b71c1064226a4ae.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Unregistered source candidate for the full original ZGEMV body.
//!
//! Column-major A and X are read-only; mutable Y must be disjoint from both.
//! ALPHA/BETA are copied Complex64 values. Original one-based accesses and
//! explicit/default-INTEGER arithmetic are checked when reached. A storage or
//! overflow error is an additional safe calling-domain outcome and retains
//! earlier Y stores; no eager full-vector/matrix check or snapshot is used.
//! Argument diagnostics use the existing structured XERBLA STOP adaptation.
//!
//! The original11arguments,13locals(TEMP;I,INFO,IX,IY,J,JX,JY,KX,KY,LENX,LENY;
//! NOCONJ) and ONE/ZERO parameters keep their spelling. Private storage/start/
//! arithmetic helpers and source_do are additional Rust names. DCONJG maps an
//! intrinsic, not a new upstream procedure. No registration is made here.
//!
//! Four-product complex arithmetic/conjugation is a concrete source-level
//! candidate. Native ABI, compiler/nonfinite recovery equivalence and floating
//! exception flags/traps are not claimed. Ordinary fixed-profile differential
//! runs can diagnose mismatches without separate provider/theorem prerequisites.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Preserve original argument/declaration and branch/index update order"
)]

use super::matrix::{LSAME, MatrixError};
use crate::fortran::Complex64;
use crate::lapack::{XERBLA, XerblaOutput};

fn vector_index(index: i32) -> Result<usize, MatrixError> {
    usize::try_from(index.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)
}

fn vector_get(
    values: &[Complex64],
    index: i32,
    array: &'static str,
) -> Result<Complex64, MatrixError> {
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
    values: &mut [Complex64],
    index: i32,
    array: &'static str,
    value: Complex64,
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

fn matrix_get(
    values: &[Complex64],
    row: i32,
    column: i32,
    leading: i32,
) -> Result<Complex64, MatrixError> {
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

fn DCONJG(value: Complex64) -> Complex64 {
    Complex64 {
        re: value.re,
        im: -value.im,
    }
}

fn illegal(INFO: i32) -> MatrixError {
    let event: XerblaOutput = XERBLA(b"ZGEMV ", INFO);
    MatrixError::Xerbla { event }
}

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

/// Original Y := ALPHA*op(A)*X + BETA*Y, all N/T/C and stride branches.
/// Zero strides are original XERBLA errors. M0/N0 return before starts/scaling;
/// ALPHA0 with BETA!=ONE still computes both starts before scaling and return.
pub fn ZGEMV(
    TRANS: u8,
    M: i32,
    N: i32,
    ALPHA: Complex64,
    A: &[Complex64],
    LDA: i32,
    X: &[Complex64],
    INCX: i32,
    BETA: Complex64,
    Y: &mut [Complex64],
    INCY: i32,
) -> Result<(), MatrixError> {
    const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };
    let mut TEMP;
    let mut I;
    let mut INFO;
    let mut IX;
    let mut IY;
    let mut J;
    let mut JX;
    let mut JY;
    let KX;
    let KY;
    let LENX;
    let LENY;
    let NOCONJ;

    INFO = 0;
    if !LSAME(TRANS, b'N') && !LSAME(TRANS, b'T') && !LSAME(TRANS, b'C') {
        INFO = 1;
    } else if M < 0 {
        INFO = 2;
    } else if N < 0 {
        INFO = 3;
    } else if LDA < 1.max(M) {
        INFO = 6;
    } else if INCX == 0 {
        INFO = 8;
    } else if INCY == 0 {
        INFO = 11;
    }
    if INFO != 0 {
        return Err(illegal(INFO));
    }
    if M == 0 || N == 0 || (ALPHA == ZERO && BETA == ONE) {
        return Ok(());
    }
    NOCONJ = LSAME(TRANS, b'T');
    if LSAME(TRANS, b'N') {
        LENX = N;
        LENY = M;
    } else {
        LENX = M;
        LENY = N;
    }
    KX = vector_start(LENX, INCX)?;
    KY = vector_start(LENY, INCY)?;

    if BETA != ONE {
        if INCY == 1 {
            if BETA == ZERO {
                source_do!(I, LENY, {
                    vector_set(Y, I, "Y", ZERO)?;
                });
            } else {
                source_do!(I, LENY, {
                    let value = complex_product(BETA, vector_get(Y, I, "Y")?);
                    vector_set(Y, I, "Y", value)?;
                });
            }
        } else {
            IY = KY;
            if BETA == ZERO {
                source_do!(I, LENY, {
                    vector_set(Y, IY, "Y", ZERO)?;
                    IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                });
            } else {
                source_do!(I, LENY, {
                    let value = complex_product(BETA, vector_get(Y, IY, "Y")?);
                    vector_set(Y, IY, "Y", value)?;
                    IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
        }
    }
    if ALPHA == ZERO {
        return Ok(());
    }
    if LSAME(TRANS, b'N') {
        JX = KX;
        if INCY == 1 {
            source_do!(J, N, {
                TEMP = complex_product(ALPHA, vector_get(X, JX, "X")?);
                source_do!(I, M, {
                    let value = complex_sum(
                        vector_get(Y, I, "Y")?,
                        complex_product(TEMP, matrix_get(A, I, J, LDA)?),
                    );
                    vector_set(Y, I, "Y", value)?;
                });
                JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
            });
        } else {
            source_do!(J, N, {
                TEMP = complex_product(ALPHA, vector_get(X, JX, "X")?);
                IY = KY;
                source_do!(I, M, {
                    let value = complex_sum(
                        vector_get(Y, IY, "Y")?,
                        complex_product(TEMP, matrix_get(A, I, J, LDA)?),
                    );
                    vector_set(Y, IY, "Y", value)?;
                    IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                });
                JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
            });
        }
    } else {
        JY = KY;
        if INCX == 1 {
            source_do!(J, N, {
                TEMP = ZERO;
                if NOCONJ {
                    source_do!(I, M, {
                        TEMP = complex_sum(
                            TEMP,
                            complex_product(matrix_get(A, I, J, LDA)?, vector_get(X, I, "X")?),
                        );
                    });
                } else {
                    source_do!(I, M, {
                        TEMP = complex_sum(
                            TEMP,
                            complex_product(
                                DCONJG(matrix_get(A, I, J, LDA)?),
                                vector_get(X, I, "X")?,
                            ),
                        );
                    });
                }
                let value = complex_sum(vector_get(Y, JY, "Y")?, complex_product(ALPHA, TEMP));
                vector_set(Y, JY, "Y", value)?;
                JY = JY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
            });
        } else {
            source_do!(J, N, {
                TEMP = ZERO;
                IX = KX;
                if NOCONJ {
                    source_do!(I, M, {
                        TEMP = complex_sum(
                            TEMP,
                            complex_product(matrix_get(A, I, J, LDA)?, vector_get(X, IX, "X")?),
                        );
                        IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                    });
                } else {
                    source_do!(I, M, {
                        TEMP = complex_sum(
                            TEMP,
                            complex_product(
                                DCONJG(matrix_get(A, I, J, LDA)?),
                                vector_get(X, IX, "X")?,
                            ),
                        );
                        IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                    });
                }
                let value = complex_sum(vector_get(Y, JY, "Y")?, complex_product(ALPHA, TEMP));
                vector_set(Y, JY, "Y", value)?;
                JY = JY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };

    fn bits(value: Complex64) -> (u64, u64) {
        (value.re.to_bits(), value.im.to_bits())
    }

    #[test]
    fn original_argument_errors_precede_empty_matrix_return() {
        let cases = [
            (b'?', -1, -1, 0, 0, 0, 1),
            (b'N', -1, -1, 0, 0, 0, 2),
            (b'N', 0, -1, 0, 0, 0, 3),
            (b'N', 0, 0, 0, 0, 0, 6),
            (b'N', 0, 0, 1, 0, 0, 8),
            (b'N', 0, 0, 1, 1, 0, 11),
        ];
        for (trans, m, n, lda, incx, incy, info) in cases {
            let error = ZGEMV(trans, m, n, ZERO, &[], lda, &[], incx, ONE, &mut [], incy);
            assert_eq!(
                error,
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZGEMV ", info)
                })
            );
        }
    }

    #[test]
    fn quickreturns_skip_storage_and_unused_overflowing_starts() {
        assert_eq!(
            ZGEMV(
                b'n',
                2,
                2,
                ZERO,
                &[],
                2,
                &[],
                i32::MIN,
                ONE,
                &mut [],
                i32::MIN
            ),
            Ok(())
        );
        assert_eq!(
            ZGEMV(
                b'C',
                2,
                0,
                ONE,
                &[],
                2,
                &[],
                i32::MIN,
                ZERO,
                &mut [],
                i32::MIN
            ),
            Ok(())
        );
        assert_eq!(
            ZGEMV(
                b'T',
                0,
                2,
                ONE,
                &[],
                1,
                &[],
                i32::MIN,
                ZERO,
                &mut [],
                i32::MIN
            ),
            Ok(())
        );
    }

    #[test]
    fn zero_beta_negative_y_stride_keeps_holes_and_skips_a_x_reads() {
        let poison = Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0042),
            im: -0.0,
        };
        let mut Y = [poison; 7];
        ZGEMV(b'N', 3, 2, ZERO, &[], 3, &[], 2, ZERO, &mut Y, -2).unwrap();
        for index in [0, 2, 4] {
            assert_eq!(bits(Y[index]), (0, 0));
        }
        for index in [1, 3, 5, 6] {
            assert_eq!(bits(Y[index]), bits(poison));
        }
    }

    #[test]
    fn short_a_failure_retains_beta_scaling_and_prior_y_store() {
        let mut Y = [Complex64 {
            re: f64::NAN,
            im: f64::NAN,
        }; 2];
        let result = ZGEMV(
            b'N',
            2,
            1,
            ONE,
            &[ONE],
            2,
            &[Complex64 { re: 2.0, im: 0.0 }],
            1,
            ZERO,
            &mut Y,
            1,
        );
        assert_eq!(
            result,
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(bits(Y[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
        assert_eq!(bits(Y[1]), (0, 0));
    }

    #[test]
    fn transpose_conjugate_and_negative_nonunit_strides_keep_padding() {
        let pad = Complex64 {
            re: f64::NAN,
            im: f64::INFINITY,
        };
        let A = [
            Complex64 { re: 1.0, im: 2.0 },
            Complex64 { re: 2.0, im: -1.0 },
            pad,
            Complex64 { re: 3.0, im: -1.0 },
            Complex64 { re: -2.0, im: 1.0 },
            pad,
        ];
        let x0 = ONE;
        let x1 = Complex64 { re: 2.0, im: 0.0 };
        for trans in *b"NTC" {
            let expected = match trans {
                b'N' => [
                    Complex64 { re: 7.0, im: 0.0 },
                    Complex64 { re: -2.0, im: 1.0 },
                ],
                b'T' => [
                    Complex64 { re: 5.0, im: 0.0 },
                    Complex64 { re: -1.0, im: 1.0 },
                ],
                _ => [
                    Complex64 { re: 5.0, im: 0.0 },
                    Complex64 { re: -1.0, im: -1.0 },
                ],
            };
            for (incx, incy) in [(1, 1), (-2, 1), (1, -2), (-2, 2), (2, -2), (-2, -2)] {
                let X = match incx {
                    1 => vec![x0, x1, pad],
                    2 => vec![x0, pad, x1, pad],
                    _ => vec![x1, pad, x0, pad],
                };
                let mut Y = [pad; 5];
                ZGEMV(trans, 2, 2, ONE, &A, 3, &X, incx, ZERO, &mut Y, incy).unwrap();
                let selected = match incy {
                    1 => [0, 1],
                    2 => [0, 2],
                    _ => [2, 0],
                };
                for (index, wanted) in selected.into_iter().zip(expected) {
                    assert_eq!(bits(Y[index]), bits(wanted));
                }
                for (index, value) in Y.iter().copied().enumerate() {
                    if !selected.contains(&index) {
                        assert_eq!(bits(value), bits(pad));
                    }
                }
            }
        }
    }

    #[test]
    fn reached_start_and_final_stride_overflow_keep_source_position() {
        let mut Y = [ONE];
        assert_eq!(
            ZGEMV(b'N', 1, 2, ZERO, &[], 1, &[], i32::MIN, ZERO, &mut Y, 1),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(bits(Y[0]), bits(ONE));
        assert_eq!(
            ZGEMV(
                b'N',
                1,
                1,
                ZERO,
                &[],
                1,
                &[],
                i32::MIN,
                ZERO,
                &mut Y,
                i32::MAX
            ),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(bits(Y[0]), (0, 0));
    }
}
