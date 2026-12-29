// Derived from Reference BLAS 3.7.0 BLAS/SRC/zhemv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Original9580B SHA256705c2bb5564a7936b6189454dac6ecc47d2c3ba6a7c9c3ca7b292ec6eb6c180a.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Unregistered complete source candidate for the original ZHEMV body.
//!
//! A/X are read-only; mutable Y is disjoint from both, with copied ALPHA/BETA.
//! Preserve INFO priority, global quicks, starts before scaling/ALPHA0 return,
//! upper/lower accumulation and unit/general-stride source statement order.
//! Diagonal DBLE(A) uses only its real component. TEMP1*DBLE(A) promotes the
//! right real operand to complex (real,+0), retaining the source operand order
//! and zero cross terms observed in fixed GNU13.3 original-source O0/O3 IR.
//!
//! Original ten arguments, eleven locals TEMP1/TEMP2/I/INFO/IX/IY/J/JX/JY/KX/KY
//! and local parameters ONE/ZERO retain their spelling. Private storage/start/
//! arithmetic/source_do helpers are Rust adaptations; DBLE/DCONJG map original
//! intrinsics without adding upstream procedures or exported Fortran ABI.
//! Reached storage/INTEGER errors retain earlier Y stores; no eager full-span
//! check, whole-input snapshot or numerical reference/model is used.
//!
//! Complex products remain the concrete four-product candidate. Compiler
//! special-value/overflow lowering, IEEE flags/traps, all-domain equivalence,
//! alternate character sets and parallel/device configurations are unvalidated.
//! Ordinary fixed-profile differential testing may diagnose them without a
//! separate provider or mathematical-proof admission job.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Retain original arguments, locals, branches and statement/index order"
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
    let event: XerblaOutput = XERBLA(b"ZHEMV ", INFO);
    MatrixError::Xerbla { event }
}

fn DBLE(value: Complex64) -> f64 {
    value.re
}

fn complex_real_product(left: Complex64, right: f64) -> Complex64 {
    // The fixed original compiler IR promotes DBLE(Ajj) to complex(real,+0).
    // Preserve the source TEMP1*DBLE(Ajj) order rather than canonicalizing it.
    complex_product(left, Complex64 { re: right, im: 0.0 })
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

/// Y := ALPHA*A*X+BETA*Y, reading only UPLO and real diagonal A components.
pub fn ZHEMV(
    UPLO: u8,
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
                    let value = complex_product(BETA, vector_get(Y, I, "Y")?);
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
    if LSAME(UPLO, b'U') {
        if INCX == 1 && INCY == 1 {
            source_do!(J, 1_i32, N, {
                TEMP1 = complex_product(ALPHA, vector_get(X, J, "X")?);
                TEMP2 = ZERO;
                source_do!(
                    I,
                    1_i32,
                    J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                    {
                        let value = complex_sum(
                            vector_get(Y, I, "Y")?,
                            complex_product(TEMP1, matrix_get(A, I, J, LDA)?),
                        );
                        vector_set(Y, I, "Y", value)?;
                        TEMP2 = complex_sum(
                            TEMP2,
                            complex_product(
                                DCONJG(matrix_get(A, I, J, LDA)?),
                                vector_get(X, I, "X")?,
                            ),
                        );
                    }
                );
                let value = complex_sum(
                    complex_sum(
                        vector_get(Y, J, "Y")?,
                        complex_real_product(TEMP1, DBLE(matrix_get(A, J, J, LDA)?)),
                    ),
                    complex_product(ALPHA, TEMP2),
                );
                vector_set(Y, J, "Y", value)?;
            });
        } else {
            JX = KX;
            JY = KY;
            source_do!(J, 1_i32, N, {
                TEMP1 = complex_product(ALPHA, vector_get(X, JX, "X")?);
                TEMP2 = ZERO;
                IX = KX;
                IY = KY;
                source_do!(
                    I,
                    1_i32,
                    J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                    {
                        let value = complex_sum(
                            vector_get(Y, IY, "Y")?,
                            complex_product(TEMP1, matrix_get(A, I, J, LDA)?),
                        );
                        vector_set(Y, IY, "Y", value)?;
                        TEMP2 = complex_sum(
                            TEMP2,
                            complex_product(
                                DCONJG(matrix_get(A, I, J, LDA)?),
                                vector_get(X, IX, "X")?,
                            ),
                        );
                        IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                    }
                );
                let value = complex_sum(
                    complex_sum(
                        vector_get(Y, JY, "Y")?,
                        complex_real_product(TEMP1, DBLE(matrix_get(A, J, J, LDA)?)),
                    ),
                    complex_product(ALPHA, TEMP2),
                );
                vector_set(Y, JY, "Y", value)?;
                JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                JY = JY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
            });
        }
    } else if INCX == 1 && INCY == 1 {
        source_do!(J, 1_i32, N, {
            TEMP1 = complex_product(ALPHA, vector_get(X, J, "X")?);
            TEMP2 = ZERO;
            let value = complex_sum(
                vector_get(Y, J, "Y")?,
                complex_real_product(TEMP1, DBLE(matrix_get(A, J, J, LDA)?)),
            );
            vector_set(Y, J, "Y", value)?;
            source_do!(
                I,
                J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                N,
                {
                    let value = complex_sum(
                        vector_get(Y, I, "Y")?,
                        complex_product(TEMP1, matrix_get(A, I, J, LDA)?),
                    );
                    vector_set(Y, I, "Y", value)?;
                    TEMP2 = complex_sum(
                        TEMP2,
                        complex_product(DCONJG(matrix_get(A, I, J, LDA)?), vector_get(X, I, "X")?),
                    );
                }
            );
            let value = complex_sum(vector_get(Y, J, "Y")?, complex_product(ALPHA, TEMP2));
            vector_set(Y, J, "Y", value)?;
        });
    } else {
        JX = KX;
        JY = KY;
        source_do!(J, 1_i32, N, {
            TEMP1 = complex_product(ALPHA, vector_get(X, JX, "X")?);
            TEMP2 = ZERO;
            let value = complex_sum(
                vector_get(Y, JY, "Y")?,
                complex_real_product(TEMP1, DBLE(matrix_get(A, J, J, LDA)?)),
            );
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
                    let value = complex_sum(
                        vector_get(Y, IY, "Y")?,
                        complex_product(TEMP1, matrix_get(A, I, J, LDA)?),
                    );
                    vector_set(Y, IY, "Y", value)?;
                    TEMP2 = complex_sum(
                        TEMP2,
                        complex_product(DCONJG(matrix_get(A, I, J, LDA)?), vector_get(X, IX, "X")?),
                    );
                }
            );
            let value = complex_sum(vector_get(Y, JY, "Y")?, complex_product(ALPHA, TEMP2));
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

    const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };

    fn raw(value: Complex64) -> [u64; 2] {
        [value.re.to_bits(), value.im.to_bits()]
    }

    fn poison() -> Complex64 {
        Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0051),
            im: f64::from_bits(0xfff8_0000_0000_00a3),
        }
    }

    #[test]
    fn argument_priority_precedes_quick_returns() {
        for (UPLO, N, LDA, INCX, INCY, INFO) in [
            (b'?', -1, 0, 0, 0, 1),
            (b'U', -1, 0, 0, 0, 2),
            (b'U', 0, 0, 0, 0, 5),
            (b'L', 0, 1, 0, 0, 7),
            (b'L', 0, 1, 1, 0, 10),
        ] {
            assert_eq!(
                ZHEMV(UPLO, N, ZERO, &[], LDA, &[], INCX, ONE, &mut [], INCY),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZHEMV ", INFO),
                })
            );
        }
    }

    #[test]
    fn global_quick_returns_preserve_raw_storage() {
        for UPLO in *b"Ul" {
            let mut Y = [poison()];
            let before = raw(Y[0]);
            ZHEMV(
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
            assert_eq!(raw(Y[0]), before);
            ZHEMV(
                UPLO,
                i32::MAX,
                Complex64 { re: -0.0, im: 0.0 },
                &[],
                i32::MAX,
                &[],
                i32::MIN,
                Complex64 { re: 1.0, im: -0.0 },
                &mut Y,
                i32::MAX,
            )
            .unwrap();
            assert_eq!(raw(Y[0]), before);
        }
    }

    #[test]
    fn zero_beta_alpha_zero_keeps_stride_holes_and_skips_a_x() {
        for UPLO in *b"UL" {
            let mut Y = [poison(); 7];
            ZHEMV(
                UPLO,
                3,
                ZERO,
                &[],
                3,
                &[],
                2,
                Complex64 { re: -0.0, im: -0.0 },
                &mut Y,
                -2,
            )
            .unwrap();
            for (position, value) in Y.into_iter().enumerate() {
                let expected = if matches!(position, 0 | 2 | 4) {
                    raw(ZERO)
                } else {
                    raw(poison())
                };
                assert_eq!(raw(value), expected);
            }
        }
    }

    #[test]
    fn diagonal_imaginary_words_do_not_enter_arithmetic() {
        for UPLO in *b"UL" {
            for imaginary in [f64::from_bits(0x7ff0_0000_0000_0051), f64::INFINITY] {
                let A = [Complex64 {
                    re: 2.0,
                    im: imaginary,
                }];
                let mut Y = [poison()];
                ZHEMV(UPLO, 1, ONE, &A, 1, &[ONE], 1, ZERO, &mut Y, 1).unwrap();
                assert_eq!(raw(Y[0]), raw(Complex64 { re: 2.0, im: 0.0 }));
                assert_eq!(A[0].im.to_bits(), imaginary.to_bits());
            }
        }
    }

    #[test]
    fn complex_times_real_promotes_with_zero_cross_terms() {
        let value = complex_real_product(
            Complex64 {
                re: f64::INFINITY,
                im: 2.0,
            },
            3.0,
        );
        assert_eq!(value.re.to_bits(), f64::INFINITY.to_bits());
        assert!(value.im.is_nan());
        assert_eq!(
            raw(complex_real_product(Complex64 { re: -0.0, im: 0.0 }, -2.0)),
            raw(Complex64 { re: 0.0, im: -0.0 })
        );
    }

    #[test]
    fn upper_lower_negative_nonunit_strides_and_padding() {
        let first = Complex64 { re: 1.0, im: 1.0 };
        let second = Complex64 { re: 2.0, im: -1.0 };
        for UPLO in *b"UL" {
            let mut A = [poison(); 7];
            A[0].re = 2.0;
            A[4].re = 3.0;
            if UPLO == b'U' {
                A[3] = Complex64 { re: 1.0, im: 2.0 };
            } else {
                A[1] = Complex64 { re: 1.0, im: -2.0 };
            }
            let before_A = A.map(raw);
            for (X, INCX, INCY, first_position, second_position, storage) in [
                (vec![first, second], 1, 1, 0, 1, 4),
                (vec![second, poison(), first], -2, 3, 0, 3, 7),
                (vec![first, poison(), second], 2, -1, 1, 0, 5),
            ] {
                let before_X: Vec<_> = X.iter().copied().map(raw).collect();
                let mut Y = vec![poison(); storage];
                ZHEMV(UPLO, 2, ONE, &A, 3, &X, INCX, ZERO, &mut Y, INCY).unwrap();
                for (position, value) in Y.into_iter().enumerate() {
                    let expected = if position == first_position {
                        raw(Complex64 { re: 6.0, im: 5.0 })
                    } else if position == second_position {
                        raw(Complex64 { re: 9.0, im: -4.0 })
                    } else {
                        raw(poison())
                    };
                    assert_eq!(raw(value), expected);
                }
                assert_eq!(A.map(raw), before_A);
                assert_eq!(X.iter().copied().map(raw).collect::<Vec<_>>(), before_X);
            }
        }
    }

    #[test]
    fn storage_errors_preserve_beta_scaling_and_prior_stores() {
        for UPLO in *b"UL" {
            let mut Y = [ONE, Complex64 { re: 2.0, im: 0.0 }];
            assert_eq!(
                ZHEMV(
                    UPLO,
                    2,
                    ONE,
                    &[],
                    2,
                    &[ONE, ONE],
                    1,
                    Complex64 { re: 2.0, im: 0.0 },
                    &mut Y,
                    1,
                ),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required: 1,
                    actual: 0
                })
            );
            assert_eq!(
                Y.map(raw),
                [
                    raw(Complex64 { re: 2.0, im: 0.0 }),
                    raw(Complex64 { re: 4.0, im: 0.0 })
                ]
            );
        }
        let A = [Complex64 { re: 2.0, im: 0.0 }];
        let mut Y = [ZERO; 2];
        assert_eq!(
            ZHEMV(b'U', 2, ONE, &A, 2, &[ONE], 1, ONE, &mut Y, 1),
            Err(MatrixError::InsufficientStorage {
                array: "X",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(Y.map(raw), [raw(Complex64 { re: 2.0, im: 0.0 }), raw(ZERO)]);
        let mut Y = [ZERO; 2];
        assert_eq!(
            ZHEMV(b'L', 2, ONE, &A, 2, &[ONE, ONE], 1, ONE, &mut Y, 1),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(Y.map(raw), [raw(Complex64 { re: 2.0, im: 0.0 }), raw(ZERO)]);
    }

    #[test]
    fn reached_start_and_final_stride_errors_keep_source_prefix() {
        for UPLO in *b"UL" {
            for (INCX, INCY) in [(i32::MIN, 1), (1, i32::MIN)] {
                let mut Y = [poison(); 2];
                assert_eq!(
                    ZHEMV(UPLO, 2, ZERO, &[], 2, &[], INCX, ZERO, &mut Y, INCY),
                    Err(MatrixError::IntegerOverflow)
                );
                assert_eq!(Y.map(raw), [raw(poison()); 2]);
            }
            let mut Y = [poison()];
            assert_eq!(
                ZHEMV(UPLO, 1, ZERO, &[], 1, &[], 1, ZERO, &mut Y, i32::MAX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(raw(Y[0]), raw(ZERO));

            let mut Y = [ZERO];
            assert_eq!(
                ZHEMV(UPLO, 1, ONE, &[ONE], 1, &[ONE], i32::MAX, ONE, &mut Y, 1),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(raw(Y[0]), raw(ONE));

            let mut Y = [poison()];
            ZHEMV(UPLO, 1, ZERO, &[], 1, &[], i32::MAX, ZERO, &mut Y, 1).unwrap();
            assert_eq!(raw(Y[0]), raw(ZERO));
        }
    }

    #[test]
    fn diagonal_real_promotion_preserves_infinite_temporary_cross_terms() {
        // Finite operands overflow TEMP1 to (Inf,+0). The subsequent right-
        // real promotion retains Inf*0 in its imaginary component.
        let alpha = Complex64 {
            re: f64::MAX,
            im: f64::MAX,
        };
        let X = [Complex64 { re: 1.0, im: -1.0 }];
        let A = [Complex64 {
            re: 1.0,
            im: poison().im,
        }];
        let before_A = A.map(raw);
        let before_X = X.map(raw);
        for UPLO in *b"UL" {
            for (INCX, INCY) in [(1, 1), (-2, 3)] {
                let mut Y = [poison(); 3];
                ZHEMV(UPLO, 1, alpha, &A, 1, &X, INCX, ZERO, &mut Y, INCY).unwrap();
                assert_eq!(Y[0].re.to_bits(), f64::INFINITY.to_bits());
                assert!(Y[0].im.is_nan());
                assert_eq!(raw(Y[1]), raw(poison()));
                assert_eq!(raw(Y[2]), raw(poison()));
                let mut finite_Y = [poison(); 3];
                ZHEMV(UPLO, 1, ONE, &A, 1, &[ONE], INCX, ZERO, &mut finite_Y, INCY).unwrap();
                assert_eq!(raw(finite_Y[0]), raw(ONE));
                assert_eq!(raw(finite_Y[1]), raw(poison()));
                assert_eq!(raw(finite_Y[2]), raw(poison()));
                assert_eq!(A.map(raw), before_A);
                assert_eq!(X.map(raw), before_X);
            }
        }
    }
}
