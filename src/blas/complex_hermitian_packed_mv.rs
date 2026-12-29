// Derived from Reference BLAS 3.7.0 BLAS/SRC/zhpmv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Original9706B SHA256fb70f5dcfdcf1b8de47f4e91aa2a6a2a0827e4aad90cdbd11d4a123b87c4e891.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Unregistered complete source candidate for ZHPMV.
//!
//! Read-only packed AP/X are disjoint from updated Y; ALPHA/BETA are copied.
//! Preserve INFO priority, global quicks, both starts, BETA then ALPHA-zero
//! return, all packed column/index updates and upper/lower assignment grouping.
//! Lower KK advances as KK+(N-J+1), preserving the explicit source grouping.
//! Diagonal DBLE discards AP.imag; the real right operand is promoted to
//! complex(real,+0), retaining TEMP1-left order and all four product terms.
//! Actual compiler lowering for this new function is unverified: no numerical
//! or IEEE/provider equivalence is inferred from related Hermitian ports.
//!
//! Original nine arguments, thirteen locals and local ONE/ZERO retain their
//! spelling. Private storage/start/arithmetic/source_do helpers are additional
//! Rust names. Reached bounds/i32 errors keep earlier Y stores. No eager packed
//! length product, unsafe/FFI, model, golden or reference delegation is used.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Retain original arguments, locals and statement/index order"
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

// Additional reached one-based packed read, without a whole-AP size check.
fn packed_get(values: &[Complex64], index: i32) -> Result<Complex64, MatrixError> {
    vector_get(values, index, "AP")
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
    let event: XerblaOutput = XERBLA(b"ZHPMV ", INFO);
    MatrixError::Xerbla { event }
}

fn DBLE(value: Complex64) -> f64 {
    value.re
}

fn complex_real_product(left: Complex64, right: f64) -> Complex64 {
    // Preserve the source mixed-product promotion and TEMP1-left order.
    // Actual lowering/profile equivalence of this new ZHPMV is unverified.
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

/// Y := ALPHA*A*X+BETA*Y with column-packed Hermitian AP storage.
pub fn ZHPMV(
    UPLO: u8,
    N: i32,
    ALPHA: Complex64,
    AP: &[Complex64],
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
        INFO = 6;
    } else if INCY == 0 {
        INFO = 9;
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
    KK = 1_i32;
    if LSAME(UPLO, b'U') {
        if INCX == 1 && INCY == 1 {
            source_do!(J, 1_i32, N, {
                TEMP1 = complex_product(ALPHA, vector_get(X, J, "X")?);
                TEMP2 = ZERO;
                K = KK;
                source_do!(
                    I,
                    1_i32,
                    J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                    {
                        let value = complex_sum(
                            vector_get(Y, I, "Y")?,
                            complex_product(TEMP1, packed_get(AP, K)?),
                        );
                        vector_set(Y, I, "Y", value)?;
                        TEMP2 = complex_sum(
                            TEMP2,
                            complex_product(DCONJG(packed_get(AP, K)?), vector_get(X, I, "X")?),
                        );
                        K = K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                    }
                );
                let value = complex_sum(
                    complex_sum(
                        vector_get(Y, J, "Y")?,
                        complex_real_product(
                            TEMP1,
                            DBLE(packed_get(
                                AP,
                                KK.checked_add(J)
                                    .ok_or(MatrixError::IntegerOverflow)?
                                    .checked_sub(1)
                                    .ok_or(MatrixError::IntegerOverflow)?,
                            )?),
                        ),
                    ),
                    complex_product(ALPHA, TEMP2),
                );
                vector_set(Y, J, "Y", value)?;
                KK = KK.checked_add(J).ok_or(MatrixError::IntegerOverflow)?;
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
                    K,
                    KK,
                    KK.checked_add(J)
                        .ok_or(MatrixError::IntegerOverflow)?
                        .checked_sub(2)
                        .ok_or(MatrixError::IntegerOverflow)?,
                    {
                        let value = complex_sum(
                            vector_get(Y, IY, "Y")?,
                            complex_product(TEMP1, packed_get(AP, K)?),
                        );
                        vector_set(Y, IY, "Y", value)?;
                        TEMP2 = complex_sum(
                            TEMP2,
                            complex_product(DCONJG(packed_get(AP, K)?), vector_get(X, IX, "X")?),
                        );
                        IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                    }
                );
                let value = complex_sum(
                    complex_sum(
                        vector_get(Y, JY, "Y")?,
                        complex_real_product(
                            TEMP1,
                            DBLE(packed_get(
                                AP,
                                KK.checked_add(J)
                                    .ok_or(MatrixError::IntegerOverflow)?
                                    .checked_sub(1)
                                    .ok_or(MatrixError::IntegerOverflow)?,
                            )?),
                        ),
                    ),
                    complex_product(ALPHA, TEMP2),
                );
                vector_set(Y, JY, "Y", value)?;
                JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                JY = JY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                KK = KK.checked_add(J).ok_or(MatrixError::IntegerOverflow)?;
            });
        }
    } else if INCX == 1 && INCY == 1 {
        source_do!(J, 1_i32, N, {
            TEMP1 = complex_product(ALPHA, vector_get(X, J, "X")?);
            TEMP2 = ZERO;
            let value = complex_sum(
                vector_get(Y, J, "Y")?,
                complex_real_product(TEMP1, DBLE(packed_get(AP, KK)?)),
            );
            vector_set(Y, J, "Y", value)?;
            K = KK.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
            source_do!(
                I,
                J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                N,
                {
                    let value = complex_sum(
                        vector_get(Y, I, "Y")?,
                        complex_product(TEMP1, packed_get(AP, K)?),
                    );
                    vector_set(Y, I, "Y", value)?;
                    TEMP2 = complex_sum(
                        TEMP2,
                        complex_product(DCONJG(packed_get(AP, K)?), vector_get(X, I, "X")?),
                    );
                    K = K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                }
            );
            let value = complex_sum(vector_get(Y, J, "Y")?, complex_product(ALPHA, TEMP2));
            vector_set(Y, J, "Y", value)?;
            KK = KK
                .checked_add(
                    N.checked_sub(J)
                        .ok_or(MatrixError::IntegerOverflow)?
                        .checked_add(1)
                        .ok_or(MatrixError::IntegerOverflow)?,
                )
                .ok_or(MatrixError::IntegerOverflow)?;
        });
    } else {
        JX = KX;
        JY = KY;
        source_do!(J, 1_i32, N, {
            TEMP1 = complex_product(ALPHA, vector_get(X, JX, "X")?);
            TEMP2 = ZERO;
            let value = complex_sum(
                vector_get(Y, JY, "Y")?,
                complex_real_product(TEMP1, DBLE(packed_get(AP, KK)?)),
            );
            vector_set(Y, JY, "Y", value)?;
            IX = JX;
            IY = JY;
            source_do!(
                K,
                KK.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                KK.checked_add(N)
                    .ok_or(MatrixError::IntegerOverflow)?
                    .checked_sub(J)
                    .ok_or(MatrixError::IntegerOverflow)?,
                {
                    IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                    IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                    let value = complex_sum(
                        vector_get(Y, IY, "Y")?,
                        complex_product(TEMP1, packed_get(AP, K)?),
                    );
                    vector_set(Y, IY, "Y", value)?;
                    TEMP2 = complex_sum(
                        TEMP2,
                        complex_product(DCONJG(packed_get(AP, K)?), vector_get(X, IX, "X")?),
                    );
                }
            );
            let value = complex_sum(vector_get(Y, JY, "Y")?, complex_product(ALPHA, TEMP2));
            vector_set(Y, JY, "Y", value)?;
            JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
            JY = JY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
            KK = KK
                .checked_add(
                    N.checked_sub(J)
                        .ok_or(MatrixError::IntegerOverflow)?
                        .checked_add(1)
                        .ok_or(MatrixError::IntegerOverflow)?,
                )
                .ok_or(MatrixError::IntegerOverflow)?;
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
    fn argument_priority_precedes_packed_quick_returns() {
        for (UPLO, N, INCX, INCY, INFO) in [
            (b'?', -1, 0, 0, 1),
            (b'U', -1, 0, 0, 2),
            (b'U', 0, 0, 0, 6),
            (b'L', 0, 1, 0, 9),
        ] {
            assert_eq!(
                ZHPMV(UPLO, N, ZERO, &[], &[], INCX, ONE, &mut [], INCY),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZHPMV ", INFO)
                }),
            );
        }
    }

    #[test]
    fn global_quicks_skip_packed_size_starts_and_buffers() {
        for UPLO in *b"Ul" {
            let mut Y = [poison()];
            ZHPMV(
                UPLO,
                0,
                poison(),
                &[],
                &[],
                i32::MIN,
                poison(),
                &mut Y,
                i32::MAX,
            )
            .unwrap();
            assert_eq!(raw(Y[0]), raw(poison()));
            ZHPMV(
                UPLO,
                i32::MAX,
                Complex64 { re: -0.0, im: 0.0 },
                &[],
                &[],
                i32::MIN,
                Complex64 { re: 1.0, im: -0.0 },
                &mut Y,
                i32::MAX,
            )
            .unwrap();
            assert_eq!(raw(Y[0]), raw(poison()));
        }
    }

    #[test]
    fn zero_beta_alpha_zero_keeps_holes_and_never_reads_ap_x() {
        for UPLO in *b"UL" {
            let mut Y = [poison(); 7];
            ZHPMV(
                UPLO,
                3,
                ZERO,
                &[],
                &[],
                2,
                Complex64 { re: -0.0, im: -0.0 },
                &mut Y,
                -2,
            )
            .unwrap();
            for (index, value) in Y.into_iter().enumerate() {
                assert_eq!(
                    raw(value),
                    if matches!(index, 0 | 2 | 4) {
                        raw(ZERO)
                    } else {
                        raw(poison())
                    }
                );
            }
        }
    }

    #[test]
    fn packed_diagonal_imaginary_canaries_do_not_enter_arithmetic() {
        for UPLO in *b"UL" {
            for imaginary in [f64::from_bits(0x7ff0_0000_0000_0051), f64::INFINITY] {
                let AP = [
                    Complex64 {
                        re: 2.0,
                        im: imaginary,
                    },
                    poison(),
                ];
                let before = AP.map(raw);
                for (INCX, INCY) in [(1, 1), (-2, 3)] {
                    let mut Y = [poison(); 3];
                    ZHPMV(UPLO, 1, ONE, &AP, &[ONE], INCX, ZERO, &mut Y, INCY).unwrap();
                    assert_eq!(raw(Y[0]), raw(Complex64 { re: 2.0, im: 0.0 }));
                    assert_eq!(raw(Y[1]), raw(poison()));
                    assert_eq!(raw(Y[2]), raw(poison()));
                    assert_eq!(AP.map(raw), before);
                }
            }
        }
    }

    #[test]
    fn upper_lower_packed_columns_and_negative_strides_preserve_guards() {
        let first = Complex64 { re: 1.0, im: 1.0 };
        let second = Complex64 { re: 2.0, im: -1.0 };
        for UPLO in *b"UL" {
            let off_diagonal = if UPLO == b'U' {
                Complex64 { re: 1.0, im: 2.0 }
            } else {
                Complex64 { re: 1.0, im: -2.0 }
            };
            let AP = [
                Complex64 {
                    re: 2.0,
                    im: poison().im,
                },
                off_diagonal,
                Complex64 {
                    re: 3.0,
                    im: poison().im,
                },
                poison(),
            ];
            let before_AP = AP.map(raw);
            for (X, INCX, INCY, first_position, second_position, length) in [
                (vec![first, second], 1, 1, 0, 1, 4),
                (vec![second, poison(), first], -2, 3, 0, 3, 7),
                (vec![first, poison(), second], 2, -1, 1, 0, 5),
                (vec![second, poison(), first], -2, -3, 3, 0, 7),
            ] {
                let before_X: Vec<_> = X.iter().copied().map(raw).collect();
                let mut Y = vec![poison(); length];
                ZHPMV(UPLO, 2, ONE, &AP, &X, INCX, ZERO, &mut Y, INCY).unwrap();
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
                assert_eq!(AP.map(raw), before_AP);
                assert_eq!(X.iter().copied().map(raw).collect::<Vec<_>>(), before_X);
            }
        }
    }

    #[test]
    fn reached_errors_keep_scaling_and_triangle_specific_store_prefix() {
        for UPLO in *b"UL" {
            let mut Y = [ONE, Complex64 { re: 2.0, im: 0.0 }];
            assert_eq!(
                ZHPMV(
                    UPLO,
                    2,
                    ONE,
                    &[],
                    &[ONE, ONE],
                    1,
                    Complex64 { re: 2.0, im: 0.0 },
                    &mut Y,
                    1
                ),
                Err(MatrixError::InsufficientStorage {
                    array: "AP",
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
            let mut Y = [ZERO; 2];
            assert_eq!(
                ZHPMV(
                    UPLO,
                    2,
                    ONE,
                    &[Complex64 { re: 2.0, im: 0.0 }],
                    &[ONE, ONE],
                    1,
                    ZERO,
                    &mut Y,
                    1
                ),
                Err(MatrixError::InsufficientStorage {
                    array: "AP",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(Y.map(raw), [raw(Complex64 { re: 2.0, im: 0.0 }), raw(ZERO)]);
            let AP = [
                Complex64 { re: 2.0, im: 0.0 },
                ONE,
                Complex64 { re: 3.0, im: 0.0 },
            ];
            let mut Y = [ZERO; 2];
            assert_eq!(
                ZHPMV(UPLO, 2, ONE, &AP, &[ONE], 1, ZERO, &mut Y, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(
                Y.map(raw),
                [
                    raw(Complex64 { re: 2.0, im: 0.0 }),
                    raw(if UPLO == b'U' { ZERO } else { ONE })
                ]
            );
        }
    }

    #[test]
    fn reached_starts_and_final_strides_preserve_source_error_position() {
        for UPLO in *b"UL" {
            for (INCX, INCY) in [(i32::MIN, 1), (1, i32::MIN)] {
                let mut Y = [poison(); 2];
                assert_eq!(
                    ZHPMV(UPLO, 2, ZERO, &[], &[], INCX, ZERO, &mut Y, INCY),
                    Err(MatrixError::IntegerOverflow)
                );
                assert_eq!(Y.map(raw), [raw(poison()); 2]);
            }
            let mut Y = [poison()];
            assert_eq!(
                ZHPMV(UPLO, 1, ZERO, &[], &[], 1, ZERO, &mut Y, i32::MAX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(raw(Y[0]), raw(ZERO));
            let mut Y = [ZERO];
            assert_eq!(
                ZHPMV(UPLO, 1, ONE, &[ONE], &[ONE], i32::MAX, ONE, &mut Y, 1),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(raw(Y[0]), raw(ONE));
            let mut Y = [ZERO];
            assert_eq!(
                ZHPMV(UPLO, 1, ONE, &[ONE], &[ONE], i32::MIN, ONE, &mut Y, 1),
                Ok(())
            );
            assert_eq!(raw(Y[0]), raw(ONE));
        }
    }

    #[test]
    fn diagonal_promotion_retains_infinite_temporary_zero_cross_terms() {
        // This is a Rust structural regression, not an observed original
        // ZHPMV compiler-lowering or numerical-equivalence result.
        let alpha = Complex64 {
            re: f64::MAX,
            im: f64::MAX,
        };
        let X = [Complex64 { re: 1.0, im: -1.0 }];
        let AP = [Complex64 {
            re: 1.0,
            im: poison().im,
        }];
        for UPLO in *b"UL" {
            for (INCX, INCY) in [(1, 1), (-2, 3)] {
                let mut Y = [poison(); 2];
                ZHPMV(UPLO, 1, alpha, &AP, &X, INCX, ZERO, &mut Y, INCY).unwrap();
                assert_eq!(Y[0].re.to_bits(), f64::INFINITY.to_bits());
                assert!(Y[0].im.is_nan());
                assert_eq!(raw(Y[1]), raw(poison()));
            }
        }
    }
}
