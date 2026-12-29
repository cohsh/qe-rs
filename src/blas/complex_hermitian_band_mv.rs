// Derived from Reference BLAS3.7.0 BLAS/SRC/zhbmv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Complete unregistered ZHBMV source candidate, not native qualification.
//!
//! Ordinary safe disjoint API: A/X read-only, Y mutable, ALPHA/BETA copied.
//! Original names, INFO priority, band coordinates, starts, beta/alpha order,
//! all twelve DO sites, upper/lower grouping and reached updates are retained.
//! Diagonal DBLE ignores its imaginary input; the real result is promoted to
//! the right complex operand with positive-zero imaginary before full product.
//! Helpers/storage checks/source_do are additional Rust names, not new BLAS.
//! Checked INTEGER/storage errors retain completed source stores. No eager
//! full-band/full-vector bound, algebraic zero shortcut, unsafe, FFI, native
//! reference delegation, model or source-provider replacement is introduced.
//! This routine's actual compiled lowering and numerical/IEEE flag behavior
//! have not been measured. Future ordinary strict-profile differential runs
//! may diagnose mismatches; no all-domain/provider theorem gate is added.
//! Fortran ABI, aliases outside disjoint native dummies, other character sets,
//! parallel/device configurations and complete BLAS/QE support are not claimed.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Retain original names, branches and reached statement/index order"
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
    let event: XerblaOutput = XERBLA(b"ZHBMV ", INFO);
    MatrixError::Xerbla { event }
}

fn DBLE(value: Complex64) -> f64 {
    value.re
}

fn complex_real_product(left: Complex64, right: f64) -> Complex64 {
    // Promote the right real operand to complex(real,+0), keeping all terms.
    // This band routine has no measured compiler/numerical qualification yet.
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

/// Y := ALPHA*A*X+BETA*Y for the original Hermitian band storage.
pub fn ZHBMV(
    UPLO: u8,
    N: i32,
    K: i32,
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
    let KPLUS1;
    let mut KX;
    let mut KY;
    let mut L;

    INFO = 0;
    if !LSAME(UPLO, b'U') && !LSAME(UPLO, b'L') {
        INFO = 1;
    } else if N < 0 {
        INFO = 2;
    } else if K < 0 {
        INFO = 3;
    } else if LDA < K.checked_add(1).ok_or(MatrixError::IntegerOverflow)? {
        INFO = 6;
    } else if INCX == 0 {
        INFO = 8;
    } else if INCY == 0 {
        INFO = 11;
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
        KPLUS1 = K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
        if INCX == 1 && INCY == 1 {
            source_do!(J, 1_i32, N, {
                TEMP1 = complex_product(ALPHA, vector_get(X, J, "X")?);
                TEMP2 = ZERO;
                L = KPLUS1.checked_sub(J).ok_or(MatrixError::IntegerOverflow)?;
                source_do!(
                    I,
                    1_i32.max(J.checked_sub(K).ok_or(MatrixError::IntegerOverflow)?),
                    J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                    {
                        let value = complex_sum(
                            vector_get(Y, I, "Y")?,
                            complex_product(
                                TEMP1,
                                matrix_get(
                                    A,
                                    L.checked_add(I).ok_or(MatrixError::IntegerOverflow)?,
                                    J,
                                    LDA,
                                )?,
                            ),
                        );
                        vector_set(Y, I, "Y", value)?;
                        TEMP2 = complex_sum(
                            TEMP2,
                            complex_product(
                                DCONJG(matrix_get(
                                    A,
                                    L.checked_add(I).ok_or(MatrixError::IntegerOverflow)?,
                                    J,
                                    LDA,
                                )?),
                                vector_get(X, I, "X")?,
                            ),
                        );
                    }
                );
                let value = complex_sum(
                    complex_sum(
                        vector_get(Y, J, "Y")?,
                        complex_real_product(TEMP1, DBLE(matrix_get(A, KPLUS1, J, LDA)?)),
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
                L = KPLUS1.checked_sub(J).ok_or(MatrixError::IntegerOverflow)?;
                source_do!(
                    I,
                    1_i32.max(J.checked_sub(K).ok_or(MatrixError::IntegerOverflow)?),
                    J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                    {
                        let value = complex_sum(
                            vector_get(Y, IY, "Y")?,
                            complex_product(
                                TEMP1,
                                matrix_get(
                                    A,
                                    L.checked_add(I).ok_or(MatrixError::IntegerOverflow)?,
                                    J,
                                    LDA,
                                )?,
                            ),
                        );
                        vector_set(Y, IY, "Y", value)?;
                        TEMP2 = complex_sum(
                            TEMP2,
                            complex_product(
                                DCONJG(matrix_get(
                                    A,
                                    L.checked_add(I).ok_or(MatrixError::IntegerOverflow)?,
                                    J,
                                    LDA,
                                )?),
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
                        complex_real_product(TEMP1, DBLE(matrix_get(A, KPLUS1, J, LDA)?)),
                    ),
                    complex_product(ALPHA, TEMP2),
                );
                vector_set(Y, JY, "Y", value)?;
                JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                JY = JY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                if J > K {
                    KX = KX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                    KY = KY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                }
            });
        }
    } else if INCX == 1 && INCY == 1 {
        source_do!(J, 1_i32, N, {
            TEMP1 = complex_product(ALPHA, vector_get(X, J, "X")?);
            TEMP2 = ZERO;
            let value = complex_sum(
                vector_get(Y, J, "Y")?,
                complex_real_product(TEMP1, DBLE(matrix_get(A, 1, J, LDA)?)),
            );
            vector_set(Y, J, "Y", value)?;
            L = 1_i32.checked_sub(J).ok_or(MatrixError::IntegerOverflow)?;
            source_do!(
                I,
                J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                N.min(J.checked_add(K).ok_or(MatrixError::IntegerOverflow)?),
                {
                    let value = complex_sum(
                        vector_get(Y, I, "Y")?,
                        complex_product(
                            TEMP1,
                            matrix_get(
                                A,
                                L.checked_add(I).ok_or(MatrixError::IntegerOverflow)?,
                                J,
                                LDA,
                            )?,
                        ),
                    );
                    vector_set(Y, I, "Y", value)?;
                    TEMP2 = complex_sum(
                        TEMP2,
                        complex_product(
                            DCONJG(matrix_get(
                                A,
                                L.checked_add(I).ok_or(MatrixError::IntegerOverflow)?,
                                J,
                                LDA,
                            )?),
                            vector_get(X, I, "X")?,
                        ),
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
                complex_real_product(TEMP1, DBLE(matrix_get(A, 1, J, LDA)?)),
            );
            vector_set(Y, JY, "Y", value)?;
            L = 1_i32.checked_sub(J).ok_or(MatrixError::IntegerOverflow)?;
            IX = JX;
            IY = JY;
            source_do!(
                I,
                J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                N.min(J.checked_add(K).ok_or(MatrixError::IntegerOverflow)?),
                {
                    IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                    IY = IY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
                    let value = complex_sum(
                        vector_get(Y, IY, "Y")?,
                        complex_product(
                            TEMP1,
                            matrix_get(
                                A,
                                L.checked_add(I).ok_or(MatrixError::IntegerOverflow)?,
                                J,
                                LDA,
                            )?,
                        ),
                    );
                    vector_set(Y, IY, "Y", value)?;
                    TEMP2 = complex_sum(
                        TEMP2,
                        complex_product(
                            DCONJG(matrix_get(
                                A,
                                L.checked_add(I).ok_or(MatrixError::IntegerOverflow)?,
                                J,
                                LDA,
                            )?),
                            vector_get(X, IX, "X")?,
                        ),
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

    fn bits(value: Complex64) -> [u64; 2] {
        [value.re.to_bits(), value.im.to_bits()]
    }

    fn poison() -> Complex64 {
        Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0042),
            im: f64::from_bits(0xfff8_0000_0000_0024),
        }
    }

    fn band_index(UPLO: u8, K: usize, LDA: usize, I: usize, J: usize) -> usize {
        J * LDA + if UPLO == b'U' { K + I - J } else { I - J }
    }

    #[test]
    fn argument_priority_and_k_plus_one_precede_quick_returns() {
        for (UPLO, N, K, LDA, INCX, INCY, INFO) in [
            (b'?', -1, -1, 0, 0, 0, 1),
            (b'U', -1, -1, 0, 0, 0, 2),
            (b'U', 0, -1, 0, 0, 0, 3),
            (b'L', 0, 1, 1, 0, 0, 6),
            (b'U', 0, 0, 1, 0, 0, 8),
            (b'L', 0, 0, 1, 1, 0, 11),
        ] {
            assert_eq!(
                ZHBMV(UPLO, N, K, ZERO, &[], LDA, &[], INCX, ONE, &mut [], INCY),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZHBMV ", INFO)
                })
            );
        }
        assert_eq!(
            ZHBMV(
                b'U',
                0,
                i32::MAX,
                ZERO,
                &[],
                i32::MAX,
                &[],
                1,
                ONE,
                &mut [],
                1
            ),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(
            ZHBMV(b'?', 0, i32::MAX, ZERO, &[], 0, &[], 0, ONE, &mut [], 0),
            Err(MatrixError::Xerbla {
                event: XERBLA(b"ZHBMV ", 1)
            })
        );
    }

    #[test]
    fn global_quicks_preserve_band_and_vector_canaries() {
        for UPLO in *b"Ul" {
            let mut Y = [poison()];
            let old = bits(Y[0]);
            ZHBMV(
                UPLO,
                0,
                i32::MAX - 1,
                poison(),
                &[],
                i32::MAX,
                &[],
                i32::MIN,
                poison(),
                &mut Y,
                i32::MAX,
            )
            .unwrap();
            assert_eq!(bits(Y[0]), old);
            ZHBMV(
                UPLO,
                i32::MAX,
                0,
                Complex64 { re: -0.0, im: 0.0 },
                &[],
                1,
                &[],
                i32::MIN,
                Complex64 { re: 1.0, im: -0.0 },
                &mut Y,
                i32::MAX,
            )
            .unwrap();
            assert_eq!(bits(Y[0]), old);
        }
    }

    #[test]
    fn alpha_zero_negative_beta_stores_skip_unused_band_and_x() {
        for UPLO in *b"UL" {
            let mut Y = [poison(); 7];
            ZHBMV(
                UPLO,
                3,
                i32::MAX - 1,
                ZERO,
                &[],
                i32::MAX,
                &[],
                1,
                Complex64 { re: -0.0, im: -0.0 },
                &mut Y,
                -2,
            )
            .unwrap();
            for (position, value) in Y.into_iter().enumerate() {
                assert_eq!(
                    bits(value),
                    if matches!(position, 0 | 2 | 4) {
                        bits(ZERO)
                    } else {
                        bits(poison())
                    }
                );
            }
        }
    }

    #[test]
    fn band_windows_and_moving_starts_keep_padding_and_stride_holes() {
        let input = [
            Complex64 { re: 1.0, im: 1.0 },
            Complex64 { re: 2.0, im: -1.0 },
            Complex64 { re: -1.0, im: 0.5 },
        ];
        for UPLO in *b"UL" {
            for K in [0_i32, 1, 4] {
                let LDA = K + 3;
                let mut A = vec![poison(); 3 * LDA as usize + 2];
                for (J, diagonal) in [2.0, 3.0, 4.0].into_iter().enumerate() {
                    A[band_index(UPLO, K as usize, LDA as usize, J, J)].re = diagonal;
                }
                if K != 0 {
                    if UPLO == b'U' {
                        A[band_index(UPLO, K as usize, LDA as usize, 0, 1)] =
                            Complex64 { re: 1.0, im: 2.0 };
                        A[band_index(UPLO, K as usize, LDA as usize, 1, 2)] =
                            Complex64 { re: -1.0, im: 1.0 };
                        if K > 1 {
                            A[band_index(UPLO, K as usize, LDA as usize, 0, 2)] = ZERO;
                        }
                    } else {
                        A[band_index(UPLO, K as usize, LDA as usize, 1, 0)] =
                            Complex64 { re: 1.0, im: -2.0 };
                        A[band_index(UPLO, K as usize, LDA as usize, 2, 1)] =
                            Complex64 { re: -1.0, im: -1.0 };
                        if K > 1 {
                            A[band_index(UPLO, K as usize, LDA as usize, 2, 0)] = ZERO;
                        }
                    }
                }
                let old_A: Vec<_> = A.iter().copied().map(bits).collect();
                for (INCX, INCY, xp, yp) in [
                    (1, 1, [0, 1, 2], [0, 1, 2]),
                    (2, 3, [0, 2, 4], [0, 3, 6]),
                    (-2, -3, [4, 2, 0], [6, 3, 0]),
                    (3, -2, [0, 3, 6], [4, 2, 0]),
                ] {
                    let mut X = vec![poison(); 9];
                    for (position, value) in xp.into_iter().zip(input) {
                        X[position] = value;
                    }
                    let old_X: Vec<_> = X.iter().copied().map(bits).collect();
                    let mut Y = vec![poison(); 9];
                    ZHBMV(UPLO, 3, K, ONE, &A, LDA, &X, INCX, ZERO, &mut Y, INCY).unwrap();
                    let expected = if K == 0 {
                        [
                            Complex64 { re: 2.0, im: 2.0 },
                            Complex64 { re: 6.0, im: -3.0 },
                            Complex64 { re: -4.0, im: 2.0 },
                        ]
                    } else {
                        [
                            Complex64 { re: 6.0, im: 5.0 },
                            Complex64 { re: 9.5, im: -5.5 },
                            Complex64 { re: -7.0, im: 1.0 },
                        ]
                    };
                    for (position, value) in Y.into_iter().enumerate() {
                        let wanted = yp
                            .iter()
                            .position(|&p| p == position)
                            .map_or_else(poison, |logical| expected[logical]);
                        assert_eq!(bits(value), bits(wanted));
                    }
                    assert_eq!(A.iter().copied().map(bits).collect::<Vec<_>>(), old_A);
                    assert_eq!(X.iter().copied().map(bits).collect::<Vec<_>>(), old_X);
                }
            }
        }
    }

    #[test]
    fn diagonal_dble_ignores_imaginary_special_words() {
        for UPLO in *b"UL" {
            for imaginary in [f64::from_bits(0x7ff0_0000_0000_0051), f64::INFINITY] {
                let A = [Complex64 {
                    re: 2.0,
                    im: imaginary,
                }];
                let mut Y = [poison()];
                ZHBMV(UPLO, 1, 0, ONE, &A, 1, &[ONE], 1, ZERO, &mut Y, 1).unwrap();
                assert_eq!(bits(Y[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
                assert_eq!(A[0].im.to_bits(), imaginary.to_bits());
            }
        }
    }

    #[test]
    fn reached_short_storage_retains_scaling_and_diagonal_prefix() {
        for UPLO in *b"UL" {
            let mut Y = [ONE, Complex64 { re: 2.0, im: 0.0 }];
            assert_eq!(
                ZHBMV(
                    UPLO,
                    2,
                    0,
                    ONE,
                    &[],
                    1,
                    &[ONE, ONE],
                    1,
                    Complex64 { re: 2.0, im: 0.0 },
                    &mut Y,
                    1
                ),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required: 1,
                    actual: 0
                })
            );
            assert_eq!(
                Y.map(bits),
                [
                    bits(Complex64 { re: 2.0, im: 0.0 }),
                    bits(Complex64 { re: 4.0, im: 0.0 })
                ]
            );
            let A = [Complex64 { re: 2.0, im: 0.0 }, ONE];
            let mut Y = [ZERO; 2];
            assert_eq!(
                ZHBMV(UPLO, 2, 0, ONE, &A, 1, &[ONE], 1, ONE, &mut Y, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(
                Y.map(bits),
                [bits(Complex64 { re: 2.0, im: 0.0 }), bits(ZERO)]
            );
        }
        let mut Y = [ZERO; 2];
        let A = [
            poison(),
            Complex64 {
                re: 2.0,
                im: f64::NAN,
            },
        ];
        assert_eq!(
            ZHBMV(b'U', 2, 1, ONE, &A, 2, &[ONE, ONE], 1, ONE, &mut Y, 1),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 3,
                actual: 2
            })
        );
        assert_eq!(
            Y.map(bits),
            [bits(Complex64 { re: 2.0, im: 0.0 }), bits(ZERO)]
        );
        let mut Y = [ZERO; 2];
        assert_eq!(
            ZHBMV(b'L', 2, 1, ONE, &A[1..], 2, &[ONE, ONE], 1, ONE, &mut Y, 1),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(
            Y.map(bits),
            [bits(Complex64 { re: 2.0, im: 0.0 }), bits(ZERO)]
        );
    }

    #[test]
    fn reached_starts_and_final_stride_updates_keep_prior_stores() {
        for UPLO in *b"UL" {
            for (INCX, INCY) in [(i32::MIN, 1), (1, i32::MIN)] {
                let mut Y = [poison(); 2];
                assert_eq!(
                    ZHBMV(UPLO, 2, 0, ZERO, &[], 1, &[], INCX, ZERO, &mut Y, INCY),
                    Err(MatrixError::IntegerOverflow)
                );
                assert_eq!(Y.map(bits), [bits(poison()); 2]);
            }
            let mut Y = [poison()];
            assert_eq!(
                ZHBMV(UPLO, 1, 0, ZERO, &[], 1, &[], 1, ZERO, &mut Y, i32::MAX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(bits(Y[0]), bits(ZERO));
            let mut Y = [ZERO];
            assert_eq!(
                ZHBMV(UPLO, 1, 0, ONE, &[ONE], 1, &[ONE], i32::MAX, ONE, &mut Y, 1),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(bits(Y[0]), bits(ONE));
            let mut Y = [poison()];
            ZHBMV(UPLO, 1, 0, ZERO, &[], 1, &[], i32::MAX, ZERO, &mut Y, 1).unwrap();
            assert_eq!(bits(Y[0]), bits(ZERO));
        }
    }

    #[test]
    fn diagonal_real_promotion_retains_infinite_zero_cross_terms() {
        let A = [Complex64 {
            re: 1.0,
            im: f64::from_bits(0x7ff0_0000_0000_0042),
        }];
        let X = [Complex64 {
            re: f64::INFINITY,
            im: 0.0,
        }];
        for UPLO in *b"UL" {
            let mut Y = [ZERO];
            ZHBMV(UPLO, 1, 0, ONE, &A, 1, &X, 1, ZERO, &mut Y, 1).unwrap();
            assert!(Y[0].re.is_nan());
            assert!(Y[0].im.is_nan());
        }
    }
}
