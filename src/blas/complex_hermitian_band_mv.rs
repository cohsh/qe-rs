// CHBMV added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS3.7.0 BLAS/SRC/zhbmv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! ZHBMV uses the original band windows and moving vector starts.
//! Only the real part of each stored diagonal enters the product.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Retain original names, branches and reached statement/index order"
)]

use super::access::*;
use super::symmetric_mv::{Symmetric, symmetric_mv, symmetric_product};

symmetric_product! {
    pub fn ZHBMV(UPLO, N, [K], ALPHA:Complex64, A, [LDA], X, INCX, BETA, Y, INCY) { Symmetric::Band(K, LDA) }
}

symmetric_product! {
    pub fn CHBMV(UPLO, N, [K], ALPHA:Complex32, A, [LDA], X, INCX, BETA, Y, INCY) { Symmetric::Band(K, LDA) }
}

#[cfg(test)]
mod tests {
    use super::{component_bits as bits, poison_rank as poison, *};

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
