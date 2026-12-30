// CHEMV added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS 3.7.0 BLAS/SRC/zhemv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Original9580B SHA256705c2bb5564a7936b6189454dac6ecc47d2c3ba6a7c9c3ca7b292ec6eb6c180a.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! ZHEMV for a column-major Hermitian matrix and strided vectors.
//! Only the selected triangle and the real part of its diagonal are read.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Retain original arguments, locals, branches and statement/index order"
)]

use super::access::*;
use super::symmetric_mv::{Symmetric, symmetric_mv, symmetric_product};

symmetric_product! {
    pub fn ZHEMV(UPLO, N, [], ALPHA:Complex64, A, [LDA], X, INCX, BETA, Y, INCY) { Symmetric::Dense(LDA) }
}

symmetric_product! {
    pub fn CHEMV(UPLO, N, [], ALPHA:Complex32, A, [LDA], X, INCX, BETA, Y, INCY) { Symmetric::Dense(LDA) }
}

#[cfg(test)]
mod tests {
    use super::{component_bits as raw, poison_mv as poison, *};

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
