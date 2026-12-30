// CHPR, CHPR2 added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS 3.7.0 BLAS/SRC/{zhpr,zhpr2}.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! ZHPR and ZHPR2 use the Hermitian rank updates with packed storage.
//! The packed cursor advances only after a column has been processed.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Retain original argument/local names, branches and statement order"
)]

use super::access::*;

use super::complex_hermitian_rank::{Rank, hermitian_update};

// Packed Hermitian rank one update with real ALPHA.
super::access::matrix_kernel! {
fn zhpr_kernel<R:Real>(UPLO, N, ALPHA:R, X, INCX, AP:out) [Complex<R>] {
    hermitian_update(UPLO, N, Rank::One(ALPHA), X, INCX, AP, None)
}
}

// Packed Hermitian rank two update retaining source TEMP/conjugation order.
super::access::matrix_kernel! {
fn zhpr2_kernel<R:Real>(UPLO, N, ALPHA, X, INCX, Y, INCY, AP:out) [Complex<R>] {
    hermitian_update(UPLO, N, Rank::Two { ALPHA, Y, INCY }, X, INCX, AP, None)
}
}

super::access::matrix_entries! {
    pub fn ZHPR(UPLO, N, ALPHA:f64, X, INCX, AP:out) { "zhpr.f", Complex64, zhpr_kernel }
    pub fn CHPR(UPLO, N, ALPHA:f32, X, INCX, AP:out) { "chpr.f", Complex32, zhpr_kernel }
    pub fn ZHPR2(UPLO, N, ALPHA, X, INCX, Y, INCY, AP:out) { "zhpr2.f", Complex64, zhpr2_kernel }
    pub fn CHPR2(UPLO, N, ALPHA, X, INCX, Y, INCY, AP:out) { "chpr2.f", Complex32, zhpr2_kernel }
}

#[cfg(test)]
mod tests {
    use super::{bit_pair as bits, *};

    #[test]
    fn argument_priority_precedes_quick_returns() {
        for (UPLO, N, INCX, INFO) in [(b'?', -1, 0, 1), (b'U', -1, 0, 2), (b'L', 0, 0, 5)] {
            match ZHPR(UPLO, N, 0.0, &[], INCX, &mut []) {
                Err(MatrixError::Xerbla { event }) => assert_eq!(event, XERBLA(b"ZHPR  ", INFO)),
                other => panic!("expected original ZHPR INFO={INFO}, got {other:?}"),
            }
        }
        for (UPLO, N, INCX, INCY, INFO) in [
            (b'?', -1, 0, 0, 1),
            (b'U', -1, 0, 0, 2),
            (b'L', 0, 0, 0, 5),
            (b'U', 0, 1, 0, 7),
        ] {
            match ZHPR2(UPLO, N, ZERO, &[], INCX, &[], INCY, &mut []) {
                Err(MatrixError::Xerbla { event }) => assert_eq!(event, XERBLA(b"ZHPR2 ", INFO)),
                other => panic!("expected original ZHPR2 INFO={INFO}, got {other:?}"),
            }
        }
    }

    #[test]
    fn quick_returns_skip_starts_packed_sizes_and_diagonal_projection() {
        let poison = Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0042),
            im: f64::from_bits(0xfff8_0000_0000_0024),
        };
        for UPLO in *b"Ul" {
            let mut AP = [poison];
            assert_eq!(ZHPR(UPLO, 0, f64::NAN, &[], i32::MIN, &mut AP), Ok(()));
            assert_eq!(ZHPR(UPLO, i32::MAX, -0.0, &[], i32::MIN, &mut AP), Ok(()));
            assert_eq!(
                ZHPR2(UPLO, 0, ONE, &[], i32::MIN, &[], i32::MAX, &mut AP),
                Ok(())
            );
            assert_eq!(
                ZHPR2(
                    UPLO,
                    i32::MAX,
                    Complex64 { re: -0.0, im: -0.0 },
                    &[],
                    i32::MIN,
                    &[],
                    i32::MAX,
                    &mut AP
                ),
                Ok(())
            );
            assert_eq!(bits(AP[0]), bits(poison));
        }
    }

    #[test]
    fn zero_columns_project_only_packed_diagonals_and_keep_tail() {
        let poison = Complex64 {
            re: f64::from_bits(0xfff0_0000_0000_0042),
            im: f64::NEG_INFINITY,
        };
        for UPLO in *b"UL" {
            for INCX in [1, -2] {
                let X = if INCX == 1 {
                    vec![ZERO; 3]
                } else {
                    vec![ZERO, poison, ZERO, poison, ZERO]
                };
                let diagonals = if UPLO == b'U' { [0, 2, 5] } else { [0, 3, 5] };
                let mut AP = [poison; 8];
                ZHPR(UPLO, 3, f64::NAN, &X, INCX, &mut AP).unwrap();
                for (index, value) in AP.into_iter().enumerate() {
                    if diagonals.contains(&index) {
                        assert_eq!(value.re.to_bits(), poison.re.to_bits());
                        assert_eq!(value.im.to_bits(), 0);
                    } else {
                        assert_eq!(bits(value), bits(poison));
                    }
                }
                let mut AP = [poison; 8];
                ZHPR2(UPLO, 3, poison, &X, INCX, &X, INCX, &mut AP).unwrap();
                for (index, value) in AP.into_iter().enumerate() {
                    if diagonals.contains(&index) {
                        assert_eq!(value.re.to_bits(), poison.re.to_bits());
                        assert_eq!(value.im.to_bits(), 0);
                    } else {
                        assert_eq!(bits(value), bits(poison));
                    }
                }
            }
        }
    }

    #[test]
    fn rank_one_packed_order_negative_strides_and_real_alpha() {
        let poison = Complex64 {
            re: f64::NAN,
            im: f64::INFINITY,
        };
        let x0 = Complex64 { re: 1.0, im: 2.0 };
        let x1 = Complex64 { re: 3.0, im: -1.0 };
        for (UPLO, expected) in [
            (b'U', Complex64 { re: 2.0, im: 14.0 }),
            (b'l', Complex64 { re: 2.0, im: -14.0 }),
        ] {
            for (X, INCX) in [(vec![x0, x1], 1), (vec![x1, poison, x0], -2)] {
                let mut AP = [
                    Complex64 {
                        re: 1.0,
                        im: f64::NAN,
                    },
                    ZERO,
                    Complex64 {
                        re: 2.0,
                        im: f64::NAN,
                    },
                    poison,
                ];
                ZHPR(UPLO, 2, 2.0, &X, INCX, &mut AP).unwrap();
                assert_eq!(bits(AP[0]), bits(Complex64 { re: 11.0, im: 0.0 }));
                assert_eq!(bits(AP[1]), bits(expected));
                assert_eq!(bits(AP[2]), bits(Complex64 { re: 22.0, im: 0.0 }));
                assert_eq!(bits(AP[3]), bits(poison));
            }
        }
    }

    #[test]
    fn rank_two_keeps_conjugation_and_mixed_stride_packing() {
        let poison = Complex64 {
            re: f64::NAN,
            im: f64::NEG_INFINITY,
        };
        let alpha = Complex64 { re: 1.0, im: 1.0 };
        let x1 = Complex64 { re: 2.0, im: 0.0 };
        for (UPLO, expected) in [
            (b'u', Complex64 { re: 3.0, im: -1.0 }),
            (b'L', Complex64 { re: 3.0, im: 1.0 }),
        ] {
            for (X, INCX, Y, INCY) in [
                (vec![ONE, x1], 1, vec![ONE, ONE], 1),
                (vec![x1, poison, ONE], -2, vec![ONE, poison, poison, ONE], 3),
            ] {
                let mut AP = [ZERO, ZERO, ZERO, poison];
                ZHPR2(UPLO, 2, alpha, &X, INCX, &Y, INCY, &mut AP).unwrap();
                assert_eq!(bits(AP[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
                assert_eq!(bits(AP[1]), bits(expected));
                assert_eq!(bits(AP[2]), bits(Complex64 { re: 4.0, im: 0.0 }));
                assert_eq!(bits(AP[3]), bits(poison));
            }
        }
    }

    #[test]
    fn reached_short_storage_preserves_completed_packed_stores() {
        for UPLO in *b"UL" {
            let mut AP = [ZERO; 2];
            assert_eq!(
                ZHPR(UPLO, 2, 1.0, &[ONE, ONE], 1, &mut AP),
                Err(MatrixError::InsufficientStorage {
                    array: "AP",
                    required: 3,
                    actual: 2
                })
            );
            assert_eq!(AP, [ONE; 2]);
            let mut AP = [ZERO; 2];
            assert_eq!(
                ZHPR2(UPLO, 2, ONE, &[ONE, ONE], 1, &[ONE, ONE], 1, &mut AP),
                Err(MatrixError::InsufficientStorage {
                    array: "AP",
                    required: 3,
                    actual: 2
                })
            );
            assert_eq!(AP, [Complex64 { re: 2.0, im: 0.0 }; 2]);
            let mut AP = [ZERO; 3];
            assert_eq!(
                ZHPR(UPLO, 2, 1.0, &[ONE], 1, &mut AP),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(AP, [ONE, ZERO, ZERO]);
            let mut AP = [ZERO; 3];
            assert_eq!(
                ZHPR2(UPLO, 2, ONE, &[ONE], 1, &[ONE, ONE], 1, &mut AP),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(AP, [Complex64 { re: 2.0, im: 0.0 }, ZERO, ZERO]);
        }
    }

    #[test]
    fn reached_negative_starts_and_final_stride_updates_keep_prefix() {
        for UPLO in *b"UL" {
            let mut AP = [ZERO];
            assert_eq!(
                ZHPR(UPLO, 1, 1.0, &[ONE], i32::MAX, &mut AP),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(AP, [ONE]);
            let mut AP = [ZERO];
            assert_eq!(
                ZHPR2(UPLO, 1, ONE, &[ONE], i32::MAX, &[ONE], 1, &mut AP),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(AP, [Complex64 { re: 2.0, im: 0.0 }]);
            let mut AP = [ZERO];
            assert_eq!(
                ZHPR(UPLO, 2, 1.0, &[], i32::MIN, &mut AP),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(AP, [ZERO]);
            assert_eq!(
                ZHPR2(UPLO, 2, ONE, &[], 1, &[], i32::MIN, &mut AP),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(AP, [ZERO]);
            assert_eq!(ZHPR(UPLO, 1, 1.0, &[ONE], i32::MIN, &mut AP), Ok(()));
            assert_eq!(AP, [ONE]);
            let mut AP = [ZERO];
            assert_eq!(
                ZHPR2(UPLO, 1, ONE, &[ONE], i32::MIN, &[ONE], 1, &mut AP),
                Ok(())
            );
            assert_eq!(AP, [Complex64 { re: 2.0, im: 0.0 }]);
        }
    }

    #[test]
    fn real_alpha_promotion_preserves_infinite_input_nan_propagation() {
        // Same mixed-product defect diagnosed in the unpacked HER cases.
        // Fixed original ZHPR IR also retains ALPHA's complex zero terms.
        let poison = Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0042),
            im: f64::from_bits(0xfff8_0000_0000_0024),
        };
        let infinite = Complex64 {
            re: f64::NEG_INFINITY,
            im: 0.0,
        };
        for UPLO in *b"UL" {
            for (X, INCX) in [(vec![infinite, ONE], 1), (vec![ONE, poison, infinite], -2)] {
                let mut AP = [
                    Complex64 {
                        re: 2.0,
                        im: f64::NAN,
                    },
                    ZERO,
                    Complex64 {
                        re: 2.0,
                        im: f64::NAN,
                    },
                    poison,
                ];
                ZHPR(UPLO, 2, 1.0, &X, INCX, &mut AP).unwrap();
                assert!(AP[0].re.is_nan());
                assert_eq!(AP[0].im.to_bits(), 0);
                assert_eq!(bits(AP[2]), bits(Complex64 { re: 3.0, im: 0.0 }));
                assert_eq!(bits(AP[3]), bits(poison));
            }
        }
    }
}
