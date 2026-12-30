// SSPR, SSPR2 added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS3.7.0 BLAS/SRC/{dspr,dspr2}.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Single and double precision packed symmetric rank-one and rank-two updates.
//!
//! The dense and packed entries share vector traversal and arithmetic.
//! A zero column skips all its packed elements. The checked packed offsets
//! retain the source order, including post-loop increments.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Retain original arguments, locals, branch and statement order"
)]

#[cfg(test)]
use super::access::MatrixError;
use super::access::Real;
#[cfg(test)]
use super::access::XERBLA;
use super::symmetric_rank::symmetric_update;

// AP := ALPHA*X*X**T+AP in original upper/lower packed-column order.
super::access::matrix_kernel! {
fn dspr_kernel<R:Real>(UPLO, N, ALPHA, X, INCX, AP:out) [R] {
    symmetric_update(UPLO, N, ALPHA, X, INCX, None, AP, None)
}
}

// AP := ALPHA*X*Y**T+ALPHA*Y*X**T+AP, preserving each left-associated store.
super::access::matrix_kernel! {
fn dspr2_kernel<R:Real>(UPLO, N, ALPHA, X, INCX, Y, INCY, AP:out) [R] {
    symmetric_update(UPLO, N, ALPHA, X, INCX, Some((Y, INCY)), AP, None)
}
}

super::access::matrix_entries! {
    pub fn DSPR(UPLO, N, ALPHA, X, INCX, AP:out) { "dspr.f", f64, dspr_kernel }
    pub fn SSPR(UPLO, N, ALPHA, X, INCX, AP:out) { "sspr.f", f32, dspr_kernel }
    pub fn DSPR2(UPLO, N, ALPHA, X, INCX, Y, INCY, AP:out) { "dspr2.f", f64, dspr2_kernel }
    pub fn SSPR2(UPLO, N, ALPHA, X, INCX, Y, INCY, AP:out) { "sspr2.f", f32, dspr2_kernel }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poison() -> f64 {
        f64::from_bits(0x7ff0_0000_0000_0051)
    }

    #[test]
    fn original_argument_priority_precedes_quick_returns() {
        for (UPLO, N, INCX, INFO) in [(b'?', -1, 0, 1), (b'U', -1, 0, 2), (b'L', 0, 0, 5)] {
            assert_eq!(
                DSPR(UPLO, N, 0.0, &[], INCX, &mut []),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"DSPR  ", INFO)
                })
            );
        }
        for (UPLO, N, INCX, INCY, INFO) in [
            (b'?', -1, 0, 0, 1),
            (b'U', -1, 0, 0, 2),
            (b'L', 0, 0, 0, 5),
            (b'U', 0, 1, 0, 7),
        ] {
            assert_eq!(
                DSPR2(UPLO, N, 0.0, &[], INCX, &[], INCY, &mut []),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"DSPR2 ", INFO)
                })
            );
        }
    }

    #[test]
    fn global_quicks_skip_starts_and_any_packed_size() {
        for UPLO in *b"Ul" {
            let mut AP = [poison(), -0.0];
            let before = AP.map(f64::to_bits);
            DSPR(UPLO, 0, poison(), &[], i32::MIN, &mut AP).unwrap();
            DSPR(UPLO, i32::MAX, -0.0, &[], i32::MIN, &mut AP).unwrap();
            DSPR2(UPLO, 0, poison(), &[], i32::MIN, &[], i32::MAX, &mut AP).unwrap();
            DSPR2(UPLO, i32::MAX, -0.0, &[], i32::MIN, &[], i32::MAX, &mut AP).unwrap();
            assert_eq!(AP.map(f64::to_bits), before);
        }
    }

    #[test]
    fn zero_columns_skip_every_packed_word_without_diagonal_projection() {
        for UPLO in *b"UL" {
            for ALPHA in [f64::INFINITY, poison()] {
                DSPR(UPLO, 3, ALPHA, &[0.0, -0.0, 0.0], 1, &mut []).unwrap();
                DSPR2(
                    UPLO,
                    3,
                    ALPHA,
                    &[0.0, -0.0, 0.0],
                    1,
                    &[-0.0, 0.0, -0.0],
                    1,
                    &mut [],
                )
                .unwrap();
                let X = [0.0, poison(), -0.0, poison(), 0.0];
                let Y = [-0.0, poison(), 0.0, poison(), -0.0];
                let mut AP = [poison(), -0.0];
                let before = AP.map(f64::to_bits);
                DSPR(UPLO, 3, ALPHA, &X, -2, &mut AP).unwrap();
                DSPR2(UPLO, 3, ALPHA, &X, -2, &Y, 2, &mut AP).unwrap();
                assert_eq!(AP.map(f64::to_bits), before);
            }
        }
    }

    #[test]
    fn rank_one_packed_order_all_stride_paths_and_tail_are_preserved() {
        for (UPLO, expected) in [
            (b'U', [12.0, 24.0, 38.0, 46.0, 62.0, 78.0]),
            (b'L', [12.0, 24.0, 36.0, 48.0, 62.0, 78.0]),
        ] {
            for (X, INCX) in [
                (vec![1.0, 2.0, 3.0], 1),
                (vec![1.0, poison(), 2.0, poison(), 3.0], 2),
                (vec![3.0, poison(), 2.0, poison(), 1.0], -2),
            ] {
                let input: Vec<_> = X.iter().copied().map(f64::to_bits).collect();
                let mut AP = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, poison()];
                DSPR(UPLO, 3, 2.0, &X, INCX, &mut AP).unwrap();
                assert_eq!(AP[..6], expected);
                assert_eq!(AP[6].to_bits(), poison().to_bits());
                assert_eq!(
                    X.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
                    input
                );
            }
        }
    }

    #[test]
    fn rank_two_mixed_strides_and_readonly_overlap_keep_packed_order() {
        for (UPLO, expected) in [
            (b'U', [18.0, 33.0, 50.0, 58.0, 77.0, 96.0]),
            (b'L', [18.0, 33.0, 48.0, 60.0, 77.0, 96.0]),
        ] {
            for (X, INCX, Y, INCY) in [
                (vec![1.0, 2.0, 3.0], 1, vec![4.0, 5.0, 6.0], 1),
                (
                    vec![3.0, poison(), 2.0, poison(), 1.0],
                    -2,
                    vec![4.0, poison(), poison(), 5.0, poison(), poison(), 6.0],
                    3,
                ),
                (
                    vec![1.0, poison(), 2.0, poison(), 3.0],
                    2,
                    vec![6.0, 5.0, 4.0],
                    -1,
                ),
            ] {
                let mut AP = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, poison()];
                DSPR2(UPLO, 3, 1.0, &X, INCX, &Y, INCY, &mut AP).unwrap();
                assert_eq!(AP[..6], expected);
                assert_eq!(AP[6].to_bits(), poison().to_bits());
            }
            let input = [1.0, 2.0, 3.0, 4.0];
            let mut AP = [0.0; 6];
            DSPR2(UPLO, 3, 1.0, &input[..3], 1, &input[1..], 1, &mut AP).unwrap();
            let overlap = if UPLO == b'U' {
                [4.0, 7.0, 12.0, 10.0, 17.0, 24.0]
            } else {
                [4.0, 7.0, 10.0, 12.0, 17.0, 24.0]
            };
            assert_eq!(AP, overlap);
        }
    }

    #[test]
    fn reached_short_packed_storage_retains_exact_prior_store_prefix() {
        for (UPLO, rank1, rank2) in [
            (b'U', [1.0, 2.0, 4.0, 3.0], [8.0, 13.0, 20.0, 18.0]),
            (b'L', [1.0, 2.0, 3.0, 4.0], [8.0, 13.0, 18.0, 20.0]),
        ] {
            let mut AP = [0.0; 4];
            assert_eq!(
                DSPR(UPLO, 3, 1.0, &[1.0, 2.0, 3.0], 1, &mut AP),
                Err(MatrixError::InsufficientStorage {
                    array: "AP",
                    required: 5,
                    actual: 4
                })
            );
            assert_eq!(AP, rank1);
            let mut AP = [0.0; 4];
            assert_eq!(
                DSPR2(
                    UPLO,
                    3,
                    1.0,
                    &[1.0, 2.0, 3.0],
                    1,
                    &[4.0, 5.0, 6.0],
                    1,
                    &mut AP
                ),
                Err(MatrixError::InsufficientStorage {
                    array: "AP",
                    required: 5,
                    actual: 4
                })
            );
            assert_eq!(AP, rank2);
        }
    }

    #[test]
    fn reached_short_vectors_keep_triangle_specific_completed_updates() {
        for (UPLO, expected1, expected2) in [
            (
                b'U',
                [1.0, 2.0, 4.0, 0.0, 0.0, 0.0],
                [8.0, 13.0, 20.0, 0.0, 0.0, 0.0],
            ),
            (
                b'L',
                [1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
                [8.0, 13.0, 0.0, 0.0, 0.0, 0.0],
            ),
        ] {
            let mut AP = [0.0; 6];
            assert_eq!(
                DSPR(UPLO, 3, 1.0, &[1.0, 2.0], 1, &mut AP),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 3,
                    actual: 2
                })
            );
            assert_eq!(AP, expected1);
            let mut AP = [0.0; 6];
            assert_eq!(
                DSPR2(UPLO, 3, 1.0, &[1.0, 2.0, 3.0], 1, &[4.0, 5.0], 1, &mut AP),
                Err(MatrixError::InsufficientStorage {
                    array: "Y",
                    required: 3,
                    actual: 2
                })
            );
            assert_eq!(AP, expected2);
        }
    }

    #[test]
    fn source_start_and_final_stride_overflow_are_checked_when_reached() {
        for UPLO in *b"UL" {
            assert_eq!(
                DSPR(UPLO, 2, 1.0, &[], i32::MIN, &mut []),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(
                DSPR2(UPLO, 2, 1.0, &[], i32::MIN, &[], 1, &mut []),
                Err(MatrixError::IntegerOverflow)
            );
            let mut AP = [2.0];
            assert_eq!(
                DSPR(UPLO, 1, 1.0, &[1.0], i32::MAX, &mut AP),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(AP, [3.0]);
            let mut AP = [3.0];
            assert_eq!(
                DSPR2(UPLO, 1, 1.0, &[1.0], 1, &[2.0], i32::MAX, &mut AP),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(AP, [7.0]);
            let mut AP = [2.0];
            DSPR(UPLO, 1, 1.0, &[1.0], i32::MAX - 1, &mut AP).unwrap();
            assert_eq!(AP, [3.0]);
            let mut AP = [3.0];
            DSPR2(UPLO, 1, 1.0, &[1.0], i32::MIN, &[2.0], 1, &mut AP).unwrap();
            assert_eq!(AP, [7.0]);
        }
    }

    #[test]
    fn skipped_columns_still_reach_original_packed_progression_order() {
        assert_eq!(
            DSPR(b'U', i32::MAX, 1.0, &[0.0], 1, &mut []),
            Err(MatrixError::InsufficientStorage {
                array: "X",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(
            DSPR(b'L', i32::MAX, 1.0, &[0.0], 1, &mut []),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(
            DSPR2(b'U', i32::MAX, 1.0, &[0.0], 1, &[0.0], 1, &mut []),
            Err(MatrixError::InsufficientStorage {
                array: "X",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(
            DSPR2(b'L', i32::MAX, 1.0, &[0.0], 1, &[0.0], 1, &mut []),
            Err(MatrixError::IntegerOverflow)
        );
    }

    #[test]
    fn upper_zero_columns_need_no_packed_product_and_lower_keeps_intermediate_overflow() {
        let X = vec![0.0; 65535];
        DSPR(b'U', 65535, 1.0, &X, 1, &mut []).unwrap();
        DSPR2(b'U', 65535, 1.0, &X, 1, &X, 1, &mut []).unwrap();
        assert_eq!(
            DSPR(b'L', 65535, 1.0, &X, 1, &mut []),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(
            DSPR2(b'L', 65535, 1.0, &X, 1, &X, 1, &mut []),
            Err(MatrixError::IntegerOverflow)
        );
    }

    #[test]
    fn zero_rows_do_not_become_an_extra_source_shortcut() {
        let mut AP = [poison(), 0.0, 0.0];
        let first = AP[0].to_bits();
        DSPR(b'U', 2, f64::INFINITY, &[0.0, 1.0], 1, &mut AP).unwrap();
        assert_eq!(AP[0].to_bits(), first);
        assert!(AP[1].is_nan());
        assert_eq!(AP[2], f64::INFINITY);
        let mut AP = [0.0];
        DSPR2(b'U', 1, f64::INFINITY, &[0.0], 1, &[1.0], 1, &mut AP).unwrap();
        assert!(AP[0].is_nan());
    }

    #[test]
    fn source_product_grouping_and_left_associated_rank_two_sums_remain() {
        let tiny = f64::from_bits(0x3ca0_0000_0000_0000);
        let huge = f64::from_bits(0x4340_0000_0000_0000);
        let alpha = f64::from_bits(0x0010_0000_0000_0000);
        for (UPLO, X) in [(b'U', [tiny, huge]), (b'L', [huge, tiny])] {
            let mut AP = [0.0; 3];
            DSPR(UPLO, 2, alpha, &X, 1, &mut AP).unwrap();
            assert_eq!(AP[1].to_bits(), 0x0010_0000_0000_0000);
        }
        for UPLO in *b"UL" {
            for INCX in [1, 2] {
                let mut AP = [1.0];
                DSPR2(
                    UPLO,
                    1,
                    f64::from_bits(0x3c90_0000_0000_0000),
                    &[1.0],
                    INCX,
                    &[2.0],
                    1,
                    &mut AP,
                )
                .unwrap();
                assert_eq!(AP[0].to_bits(), 1.0_f64.to_bits());
            }
        }
    }
}
