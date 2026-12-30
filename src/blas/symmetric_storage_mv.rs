// Derived from Reference BLAS 3.7.0 BLAS/SRC/dspmv.f and dsbmv.f at
// QE7.6 external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Complete unregistered source candidates for original DSPMV and DSBMV.
//!
//! AP/A and X are readonly and may overlap; mutable Y is disjoint. Original
//! names, INFO priority, quicks, starts, scaling and late ALPHA return remain
//! at their source points. Packed KK expressions, band window endpoints and
//! moving upper KX/KY updates retain their original INTEGER32 grouping.
//! Original real products/sums are used directly: no conjugation, projection,
//! complex promotion, zero-X shortcut, eager extent check or matrix snapshot.
//! Reached storage/integer errors retain all completed source stores. Helpers
//! and source_do are Rust additions; no unsafe, FFI or legacy delegation.
//! Type checking, tests, compiler/FP behavior, numerical profiles and native
//! ABI/configuration validation remain pending; no full-QE credit is claimed.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    reason = "Retain original names, branches and statement/index order"
)]

use super::access::MatrixError;
#[cfg(test)]
use super::access::XERBLA;
#[cfg(test)]
use super::access::source_do;
use super::symmetric_mv::{Symmetric, symmetric_mv, symmetric_product};

symmetric_product! {
/// Original packed symmetric Y := ALPHA*A*X+BETA*Y.
/// AP contains UPLO's columns consecutively; only reached entries are checked.
pub fn DSPMV(UPLO, N, [], ALPHA, AP, [], X, INCX, BETA, Y, INCY) { Symmetric::Packed }
}

symmetric_product! {
/// Original symmetric band Y := ALPHA*A*X+BETA*Y.
/// A is column-major with UPLO's band in the first K+1 rows of LDA.
pub fn DSBMV(UPLO, N, [K], ALPHA, A, [LDA], X, INCX, BETA, Y, INCY) { Symmetric::Band(K, LDA) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poison() -> f64 {
        f64::from_bits(0x7ff0_0000_0000_0051)
    }

    fn positions(increment: i32, count: usize) -> Vec<usize> {
        let step = increment.unsigned_abs() as usize;
        (0..count)
            .map(|i| {
                if increment > 0 {
                    i * step
                } else {
                    (count - 1 - i) * step
                }
            })
            .collect()
    }

    #[test]
    fn packed_info_priority_precedes_quicks_and_start_math() {
        for (UPLO, N, INCX, INCY, INFO) in [
            (b'?', -1, 0, 0, 1),
            (b'U', -1, 0, 0, 2),
            (b'U', 0, 0, 0, 6),
            (b'L', 0, 1, 0, 9),
        ] {
            assert_eq!(
                DSPMV(UPLO, N, 0.0, &[], &[], INCX, 1.0, &mut [], INCY),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"DSPMV ", INFO)
                })
            );
        }
    }

    #[test]
    fn band_info_priority_reaches_k_plus_one_before_quick() {
        for (UPLO, N, K, LDA, INCX, INCY, INFO) in [
            (b'?', -1, -1, 0, 0, 0, 1),
            (b'U', -1, -1, 0, 0, 0, 2),
            (b'U', 0, -1, 0, 0, 0, 3),
            (b'L', 0, 0, 0, 0, 0, 6),
            (b'L', 0, 0, 1, 0, 0, 8),
            (b'L', 0, 0, 1, 1, 0, 11),
            (b'?', 0, i32::MAX, i32::MAX, 1, 1, 1),
        ] {
            assert_eq!(
                DSBMV(UPLO, N, K, 0.0, &[], LDA, &[], INCX, 1.0, &mut [], INCY),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"DSBMV ", INFO)
                })
            );
        }
        assert_eq!(
            DSBMV(
                b'U',
                0,
                i32::MAX,
                0.0,
                &[],
                i32::MAX,
                &[],
                1,
                1.0,
                &mut [],
                1
            ),
            Err(MatrixError::IntegerOverflow)
        );
        DSBMV(
            b'L',
            0,
            i32::MAX - 1,
            poison(),
            &[],
            i32::MAX,
            &[],
            i32::MIN,
            poison(),
            &mut [],
            i32::MAX,
        )
        .unwrap();
    }

    #[test]
    fn global_quicks_leave_all_raw_storage_and_skip_starts() {
        for UPLO in *b"Ul" {
            let mut Y = [poison(), -0.0];
            let before = Y.map(f64::to_bits);
            DSPMV(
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
            DSPMV(
                UPLO,
                i32::MAX,
                -0.0,
                &[],
                &[],
                i32::MIN,
                1.0,
                &mut Y,
                i32::MAX,
            )
            .unwrap();
            DSBMV(
                UPLO,
                0,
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
            DSBMV(
                UPLO,
                i32::MAX,
                0,
                -0.0,
                &[],
                1,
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
    fn alpha_zero_beta_scaling_does_not_read_matrix_or_x_or_zero_beta_y() {
        for packed in [true, false] {
            for UPLO in *b"UL" {
                for INCY in [1, -2] {
                    for (BETA, expected) in [(-0.0, 0.0_f64), (-2.0, -6.0_f64)] {
                        let active = positions(INCY, 3);
                        let mut Y = [poison(); 7];
                        if BETA != 0.0 {
                            for &p in &active {
                                Y[p] = 3.0;
                            }
                        }
                        if packed {
                            DSPMV(UPLO, 3, 0.0, &[], &[], 2, BETA, &mut Y, INCY).unwrap();
                        } else {
                            DSBMV(UPLO, 3, 2, 0.0, &[], 3, &[], 2, BETA, &mut Y, INCY).unwrap();
                        }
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
    }

    #[test]
    fn packed_upper_lower_and_signed_strides_preserve_guards() {
        for UPLO in *b"Ul" {
            let AP = [2.0, 1.0, 3.0, poison()];
            let before_AP = AP.map(f64::to_bits);
            for (INCX, INCY) in [(1, 1), (-2, 3), (2, -1), (-2, -3), (1, 2), (2, 1)] {
                let px = positions(INCX, 2);
                let py = positions(INCY, 2);
                let mut X = [poison(); 5];
                X[px[0]] = 1.0;
                X[px[1]] = 2.0;
                let before_X = X.map(f64::to_bits);
                for (ALPHA, BETA, expected) in [(1.0, 0.0, [4.0, 7.0]), (2.0, -1.0, [5.0, 11.0])] {
                    let mut Y = [poison(); 7];
                    if BETA != 0.0 {
                        for &p in &py {
                            Y[p] = 3.0;
                        }
                    }
                    DSPMV(UPLO, 2, ALPHA, &AP, &X, INCX, BETA, &mut Y, INCY).unwrap();
                    for (&p, value) in py.iter().zip(expected) {
                        assert_eq!(Y[p], value);
                    }
                    for (i, value) in Y.into_iter().enumerate() {
                        if !py.contains(&i) {
                            assert_eq!(value.to_bits(), poison().to_bits());
                        }
                    }
                    assert_eq!(AP.map(f64::to_bits), before_AP);
                    assert_eq!(X.map(f64::to_bits), before_X);
                }
            }
        }
    }

    #[test]
    fn band_window_edges_moving_starts_and_unused_rows_are_preserved() {
        for UPLO in *b"Ul" {
            for (K, expected) in [
                (0_i32, [2.0, 6.0, 12.0, 20.0]),
                (1, [4.0, 10.0, 18.0, 23.0]),
                (3, [11.0, 14.0, 19.0, 26.0]),
                (5, [11.0, 14.0, 19.0, 26.0]),
            ] {
                let LDA = K + 3;
                let mut A = vec![poison(); LDA as usize * 4 + 2];
                // Literal dense fixture: diagonal2,3,4,5; all in-band offdiagonals1.
                for j in 0..4_i32 {
                    for i in 0..4_i32 {
                        if (i - j).abs() <= K
                            && ((UPLO == b'U' && i <= j) || (UPLO == b'l' && i >= j))
                        {
                            let row = if UPLO == b'U' { K + i - j } else { i - j };
                            A[(j * LDA + row) as usize] = if i == j {
                                [2.0, 3.0, 4.0, 5.0][i as usize]
                            } else {
                                1.0
                            };
                        }
                    }
                }
                let before_A: Vec<_> = A.iter().copied().map(f64::to_bits).collect();
                for (INCX, INCY) in [(1, 1), (-2, 3), (2, -1), (-2, -3), (1, 2), (2, 1)] {
                    let px = positions(INCX, 4);
                    let py = positions(INCY, 4);
                    let mut X = [poison(); 8];
                    for (&p, value) in px.iter().zip([1.0, 2.0, 3.0, 4.0]) {
                        X[p] = value;
                    }
                    let before_X = X.map(f64::to_bits);
                    let mut Y = [poison(); 12];
                    DSBMV(UPLO, 4, K, 1.0, &A, LDA, &X, INCX, 0.0, &mut Y, INCY).unwrap();
                    for (&p, value) in py.iter().zip(expected) {
                        assert_eq!(Y[p], value);
                    }
                    for (i, value) in Y.into_iter().enumerate() {
                        if !py.contains(&i) {
                            assert_eq!(value.to_bits(), poison().to_bits());
                        }
                    }
                    assert_eq!(
                        A.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
                        before_A
                    );
                    assert_eq!(X.map(f64::to_bits), before_X);
                }
            }
        }
    }

    #[test]
    fn readonly_storage_and_x_can_share_the_same_allocation() {
        for UPLO in *b"UL" {
            let AP = [2.0, 1.0, 3.0];
            let before_AP = AP.map(f64::to_bits);
            let mut Y = [poison(); 2];
            DSPMV(UPLO, 2, 1.0, &AP, &AP[..2], 1, 0.0, &mut Y, 1).unwrap();
            assert_eq!(Y, [5.0, 5.0]);
            assert_eq!(AP.map(f64::to_bits), before_AP);
            let AX = [2.0, 3.0];
            let before_AX = AX.map(f64::to_bits);
            DSBMV(UPLO, 2, 0, 1.0, &AX, 1, &AX, 1, 0.0, &mut Y, 1).unwrap();
            assert_eq!(Y, [4.0, 9.0]);
            assert_eq!(AX.map(f64::to_bits), before_AX);
        }
    }

    #[test]
    fn packed_reached_storage_failures_preserve_completed_y_stores() {
        for UPLO in *b"UL" {
            let mut Y = [1.0, 2.0];
            assert_eq!(
                DSPMV(UPLO, 2, 1.0, &[], &[1.0, 1.0], 1, 2.0, &mut Y, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "AP",
                    required: 1,
                    actual: 0
                })
            );
            assert_eq!(Y, [2.0, 4.0]);
            let mut Y = [0.0; 2];
            assert_eq!(
                DSPMV(UPLO, 2, 1.0, &[2.0, 1.0], &[1.0, 1.0], 1, 1.0, &mut Y, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "AP",
                    required: 3,
                    actual: 2
                })
            );
            assert_eq!(Y, if UPLO == b'U' { [3.0, 0.0] } else { [3.0, 1.0] });
        }
        let mut Y = [1.0];
        assert_eq!(
            DSPMV(b'U', 2, 1.0, &[], &[], 1, 2.0, &mut Y, 1),
            Err(MatrixError::InsufficientStorage {
                array: "Y",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(Y, [2.0]);
    }

    #[test]
    fn band_reached_storage_failures_preserve_completed_y_stores() {
        for UPLO in *b"UL" {
            let mut Y = [1.0, 2.0];
            assert_eq!(
                DSBMV(UPLO, 2, 1, 1.0, &[], 2, &[1.0, 1.0], 1, 2.0, &mut Y, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required: if UPLO == b'U' { 2 } else { 1 },
                    actual: 0
                })
            );
            assert_eq!(Y, [2.0, 4.0]);
            let A = if UPLO == b'U' {
                vec![poison(), 2.0, 1.0]
            } else {
                vec![2.0, 1.0]
            };
            let mut Y = [0.0; 2];
            assert_eq!(
                DSBMV(UPLO, 2, 1, 1.0, &A, 2, &[1.0, 1.0], 1, 1.0, &mut Y, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required: if UPLO == b'U' { 4 } else { 3 },
                    actual: A.len()
                })
            );
            assert_eq!(Y, if UPLO == b'U' { [3.0, 0.0] } else { [3.0, 1.0] });
        }
        let mut Y = [1.0];
        assert_eq!(
            DSBMV(b'U', 2, 0, 1.0, &[], 1, &[], 1, 2.0, &mut Y, 1),
            Err(MatrixError::InsufficientStorage {
                array: "Y",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(Y, [2.0]);
    }

    #[test]
    fn reached_start_and_final_stride_overflows_keep_source_prefixes() {
        for packed in [true, false] {
            for UPLO in *b"UL" {
                for (INCX, INCY) in [(i32::MIN, 1), (1, i32::MIN)] {
                    let mut Y = [poison(); 2];
                    let result = if packed {
                        DSPMV(UPLO, 2, 0.0, &[], &[], INCX, 0.0, &mut Y, INCY)
                    } else {
                        DSBMV(UPLO, 2, 0, 0.0, &[], 1, &[], INCX, 0.0, &mut Y, INCY)
                    };
                    assert_eq!(result, Err(MatrixError::IntegerOverflow));
                    assert_eq!(Y.map(f64::to_bits), [poison().to_bits(); 2]);
                }
                let mut Y = [poison()];
                let result = if packed {
                    DSPMV(UPLO, 1, 0.0, &[], &[], 1, 0.0, &mut Y, i32::MAX)
                } else {
                    DSBMV(UPLO, 1, 0, 0.0, &[], 1, &[], 1, 0.0, &mut Y, i32::MAX)
                };
                assert_eq!(result, Err(MatrixError::IntegerOverflow));
                assert_eq!(Y[0].to_bits(), 0.0_f64.to_bits());
                for (INCX, INCY) in [(i32::MAX, 1), (1, i32::MAX)] {
                    let mut Y = [0.0];
                    let result = if packed {
                        DSPMV(UPLO, 1, 1.0, &[2.0], &[1.0], INCX, 1.0, &mut Y, INCY)
                    } else {
                        DSBMV(UPLO, 1, 0, 1.0, &[2.0], 1, &[1.0], INCX, 1.0, &mut Y, INCY)
                    };
                    assert_eq!(result, Err(MatrixError::IntegerOverflow));
                    assert_eq!(Y, [2.0]);
                }
                let mut Y = [0.0];
                if packed {
                    DSPMV(UPLO, 1, 1.0, &[2.0], &[1.0], i32::MIN, 1.0, &mut Y, 1).unwrap();
                } else {
                    DSBMV(UPLO, 1, 0, 1.0, &[2.0], 1, &[1.0], i32::MIN, 1.0, &mut Y, 1).unwrap();
                }
                assert_eq!(Y, [2.0]);
            }
        }
    }

    #[test]
    fn zero_x_still_multiplies_infinity_and_x_is_read_before_matrix() {
        for packed in [true, false] {
            for UPLO in *b"UL" {
                let mut Y = [poison(), -0.0];
                if packed {
                    DSPMV(UPLO, 1, 1.0, &[f64::INFINITY], &[0.0], 1, 0.0, &mut Y, 1).unwrap();
                } else {
                    DSBMV(
                        UPLO,
                        1,
                        0,
                        1.0,
                        &[f64::INFINITY],
                        1,
                        &[0.0],
                        1,
                        0.0,
                        &mut Y,
                        1,
                    )
                    .unwrap();
                }
                assert!(Y[0].is_nan());
                assert_eq!(Y[1].to_bits(), (-0.0_f64).to_bits());
                let result = if packed {
                    DSPMV(UPLO, 1, 1.0, &[], &[], 1, 1.0, &mut Y, 1)
                } else {
                    DSBMV(UPLO, 1, 0, 1.0, &[], 1, &[], 1, 1.0, &mut Y, 1)
                };
                assert_eq!(
                    result,
                    Err(MatrixError::InsufficientStorage {
                        array: "X",
                        required: 1,
                        actual: 0
                    })
                );
            }
        }
    }

    #[test]
    fn upper_three_term_grouping_and_lower_y_reload_are_distinct() {
        let two53 = f64::from_bits(0x4340_0000_0000_0000);
        for UPLO in *b"UL" {
            for (INCX, INCY) in [(1, 1), (2, 3)] {
                let px = positions(INCX, 2);
                let py = positions(INCY, 2);
                let mut X = [poison(); 4];
                X[px[0]] = 1.0;
                X[px[1]] = 1.0;
                let mut Y = [poison(); 5];
                Y[py[0]] = 0.0;
                Y[py[1]] = 1.0;
                DSPMV(
                    UPLO,
                    2,
                    1.0,
                    &[0.0, -two53, two53],
                    &X,
                    INCX,
                    1.0,
                    &mut Y,
                    INCY,
                )
                .unwrap();
                assert_eq!(Y[py[0]], -two53);
                assert_eq!(
                    Y[py[1]].to_bits(),
                    if UPLO == b'U' {
                        0.0_f64.to_bits()
                    } else {
                        1.0_f64.to_bits()
                    }
                );
                Y[py[0]] = 0.0;
                Y[py[1]] = 1.0;
                let A = if UPLO == b'U' {
                    [poison(), 0.0, -two53, two53]
                } else {
                    [0.0, -two53, two53, poison()]
                };
                DSBMV(UPLO, 2, 1, 1.0, &A, 2, &X, INCX, 1.0, &mut Y, INCY).unwrap();
                assert_eq!(Y[py[0]], -two53);
                assert_eq!(
                    Y[py[1]].to_bits(),
                    if UPLO == b'U' {
                        0.0_f64.to_bits()
                    } else {
                        1.0_f64.to_bits()
                    }
                );
            }
        }
    }

    #[test]
    fn source_do_retains_empty_start_and_checked_terminal_step() {
        let mut visits = 0;
        let empty = (|| -> Result<(), MatrixError> {
            let mut I;
            source_do!(I, 5_i32, 4_i32, {
                visits += 1;
            });
            assert_eq!(I, 5);
            Ok(())
        })();
        assert_eq!(empty, Ok(()));
        assert_eq!(visits, 0);
        let terminal = (|| -> Result<(), MatrixError> {
            let mut J;
            source_do!(J, i32::MAX, i32::MAX, {});
            Ok(())
        })();
        assert_eq!(terminal, Err(MatrixError::IntegerOverflow));
    }
}
