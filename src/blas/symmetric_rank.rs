// Derived from Reference BLAS 3.7.0 BLAS/SRC/{dsyr,dsyr2}.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Complete unregistered source candidates for DSYR and DSYR2.
//!
//! A is column major and disjoint from readonly X/Y; readonly X/Y may overlap
//! and ALPHA is copied. Original INFO priority, global quicks, zero-column
//! skips, four source paths, operand grouping and reached storage order are
//! retained. Real symmetric diagonals use the same real assignments as the
//! rest of the selected triangle; there is no conjugation or projection.
//!
//! Explicit source INTEGER32 expressions and each DO/stride post-final step
//! are checked where reached. Completed A stores survive subsequent errors.
//! Option<i32> retains the definedness of original locals not assigned in
//! unit-stride branches. Private storage/start/error/source_do helpers and
//! source_assigned are additional Rust names, not extra BLAS procedures.
//! Native type/Clippy/tests, numerical comparison, flags/traps, Fortran ABI,
//! non-ASCII character sets and configurations remain pending. No eager
//! extent checks, snapshots, unsafe, FFI or reference delegates are used.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    reason = "Retain original declarations, branches, operands and statement order"
)]

use super::access::{
    MatrixError, MatrixResult, RankStrides, advance, illegal, rank_check, rank_next, rank2_active,
    source_add, source_do, source_sub, update_element, vector_get, x_get,
};

/// Original real symmetric rank-one update, with reached safe API errors.
pub fn DSYR(
    UPLO: u8,
    N: i32,
    ALPHA: f64,
    X: &[f64],
    INCX: i32,
    A: &mut [f64],
    LDA: i32,
) -> Result<(), MatrixError> {
    symmetric_update(UPLO, N, ALPHA, X, INCX, None, A, Some(LDA))
}

/// Original real symmetric rank-two update. X/Y may share readonly storage.
pub fn DSYR2(
    UPLO: u8,
    N: i32,
    ALPHA: f64,
    X: &[f64],
    INCX: i32,
    Y: &[f64],
    INCY: i32,
    A: &mut [f64],
    LDA: i32,
) -> Result<(), MatrixError> {
    symmetric_update(UPLO, N, ALPHA, X, INCX, Some((Y, INCY)), A, Some(LDA))
}

/// Dense and packed real rank updates have the same operand order, including
/// the diagonal. A packed nonunit path computes both K bounds before storing.
pub(super) fn symmetric_update(
    UPLO: u8,
    N: i32,
    ALPHA: f64,
    X: &[f64],
    INCX: i32,
    second: Option<(&[f64], i32)>,
    A: &mut [f64],
    LDA: Option<i32>,
) -> MatrixResult {
    let INCY = second.map(|(_, step)| step);
    let (upper, INFO) = rank_check(UPLO, N, INCX, INCY, LDA);
    if INFO != 0 {
        let routine = match (LDA, INCY) {
            (Some(_), None) => b"DSYR  ",
            (Some(_), Some(_)) => b"DSYR2 ",
            (None, None) => b"DSPR  ",
            (None, Some(_)) => b"DSPR2 ",
        };
        return Err(illegal(routine, INFO));
    }
    if N == 0 || ALPHA == 0.0 {
        return Ok(());
    }
    let strides = RankStrides::new(N, INCX, INCY)?;
    let (KX, KY) = (strides.kx, strides.ky);
    let (mut JX, mut JY) = (KX, KY);
    let mut KK = LDA.is_none().then_some(1);
    let mut J;
    source_do!(J, N, {
        let (jx, jy) = (JX.unwrap_or(J), JY.unwrap_or(J));
        let active = match second {
            Some((Y, _)) => rank2_active(X, jx, Y, jy)?,
            None => x_get(X, jx)? != 0.0,
        };
        if active {
            let (TEMP1, TEMP2) = if let Some((Y, _)) = second {
                (
                    ALPHA * vector_get(Y, jy, "Y")?,
                    Some((Y, ALPHA * x_get(X, jx)?)),
                )
            } else {
                (ALPHA * x_get(X, jx)?, None)
            };
            let (mut IX, mut IY) = if upper { (KX, KY) } else { (JX, JY) };
            let mut K = if strides.unit() { KK } else { None };
            let (first, last) = match (KK, strides.unit(), upper) {
                (Some(base), false, true) => (base, source_sub(source_add(base, J)?, 1)?),
                (Some(base), false, false) => (base, source_sub(source_add(base, N)?, J)?),
                (_, _, true) => (1, J),
                (_, _, false) => (J, N),
            };
            let mut I;
            source_do!(I, first, last, {
                update_element(A, LDA, K.unwrap_or(I), J, |old| {
                    let value = old + x_get(X, IX.unwrap_or(I))? * TEMP1;
                    if let Some((Y, coefficient)) = TEMP2 {
                        Ok(value + vector_get(Y, IY.unwrap_or(I), "Y")? * coefficient)
                    } else {
                        Ok(value)
                    }
                })?;
                if K.is_some() {
                    K = advance(K, 1)?;
                }
                strides.step(&mut IX, &mut IY)?;
            });
        }
        strides.step(&mut JX, &mut JY)?;
        if let Some(base) = KK {
            KK = Some(rank_next(base, J, N, upper)?);
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poison() -> f64 {
        f64::from_bits(0x7ff8_0000_0000_0042)
    }

    #[test]
    fn argument_priority_precedes_global_quick_returns() {
        for (UPLO, N, INCX, LDA, INFO) in [
            (b'?', -1, 0, 0, 1),
            (b'U', -1, 0, 0, 2),
            (b'U', 0, 0, 0, 5),
            (b'L', 0, 1, 0, 7),
        ] {
            assert_eq!(
                DSYR(UPLO, N, 0.0, &[], INCX, &mut [], LDA),
                Err(illegal(b"DSYR  ", INFO))
            );
        }
        for (UPLO, N, INCX, INCY, LDA, INFO) in [
            (b'?', -1, 0, 0, 0, 1),
            (b'U', -1, 0, 0, 0, 2),
            (b'U', 0, 0, 0, 0, 5),
            (b'L', 0, 1, 0, 0, 7),
            (b'L', 0, 1, 1, 0, 9),
        ] {
            assert_eq!(
                DSYR2(UPLO, N, 0.0, &[], INCX, &[], INCY, &mut [], LDA),
                Err(illegal(b"DSYR2 ", INFO))
            );
        }
    }

    #[test]
    fn global_quicks_preserve_raw_words_and_skip_start_arithmetic() {
        for UPLO in *b"Ul" {
            let mut A = [poison(), -0.0];
            let before = A.map(f64::to_bits);
            DSYR(UPLO, 0, poison(), &[], i32::MIN, &mut A, 1).unwrap();
            DSYR(UPLO, i32::MAX, -0.0, &[], i32::MIN, &mut A, i32::MAX).unwrap();
            DSYR2(UPLO, 0, poison(), &[], i32::MIN, &[], i32::MAX, &mut A, 1).unwrap();
            DSYR2(
                UPLO,
                i32::MAX,
                -0.0,
                &[],
                i32::MIN,
                &[],
                i32::MIN,
                &mut A,
                i32::MAX,
            )
            .unwrap();
            assert_eq!(A.map(f64::to_bits), before);
        }
    }

    #[test]
    fn rank_one_all_triangle_and_stride_paths_keep_guards() {
        for UPLO in *b"Ul" {
            for INCX in [1_i32, 2, 3, -1, -2, -3] {
                let positions = if INCX > 0 {
                    [0, INCX as usize]
                } else {
                    [INCX.unsigned_abs() as usize, 0]
                };
                let mut X = [poison(); 5];
                X[positions[0]] = 1.0;
                X[positions[1]] = 2.0;
                let before = X.map(f64::to_bits);
                let selected = if UPLO == b'U' { [0, 3, 4] } else { [0, 1, 4] };
                let mut A = [poison(); 7];
                for i in selected {
                    A[i] = 3.0;
                }
                DSYR(UPLO, 2, 2.0, &X, INCX, &mut A, 3).unwrap();
                for (i, expected) in selected.into_iter().zip([5.0, 7.0, 11.0]) {
                    assert_eq!(A[i], expected);
                }
                for (i, value) in A.into_iter().enumerate() {
                    if !selected.contains(&i) {
                        assert_eq!(value.to_bits(), poison().to_bits());
                    }
                }
                assert_eq!(X.map(f64::to_bits), before);
            }
        }
    }

    #[test]
    fn rank_two_all_triangle_and_mixed_stride_paths_keep_guards() {
        for UPLO in *b"UL" {
            for (INCX, INCY) in [(1_i32, 1_i32), (-2, 3), (2, -1), (-2, -3), (1, 2), (2, 1)] {
                let px = if INCX > 0 {
                    [0, INCX as usize]
                } else {
                    [INCX.unsigned_abs() as usize, 0]
                };
                let py = if INCY > 0 {
                    [0, INCY as usize]
                } else {
                    [INCY.unsigned_abs() as usize, 0]
                };
                let mut X = [poison(); 5];
                let mut Y = [poison(); 5];
                X[px[0]] = 1.0;
                X[px[1]] = 2.0;
                Y[py[0]] = 3.0;
                Y[py[1]] = 4.0;
                let before_X = X.map(f64::to_bits);
                let before_Y = Y.map(f64::to_bits);
                let selected = if UPLO == b'U' { [0, 3, 4] } else { [0, 1, 4] };
                let mut A = [poison(); 7];
                for i in selected {
                    A[i] = 3.0;
                }
                DSYR2(UPLO, 2, 2.0, &X, INCX, &Y, INCY, &mut A, 3).unwrap();
                for (i, expected) in selected.into_iter().zip([15.0, 23.0, 35.0]) {
                    assert_eq!(A[i], expected);
                }
                for (i, value) in A.into_iter().enumerate() {
                    if !selected.contains(&i) {
                        assert_eq!(value.to_bits(), poison().to_bits());
                    }
                }
                assert_eq!(X.map(f64::to_bits), before_X);
                assert_eq!(Y.map(f64::to_bits), before_Y);
            }
        }
    }

    #[test]
    fn zero_columns_skip_even_diagonal_storage_but_one_nonzero_reaches_arithmetic() {
        for UPLO in *b"UL" {
            for INCX in [1_i32, -2, 3] {
                let positions = if INCX > 0 {
                    [0, INCX as usize]
                } else {
                    [INCX.unsigned_abs() as usize, 0]
                };
                let mut X = [poison(); 4];
                X[positions[0]] = 0.0;
                X[positions[1]] = -0.0;
                DSYR(UPLO, 2, f64::INFINITY, &X, INCX, &mut [], 2).unwrap();
            }
            for (INCX, INCY) in [(1_i32, 1_i32), (-2, 3)] {
                DSYR2(
                    UPLO,
                    2,
                    f64::INFINITY,
                    &[0.0; 4],
                    INCX,
                    &[-0.0; 4],
                    INCY,
                    &mut [],
                    2,
                )
                .unwrap();
            }
            let mut A = [2.0];
            DSYR2(UPLO, 1, f64::INFINITY, &[0.0], 1, &[1.0], 1, &mut A, 1).unwrap();
            assert!(A[0].is_nan());
        }
    }

    #[test]
    fn readonly_vectors_may_overlap_without_snapshotting() {
        let XY = [1.0, 2.0, 3.0];
        let before = XY.map(f64::to_bits);
        for UPLO in *b"UL" {
            let selected = if UPLO == b'U' { [0, 2, 3] } else { [0, 1, 3] };
            let mut A = [poison(); 4];
            for i in selected {
                A[i] = 0.0;
            }
            DSYR2(UPLO, 2, 1.0, &XY[..2], 1, &XY[1..], 1, &mut A, 2).unwrap();
            for (i, expected) in selected.into_iter().zip([4.0, 7.0, 12.0]) {
                assert_eq!(A[i], expected);
            }
            assert_eq!(XY.map(f64::to_bits), before);
        }
    }

    #[test]
    fn reached_errors_preserve_prior_stores_and_operand_read_order() {
        for UPLO in *b"UL" {
            let required = if UPLO == b'U' { 3 } else { 2 };
            let mut A = [0.0];
            assert_eq!(
                DSYR(UPLO, 2, 1.0, &[1.0, 2.0], 1, &mut A, 2),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required,
                    actual: 1
                })
            );
            assert_eq!(A[0], 1.0);
            let mut A = [0.0];
            assert_eq!(
                DSYR2(UPLO, 2, 1.0, &[1.0, 2.0], 1, &[3.0, 4.0], 1, &mut A, 2),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required,
                    actual: 1
                })
            );
            assert_eq!(A[0], 6.0);
            let mut A = [0.0; 4];
            assert_eq!(
                DSYR2(UPLO, 2, 1.0, &[1.0, 2.0], 1, &[3.0], 1, &mut A, 2),
                Err(MatrixError::InsufficientStorage {
                    array: "Y",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(A[0], 6.0);
            let mut A = [poison()];
            assert_eq!(
                DSYR2(UPLO, 1, 1.0, &[1.0], 1, &[], 1, &mut A, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "Y",
                    required: 1,
                    actual: 0
                })
            );
            assert_eq!(A[0].to_bits(), poison().to_bits());
        }
    }

    #[test]
    fn reached_start_and_post_store_stride_errors_keep_prefixes() {
        for UPLO in *b"UL" {
            let mut A = [poison()];
            assert_eq!(
                DSYR(UPLO, 2, 1.0, &[], i32::MIN, &mut A, 2),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(
                DSYR2(UPLO, 2, 1.0, &[], i32::MIN, &[], i32::MIN, &mut A, 2),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(A[0].to_bits(), poison().to_bits());
            let mut A = [0.0];
            assert_eq!(
                DSYR(UPLO, 1, 1.0, &[2.0], i32::MAX, &mut A, 1),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(A[0], 4.0);
            for (INCX, INCY) in [(i32::MAX, 1), (1, i32::MAX)] {
                let mut A = [0.0];
                assert_eq!(
                    DSYR2(UPLO, 1, 1.0, &[2.0], INCX, &[3.0], INCY, &mut A, 1),
                    Err(MatrixError::IntegerOverflow)
                );
                assert_eq!(A[0], 12.0);
            }
            let mut A = [poison()];
            assert_eq!(
                DSYR(UPLO, 1, 1.0, &[-0.0], i32::MAX, &mut A, 1),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(A[0].to_bits(), poison().to_bits());
        }
    }

    #[test]
    fn source_do_empty_and_post_final_values_are_checked() {
        fn empty() -> Result<(), MatrixError> {
            let mut I;
            let mut visits = 0;
            source_do!(I, 1_i32, 0_i32, {
                visits += 1;
            });
            assert_eq!(I, 1);
            assert_eq!(visits, 0);
            Ok(())
        }
        fn final_step(stores: &mut usize) -> Result<(), MatrixError> {
            let mut J;
            source_do!(J, i32::MAX, i32::MAX, {
                *stores += 1;
            });
            Ok(())
        }
        empty().unwrap();
        let mut stores = 0;
        assert_eq!(final_step(&mut stores), Err(MatrixError::IntegerOverflow));
        assert_eq!(stores, 1);
    }
}
