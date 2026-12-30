// Derived from Reference BLAS 3.7.0 BLAS/SRC/dsymv.f at QE7.6 LAPACK
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Original 9397 B, SHA256
// c8775181bd3e9b0df8f8feb2c0bd05975ee332d229ac1dc0a7088545e8317666.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Complete unregistered source candidate for the original DSYMV body.
//!
//! A/X are readonly and may overlap; mutable Y is disjoint and coefficients
//! are copied. Original INFO/global quicks precede KX/KY starts; starts precede
//! BETA scaling and the late ALPHA=ZERO return. All upper/lower unit/general
//! stride statements retain their operand grouping and reached access order.
//! Upper's final three-term sum remains distinct from lower's separate
//! diagonal store and final Y reload. There is no zero-X shortcut.
//!
//! Original DSYMV, ten arguments, eleven locals and real ONE/ZERO keep their
//! declaration spelling. Matrix/vector/start/error/source_do helpers are
//! Rust additions. Explicit source INTEGER32 arithmetic and post-final steps
//! are checked at their source point; completed Y stores survive errors.
//! No eager extent check, snapshot, unsafe, FFI, model or oracle call is used.
//! Original aliases outside the ordinary safe API, native type/Clippy/tests,
//! FP flags/traps, numerical profiles and ABI/configuration support remain
//! pending. This candidate is unregistered and grants no full-QE credit.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    reason = "Retain original arguments, locals, branches and statement/index order"
)]

#[cfg(test)]
use super::access::XERBLA;
use super::access::{
    LSAME, MatrixError, MatrixResult, RankStrides, a_get, advance, illegal, packed_get, source_add,
    source_do, source_sub, vector_get, vector_set, x_get,
};

// Only the band form has K, and only packed storage omits LDA.
macro_rules! symmetric_product {
    ($(#[$attr:meta])* pub fn $name:ident($side:ident,$n:ident,[$($k:ident)?],$alpha:ident,$a:ident,
        [$($ld:ident)?],$x:ident,$ix:ident,$beta:ident,$y:ident,$iy:ident) { $layout:expr }) => {
        $(#[$attr])*
        pub fn $name($side:u8,$n:i32,$($k:i32,)?$alpha:f64,$a:&[f64],$($ld:i32,)?
            $x:&[f64],$ix:i32,$beta:f64,$y:&mut [f64],$iy:i32) -> Result<(),MatrixError> {
            symmetric_mv($layout,$side,$n,$alpha,$a,$x,$ix,$beta,$y,$iy)
        }
    };
}
pub(super) use symmetric_product;

symmetric_product! {
/// Original Y := ALPHA*A*X+BETA*Y, reading only UPLO's real symmetric A.
/// Invalid arguments return the existing structured XERBLA event.
pub fn DSYMV(UPLO, N, [], ALPHA, A, [LDA], X, INCX, BETA, Y, INCY) { Symmetric::Dense(LDA) }
}

/// Storage changes row addressing and the positions of error arguments.
/// All three routines perform the same pair of symmetric updates.
#[derive(Clone, Copy)]
pub(super) enum Symmetric {
    Dense(i32),
    Band(i32, i32),
    Packed,
}

pub(super) fn symmetric_mv(
    layout: Symmetric,
    UPLO: u8,
    N: i32,
    ALPHA: f64,
    A: &[f64],
    X: &[f64],
    INCX: i32,
    BETA: f64,
    Y: &mut [f64],
    INCY: i32,
) -> MatrixResult {
    let upper = LSAME(UPLO, b'U');
    let (routine, x_arg) = match layout {
        Symmetric::Dense(_) => (b"DSYMV ", 7),
        Symmetric::Packed => (b"DSPMV ", 6),
        Symmetric::Band(..) => (b"DSBMV ", 8),
    };
    let INFO = if !upper && !LSAME(UPLO, b'L') {
        1
    } else if N < 0 {
        2
    } else {
        match layout {
            Symmetric::Dense(LDA) if LDA < 1.max(N) => 5,
            Symmetric::Band(K, _) if K < 0 => 3,
            Symmetric::Band(K, LDA) if LDA < source_add(K, 1)? => 6,
            _ if INCX == 0 => x_arg,
            _ if INCY == 0 => x_arg + 3,
            _ => 0,
        }
    };
    if INFO != 0 {
        return Err(illegal(routine, INFO));
    }
    if N == 0 || (ALPHA == 0.0 && BETA == 1.0) {
        return Ok(());
    }
    let strides = RankStrides::new(N, INCX, Some(INCY))?;
    let (mut KX, mut KY) = (strides.kx, strides.ky);
    if BETA != 1.0 {
        let mut IY = KY.unwrap_or(1);
        let mut I;
        source_do!(I, N, {
            let index = if INCY == 1 { I } else { IY };
            let value = if BETA == 0.0 {
                0.0
            } else {
                BETA * vector_get(Y, index, "Y")?
            };
            vector_set(Y, index, "Y", value)?;
            if INCY != 1 {
                IY = source_add(IY, INCY)?;
            }
        });
    }
    if ALPHA == 0.0 {
        return Ok(());
    }
    let (mut JX, mut JY) = (KX, KY);
    let mut KK = 1;
    let mut J;
    source_do!(J, N, {
        let jy = JY.unwrap_or(J);
        let TEMP1 = ALPHA * x_get(X, JX.unwrap_or(J))?;
        let mut TEMP2 = 0.0;
        let diagonal = || match layout {
            Symmetric::Dense(LDA) => a_get(A, J, J, LDA),
            Symmetric::Band(K, LDA) => a_get(A, if upper { source_add(K, 1)? } else { 1 }, J, LDA),
            Symmetric::Packed => packed_get(
                A,
                if upper {
                    source_sub(source_add(KK, J)?, 1)?
                } else {
                    KK
                },
            ),
        };
        // Lower storage updates Y(J) before the loop and reads it again
        // afterward. The upper path delays the entire three-term sum.
        if !upper {
            let value = vector_get(Y, jy, "Y")? + TEMP1 * diagonal()?;
            vector_set(Y, jy, "Y", value)?;
        }
        let (mut IX, mut IY) = if upper { (KX, KY) } else { (JX, JY) };
        let mut K = if matches!(layout, Symmetric::Packed) && strides.unit() {
            Some(if upper { KK } else { source_add(KK, 1)? })
        } else {
            None
        };
        let (first, last) = match layout {
            Symmetric::Packed if !strides.unit() => {
                if upper {
                    (KK, source_sub(source_add(KK, J)?, 2)?)
                } else {
                    (source_add(KK, 1)?, source_sub(source_add(KK, N)?, J)?)
                }
            }
            Symmetric::Band(k, _) if upper => (1.max(source_sub(J, k)?), source_sub(J, 1)?),
            Symmetric::Band(k, _) => (source_add(J, 1)?, N.min(source_add(J, k)?)),
            _ if upper => (1, source_sub(J, 1)?),
            _ => (source_add(J, 1)?, N),
        };
        let mut I;
        source_do!(I, first, last, {
            if !upper {
                strides.step(&mut IX, &mut IY)?;
            }
            let iy = IY.unwrap_or(I);
            let old = vector_get(Y, iy, "Y")?;
            let entry = match layout {
                Symmetric::Dense(LDA) => a_get(A, I, J, LDA)?,
                Symmetric::Band(k, LDA) => {
                    let L = source_sub(if upper { source_add(k, 1)? } else { 1 }, J)?;
                    a_get(A, source_add(L, I)?, J, LDA)?
                }
                Symmetric::Packed => packed_get(A, K.unwrap_or(I))?,
            };
            vector_set(Y, iy, "Y", old + TEMP1 * entry)?;
            TEMP2 += entry * x_get(X, IX.unwrap_or(I))?;
            if K.is_some() {
                K = advance(K, 1)?;
            }
            if upper {
                strides.step(&mut IX, &mut IY)?;
            }
        });
        let mut value = vector_get(Y, jy, "Y")?;
        if upper {
            value += TEMP1 * diagonal()?;
        }
        vector_set(Y, jy, "Y", value + ALPHA * TEMP2)?;
        strides.step(&mut JX, &mut JY)?;
        match layout {
            Symmetric::Packed => {
                // DSPMV adds the column length to KK after evaluating N-J+1.
                KK = source_add(
                    KK,
                    if upper {
                        J
                    } else {
                        source_add(source_sub(N, J)?, 1)?
                    },
                )?;
            }
            Symmetric::Band(k, _) if upper && J > k => strides.step(&mut KX, &mut KY)?,
            _ => {}
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poison() -> f64 {
        f64::from_bits(0x7ff0_0000_0000_0051)
    }

    #[test]
    fn argument_priority_precedes_every_quick_return() {
        for (UPLO, N, LDA, INCX, INCY, INFO) in [
            (b'?', -1, 0, 0, 0, 1),
            (b'U', -1, 0, 0, 0, 2),
            (b'U', 0, 0, 0, 0, 5),
            (b'L', 0, 1, 0, 0, 7),
            (b'L', 0, 1, 1, 0, 10),
        ] {
            assert_eq!(
                DSYMV(UPLO, N, 0.0, &[], LDA, &[], INCX, 1.0, &mut [], INCY),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"DSYMV ", INFO),
                })
            );
        }
    }

    #[test]
    fn global_quicks_preserve_raw_storage_and_skip_start_arithmetic() {
        for UPLO in *b"Ul" {
            let mut Y = [poison(), -0.0];
            let before = Y.map(f64::to_bits);
            DSYMV(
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
            assert_eq!(Y.map(f64::to_bits), before);
            DSYMV(
                UPLO,
                i32::MAX,
                -0.0,
                &[],
                i32::MAX,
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
    fn alpha_zero_scales_only_y_and_zero_beta_does_not_read_old_values() {
        for UPLO in *b"UL" {
            for (INCY, active) in [(1, [0, 1, 2]), (-2, [4, 2, 0])] {
                for (BETA, expected) in [(-0.0, 0.0_f64), (-2.0, -6.0_f64)] {
                    let mut Y = [poison(); 7];
                    if BETA != 0.0 {
                        for i in active {
                            Y[i] = 3.0;
                        }
                    }
                    DSYMV(UPLO, 3, 0.0, &[], 3, &[], 2, BETA, &mut Y, INCY).unwrap();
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

    #[test]
    fn upper_lower_unit_and_signed_general_strides_preserve_guards() {
        for UPLO in *b"Ul" {
            let mut A = [poison(); 7];
            A[0] = 2.0;
            A[4] = 3.0;
            A[if UPLO == b'U' { 3 } else { 1 }] = 1.0;
            let before_A = A.map(f64::to_bits);
            for (INCX, INCY) in [(1_i32, 1_i32), (-2, 3), (2, -1), (-2, -3), (1, 2), (2, 1)] {
                let positions_X = if INCX > 0 {
                    [0, INCX as usize]
                } else {
                    [INCX.unsigned_abs() as usize, 0]
                };
                let positions_Y = if INCY > 0 {
                    [0, INCY as usize]
                } else {
                    [INCY.unsigned_abs() as usize, 0]
                };
                let mut X = [poison(); 5];
                X[positions_X[0]] = 1.0;
                X[positions_X[1]] = 2.0;
                let before_X = X.map(f64::to_bits);
                for (ALPHA, BETA, expected) in [(1.0, 0.0, [4.0, 7.0]), (2.0, -1.0, [5.0, 11.0])] {
                    let mut Y = [poison(); 7];
                    if BETA != 0.0 {
                        for i in positions_Y {
                            Y[i] = 3.0;
                        }
                    }
                    DSYMV(UPLO, 2, ALPHA, &A, 3, &X, INCX, BETA, &mut Y, INCY).unwrap();
                    for (i, wanted) in positions_Y.into_iter().zip(expected) {
                        assert_eq!(Y[i], wanted);
                    }
                    for (i, value) in Y.into_iter().enumerate() {
                        if !positions_Y.contains(&i) {
                            assert_eq!(value.to_bits(), poison().to_bits());
                        }
                    }
                    assert_eq!(A.map(f64::to_bits), before_A);
                    assert_eq!(X.map(f64::to_bits), before_X);
                }
            }
        }
    }

    #[test]
    fn readonly_a_and_x_may_share_storage() {
        let AX = [2.0, 1.0, 1.0, 3.0];
        let before = AX.map(f64::to_bits);
        for UPLO in *b"UL" {
            let mut Y = [poison(); 2];
            DSYMV(UPLO, 2, 1.0, &AX, 2, &AX[..2], 1, 0.0, &mut Y, 1).unwrap();
            assert_eq!(Y, [5.0, 5.0]);
            assert_eq!(AX.map(f64::to_bits), before);
        }
    }

    #[test]
    fn reached_storage_errors_keep_scaling_and_earlier_arithmetic_stores() {
        for UPLO in *b"UL" {
            let mut Y = [1.0, 2.0];
            assert_eq!(
                DSYMV(UPLO, 2, 1.0, &[], 2, &[1.0, 1.0], 1, 2.0, &mut Y, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required: 1,
                    actual: 0
                })
            );
            assert_eq!(Y, [2.0, 4.0]);
        }
        let A = [2.0];
        let mut Y = [0.0; 2];
        assert_eq!(
            DSYMV(b'U', 2, 1.0, &A, 2, &[1.0], 1, 1.0, &mut Y, 1),
            Err(MatrixError::InsufficientStorage {
                array: "X",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(Y, [2.0, 0.0]);
        let mut Y = [0.0; 2];
        assert_eq!(
            DSYMV(b'L', 2, 1.0, &A, 2, &[1.0, 1.0], 1, 1.0, &mut Y, 1),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(Y, [2.0, 0.0]);
    }

    #[test]
    fn reached_start_and_final_stride_errors_preserve_source_prefixes() {
        for UPLO in *b"UL" {
            for (INCX, INCY) in [(i32::MIN, 1), (1, i32::MIN)] {
                let mut Y = [poison(); 2];
                assert_eq!(
                    DSYMV(UPLO, 2, 0.0, &[], 2, &[], INCX, 0.0, &mut Y, INCY),
                    Err(MatrixError::IntegerOverflow)
                );
                assert_eq!(Y.map(f64::to_bits), [poison().to_bits(); 2]);
            }
            let mut Y = [poison()];
            assert_eq!(
                DSYMV(UPLO, 1, 0.0, &[], 1, &[], 1, 0.0, &mut Y, i32::MAX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(Y[0].to_bits(), 0.0_f64.to_bits());
            let mut Y = [0.0];
            assert_eq!(
                DSYMV(UPLO, 1, 1.0, &[2.0], 1, &[1.0], i32::MAX, 1.0, &mut Y, 1),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(Y[0], 2.0);
            let mut Y = [poison()];
            DSYMV(UPLO, 1, 0.0, &[], 1, &[], i32::MAX, 0.0, &mut Y, 1).unwrap();
            assert_eq!(Y[0].to_bits(), 0.0_f64.to_bits());
            let mut Y = [0.0];
            assert_eq!(
                DSYMV(UPLO, 1, 1.0, &[2.0], 1, &[1.0], 1, 1.0, &mut Y, i32::MAX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(Y[0], 2.0);
        }
    }

    #[test]
    fn zero_x_does_not_skip_matrix_products_and_x_read_priority() {
        for UPLO in *b"UL" {
            for (INCX, INCY) in [(1, 1), (-2, 3)] {
                let mut Y = [poison(); 3];
                DSYMV(
                    UPLO,
                    1,
                    1.0,
                    &[f64::INFINITY],
                    1,
                    &[0.0],
                    INCX,
                    0.0,
                    &mut Y,
                    INCY,
                )
                .unwrap();
                assert!(Y[0].is_nan());
                assert_eq!(Y[1].to_bits(), poison().to_bits());
                assert_eq!(Y[2].to_bits(), poison().to_bits());
            }
            let mut Y = [poison()];
            assert_eq!(
                DSYMV(UPLO, 1, 1.0, &[], 1, &[], 1, 1.0, &mut Y, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 1,
                    actual: 0
                })
            );
            assert_eq!(Y[0].to_bits(), poison().to_bits());
        }
    }

    #[test]
    fn source_do_empty_and_post_final_integer_values_are_preserved() {
        fn last_step(updates: &mut usize) -> Result<(), MatrixError> {
            let mut I;
            source_do!(I, i32::MAX, i32::MAX, {
                *updates += 1;
            });
            Ok(())
        }
        fn empty(updates: &mut usize) -> Result<(), MatrixError> {
            let mut I;
            source_do!(I, 1_i32, 0_i32, {
                *updates += 1;
            });
            assert_eq!(I, 1);
            Ok(())
        }
        let mut updates = 0;
        assert_eq!(last_step(&mut updates), Err(MatrixError::IntegerOverflow));
        assert_eq!(updates, 1);
        updates = 0;
        empty(&mut updates).unwrap();
        assert_eq!(updates, 0);
    }
}
