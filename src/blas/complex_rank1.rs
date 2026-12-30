// CGERU, CGERC added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS 3.7.0 BLAS/SRC/{zgeru,zgerc}.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! ZGERU and ZGERC share the strided column update. ZGERC conjugates
//! only Y. A zero Y component skips the corresponding matrix column.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Retain original arguments, declarations, branches and index order"
)]

use super::access::a_get as matrix_get;
use super::access::a_set as matrix_set;
use super::access::*;

// Original unconjugated rank-one update, retaining both stride branches.
super::access::matrix_kernel! {
fn zgeru_kernel<R:Real>(M, N, ALPHA, X, INCX, Y, INCY, A:out, LDA) [Complex<R>] {
    rank_one(false, M, N, ALPHA, X, INCX, Y, INCY, A, LDA)
}
}

// Original rank-one update with only Y conjugated, in source operand order.
super::access::matrix_kernel! {
fn zgerc_kernel<R:Real>(M, N, ALPHA, X, INCX, Y, INCY, A:out, LDA) [Complex<R>] {
    rank_one(true, M, N, ALPHA, X, INCX, Y, INCY, A, LDA)
}
}

fn rank_one<R: Real>(
    conjugate: bool,
    M: i32,
    N: i32,
    ALPHA: Complex<R>,
    X: &[Complex<R>],
    INCX: i32,
    Y: &[Complex<R>],
    INCY: i32,
    A: &mut [Complex<R>],
    LDA: i32,
) -> Result<(), MatrixError> {
    let zero = Complex::<R>::default();
    let op = |y| if conjugate { DCONJG(y) } else { y };
    let (mut TEMP, mut I, mut INFO, mut IX, mut J, mut JY, KX);

    INFO = 0;
    if M < 0 {
        INFO = 1;
    } else if N < 0 {
        INFO = 2;
    } else if INCX == 0 {
        INFO = 5;
    } else if INCY == 0 {
        INFO = 7;
    } else if LDA < 1.max(M) {
        INFO = 9;
    }
    if INFO != 0 {
        return Err(super::access::illegal_kind::<R>(
            if conjugate { b"ZGERC " } else { b"ZGERU " },
            INFO,
        ));
    }
    if M == 0 || N == 0 || ALPHA == zero {
        return Ok(());
    }

    if INCY > 0 {
        JY = 1_i32;
    } else {
        JY = negative_start(N, INCY)?;
    }
    if INCX == 1 {
        source_do!(J, N, {
            if vector_get(Y, JY, "Y")? != zero {
                TEMP = complex_product(ALPHA, op(vector_get(Y, JY, "Y")?));
                source_do!(I, M, {
                    let value = complex_sum(
                        matrix_get(A, I, J, LDA)?,
                        complex_product(vector_get(X, I, "X")?, TEMP),
                    );
                    matrix_set(A, I, J, LDA, value)?;
                });
            }
            JY = JY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
        });
    } else {
        if INCX > 0 {
            KX = 1_i32;
        } else {
            KX = negative_start(M, INCX)?;
        }
        source_do!(J, N, {
            if vector_get(Y, JY, "Y")? != zero {
                TEMP = complex_product(ALPHA, op(vector_get(Y, JY, "Y")?));
                IX = KX;
                source_do!(I, M, {
                    let value = complex_sum(
                        matrix_get(A, I, J, LDA)?,
                        complex_product(vector_get(X, IX, "X")?, TEMP),
                    );
                    matrix_set(A, I, J, LDA, value)?;
                    IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
            JY = JY.checked_add(INCY).ok_or(MatrixError::IntegerOverflow)?;
        });
    }
    Ok(())
}

super::access::matrix_entries! {
    pub fn ZGERU(M, N, ALPHA, X, INCX, Y, INCY, A:out, LDA) { "zgeru.f", Complex64, zgeru_kernel }
    pub fn CGERU(M, N, ALPHA, X, INCX, Y, INCY, A:out, LDA) { "cgeru.f", Complex32, zgeru_kernel }
    pub fn ZGERC(M, N, ALPHA, X, INCX, Y, INCY, A:out, LDA) { "zgerc.f", Complex64, zgerc_kernel }
    pub fn CGERC(M, N, ALPHA, X, INCX, Y, INCY, A:out, LDA) { "cgerc.f", Complex32, zgerc_kernel }
}

#[cfg(test)]
mod tests {
    use super::*;

    type RankOne = fn(
        i32,
        i32,
        Complex64,
        &[Complex64],
        i32,
        &[Complex64],
        i32,
        &mut [Complex64],
        i32,
    ) -> Result<(), MatrixError>;

    use super::bit_pair as bits;

    #[test]
    fn argument_priority_precedes_empty_and_zero_alpha_returns() {
        for (operation, name) in [(ZGERU as RankOne, b"ZGERU "), (ZGERC, b"ZGERC ")] {
            for (m, n, incx, incy, lda, info) in [
                (-1, -1, 0, 0, 0, 1),
                (0, -1, 0, 0, 0, 2),
                (0, 0, 0, 0, 0, 5),
                (0, 0, 1, 0, 0, 7),
                (0, 0, 1, 1, 0, 9),
            ] {
                match operation(m, n, ZERO, &[], incx, &[], incy, &mut [], lda) {
                    Err(MatrixError::Xerbla { event }) => {
                        assert_eq!(event, XERBLA(name, info));
                        assert!(event.stop);
                    }
                    other => panic!("expected original XERBLA {info}, got {other:?}"),
                }
            }
            assert_eq!(
                operation(0, i32::MAX, ONE, &[], i32::MIN, &[], i32::MAX, &mut [], 1),
                Ok(())
            );
            assert_eq!(
                operation(
                    i32::MAX,
                    0,
                    ONE,
                    &[],
                    i32::MIN,
                    &[],
                    i32::MIN,
                    &mut [],
                    i32::MAX
                ),
                Ok(())
            );
            assert_eq!(operation(2, 3, ZERO, &[], -2, &[], -3, &mut [], 2), Ok(()));
        }
    }

    #[test]
    fn zero_y_columns_skip_input_and_matrix_accesses() {
        let signed_zero = Complex64 { re: -0.0, im: -0.0 };
        let alpha = Complex64 {
            re: f64::NAN,
            im: f64::INFINITY,
        };
        let poison = Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0042),
            im: -0.0,
        };
        for operation in [ZGERU as RankOne, ZGERC] {
            for incx in [1, 2, -2] {
                assert_eq!(
                    operation(3, 2, alpha, &[], incx, &[ZERO, signed_zero], 1, &mut [], 3),
                    Ok(())
                );
                let mut A = [poison; 8];
                operation(3, 2, alpha, &[], incx, &[ZERO, signed_zero], 1, &mut A, 4).unwrap();
                assert!(A.into_iter().all(|value| bits(value) == bits(poison)));
            }
        }
    }

    #[test]
    fn conjugation_negative_strides_and_padding_follow_source() {
        let pad = Complex64 {
            re: f64::NAN,
            im: f64::INFINITY,
        };
        let x0 = Complex64 { re: 1.0, im: 2.0 };
        let x1 = Complex64 { re: 2.0, im: -1.0 };
        let y0 = Complex64 { re: 3.0, im: -1.0 };
        let y1 = Complex64 { re: -2.0, im: 1.0 };
        let unconjugated = [
            Complex64 { re: 5.0, im: 5.0 },
            Complex64 { re: 5.0, im: -5.0 },
            Complex64 { re: -4.0, im: -3.0 },
            Complex64 { re: -3.0, im: 4.0 },
        ];
        let conjugated = [
            Complex64 { re: 1.0, im: 7.0 },
            Complex64 { re: 7.0, im: -1.0 },
            Complex64 { re: 0.0, im: -5.0 },
            Complex64 { re: -5.0, im: 0.0 },
        ];
        for (operation, expected) in [(ZGERU as RankOne, unconjugated), (ZGERC, conjugated)] {
            for (X, INCX, Y, INCY) in [
                (vec![x0, x1], 1, vec![y0, y1], 1),
                (vec![x1, pad, x0], -2, vec![y1, pad, y0], -2),
            ] {
                let mut A = [pad; 7];
                for index in [0, 1, 3, 4] {
                    A[index] = ZERO;
                }
                operation(2, 2, ONE, &X, INCX, &Y, INCY, &mut A, 3).unwrap();
                for (index, value) in [0, 1, 3, 4].into_iter().zip(expected) {
                    assert_eq!(bits(A[index]), bits(value));
                }
                for index in [2, 5, 6] {
                    assert_eq!(bits(A[index]), bits(pad));
                }
            }
        }
    }

    #[test]
    fn reached_missing_storage_retains_completed_updates() {
        let value = Complex64 { re: 2.0, im: -1.0 };
        for operation in [ZGERU as RankOne, ZGERC] {
            let mut A = [ZERO; 2];
            assert_eq!(
                operation(2, 1, ONE, &[value], 1, &[ONE], 1, &mut A, 2),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(bits(A[0]), bits(value));
            assert_eq!(bits(A[1]), bits(ZERO));
            let mut A = [ZERO; 2];
            assert_eq!(
                operation(1, 2, ONE, &[value], 1, &[ONE], 1, &mut A, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "Y",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(bits(A[0]), bits(value));
            assert_eq!(bits(A[1]), bits(ZERO));
        }
    }

    #[test]
    fn source_start_and_final_updates_are_checked_when_reached() {
        for operation in [ZGERU as RankOne, ZGERC] {
            for (INCX, INCY) in [(i32::MAX, 1), (1, i32::MAX)] {
                let mut A = [ZERO];
                assert_eq!(
                    operation(1, 1, ONE, &[ONE], INCX, &[ONE], INCY, &mut A, 1),
                    Err(MatrixError::IntegerOverflow)
                );
                assert_eq!(bits(A[0]), bits(ONE));
            }
            let mut A = [ONE];
            assert_eq!(
                operation(2, 1, ONE, &[], i32::MIN, &[ZERO], 1, &mut A, 2),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(bits(A[0]), bits(ONE));
            assert_eq!(
                operation(1, 1, ONE, &[ONE], i32::MIN, &[ONE], 1, &mut A, i32::MAX),
                Ok(())
            );
            assert_eq!(bits(A[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
        }
    }
}
