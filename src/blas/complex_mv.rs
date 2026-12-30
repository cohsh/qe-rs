// CGEMV, SGBMV, DGBMV, CGBMV and ZGBMV added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS 3.7.0 BLAS/SRC/zgemv.f at QE7.6 LAPACK gitlink
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Original9376B SHA256
// 18a6f823cb8afa14a59a9083cfda8c526ae61bd16e5358e00b71c1064226a4ae.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! ZGEMV with N, T and C operation selectors and signed strides.
//! Both vector starts are computed before the BETA update.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Preserve original argument/declaration and branch/index update order"
)]

use super::access::*;

// Original Y := ALPHA*op(A)*X + BETA*Y, all N/T/C and stride branches.
// Zero strides are original XERBLA errors. M0/N0 return before starts/scaling;
// ALPHA0 with BETA!=ONE still computes both starts before scaling and return.
super::access::matrix_kernel! {
fn zgemv_kernel<R:Real>(TRANS, M, N, ALPHA, A, LDA, X, INCX, BETA, Y:out, INCY) [Complex<R>] {
    general_mv(TRANS, M, N, None, ALPHA, A, LDA, X, INCX, BETA, Y, INCY)
}
}

super::access::matrix_kernel! {
fn gbmv<T:Scalar>(TRANS, M, N, KL, KU, ALPHA, A, LDA, X, INCX, BETA, Y:out, INCY) [T] {
    general_mv(
        TRANS,
        M,
        N,
        Some((KL, KU)),
        ALPHA,
        A,
        LDA,
        X,
        INCX,
        BETA,
        Y,
        INCY,
    )
}
}

// The band storage form shifts the row index by KU+1-J and advances
// the initial vector cursor after column KU, including the last step.
fn general_mv<T: Scalar>(
    TRANS: u8,
    M: i32,
    N: i32,
    band: Option<(i32, i32)>,
    ALPHA: T,
    A: &[T],
    LDA: i32,
    X: &[T],
    INCX: i32,
    BETA: T,
    Y: &mut [T],
    INCY: i32,
) -> MatrixResult {
    let normal = LSAME(TRANS, b'N');
    let NOCONJ = LSAME(TRANS, b'T');
    let extra = if band.is_some() { 2 } else { 0 };
    let INFO = if !normal && !NOCONJ && !LSAME(TRANS, b'C') {
        1
    } else if M < 0 {
        2
    } else if N < 0 {
        3
    } else {
        match band {
            Some((KL, _)) if KL < 0 => 4,
            Some((_, KU)) if KU < 0 => 5,
            Some((KL, KU)) if LDA < source_add(source_add(KL, KU)?, 1)? => 8,
            None if LDA < 1.max(M) => 6,
            _ if INCX == 0 => 8 + extra,
            _ if INCY == 0 => 11 + extra,
            _ => 0,
        }
    };
    if INFO != 0 {
        let name = if band.is_none() {
            b"ZGEMV "
        } else if T::COMPLEX {
            b"ZGBMV "
        } else {
            b"DGBMV "
        };
        return Err(illegal_kind::<T::Kind>(name, INFO));
    }
    if M == 0 || N == 0 || (ALPHA == T::default() && BETA == T::one()) {
        return Ok(());
    }
    let (LENX, LENY) = if normal { (N, M) } else { (M, N) };
    let mut KX = vector_start(LENX, INCX)?;
    let mut KY = vector_start(LENY, INCY)?;
    scale_y(Y, LENY, KY, INCY, BETA)?;
    if ALPHA == T::default() {
        return Ok(());
    }
    let KUP1 = if let Some((_, KU)) = band {
        source_add(KU, 1)?
    } else {
        0
    };
    let mut JX = KX;
    let mut JY = KY;
    let mut J;
    source_do!(J, N, {
        let mut TEMP = if normal {
            ALPHA.times(x_get(X, JX)?)
        } else {
            T::default()
        };
        let mut IX = KX;
        let mut IY = KY;
        let (K, first, last) = if let Some((KL, KU)) = band {
            (
                source_sub(KUP1, J)?,
                1.max(source_sub(J, KU)?),
                M.min(source_add(J, KL)?),
            )
        } else {
            (0, 1, M)
        };
        let mut I;
        source_do!(I, first, last, {
            let coefficient = || a_get(A, source_add(K, I)?, J, LDA);
            if normal {
                let index = if INCY == 1 { I } else { IY };
                let value = vector_get(Y, index, "Y")?.plus(TEMP.times(coefficient()?));
                vector_set(Y, index, "Y", value)?;
                if INCY != 1 {
                    IY = source_add(IY, INCY)?;
                }
            } else {
                let index = if INCX == 1 { I } else { IX };
                TEMP = TEMP.plus(coefficient()?.conjugated(!NOCONJ).times(x_get(X, index)?));
                if INCX != 1 {
                    IX = source_add(IX, INCX)?;
                }
            }
        });
        let slide = band.is_some_and(|(_, KU)| J > KU);
        if normal {
            JX = source_add(JX, INCX)?;
            if slide && INCY != 1 {
                KY = source_add(KY, INCY)?;
            }
        } else {
            let value = vector_get(Y, JY, "Y")?.plus(ALPHA.times(TEMP));
            vector_set(Y, JY, "Y", value)?;
            JY = source_add(JY, INCY)?;
            if slide && INCX != 1 {
                KX = source_add(KX, INCX)?;
            }
        }
    });
    Ok(())
}

super::access::matrix_entries! {
    pub fn SGBMV(TRANS, M, N, KL, KU, ALPHA, A, LDA, X, INCX, BETA, Y:out, INCY) { "sgbmv.f", f32, gbmv }
    pub fn DGBMV(TRANS, M, N, KL, KU, ALPHA, A, LDA, X, INCX, BETA, Y:out, INCY) { "dgbmv.f", f64, gbmv }
    pub fn CGBMV(TRANS, M, N, KL, KU, ALPHA, A, LDA, X, INCX, BETA, Y:out, INCY) { "cgbmv.f", Complex32, gbmv }
    pub fn ZGBMV(TRANS, M, N, KL, KU, ALPHA, A, LDA, X, INCX, BETA, Y:out, INCY) { "zgbmv.f", Complex64, gbmv }
    pub fn ZGEMV(TRANS, M, N, ALPHA, A, LDA, X, INCX, BETA, Y:out, INCY) { "zgemv.f", Complex64, zgemv_kernel }
    pub fn CGEMV(TRANS, M, N, ALPHA, A, LDA, X, INCX, BETA, Y:out, INCY) { "cgemv.f", Complex32, zgemv_kernel }
}

#[cfg(test)]
mod tests {
    use super::{bit_pair as bits, *};

    #[test]
    fn band_window_skips_padding_and_checks_argument_priority() {
        let mut y = [1.0, 99.0, 2.0];
        let a = [f32::NAN, 2.0, 9.0, 3.0, 4.0, 9.0, 5.0, f32::NAN, 9.0];
        SGBMV(
            b'N',
            2,
            3,
            0,
            1,
            1.0,
            &a,
            3,
            &[6.0, 7.0, 8.0],
            -1,
            0.0,
            &mut y,
            -2,
        )
        .unwrap();
        assert_eq!(y, [58.0, 99.0, 37.0]);
        assert_eq!(
            DGBMV(
                b'N',
                0,
                0,
                -1,
                i32::MAX,
                1.0,
                &[],
                1,
                &[],
                0,
                1.0,
                &mut [],
                0
            ),
            Err(illegal(b"DGBMV ", 4))
        );
        assert_eq!(
            CGBMV(
                b'N',
                0,
                0,
                0,
                i32::MAX,
                Complex32::default(),
                &[],
                1,
                &[],
                1,
                Complex32::default(),
                &mut [],
                1
            ),
            Err(MatrixError::IntegerOverflow)
        );
    }

    #[test]
    fn original_argument_errors_precede_empty_matrix_return() {
        let cases = [
            (b'?', -1, -1, 0, 0, 0, 1),
            (b'N', -1, -1, 0, 0, 0, 2),
            (b'N', 0, -1, 0, 0, 0, 3),
            (b'N', 0, 0, 0, 0, 0, 6),
            (b'N', 0, 0, 1, 0, 0, 8),
            (b'N', 0, 0, 1, 1, 0, 11),
        ];
        for (trans, m, n, lda, incx, incy, info) in cases {
            let error = ZGEMV(trans, m, n, ZERO, &[], lda, &[], incx, ONE, &mut [], incy);
            assert_eq!(
                error,
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZGEMV ", info)
                })
            );
        }
    }

    #[test]
    fn quickreturns_skip_storage_and_unused_overflowing_starts() {
        assert_eq!(
            ZGEMV(
                b'n',
                2,
                2,
                ZERO,
                &[],
                2,
                &[],
                i32::MIN,
                ONE,
                &mut [],
                i32::MIN
            ),
            Ok(())
        );
        assert_eq!(
            ZGEMV(
                b'C',
                2,
                0,
                ONE,
                &[],
                2,
                &[],
                i32::MIN,
                ZERO,
                &mut [],
                i32::MIN
            ),
            Ok(())
        );
        assert_eq!(
            ZGEMV(
                b'T',
                0,
                2,
                ONE,
                &[],
                1,
                &[],
                i32::MIN,
                ZERO,
                &mut [],
                i32::MIN
            ),
            Ok(())
        );
    }

    #[test]
    fn zero_beta_negative_y_stride_keeps_holes_and_skips_a_x_reads() {
        let poison = Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0042),
            im: -0.0,
        };
        let mut Y = [poison; 7];
        ZGEMV(b'N', 3, 2, ZERO, &[], 3, &[], 2, ZERO, &mut Y, -2).unwrap();
        for index in [0, 2, 4] {
            assert_eq!(bits(Y[index]), (0, 0));
        }
        for index in [1, 3, 5, 6] {
            assert_eq!(bits(Y[index]), bits(poison));
        }
    }

    #[test]
    fn short_a_failure_retains_beta_scaling_and_prior_y_store() {
        let mut Y = [Complex64 {
            re: f64::NAN,
            im: f64::NAN,
        }; 2];
        let result = ZGEMV(
            b'N',
            2,
            1,
            ONE,
            &[ONE],
            2,
            &[Complex64 { re: 2.0, im: 0.0 }],
            1,
            ZERO,
            &mut Y,
            1,
        );
        assert_eq!(
            result,
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(bits(Y[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
        assert_eq!(bits(Y[1]), (0, 0));
    }

    #[test]
    fn transpose_conjugate_and_negative_nonunit_strides_keep_padding() {
        let pad = Complex64 {
            re: f64::NAN,
            im: f64::INFINITY,
        };
        let A = [
            Complex64 { re: 1.0, im: 2.0 },
            Complex64 { re: 2.0, im: -1.0 },
            pad,
            Complex64 { re: 3.0, im: -1.0 },
            Complex64 { re: -2.0, im: 1.0 },
            pad,
        ];
        let x0 = ONE;
        let x1 = Complex64 { re: 2.0, im: 0.0 };
        for trans in *b"NTC" {
            let expected = match trans {
                b'N' => [
                    Complex64 { re: 7.0, im: 0.0 },
                    Complex64 { re: -2.0, im: 1.0 },
                ],
                b'T' => [
                    Complex64 { re: 5.0, im: 0.0 },
                    Complex64 { re: -1.0, im: 1.0 },
                ],
                _ => [
                    Complex64 { re: 5.0, im: 0.0 },
                    Complex64 { re: -1.0, im: -1.0 },
                ],
            };
            for (incx, incy) in [(1, 1), (-2, 1), (1, -2), (-2, 2), (2, -2), (-2, -2)] {
                let X = match incx {
                    1 => vec![x0, x1, pad],
                    2 => vec![x0, pad, x1, pad],
                    _ => vec![x1, pad, x0, pad],
                };
                let mut Y = [pad; 5];
                ZGEMV(trans, 2, 2, ONE, &A, 3, &X, incx, ZERO, &mut Y, incy).unwrap();
                let selected = match incy {
                    1 => [0, 1],
                    2 => [0, 2],
                    _ => [2, 0],
                };
                for (index, wanted) in selected.into_iter().zip(expected) {
                    assert_eq!(bits(Y[index]), bits(wanted));
                }
                for (index, value) in Y.iter().copied().enumerate() {
                    if !selected.contains(&index) {
                        assert_eq!(bits(value), bits(pad));
                    }
                }
            }
        }
    }

    #[test]
    fn reached_start_and_final_stride_overflow_keep_source_position() {
        let mut Y = [ONE];
        assert_eq!(
            ZGEMV(b'N', 1, 2, ZERO, &[], 1, &[], i32::MIN, ZERO, &mut Y, 1),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(bits(Y[0]), bits(ONE));
        assert_eq!(
            ZGEMV(
                b'N',
                1,
                1,
                ZERO,
                &[],
                1,
                &[],
                i32::MIN,
                ZERO,
                &mut Y,
                i32::MAX
            ),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(bits(Y[0]), (0, 0));
    }
}
