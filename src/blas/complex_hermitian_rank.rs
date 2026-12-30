// CHER, CHER2 added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS 3.7.0 BLAS/SRC/{zher,zher2}.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! ZHER and ZHER2 share column updates with ZHPR and ZHPR2.
//!
//! The upper and lower paths place the diagonal update on different sides
//! of the off-diagonal loop. A skipped column still clears its diagonal
//! imaginary component. Global quick returns skip this projection. Packed
//! storage retains the checked default-integer bounds of the original DO
//! loops, including empty ranges and post-loop increments.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Retain original argument/local names, branches and statement order"
)]

use super::access::*;

#[derive(Clone, Copy)]
pub(super) enum Rank<'a, R> {
    One(R),
    Two {
        ALPHA: Complex<R>,
        Y: &'a [Complex<R>],
        INCY: i32,
    },
}

#[derive(Clone, Copy)]
struct Column<'a, R> {
    X: &'a [Complex<R>],
    TEMP1: Complex<R>,
    second: Option<(&'a [Complex<R>], Complex<R>)>,
}

impl<'a, R: Real> Rank<'a, R> {
    fn column(
        self,
        X: &'a [Complex<R>],
        JX: i32,
        JY: i32,
    ) -> Result<Option<Column<'a, R>>, MatrixError> {
        match self {
            Self::One(ALPHA) => {
                if x_get(X, JX)? == Complex::<R>::default() {
                    return Ok(None);
                }
                let TEMP = real_complex_product(ALPHA, DCONJG(x_get(X, JX)?));
                Ok(Some(Column {
                    X,
                    TEMP1: TEMP,
                    second: None,
                }))
            }
            Self::Two { ALPHA, Y, .. } => {
                if !rank2_active(X, JX, Y, JY)? {
                    return Ok(None);
                }
                let TEMP1 = complex_product(ALPHA, DCONJG(vector_get(Y, JY, "Y")?));
                let TEMP2 = DCONJG(complex_product(ALPHA, x_get(X, JX)?));
                Ok(Some(Column {
                    X,
                    TEMP1,
                    second: Some((Y, TEMP2)),
                }))
            }
        }
    }
}

impl<R: Real> Column<'_, R> {
    fn updated(
        self,
        old: Complex<R>,
        IX: i32,
        IY: i32,
        diagonal: bool,
        upper: bool,
    ) -> Result<Complex<R>, MatrixError> {
        let x = x_get(self.X, IX)?;
        let first = if diagonal && !upper && self.second.is_none() {
            complex_product(self.TEMP1, x)
        } else {
            complex_product(x, self.TEMP1)
        };
        // Off the diagonal, accumulate (A + X*TEMP1) + Y*TEMP2. For
        // diagonal entries, add the real part of the entire update to DBLE(A).
        let mut value = if diagonal {
            first
        } else {
            complex_sum(old, first)
        };
        if let Some((Y, TEMP2)) = self.second {
            value = complex_sum(value, complex_product(vector_get(Y, IY, "Y")?, TEMP2));
        }
        if diagonal {
            value = complex_from_real(DBLE(old) + DBLE(value));
        }
        Ok(value)
    }
}

pub(super) fn hermitian_update<'a, R: Real>(
    UPLO: u8,
    N: i32,
    rank: Rank<'a, R>,
    X: &'a [Complex<R>],
    INCX: i32,
    A: &mut [Complex<R>],
    LDA: Option<i32>,
) -> Result<(), MatrixError> {
    let zero = Complex::<R>::default();
    let INCY = match rank {
        Rank::One(_) => None,
        Rank::Two { INCY, .. } => Some(INCY),
    };
    let (upper, INFO) = rank_check(UPLO, N, INCX, INCY, LDA);
    if INFO != 0 {
        let name = match (LDA, INCY) {
            (Some(_), None) => b"ZHER  ",
            (Some(_), Some(_)) => b"ZHER2 ",
            (None, None) => b"ZHPR  ",
            (None, Some(_)) => b"ZHPR2 ",
        };
        return Err(super::access::illegal_kind::<R>(name, INFO));
    }
    if N == 0
        || match rank {
            Rank::One(ALPHA) => ALPHA == DBLE(zero),
            Rank::Two { ALPHA, .. } => ALPHA == zero,
        }
    {
        return Ok(());
    }

    // The rank-two routine advances both vectors even if only one stride
    // differs from unity. The unit path uses the DO variable directly.
    let strides = RankStrides::new(N, INCX, INCY)?;
    let (unit, KX, KY) = (strides.unit(), strides.kx, strides.ky);
    let (mut JX, mut JY) = (KX, KY);
    let mut KK = LDA.is_none().then_some(1);
    let mut J;
    source_do!(J, N, {
        let jx = JX.unwrap_or(J);
        let jy = JY.unwrap_or(J);
        let update = rank.column(X, jx, jy)?;
        let diagonal = |A: &mut [Complex<R>]| {
            if let (None, Some(ld)) = (update, LDA) {
                return project_diagonal(A, J, ld);
            }
            let position = match KK {
                Some(base) if upper => source_sub(source_add(base, J)?, 1)?,
                Some(base) => base,
                None => J,
            };
            update_element(A, LDA, position, J, |old| match update {
                Some(column) => column.updated(old, jx, jy, true, upper),
                None => Ok(complex_from_real(DBLE(old))),
            })
        };
        if !upper || update.is_none() {
            diagonal(A)?;
        }
        if let Some(column) = update {
            let (mut IX, mut IY) = if upper { (KX, KY) } else { (JX, JY) };
            // Packed unit strides advance K manually after each store. With
            // other strides, the packed DO bounds are evaluated before the
            // first store, even if the off-diagonal range is empty.
            let mut K = if unit {
                match KK {
                    Some(base) if !upper => Some(source_add(base, 1)?),
                    _ => KK,
                }
            } else {
                None
            };
            let (first, last) = match (KK, unit, upper) {
                (Some(base), false, true) => (base, source_sub(source_add(base, J)?, 2)?),
                (Some(base), false, false) => {
                    (source_add(base, 1)?, source_sub(source_add(base, N)?, J)?)
                }
                (_, _, true) => (1, source_sub(J, 1)?),
                (_, _, false) => (source_add(J, 1)?, N),
            };
            let mut I;
            source_do!(I, first, last, {
                if !upper {
                    strides.step(&mut IX, &mut IY)?;
                }
                update_element(A, LDA, K.unwrap_or(I), J, |old| {
                    column.updated(old, IX.unwrap_or(I), IY.unwrap_or(I), false, upper)
                })?;
                if K.is_some() {
                    K = advance(K, 1)?;
                }
                if upper {
                    strides.step(&mut IX, &mut IY)?;
                }
            });
            if upper {
                diagonal(A)?;
            }
        }
        strides.step(&mut JX, &mut JY)?;
        if let Some(base) = KK {
            KK = Some(rank_next(base, J, N, upper)?);
        }
    });
    Ok(())
}

// Hermitian rank one update with real ALPHA and source-specific diagonals.
super::access::matrix_kernel! {
fn zher_kernel<R:Real>(UPLO, N, ALPHA:R, X, INCX, A:out, LDA) [Complex<R>] {
    hermitian_update(UPLO, N, Rank::One(ALPHA), X, INCX, A, Some(LDA))
}
}

// Hermitian rank two update, preserving ALPHA*conjg(Y) and conjg(ALPHA*X).
super::access::matrix_kernel! {
fn zher2_kernel<R:Real>(UPLO, N, ALPHA, X, INCX, Y, INCY, A:out, LDA) [Complex<R>] {
    hermitian_update(UPLO, N, Rank::Two { ALPHA, Y, INCY }, X, INCX, A, Some(LDA))
}
}

super::access::matrix_entries! {
    pub fn ZHER(UPLO, N, ALPHA:f64, X, INCX, A:out, LDA) { "zher.f", Complex64, zher_kernel }
    pub fn CHER(UPLO, N, ALPHA:f32, X, INCX, A:out, LDA) { "cher.f", Complex32, zher_kernel }
    pub fn ZHER2(UPLO, N, ALPHA, X, INCX, Y, INCY, A:out, LDA) { "zher2.f", Complex64, zher2_kernel }
    pub fn CHER2(UPLO, N, ALPHA, X, INCX, Y, INCY, A:out, LDA) { "cher2.f", Complex32, zher2_kernel }
}

#[cfg(test)]
mod tests {
    use super::{bit_pair as bits, *};

    #[test]
    fn argument_priority_precedes_empty_and_zero_alpha_returns() {
        for (UPLO, N, INCX, LDA, INFO) in [
            (b'?', -1, 0, 0, 1),
            (b'U', -1, 0, 0, 2),
            (b'U', 0, 0, 0, 5),
            (b'L', 0, 1, 0, 7),
        ] {
            match ZHER(UPLO, N, 0.0, &[], INCX, &mut [], LDA) {
                Err(MatrixError::Xerbla { event }) => assert_eq!(event, XERBLA(b"ZHER  ", INFO)),
                other => panic!("expected original ZHER INFO={INFO}, got {other:?}"),
            }
        }
        for (UPLO, N, INCX, INCY, LDA, INFO) in [
            (b'?', -1, 0, 0, 0, 1),
            (b'U', -1, 0, 0, 0, 2),
            (b'L', 0, 0, 0, 0, 5),
            (b'L', 0, 1, 0, 0, 7),
            (b'U', 0, 1, 1, 0, 9),
        ] {
            match ZHER2(UPLO, N, ZERO, &[], INCX, &[], INCY, &mut [], LDA) {
                Err(MatrixError::Xerbla { event }) => assert_eq!(event, XERBLA(b"ZHER2 ", INFO)),
                other => panic!("expected original ZHER2 INFO={INFO}, got {other:?}"),
            }
        }
    }

    #[test]
    fn quick_returns_preserve_even_diagonal_raw_words() {
        let poison = Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0042),
            im: f64::from_bits(0xfff8_0000_0000_0024),
        };
        for UPLO in *b"Ul" {
            let mut A = [poison];
            assert_eq!(ZHER(UPLO, 0, f64::NAN, &[], i32::MIN, &mut A, 1), Ok(()));
            assert_eq!(
                ZHER(UPLO, i32::MAX, -0.0, &[], i32::MIN, &mut A, i32::MAX),
                Ok(())
            );
            assert_eq!(
                ZHER2(UPLO, 0, ONE, &[], i32::MIN, &[], i32::MAX, &mut A, 1),
                Ok(())
            );
            assert_eq!(
                ZHER2(
                    UPLO,
                    i32::MAX,
                    Complex64 { re: -0.0, im: -0.0 },
                    &[],
                    i32::MIN,
                    &[],
                    i32::MAX,
                    &mut A,
                    i32::MAX,
                ),
                Ok(())
            );
            assert_eq!(bits(A[0]), bits(poison));
        }
    }

    #[test]
    fn zero_columns_only_project_reached_diagonals_to_real() {
        let poison = Complex64 {
            re: f64::from_bits(0xfff8_0000_0000_0042),
            im: f64::NEG_INFINITY,
        };
        for UPLO in *b"UL" {
            for INCX in [1, -2] {
                let X = if INCX == 1 {
                    vec![ZERO; 3]
                } else {
                    vec![ZERO, poison, ZERO, poison, ZERO]
                };
                let mut A = [poison; 11];
                ZHER(UPLO, 3, f64::NAN, &X, INCX, &mut A, 4).unwrap();
                for (index, value) in A.into_iter().enumerate() {
                    if [0, 5, 10].contains(&index) {
                        assert_eq!(value.re.to_bits(), poison.re.to_bits());
                        assert_eq!(value.im.to_bits(), 0);
                    } else {
                        assert_eq!(bits(value), bits(poison));
                    }
                }
                let mut A = [poison; 11];
                ZHER2(UPLO, 3, poison, &X, INCX, &X, INCX, &mut A, 4).unwrap();
                for (index, value) in A.into_iter().enumerate() {
                    if [0, 5, 10].contains(&index) {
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
    fn rank_one_upper_lower_negative_stride_and_padding() {
        let poison = Complex64 {
            re: f64::NAN,
            im: f64::INFINITY,
        };
        let x0 = Complex64 { re: 1.0, im: 2.0 };
        let x1 = Complex64 { re: 3.0, im: -1.0 };
        for (UPLO, target, expected) in [
            (b'U', 3, Complex64 { re: 2.0, im: 14.0 }),
            (b'l', 1, Complex64 { re: 2.0, im: -14.0 }),
        ] {
            for (X, INCX) in [(vec![x0, x1], 1), (vec![x1, poison, x0], -2)] {
                let mut A = [poison; 7];
                A[0] = Complex64 {
                    re: 1.0,
                    im: f64::NAN,
                };
                A[4] = Complex64 {
                    re: 2.0,
                    im: f64::NAN,
                };
                A[target] = ZERO;
                ZHER(UPLO, 2, 2.0, &X, INCX, &mut A, 3).unwrap();
                assert_eq!(bits(A[0]), bits(Complex64 { re: 11.0, im: 0.0 }));
                assert_eq!(bits(A[4]), bits(Complex64 { re: 22.0, im: 0.0 }));
                assert_eq!(bits(A[target]), bits(expected));
                for index in [1, 2, 3, 5, 6] {
                    if index != target {
                        assert_eq!(bits(A[index]), bits(poison));
                    }
                }
            }
        }
    }

    #[test]
    fn rank_two_conjugates_alpha_times_x_and_keeps_triangle() {
        let poison = Complex64 {
            re: f64::NAN,
            im: f64::NEG_INFINITY,
        };
        let alpha = Complex64 { re: 1.0, im: 1.0 };
        let x1 = Complex64 { re: 2.0, im: 0.0 };
        for (UPLO, target, expected) in [
            (b'u', 3, Complex64 { re: 3.0, im: -1.0 }),
            (b'L', 1, Complex64 { re: 3.0, im: 1.0 }),
        ] {
            for (X, INCX, Y, INCY) in [
                (vec![ONE, x1], 1, vec![ONE, ONE], 1),
                (vec![x1, poison, ONE], -2, vec![ONE, poison, poison, ONE], 3),
            ] {
                let mut A = [poison; 7];
                A[0] = Complex64 {
                    re: 0.0,
                    im: f64::NAN,
                };
                A[4] = Complex64 {
                    re: 0.0,
                    im: f64::NAN,
                };
                A[target] = ZERO;
                ZHER2(UPLO, 2, alpha, &X, INCX, &Y, INCY, &mut A, 3).unwrap();
                assert_eq!(bits(A[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
                assert_eq!(bits(A[4]), bits(Complex64 { re: 4.0, im: 0.0 }));
                assert_eq!(bits(A[target]), bits(expected));
                for index in [1, 2, 3, 5, 6] {
                    if index != target {
                        assert_eq!(bits(A[index]), bits(poison));
                    }
                }
            }
        }
    }

    #[test]
    fn reached_short_vector_keeps_prior_diagonal_store() {
        for UPLO in *b"UL" {
            let mut A = [ZERO; 2];
            assert_eq!(
                ZHER(UPLO, 2, 1.0, &[ONE], 1, &mut A, 2),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(bits(A[0]), bits(ONE));
            assert_eq!(bits(A[1]), bits(ZERO));
            let mut A = [ZERO; 2];
            assert_eq!(
                ZHER2(UPLO, 2, ONE, &[ONE], 1, &[ONE, ONE], 1, &mut A, 2),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(bits(A[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
            assert_eq!(bits(A[1]), bits(ZERO));
        }
    }

    #[test]
    fn starts_and_final_steps_are_checked_only_when_reached() {
        for UPLO in *b"UL" {
            let mut A = [ZERO];
            assert_eq!(
                ZHER(UPLO, 1, 1.0, &[ONE], i32::MAX, &mut A, 1),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(bits(A[0]), bits(ONE));
            let mut A = [ZERO];
            assert_eq!(
                ZHER2(UPLO, 1, ONE, &[ONE], i32::MAX, &[ONE], 1, &mut A, 1),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(bits(A[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
            let mut A = [ZERO];
            assert_eq!(
                ZHER(UPLO, 2, 1.0, &[], i32::MIN, &mut A, 2),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(bits(A[0]), bits(ZERO));
            assert_eq!(
                ZHER2(UPLO, 2, ONE, &[], 1, &[], i32::MIN, &mut A, 2),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(bits(A[0]), bits(ZERO));
            assert_eq!(
                ZHER(UPLO, 1, 1.0, &[ONE], i32::MIN, &mut A, i32::MAX),
                Ok(())
            );
            assert_eq!(
                ZHER2(UPLO, 1, ONE, &[ONE], i32::MIN, &[ONE], 1, &mut A, i32::MAX),
                Ok(())
            );
        }
    }

    #[test]
    fn real_alpha_promotion_preserves_infinite_input_nan_propagation() {
        // Minimal regression for frozen IEEE_inf cases318..321. Promoting
        // ALPHA=1 to (1,+0) retains the 0*(-Inf) term in TEMP.imag.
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
                let mut A = [poison; 7];
                A[0] = Complex64 {
                    re: 2.0,
                    im: f64::NAN,
                };
                A[4] = Complex64 {
                    re: 2.0,
                    im: f64::NAN,
                };
                let target = if UPLO == b'U' { 3 } else { 1 };
                A[target] = ZERO;
                ZHER(UPLO, 2, 1.0, &X, INCX, &mut A, 3).unwrap();
                assert!(A[0].re.is_nan());
                assert_eq!(A[0].im.to_bits(), 0);
                assert_eq!(bits(A[4]), bits(Complex64 { re: 3.0, im: 0.0 }));
                for index in [1, 2, 3, 5, 6] {
                    if index != target {
                        assert_eq!(bits(A[index]), bits(poison));
                    }
                }
            }
        }
    }
}
