// Derived from Reference BLAS3.7.0 BLAS/SRC/ztpmv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Original packed complex triangular matrix-vector multiplication.
//!
//! Preserve all20 DO sites, N/T/C operand/conjugation order, current-X zero
//! skips, unit-diagonal no-read, original packed INTEGER grouping and reached
//! empty/final steps. AP is readonly and disjoint from mutable X. Native
//! validation is separate from this full-source implementation.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    clippy::collapsible_else_if,
    reason = "Preserve the original declarations, branches and reached statements"
)]

use super::matrix::{LSAME, MatrixError};
use crate::fortran::Complex64;
use crate::lapack::XERBLA;

fn source_add(left: i32, right: i32) -> Result<i32, MatrixError> {
    left.checked_add(right).ok_or(MatrixError::IntegerOverflow)
}

fn source_sub(left: i32, right: i32) -> Result<i32, MatrixError> {
    left.checked_sub(right).ok_or(MatrixError::IntegerOverflow)
}

fn source_mul(left: i32, right: i32) -> Result<i32, MatrixError> {
    left.checked_mul(right).ok_or(MatrixError::IntegerOverflow)
}

fn vector_index(index: i32) -> Result<usize, MatrixError> {
    usize::try_from(source_sub(index, 1)?).map_err(|_| MatrixError::IntegerOverflow)
}

fn vector_get(values: &[Complex64], index: i32) -> Result<Complex64, MatrixError> {
    let index = vector_index(index)?;
    values
        .get(index)
        .copied()
        .ok_or(MatrixError::InsufficientStorage {
            array: "X",
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual: values.len(),
        })
}

fn vector_set(values: &mut [Complex64], index: i32, value: Complex64) -> Result<(), MatrixError> {
    let index = vector_index(index)?;
    let actual = values.len();
    let target = values
        .get_mut(index)
        .ok_or(MatrixError::InsufficientStorage {
            array: "X",
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual,
        })?;
    *target = value;
    Ok(())
}

fn packed_get(values: &[Complex64], index: i32) -> Result<Complex64, MatrixError> {
    let index = vector_index(index)?;
    values
        .get(index)
        .copied()
        .ok_or(MatrixError::InsufficientStorage {
            array: "AP",
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual: values.len(),
        })
}

fn source_packed_last(N: i32) -> Result<i32, MatrixError> {
    Ok(source_mul(N, source_add(N, 1)?)? / 2)
}

fn source_assigned(value: Option<i32>) -> i32 {
    value.expect("the original KX is assigned before every reached nonunit use")
}

fn complex_product(left: Complex64, right: Complex64) -> Complex64 {
    Complex64 {
        re: left.re * right.re - left.im * right.im,
        im: left.re * right.im + left.im * right.re,
    }
}

fn complex_sum(left: Complex64, right: Complex64) -> Complex64 {
    Complex64 {
        re: left.re + right.re,
        im: left.im + right.im,
    }
}

fn DCONJG(value: Complex64) -> Complex64 {
    Complex64 {
        re: value.re,
        im: -value.im,
    }
}

fn illegal(INFO: i32) -> MatrixError {
    MatrixError::Xerbla {
        event: XERBLA(b"ZTPMV ", INFO),
    }
}

macro_rules! source_do {
    ($index:ident, $first:expr, $last:expr, $step:expr, $body:block) => {{
        let source_first = $first;
        let source_last = $last;
        let source_step = $step;
        $index = source_first;
        while if source_step > 0 { $index <= source_last } else { $index >= source_last } {
            $body
            $index = source_add($index, source_step)?;
        }
    }};
}

/// Replace X by op(A)*X using the original in-place packed triangular loops.
pub fn ZTPMV(
    UPLO: u8,
    TRANS: u8,
    DIAG: u8,
    N: i32,
    AP: &[Complex64],
    X: &mut [Complex64],
    INCX: i32,
) -> Result<(), MatrixError> {
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };
    let mut TEMP;
    let mut I;
    let mut INFO;
    let mut IX;
    let mut J;
    let mut JX;
    let mut K;
    let mut KK;
    let mut KX;
    let NOCONJ;
    let NOUNIT;

    INFO = 0;
    if !LSAME(UPLO, b'U') && !LSAME(UPLO, b'L') {
        INFO = 1;
    } else if !LSAME(TRANS, b'N') && !LSAME(TRANS, b'T') && !LSAME(TRANS, b'C') {
        INFO = 2;
    } else if !LSAME(DIAG, b'U') && !LSAME(DIAG, b'N') {
        INFO = 3;
    } else if N < 0 {
        INFO = 4;
    } else if INCX == 0 {
        INFO = 7;
    }
    if INFO != 0 {
        return Err(illegal(INFO));
    }
    if N == 0 {
        return Ok(());
    }
    NOCONJ = LSAME(TRANS, b'T');
    NOUNIT = LSAME(DIAG, b'N');
    if INCX <= 0 {
        KX = Some(source_sub(1, source_mul(source_sub(N, 1)?, INCX)?)?);
    } else if INCX != 1 {
        KX = Some(1);
    } else {
        KX = None;
    }

    if LSAME(TRANS, b'N') {
        if LSAME(UPLO, b'U') {
            KK = 1;
            if INCX == 1 {
                source_do!(J, 1, N, 1, {
                    if vector_get(X, J)? != ZERO {
                        TEMP = vector_get(X, J)?;
                        K = KK;
                        source_do!(I, 1, source_sub(J, 1)?, 1, {
                            let rust_value = complex_sum(
                                vector_get(X, I)?,
                                complex_product(TEMP, packed_get(AP, K)?),
                            );
                            vector_set(X, I, rust_value)?;
                            K = source_add(K, 1)?;
                        });
                        if NOUNIT {
                            let rust_value = complex_product(
                                vector_get(X, J)?,
                                packed_get(AP, source_sub(source_add(KK, J)?, 1)?)?,
                            );
                            vector_set(X, J, rust_value)?;
                        }
                    }
                    KK = source_add(KK, J)?;
                });
            } else {
                JX = source_assigned(KX);
                source_do!(J, 1, N, 1, {
                    if vector_get(X, JX)? != ZERO {
                        TEMP = vector_get(X, JX)?;
                        IX = source_assigned(KX);
                        source_do!(K, KK, source_sub(source_add(KK, J)?, 2)?, 1, {
                            let rust_value = complex_sum(
                                vector_get(X, IX)?,
                                complex_product(TEMP, packed_get(AP, K)?),
                            );
                            vector_set(X, IX, rust_value)?;
                            IX = source_add(IX, INCX)?;
                        });
                        if NOUNIT {
                            let rust_value = complex_product(
                                vector_get(X, JX)?,
                                packed_get(AP, source_sub(source_add(KK, J)?, 1)?)?,
                            );
                            vector_set(X, JX, rust_value)?;
                        }
                    }
                    JX = source_add(JX, INCX)?;
                    KK = source_add(KK, J)?;
                });
            }
        } else {
            KK = source_packed_last(N)?;
            if INCX == 1 {
                source_do!(J, N, 1, -1, {
                    if vector_get(X, J)? != ZERO {
                        TEMP = vector_get(X, J)?;
                        K = KK;
                        source_do!(I, N, source_add(J, 1)?, -1, {
                            let rust_value = complex_sum(
                                vector_get(X, I)?,
                                complex_product(TEMP, packed_get(AP, K)?),
                            );
                            vector_set(X, I, rust_value)?;
                            K = source_sub(K, 1)?;
                        });
                        if NOUNIT {
                            let rust_value = complex_product(
                                vector_get(X, J)?,
                                packed_get(AP, source_add(source_sub(KK, N)?, J)?)?,
                            );
                            vector_set(X, J, rust_value)?;
                        }
                    }
                    KK = source_sub(KK, source_add(source_sub(N, J)?, 1)?)?;
                });
            } else {
                KX = Some(source_add(
                    source_assigned(KX),
                    source_mul(source_sub(N, 1)?, INCX)?,
                )?);
                JX = source_assigned(KX);
                source_do!(J, N, 1, -1, {
                    if vector_get(X, JX)? != ZERO {
                        TEMP = vector_get(X, JX)?;
                        IX = source_assigned(KX);
                        source_do!(
                            K,
                            KK,
                            source_sub(KK, source_sub(N, source_add(J, 1)?)?)?,
                            -1,
                            {
                                let rust_value = complex_sum(
                                    vector_get(X, IX)?,
                                    complex_product(TEMP, packed_get(AP, K)?),
                                );
                                vector_set(X, IX, rust_value)?;
                                IX = source_sub(IX, INCX)?;
                            }
                        );
                        if NOUNIT {
                            let rust_value = complex_product(
                                vector_get(X, JX)?,
                                packed_get(AP, source_add(source_sub(KK, N)?, J)?)?,
                            );
                            vector_set(X, JX, rust_value)?;
                        }
                    }
                    JX = source_sub(JX, INCX)?;
                    KK = source_sub(KK, source_add(source_sub(N, J)?, 1)?)?;
                });
            }
        }
    } else {
        if LSAME(UPLO, b'U') {
            KK = source_packed_last(N)?;
            if INCX == 1 {
                source_do!(J, N, 1, -1, {
                    TEMP = vector_get(X, J)?;
                    K = source_sub(KK, 1)?;
                    if NOCONJ {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, packed_get(AP, KK)?);
                        }
                        source_do!(I, source_sub(J, 1)?, 1, -1, {
                            TEMP = complex_sum(
                                TEMP,
                                complex_product(packed_get(AP, K)?, vector_get(X, I)?),
                            );
                            K = source_sub(K, 1)?;
                        });
                    } else {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, DCONJG(packed_get(AP, KK)?));
                        }
                        source_do!(I, source_sub(J, 1)?, 1, -1, {
                            TEMP = complex_sum(
                                TEMP,
                                complex_product(DCONJG(packed_get(AP, K)?), vector_get(X, I)?),
                            );
                            K = source_sub(K, 1)?;
                        });
                    }
                    vector_set(X, J, TEMP)?;
                    KK = source_sub(KK, J)?;
                });
            } else {
                JX = source_add(source_assigned(KX), source_mul(source_sub(N, 1)?, INCX)?)?;
                source_do!(J, N, 1, -1, {
                    TEMP = vector_get(X, JX)?;
                    IX = JX;
                    if NOCONJ {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, packed_get(AP, KK)?);
                        }
                        source_do!(
                            K,
                            source_sub(KK, 1)?,
                            source_add(source_sub(KK, J)?, 1)?,
                            -1,
                            {
                                IX = source_sub(IX, INCX)?;
                                TEMP = complex_sum(
                                    TEMP,
                                    complex_product(packed_get(AP, K)?, vector_get(X, IX)?),
                                );
                            }
                        );
                    } else {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, DCONJG(packed_get(AP, KK)?));
                        }
                        source_do!(
                            K,
                            source_sub(KK, 1)?,
                            source_add(source_sub(KK, J)?, 1)?,
                            -1,
                            {
                                IX = source_sub(IX, INCX)?;
                                TEMP = complex_sum(
                                    TEMP,
                                    complex_product(DCONJG(packed_get(AP, K)?), vector_get(X, IX)?),
                                );
                            }
                        );
                    }
                    vector_set(X, JX, TEMP)?;
                    JX = source_sub(JX, INCX)?;
                    KK = source_sub(KK, J)?;
                });
            }
        } else {
            KK = 1;
            if INCX == 1 {
                source_do!(J, 1, N, 1, {
                    TEMP = vector_get(X, J)?;
                    K = source_add(KK, 1)?;
                    if NOCONJ {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, packed_get(AP, KK)?);
                        }
                        source_do!(I, source_add(J, 1)?, N, 1, {
                            TEMP = complex_sum(
                                TEMP,
                                complex_product(packed_get(AP, K)?, vector_get(X, I)?),
                            );
                            K = source_add(K, 1)?;
                        });
                    } else {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, DCONJG(packed_get(AP, KK)?));
                        }
                        source_do!(I, source_add(J, 1)?, N, 1, {
                            TEMP = complex_sum(
                                TEMP,
                                complex_product(DCONJG(packed_get(AP, K)?), vector_get(X, I)?),
                            );
                            K = source_add(K, 1)?;
                        });
                    }
                    vector_set(X, J, TEMP)?;
                    KK = source_add(KK, source_add(source_sub(N, J)?, 1)?)?;
                });
            } else {
                JX = source_assigned(KX);
                source_do!(J, 1, N, 1, {
                    TEMP = vector_get(X, JX)?;
                    IX = JX;
                    if NOCONJ {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, packed_get(AP, KK)?);
                        }
                        source_do!(
                            K,
                            source_add(KK, 1)?,
                            source_sub(source_add(KK, N)?, J)?,
                            1,
                            {
                                IX = source_add(IX, INCX)?;
                                TEMP = complex_sum(
                                    TEMP,
                                    complex_product(packed_get(AP, K)?, vector_get(X, IX)?),
                                );
                            }
                        );
                    } else {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, DCONJG(packed_get(AP, KK)?));
                        }
                        source_do!(
                            K,
                            source_add(KK, 1)?,
                            source_sub(source_add(KK, N)?, J)?,
                            1,
                            {
                                IX = source_add(IX, INCX)?;
                                TEMP = complex_sum(
                                    TEMP,
                                    complex_product(DCONJG(packed_get(AP, K)?), vector_get(X, IX)?),
                                );
                            }
                        );
                    }
                    vector_set(X, JX, TEMP)?;
                    JX = source_add(JX, INCX)?;
                    KK = source_add(KK, source_add(source_sub(N, J)?, 1)?)?;
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> Complex64 {
        Complex64 { re, im }
    }

    fn bits(value: Complex64) -> (u64, u64) {
        (value.re.to_bits(), value.im.to_bits())
    }

    #[test]
    fn triangles_transpose_conjugation_diagonals_and_signed_strides_keep_guards() {
        let AP = [c(2.0, 1.0), c(3.0, -2.0), c(5.0, -1.0)];
        let before: Vec<_> = AP.iter().copied().map(bits).collect();
        for UPLO in *b"ul" {
            for TRANS in *b"ntc" {
                for DIAG in *b"un" {
                    let expected = match (DIAG, UPLO, TRANS) {
                        (b'n', b'u', b'n') | (b'n', b'l', b't') => [c(39.0, -20.0), c(52.0, -26.0)],
                        (b'n', b'l', b'n') | (b'n', b'u', b't') => [c(12.0, 11.0), c(77.0, -34.0)],
                        (b'n', b'u', b'c') => [c(16.0, -3.0), c(75.0, 16.0)],
                        (b'n', b'l', b'c') => [c(55.0, 10.0), c(58.0, -4.0)],
                        (b'u', b'u', b'n') | (b'u', b'l', b't') => [c(34.0, -29.0), c(11.0, -3.0)],
                        (b'u', b'l', b'n') | (b'u', b'u', b't') => [c(7.0, 2.0), c(36.0, -11.0)],
                        (b'u', b'u', b'c') => [c(7.0, 2.0), c(28.0, 17.0)],
                        (b'u', b'l', b'c') => [c(46.0, 15.0), c(11.0, -3.0)],
                        _ => unreachable!(),
                    };
                    for INCX in [1_i32, 2, -1, -3] {
                        let last = INCX.unsigned_abs() as usize;
                        let (first, second) = if INCX > 0 { (0, last) } else { (last, 0) };
                        let guard = c(f64::from_bits(0x7ff0_0000_0000_02a5), -0.0);
                        let mut X = vec![guard; last + 3];
                        X[first] = c(7.0, 2.0);
                        X[second] = c(11.0, -3.0);
                        let X_before: Vec<_> = X.iter().copied().map(bits).collect();
                        ZTPMV(UPLO, TRANS, DIAG, 2, &AP, &mut X, INCX).unwrap();
                        assert_eq!(bits(X[first]), bits(expected[0]));
                        assert_eq!(bits(X[second]), bits(expected[1]));
                        assert_eq!(AP.iter().copied().map(bits).collect::<Vec<_>>(), before);
                        for (index, value) in X.iter().copied().enumerate() {
                            if index != first && index != second {
                                assert_eq!(bits(value), X_before[index]);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn info_priority_precedes_empty_return_and_empty_skips_starts() {
        for (UPLO, TRANS, DIAG, N, INCX, INFO) in [
            (b'?', b'?', b'?', -1, 0, 1),
            (b'U', b'?', b'?', -1, 0, 2),
            (b'U', b'N', b'?', -1, 0, 3),
            (b'U', b'N', b'U', -1, 0, 4),
            (b'U', b'N', b'U', 0, 0, 7),
        ] {
            assert_eq!(
                ZTPMV(UPLO, TRANS, DIAG, N, &[], &mut [], INCX),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZTPMV ", INFO)
                })
            );
        }
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1, i32::MIN, i32::MAX] {
                    ZTPMV(UPLO, TRANS, b'U', 0, &[], &mut [], INCX).unwrap();
                }
            }
        }
    }

    #[test]
    fn unit_singleton_transports_both_raw_components_without_diagonal_reads() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1, 2, -1, -3] {
                    for word in [
                        0,
                        0x8000_0000_0000_0000,
                        0x7ff8_0000_0000_00a5,
                        0xfff0_0000_0000_00b6,
                    ] {
                        let mut X = [c(
                            f64::from_bits(word),
                            f64::from_bits(word ^ (1_u64 << 63)),
                        )];
                        let before = bits(X[0]);
                        ZTPMV(UPLO, TRANS, b'U', 1, &[], &mut X, INCX).unwrap();
                        assert_eq!(bits(X[0]), before);
                    }
                }
            }
        }
    }

    #[test]
    fn nontranspose_complex_zero_columns_skip_all_packed_reads() {
        for UPLO in *b"UL" {
            for INCX in [1_i32, 2, -1, -3] {
                let len = 1 + 2 * INCX.unsigned_abs() as usize;
                let mut X = vec![c(-0.0, 0.0); len];
                let before: Vec<_> = X.iter().copied().map(bits).collect();
                ZTPMV(UPLO, b'N', b'N', 3, &[], &mut X, INCX).unwrap();
                assert_eq!(X.iter().copied().map(bits).collect::<Vec<_>>(), before);
            }
        }
    }

    #[test]
    fn transpose_and_conjugate_zero_still_read_nonunit_diagonals() {
        for UPLO in *b"UL" {
            for TRANS in *b"TC" {
                let mut X = [c(-0.0, 0.0)];
                assert_eq!(
                    ZTPMV(UPLO, TRANS, b'N', 1, &[], &mut X, 1),
                    Err(MatrixError::InsufficientStorage {
                        array: "AP",
                        required: 1,
                        actual: 0
                    })
                );
                assert_eq!(bits(X[0]), bits(c(-0.0, 0.0)));
            }
        }
    }

    #[test]
    fn reached_missing_diagonal_retains_prior_complex_offdiagonal_store() {
        let mut X = [c(3.0, 1.0), c(2.0, -1.0)];
        assert_eq!(
            ZTPMV(b'U', b'N', b'N', 2, &[c(1.0, 0.0), c(5.0, 2.0)], &mut X, 1),
            Err(MatrixError::InsufficientStorage {
                array: "AP",
                required: 3,
                actual: 2
            })
        );
        assert_eq!(X, [c(15.0, 0.0), c(2.0, -1.0)]);
    }

    #[test]
    fn packed_integer_multiplication_is_checked_only_in_reached_branches() {
        assert_eq!(source_packed_last(46_340), Ok(1_073_720_970));
        assert_eq!(
            source_packed_last(46_341),
            Err(MatrixError::IntegerOverflow)
        );
        for (UPLO, TRANS) in [(b'L', b'N'), (b'U', b'T'), (b'U', b'C')] {
            assert_eq!(
                ZTPMV(UPLO, TRANS, b'U', 46_341, &[], &mut [], 1),
                Err(MatrixError::IntegerOverflow)
            );
        }
        for (UPLO, TRANS) in [(b'U', b'N'), (b'L', b'T'), (b'L', b'C')] {
            assert_eq!(
                ZTPMV(UPLO, TRANS, b'U', 46_341, &[], &mut [], 1),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 1,
                    actual: 0
                })
            );
        }
    }

    #[test]
    fn terminal_stride_overflow_retains_full_complex_diagonal_store() {
        let mut X = [c(3.0, 1.0)];
        assert_eq!(
            ZTPMV(b'U', b'N', b'N', 1, &[c(2.0, -1.0)], &mut X, i32::MAX),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(X, [c(7.0, -1.0)]);
    }

    #[test]
    fn zero_imaginary_diagonal_still_uses_full_complex_multiply() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                let mut X = [c(1.0, 0.0)];
                ZTPMV(UPLO, TRANS, b'N', 1, &[c(f64::INFINITY, 0.0)], &mut X, 1).unwrap();
                assert_eq!(X[0].re, f64::INFINITY);
                assert!(X[0].im.is_nan());
                let mut X = [c(0.0, 1.0)];
                ZTPMV(UPLO, TRANS, b'N', 1, &[c(f64::INFINITY, 0.0)], &mut X, 1).unwrap();
                assert!(X[0].re.is_nan());
                assert_eq!(X[0].im, f64::INFINITY);
            }
        }
    }
}
