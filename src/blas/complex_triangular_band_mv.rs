// Derived from Reference BLAS3.7.0 BLAS/SRC/ztbmv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Original triangular band matrix-vector multiplication, without FFI.
//!
//! Keep all twenty DO sites, current-X predicates, scalar product order,
//! moving band windows and reached INTEGER expressions. A is readonly and
//! disjoint from mutable X. Unit diagonals are not read; reached safe errors
//! retain earlier stores. KX=None records source definedness only.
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

fn vector_index(index: i32) -> Result<usize, MatrixError> {
    usize::try_from(index.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)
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

fn matrix_get(
    values: &[Complex64],
    row: i32,
    column: i32,
    leading: i32,
) -> Result<Complex64, MatrixError> {
    let row = vector_index(row)?;
    let column = vector_index(column)?;
    let leading = usize::try_from(leading).map_err(|_| MatrixError::IntegerOverflow)?;
    let index = column
        .checked_mul(leading)
        .and_then(|value| value.checked_add(row))
        .ok_or(MatrixError::IntegerOverflow)?;
    values
        .get(index)
        .copied()
        .ok_or(MatrixError::InsufficientStorage {
            array: "A",
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual: values.len(),
        })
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
        event: XERBLA(b"ZTBMV ", INFO),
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
            $index = $index.checked_add(source_step).ok_or(MatrixError::IntegerOverflow)?;
        }
    }};
}

fn source_add(left: i32, right: i32) -> Result<i32, MatrixError> {
    left.checked_add(right).ok_or(MatrixError::IntegerOverflow)
}

fn source_sub(left: i32, right: i32) -> Result<i32, MatrixError> {
    left.checked_sub(right).ok_or(MatrixError::IntegerOverflow)
}

fn source_mul(left: i32, right: i32) -> Result<i32, MatrixError> {
    left.checked_mul(right).ok_or(MatrixError::IntegerOverflow)
}

/// Replace X by op(A)*X using the original in-place triangular band loops.
pub fn ZTBMV(
    UPLO: u8,
    TRANS: u8,
    DIAG: u8,
    N: i32,
    K: i32,
    A: &[Complex64],
    LDA: i32,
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
    let KPLUS1;
    let mut KX;
    let mut L;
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
    } else if K < 0 {
        INFO = 5;
    } else if LDA < source_add(K, 1)? {
        INFO = 7;
    } else if INCX == 0 {
        INFO = 9;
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
            KPLUS1 = source_add(K, 1)?;
            if INCX == 1 {
                source_do!(J, 1, N, 1, {
                    if vector_get(X, J)? != ZERO {
                        TEMP = vector_get(X, J)?;
                        L = source_sub(KPLUS1, J)?;
                        source_do!(I, 1.max(source_sub(J, K)?), source_sub(J, 1)?, 1, {
                            let rust_value = complex_sum(
                                vector_get(X, I)?,
                                complex_product(TEMP, matrix_get(A, source_add(L, I)?, J, LDA)?),
                            );
                            vector_set(X, I, rust_value)?;
                        });
                        if NOUNIT {
                            let rust_value =
                                complex_product(vector_get(X, J)?, matrix_get(A, KPLUS1, J, LDA)?);
                            vector_set(X, J, rust_value)?;
                        }
                    }
                });
            } else {
                JX = source_assigned(KX);
                source_do!(J, 1, N, 1, {
                    if vector_get(X, JX)? != ZERO {
                        TEMP = vector_get(X, JX)?;
                        IX = source_assigned(KX);
                        L = source_sub(KPLUS1, J)?;
                        source_do!(I, 1.max(source_sub(J, K)?), source_sub(J, 1)?, 1, {
                            let rust_value = complex_sum(
                                vector_get(X, IX)?,
                                complex_product(TEMP, matrix_get(A, source_add(L, I)?, J, LDA)?),
                            );
                            vector_set(X, IX, rust_value)?;
                            IX = source_add(IX, INCX)?;
                        });
                        if NOUNIT {
                            let rust_value =
                                complex_product(vector_get(X, JX)?, matrix_get(A, KPLUS1, J, LDA)?);
                            vector_set(X, JX, rust_value)?;
                        }
                    }
                    JX = source_add(JX, INCX)?;
                    if J > K {
                        KX = Some(source_add(source_assigned(KX), INCX)?);
                    }
                });
            }
        } else {
            if INCX == 1 {
                source_do!(J, N, 1, -1, {
                    if vector_get(X, J)? != ZERO {
                        TEMP = vector_get(X, J)?;
                        L = source_sub(1, J)?;
                        source_do!(I, N.min(source_add(J, K)?), source_add(J, 1)?, -1, {
                            let rust_value = complex_sum(
                                vector_get(X, I)?,
                                complex_product(TEMP, matrix_get(A, source_add(L, I)?, J, LDA)?),
                            );
                            vector_set(X, I, rust_value)?;
                        });
                        if NOUNIT {
                            let rust_value =
                                complex_product(vector_get(X, J)?, matrix_get(A, 1, J, LDA)?);
                            vector_set(X, J, rust_value)?;
                        }
                    }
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
                        L = source_sub(1, J)?;
                        source_do!(I, N.min(source_add(J, K)?), source_add(J, 1)?, -1, {
                            let rust_value = complex_sum(
                                vector_get(X, IX)?,
                                complex_product(TEMP, matrix_get(A, source_add(L, I)?, J, LDA)?),
                            );
                            vector_set(X, IX, rust_value)?;
                            IX = source_sub(IX, INCX)?;
                        });
                        if NOUNIT {
                            let rust_value =
                                complex_product(vector_get(X, JX)?, matrix_get(A, 1, J, LDA)?);
                            vector_set(X, JX, rust_value)?;
                        }
                    }
                    JX = source_sub(JX, INCX)?;
                    if source_sub(N, J)? >= K {
                        KX = Some(source_sub(source_assigned(KX), INCX)?);
                    }
                });
            }
        }
    } else {
        if LSAME(UPLO, b'U') {
            KPLUS1 = source_add(K, 1)?;
            if INCX == 1 {
                source_do!(J, N, 1, -1, {
                    TEMP = vector_get(X, J)?;
                    L = source_sub(KPLUS1, J)?;
                    if NOCONJ {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, matrix_get(A, KPLUS1, J, LDA)?);
                        }
                        source_do!(I, source_sub(J, 1)?, 1.max(source_sub(J, K)?), -1, {
                            TEMP = complex_sum(
                                TEMP,
                                complex_product(
                                    matrix_get(A, source_add(L, I)?, J, LDA)?,
                                    vector_get(X, I)?,
                                ),
                            );
                        });
                    } else {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, DCONJG(matrix_get(A, KPLUS1, J, LDA)?));
                        }
                        source_do!(I, source_sub(J, 1)?, 1.max(source_sub(J, K)?), -1, {
                            TEMP = complex_sum(
                                TEMP,
                                complex_product(
                                    DCONJG(matrix_get(A, source_add(L, I)?, J, LDA)?),
                                    vector_get(X, I)?,
                                ),
                            );
                        });
                    }
                    vector_set(X, J, TEMP)?;
                });
            } else {
                KX = Some(source_add(
                    source_assigned(KX),
                    source_mul(source_sub(N, 1)?, INCX)?,
                )?);
                JX = source_assigned(KX);
                source_do!(J, N, 1, -1, {
                    TEMP = vector_get(X, JX)?;
                    KX = Some(source_sub(source_assigned(KX), INCX)?);
                    IX = source_assigned(KX);
                    L = source_sub(KPLUS1, J)?;
                    if NOCONJ {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, matrix_get(A, KPLUS1, J, LDA)?);
                        }
                        source_do!(I, source_sub(J, 1)?, 1.max(source_sub(J, K)?), -1, {
                            TEMP = complex_sum(
                                TEMP,
                                complex_product(
                                    matrix_get(A, source_add(L, I)?, J, LDA)?,
                                    vector_get(X, IX)?,
                                ),
                            );
                            IX = source_sub(IX, INCX)?;
                        });
                    } else {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, DCONJG(matrix_get(A, KPLUS1, J, LDA)?));
                        }
                        source_do!(I, source_sub(J, 1)?, 1.max(source_sub(J, K)?), -1, {
                            TEMP = complex_sum(
                                TEMP,
                                complex_product(
                                    DCONJG(matrix_get(A, source_add(L, I)?, J, LDA)?),
                                    vector_get(X, IX)?,
                                ),
                            );
                            IX = source_sub(IX, INCX)?;
                        });
                    }
                    vector_set(X, JX, TEMP)?;
                    JX = source_sub(JX, INCX)?;
                });
            }
        } else {
            if INCX == 1 {
                source_do!(J, 1, N, 1, {
                    TEMP = vector_get(X, J)?;
                    L = source_sub(1, J)?;
                    if NOCONJ {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, matrix_get(A, 1, J, LDA)?);
                        }
                        source_do!(I, source_add(J, 1)?, N.min(source_add(J, K)?), 1, {
                            TEMP = complex_sum(
                                TEMP,
                                complex_product(
                                    matrix_get(A, source_add(L, I)?, J, LDA)?,
                                    vector_get(X, I)?,
                                ),
                            );
                        });
                    } else {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, DCONJG(matrix_get(A, 1, J, LDA)?));
                        }
                        source_do!(I, source_add(J, 1)?, N.min(source_add(J, K)?), 1, {
                            TEMP = complex_sum(
                                TEMP,
                                complex_product(
                                    DCONJG(matrix_get(A, source_add(L, I)?, J, LDA)?),
                                    vector_get(X, I)?,
                                ),
                            );
                        });
                    }
                    vector_set(X, J, TEMP)?;
                });
            } else {
                JX = source_assigned(KX);
                source_do!(J, 1, N, 1, {
                    TEMP = vector_get(X, JX)?;
                    KX = Some(source_add(source_assigned(KX), INCX)?);
                    IX = source_assigned(KX);
                    L = source_sub(1, J)?;
                    if NOCONJ {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, matrix_get(A, 1, J, LDA)?);
                        }
                        source_do!(I, source_add(J, 1)?, N.min(source_add(J, K)?), 1, {
                            TEMP = complex_sum(
                                TEMP,
                                complex_product(
                                    matrix_get(A, source_add(L, I)?, J, LDA)?,
                                    vector_get(X, IX)?,
                                ),
                            );
                            IX = source_add(IX, INCX)?;
                        });
                    } else {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, DCONJG(matrix_get(A, 1, J, LDA)?));
                        }
                        source_do!(I, source_add(J, 1)?, N.min(source_add(J, K)?), 1, {
                            TEMP = complex_sum(
                                TEMP,
                                complex_product(
                                    DCONJG(matrix_get(A, source_add(L, I)?, J, LDA)?),
                                    vector_get(X, IX)?,
                                ),
                            );
                            IX = source_add(IX, INCX)?;
                        });
                    }
                    vector_set(X, JX, TEMP)?;
                    JX = source_add(JX, INCX)?;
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
    fn triangles_conjugation_diagonals_strides_and_band_edges_keep_guards() {
        for UPLO in *b"ul" {
            for TRANS in *b"ntc" {
                for DIAG in *b"un" {
                    for K in [0_i32, 1, 3] {
                        let expected = if K == 0 {
                            match (DIAG, TRANS) {
                                (b'u', _) => [c(7.0, 2.0), c(11.0, -3.0)],
                                (b'n', b'c') => [c(16.0, -3.0), c(58.0, -4.0)],
                                _ => [c(12.0, 11.0), c(52.0, -26.0)],
                            }
                        } else {
                            match (DIAG, UPLO, TRANS) {
                                (b'n', b'u', b'n') | (b'n', b'l', b't') => {
                                    [c(39.0, -20.0), c(52.0, -26.0)]
                                }
                                (b'n', b'l', b'n') | (b'n', b'u', b't') => {
                                    [c(12.0, 11.0), c(77.0, -34.0)]
                                }
                                (b'n', b'u', b'c') => [c(16.0, -3.0), c(75.0, 16.0)],
                                (b'n', b'l', b'c') => [c(55.0, 10.0), c(58.0, -4.0)],
                                (b'u', b'u', b'n') | (b'u', b'l', b't') => {
                                    [c(34.0, -29.0), c(11.0, -3.0)]
                                }
                                (b'u', b'l', b'n') | (b'u', b'u', b't') => {
                                    [c(7.0, 2.0), c(36.0, -11.0)]
                                }
                                (b'u', b'u', b'c') => [c(7.0, 2.0), c(28.0, 17.0)],
                                (b'u', b'l', b'c') => [c(46.0, 15.0), c(11.0, -3.0)],
                                _ => unreachable!(),
                            }
                        };
                        let LDA = K + 3;
                        let guard = c(f64::from_bits(0x7ff0_0000_0000_02a5), -0.0);
                        let mut A = vec![guard; (2 * LDA + 2) as usize];
                        let row = if UPLO == b'u' { K as usize } else { 0 };
                        A[row] = c(2.0, 1.0);
                        A[LDA as usize + row] = c(5.0, -1.0);
                        if K != 0 {
                            if UPLO == b'u' {
                                A[(LDA + K - 1) as usize] = c(3.0, -2.0);
                            } else {
                                A[1] = c(3.0, -2.0);
                            }
                        }
                        let before: Vec<_> = A.iter().copied().map(bits).collect();
                        for INCX in [1_i32, 2, -1, -3] {
                            let last = INCX.unsigned_abs() as usize;
                            let (first, second) = if INCX > 0 { (0, last) } else { (last, 0) };
                            let mut X = vec![guard; last + 3];
                            X[first] = c(7.0, 2.0);
                            X[second] = c(11.0, -3.0);
                            let X_before: Vec<_> = X.iter().copied().map(bits).collect();
                            ZTBMV(UPLO, TRANS, DIAG, 2, K, &A, LDA, &mut X, INCX).unwrap();
                            assert_eq!(bits(X[first]), bits(expected[0]));
                            assert_eq!(bits(X[second]), bits(expected[1]));
                            assert_eq!(A.iter().copied().map(bits).collect::<Vec<_>>(), before);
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
    }

    #[test]
    fn info_priority_and_k_plus_one_precede_empty_return() {
        for (UPLO, TRANS, DIAG, N, K, LDA, INCX, INFO) in [
            (b'?', b'?', b'?', -1, -1, -1, 0, 1),
            (b'U', b'?', b'?', -1, -1, -1, 0, 2),
            (b'U', b'N', b'?', -1, -1, -1, 0, 3),
            (b'U', b'N', b'U', -1, -1, -1, 0, 4),
            (b'U', b'N', b'U', 0, -1, -1, 0, 5),
            (b'U', b'N', b'U', 0, 0, 0, 0, 7),
            (b'U', b'N', b'U', 0, 0, 1, 0, 9),
        ] {
            assert_eq!(
                ZTBMV(UPLO, TRANS, DIAG, N, K, &[], LDA, &mut [], INCX),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZTBMV ", INFO)
                })
            );
        }
        assert_eq!(
            ZTBMV(b'U', b'N', b'U', 0, i32::MAX, &[], i32::MAX, &mut [], 0),
            Err(MatrixError::IntegerOverflow)
        );
    }

    #[test]
    fn empty_return_skips_starts_and_unreached_band_work() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                ZTBMV(
                    UPLO,
                    TRANS,
                    b'N',
                    0,
                    i32::MAX - 1,
                    &[],
                    i32::MAX,
                    &mut [],
                    i32::MIN,
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn unit_singletons_keep_both_raw_components_and_skip_missing_diagonals() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1, 2, -1, -3] {
                    for K in [0, 1, i32::MAX - 1] {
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
                            ZTBMV(UPLO, TRANS, b'U', 1, K, &[], K + 1, &mut X, INCX).unwrap();
                            assert_eq!(bits(X[0]), before);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn complex_zero_skips_apply_only_to_nontranspose_columns() {
        for UPLO in *b"UL" {
            let mut X = [c(-0.0, 0.0); 3];
            ZTBMV(UPLO, b'N', b'N', 3, 1, &[], 2, &mut X, 1).unwrap();
            assert!(
                X.iter()
                    .copied()
                    .all(|value| bits(value) == bits(c(-0.0, 0.0)))
            );
            for TRANS in *b"TC" {
                assert_eq!(
                    ZTBMV(UPLO, TRANS, b'N', 1, 0, &[], 1, &mut X, 1),
                    Err(MatrixError::InsufficientStorage {
                        array: "A",
                        required: 1,
                        actual: 0
                    })
                );
            }
        }
    }

    #[test]
    fn missing_diagonal_retains_prior_complex_offdiagonal_store() {
        let mut X = [c(3.0, 1.0), c(2.0, -1.0)];
        assert_eq!(
            ZTBMV(
                b'U',
                b'N',
                b'N',
                2,
                1,
                &[c(0.0, 0.0), c(1.0, 0.0), c(5.0, 2.0)],
                2,
                &mut X,
                1
            ),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(X, [c(15.0, 0.0), c(2.0, -1.0)]);
    }

    #[test]
    fn pre_store_band_starts_and_post_store_stride_updates_remain_distinct() {
        for UPLO in *b"UL" {
            for TRANS in *b"TC" {
                let INCX = if UPLO == b'U' { i32::MIN } else { i32::MAX };
                let mut X = [c(3.0, 1.0)];
                assert_eq!(
                    ZTBMV(UPLO, TRANS, b'U', 1, 0, &[], 1, &mut X, INCX),
                    Err(MatrixError::IntegerOverflow)
                );
                assert_eq!(X, [c(3.0, 1.0)]);
            }
            let INCX = if UPLO == b'U' { i32::MAX } else { i32::MIN };
            let mut X = [c(3.0, 1.0)];
            assert_eq!(
                ZTBMV(UPLO, b'N', b'N', 1, 0, &[c(2.0, -1.0)], 1, &mut X, INCX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(X, [c(7.0, -1.0)]);
        }
    }

    #[test]
    fn j_plus_k_is_checked_before_min_but_skipped_zero_column_does_not_reach_it() {
        let mut X = [c(3.0, 0.0), c(2.0, 0.0)];
        assert_eq!(
            ZTBMV(b'L', b'N', b'U', 2, i32::MAX - 1, &[], i32::MAX, &mut X, 1),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(X, [c(3.0, 0.0), c(2.0, 0.0)]);
        let mut X = [c(3.0, 0.0), c(0.0, 0.0)];
        ZTBMV(
            b'L',
            b'N',
            b'U',
            2,
            i32::MAX - 1,
            &[c(0.0, 0.0), c(2.0, 0.0)],
            i32::MAX,
            &mut X,
            1,
        )
        .unwrap();
        assert_eq!(X, [c(3.0, 0.0), c(6.0, 0.0)]);
    }

    #[test]
    fn zero_width_unit_band_transports_entire_complex_vector_without_a() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1_i32, 2, -1, -3] {
                    let len = 1 + 2 * INCX.unsigned_abs() as usize;
                    let mut X = vec![
                        c(
                            f64::from_bits(0x7ff0_0000_0000_00a5),
                            f64::from_bits(0xfff8_0000_0000_00b6)
                        );
                        len + 2
                    ];
                    X[0] = c(-0.0, 0.0);
                    X[len - 1] = c(1.0, -1.0);
                    let before: Vec<_> = X.iter().copied().map(bits).collect();
                    ZTBMV(UPLO, TRANS, b'U', 3, 0, &[], 1, &mut X, INCX).unwrap();
                    assert_eq!(X.iter().copied().map(bits).collect::<Vec<_>>(), before);
                }
            }
        }
    }

    #[test]
    fn zero_imaginary_diagonal_still_uses_full_complex_multiply() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                let mut X = [c(1.0, 0.0)];
                ZTBMV(
                    UPLO,
                    TRANS,
                    b'N',
                    1,
                    0,
                    &[c(f64::INFINITY, 0.0)],
                    1,
                    &mut X,
                    1,
                )
                .unwrap();
                assert_eq!(X[0].re, f64::INFINITY);
                assert!(X[0].im.is_nan());
                let mut X = [c(0.0, 1.0)];
                ZTBMV(
                    UPLO,
                    TRANS,
                    b'N',
                    1,
                    0,
                    &[c(f64::INFINITY, 0.0)],
                    1,
                    &mut X,
                    1,
                )
                .unwrap();
                assert!(X[0].re.is_nan());
                assert_eq!(X[0].im, f64::INFINITY);
            }
        }
    }
}
