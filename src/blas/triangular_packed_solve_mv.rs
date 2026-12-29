// Derived from Reference BLAS3.7.0 BLAS/SRC/dtpsv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Unregistered full DTPSV source candidate. Native/type/numerical checks pending.
//!
//! Keep all sixteen DO sites, packed KK/K integer grouping, current-X zero
//! tests and scalar division/subtraction order. AP is readonly and disjoint
//! from mutable X. Only original upper-N and lower-T/C evaluate N*(N+1)/2,
//! after starts, with checked original multiplication before division.
//! Unit diagonals are not read. Reached errors retain earlier stores.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    clippy::collapsible_else_if,
    reason = "Preserve the original declarations, branches and reached statements"
)]

use super::matrix::{LSAME, MatrixError};
use crate::lapack::XERBLA;

fn vector_index(index: i32) -> Result<usize, MatrixError> {
    usize::try_from(index.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)
}

fn vector_get(values: &[f64], index: i32) -> Result<f64, MatrixError> {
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

fn vector_set(values: &mut [f64], index: i32, value: f64) -> Result<(), MatrixError> {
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

fn packed_get(values: &[f64], index: i32) -> Result<f64, MatrixError> {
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
    N.checked_add(1)
        .and_then(|value| N.checked_mul(value))
        .map(|value| value / 2)
        .ok_or(MatrixError::IntegerOverflow)
}

fn source_assigned(value: Option<i32>) -> i32 {
    value.expect("the original KX is assigned before every reached nonunit use")
}

fn illegal(INFO: i32) -> MatrixError {
    MatrixError::Xerbla {
        event: XERBLA(b"DTPSV ", INFO),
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

/// Solve op(A)*X=X in place with the original packed triangular algorithm.
pub fn DTPSV(
    UPLO: u8,
    TRANS: u8,
    DIAG: u8,
    N: i32,
    AP: &[f64],
    X: &mut [f64],
    INCX: i32,
) -> Result<(), MatrixError> {
    const ZERO: f64 = 0.0;
    let mut TEMP;
    let mut I;
    let mut INFO;
    let mut IX;
    let mut J;
    let mut JX;
    let mut K;
    let mut KK;
    let mut KX;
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
    NOUNIT = LSAME(DIAG, b'N');
    if INCX <= 0 {
        KX = Some(
            1_i32
                .checked_sub(
                    N.checked_sub(1)
                        .and_then(|value| value.checked_mul(INCX))
                        .ok_or(MatrixError::IntegerOverflow)?,
                )
                .ok_or(MatrixError::IntegerOverflow)?,
        );
    } else if INCX != 1 {
        KX = Some(1);
    } else {
        KX = None;
    }

    if LSAME(TRANS, b'N') {
        if LSAME(UPLO, b'U') {
            KK = source_packed_last(N)?;
            if INCX == 1 {
                source_do!(J, N, 1, -1, {
                    if vector_get(X, J)? != ZERO {
                        if NOUNIT {
                            let rust_value = vector_get(X, J)? / packed_get(AP, KK)?;
                            vector_set(X, J, rust_value)?;
                        }
                        TEMP = vector_get(X, J)?;
                        K = KK.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?;
                        source_do!(
                            I,
                            J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                            1,
                            -1,
                            {
                                let rust_value = vector_get(X, I)? - TEMP * packed_get(AP, K)?;
                                vector_set(X, I, rust_value)?;
                                K = K.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?;
                            }
                        );
                    }
                    KK = KK.checked_sub(J).ok_or(MatrixError::IntegerOverflow)?;
                });
            } else {
                JX = source_assigned(KX)
                    .checked_add(
                        N.checked_sub(1)
                            .and_then(|value| value.checked_mul(INCX))
                            .ok_or(MatrixError::IntegerOverflow)?,
                    )
                    .ok_or(MatrixError::IntegerOverflow)?;
                source_do!(J, N, 1, -1, {
                    if vector_get(X, JX)? != ZERO {
                        if NOUNIT {
                            let rust_value = vector_get(X, JX)? / packed_get(AP, KK)?;
                            vector_set(X, JX, rust_value)?;
                        }
                        TEMP = vector_get(X, JX)?;
                        IX = JX;
                        source_do!(
                            K,
                            KK.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                            KK.checked_sub(J)
                                .and_then(|value| value.checked_add(1))
                                .ok_or(MatrixError::IntegerOverflow)?,
                            -1,
                            {
                                IX = IX.checked_sub(INCX).ok_or(MatrixError::IntegerOverflow)?;
                                let rust_value = vector_get(X, IX)? - TEMP * packed_get(AP, K)?;
                                vector_set(X, IX, rust_value)?;
                            }
                        );
                    }
                    JX = JX.checked_sub(INCX).ok_or(MatrixError::IntegerOverflow)?;
                    KK = KK.checked_sub(J).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
        } else {
            KK = 1;
            if INCX == 1 {
                source_do!(J, 1, N, 1, {
                    if vector_get(X, J)? != ZERO {
                        if NOUNIT {
                            let rust_value = vector_get(X, J)? / packed_get(AP, KK)?;
                            vector_set(X, J, rust_value)?;
                        }
                        TEMP = vector_get(X, J)?;
                        K = KK.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                        source_do!(
                            I,
                            J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                            N,
                            1,
                            {
                                let rust_value = vector_get(X, I)? - TEMP * packed_get(AP, K)?;
                                vector_set(X, I, rust_value)?;
                                K = K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                            }
                        );
                    }
                    KK = KK
                        .checked_add(
                            N.checked_sub(J)
                                .and_then(|value| value.checked_add(1))
                                .ok_or(MatrixError::IntegerOverflow)?,
                        )
                        .ok_or(MatrixError::IntegerOverflow)?;
                });
            } else {
                JX = source_assigned(KX);
                source_do!(J, 1, N, 1, {
                    if vector_get(X, JX)? != ZERO {
                        if NOUNIT {
                            let rust_value = vector_get(X, JX)? / packed_get(AP, KK)?;
                            vector_set(X, JX, rust_value)?;
                        }
                        TEMP = vector_get(X, JX)?;
                        IX = JX;
                        source_do!(
                            K,
                            KK.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                            KK.checked_add(N)
                                .and_then(|value| value.checked_sub(J))
                                .ok_or(MatrixError::IntegerOverflow)?,
                            1,
                            {
                                IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                                let rust_value = vector_get(X, IX)? - TEMP * packed_get(AP, K)?;
                                vector_set(X, IX, rust_value)?;
                            }
                        );
                    }
                    JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                    KK = KK
                        .checked_add(
                            N.checked_sub(J)
                                .and_then(|value| value.checked_add(1))
                                .ok_or(MatrixError::IntegerOverflow)?,
                        )
                        .ok_or(MatrixError::IntegerOverflow)?;
                });
            }
        }
    } else {
        if LSAME(UPLO, b'U') {
            KK = 1;
            if INCX == 1 {
                source_do!(J, 1, N, 1, {
                    TEMP = vector_get(X, J)?;
                    K = KK;
                    source_do!(
                        I,
                        1,
                        J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        1,
                        {
                            TEMP = TEMP - packed_get(AP, K)? * vector_get(X, I)?;
                            K = K.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
                        }
                    );
                    if NOUNIT {
                        TEMP = TEMP
                            / packed_get(
                                AP,
                                KK.checked_add(J)
                                    .and_then(|value| value.checked_sub(1))
                                    .ok_or(MatrixError::IntegerOverflow)?,
                            )?;
                    }
                    vector_set(X, J, TEMP)?;
                    KK = KK.checked_add(J).ok_or(MatrixError::IntegerOverflow)?;
                });
            } else {
                JX = source_assigned(KX);
                source_do!(J, 1, N, 1, {
                    TEMP = vector_get(X, JX)?;
                    IX = source_assigned(KX);
                    source_do!(
                        K,
                        KK,
                        KK.checked_add(J)
                            .and_then(|value| value.checked_sub(2))
                            .ok_or(MatrixError::IntegerOverflow)?,
                        1,
                        {
                            TEMP = TEMP - packed_get(AP, K)? * vector_get(X, IX)?;
                            IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        }
                    );
                    if NOUNIT {
                        TEMP = TEMP
                            / packed_get(
                                AP,
                                KK.checked_add(J)
                                    .and_then(|value| value.checked_sub(1))
                                    .ok_or(MatrixError::IntegerOverflow)?,
                            )?;
                    }
                    vector_set(X, JX, TEMP)?;
                    JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                    KK = KK.checked_add(J).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
        } else {
            KK = source_packed_last(N)?;
            if INCX == 1 {
                source_do!(J, N, 1, -1, {
                    TEMP = vector_get(X, J)?;
                    K = KK;
                    source_do!(
                        I,
                        N,
                        J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                        -1,
                        {
                            TEMP = TEMP - packed_get(AP, K)? * vector_get(X, I)?;
                            K = K.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?;
                        }
                    );
                    if NOUNIT {
                        TEMP = TEMP
                            / packed_get(
                                AP,
                                KK.checked_sub(N)
                                    .and_then(|value| value.checked_add(J))
                                    .ok_or(MatrixError::IntegerOverflow)?,
                            )?;
                    }
                    vector_set(X, J, TEMP)?;
                    KK = KK
                        .checked_sub(
                            N.checked_sub(J)
                                .and_then(|value| value.checked_add(1))
                                .ok_or(MatrixError::IntegerOverflow)?,
                        )
                        .ok_or(MatrixError::IntegerOverflow)?;
                });
            } else {
                KX = Some(
                    source_assigned(KX)
                        .checked_add(
                            N.checked_sub(1)
                                .and_then(|value| value.checked_mul(INCX))
                                .ok_or(MatrixError::IntegerOverflow)?,
                        )
                        .ok_or(MatrixError::IntegerOverflow)?,
                );
                JX = source_assigned(KX);
                source_do!(J, N, 1, -1, {
                    TEMP = vector_get(X, JX)?;
                    IX = source_assigned(KX);
                    source_do!(
                        K,
                        KK,
                        KK.checked_sub(
                            N.checked_sub(J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?)
                                .ok_or(MatrixError::IntegerOverflow)?
                        )
                        .ok_or(MatrixError::IntegerOverflow)?,
                        -1,
                        {
                            TEMP = TEMP - packed_get(AP, K)? * vector_get(X, IX)?;
                            IX = IX.checked_sub(INCX).ok_or(MatrixError::IntegerOverflow)?;
                        }
                    );
                    if NOUNIT {
                        TEMP = TEMP
                            / packed_get(
                                AP,
                                KK.checked_sub(N)
                                    .and_then(|value| value.checked_add(J))
                                    .ok_or(MatrixError::IntegerOverflow)?,
                            )?;
                    }
                    vector_set(X, JX, TEMP)?;
                    JX = JX.checked_sub(INCX).ok_or(MatrixError::IntegerOverflow)?;
                    KK = KK
                        .checked_sub(
                            N.checked_sub(J)
                                .and_then(|value| value.checked_add(1))
                                .ok_or(MatrixError::IntegerOverflow)?,
                        )
                        .ok_or(MatrixError::IntegerOverflow)?;
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn poison() -> f64 {
        f64::from_bits(0xFFF8_0000_0000_002A)
    }

    #[test]
    fn original_argument_priority_precedes_empty_return() {
        for (UPLO, TRANS, DIAG, N, INCX, INFO) in [
            (b'?', b'?', b'?', -1, 0, 1),
            (b'U', b'?', b'?', -1, 0, 2),
            (b'U', b'N', b'?', -1, 0, 3),
            (b'U', b'N', b'U', -1, 0, 4),
            (b'U', b'N', b'U', 0, 0, 7),
        ] {
            assert_eq!(
                DTPSV(UPLO, TRANS, DIAG, N, &[], &mut [], INCX),
                Err(illegal(INFO))
            );
        }
    }

    #[test]
    fn empty_return_skips_packed_product_starts_and_all_storage() {
        let mut X = [poison(), -0.0];
        let before = X.map(f64::to_bits);
        for UPLO in *b"Ul" {
            for TRANS in *b"NtC" {
                for DIAG in *b"Un" {
                    DTPSV(UPLO, TRANS, DIAG, 0, &[], &mut X, i32::MIN).unwrap();
                    assert_eq!(X.map(f64::to_bits), before);
                }
            }
        }
    }

    #[test]
    fn unit_singletons_skip_packed_diagonal_and_keep_raw_words() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1, 2, -2] {
                    for value in [poison(), -0.0, f64::INFINITY] {
                        let mut X = [poison(), value, poison()];
                        let before = X.map(f64::to_bits);
                        DTPSV(UPLO, TRANS, b'U', 1, &[], &mut X[1..], INCX).unwrap();
                        assert_eq!(X.map(f64::to_bits), before);
                    }
                }
            }
        }
    }

    #[test]
    fn all_six_operations_diag_and_signed_stride_paths_follow_packing() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for DIAG in *b"UN" {
                    let mut packed = if UPLO == b'U' {
                        [2.0, 2.0, 4.0, 1.0, 2.0, 8.0]
                    } else {
                        [2.0, 2.0, 1.0, 4.0, 2.0, 8.0]
                    };
                    if DIAG == b'U' {
                        for index in if UPLO == b'U' { [0, 2, 5] } else { [0, 3, 5] } {
                            packed[index] = poison();
                        }
                    }
                    let mut AP = [poison(); 9];
                    AP[1..7].copy_from_slice(&packed);
                    let before_AP = AP.map(f64::to_bits);
                    let upper_n_or_lower_t = (UPLO == b'U') == (TRANS == b'N');
                    let rhs = match (DIAG, upper_n_or_lower_t) {
                        (b'N', true) => [9.0, 14.0, 24.0],
                        (b'N', false) => [2.0, 10.0, 29.0],
                        (_, true) => [8.0, 8.0, 3.0],
                        (_, false) => [1.0, 4.0, 8.0],
                    };
                    for INCX in [1_i32, 2, -1, -2, 3, -3] {
                        let step = INCX.unsigned_abs() as usize;
                        let positions = if INCX > 0 {
                            [1, 1 + step, 1 + 2 * step]
                        } else {
                            [1 + 2 * step, 1 + step, 1]
                        };
                        let mut X = [poison(); 9];
                        for (position, value) in positions.into_iter().zip(rhs) {
                            X[position] = value;
                        }
                        let before = X.map(f64::to_bits);
                        DTPSV(UPLO, TRANS, DIAG, 3, &AP[1..], &mut X[1..], INCX).unwrap();
                        for (position, expected) in positions.into_iter().zip([1.0_f64, 2.0, 3.0]) {
                            assert_eq!(X[position].to_bits(), expected.to_bits());
                        }
                        for (index, value) in X.into_iter().enumerate() {
                            if !positions.contains(&index) {
                                assert_eq!(value.to_bits(), before[index]);
                            }
                        }
                        assert_eq!(AP.map(f64::to_bits), before_AP);
                    }
                }
            }
        }
    }

    #[test]
    fn no_transpose_zero_skip_does_not_skip_transposed_division() {
        for UPLO in *b"UL" {
            for INCX in [1, 2, -2] {
                let mut X = [-0.0_f64];
                DTPSV(UPLO, b'N', b'N', 1, &[], &mut X, INCX).unwrap();
                assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
                for TRANS in *b"TC" {
                    assert!(matches!(
                        DTPSV(UPLO, TRANS, b'N', 1, &[], &mut X, INCX),
                        Err(MatrixError::InsufficientStorage { array: "AP", .. })
                    ));
                    assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
                }
            }
        }
    }

    #[test]
    fn reached_missing_packed_diagonal_retains_distinct_store_prefixes() {
        let mut X = [2.0, 6.0];
        assert!(matches!(
            DTPSV(b'L', b'N', b'N', 2, &[2.0, 2.0], &mut X, 1),
            Err(MatrixError::InsufficientStorage {
                array: "AP",
                required: 3,
                actual: 2
            })
        ));
        assert_eq!(X, [1.0, 4.0]);
        let mut X = [2.0, 6.0];
        assert!(matches!(
            DTPSV(b'U', b'T', b'N', 2, &[2.0, 2.0], &mut X, 1),
            Err(MatrixError::InsufficientStorage {
                array: "AP",
                required: 3,
                actual: 2
            })
        ));
        assert_eq!(X, [1.0, 6.0]);
    }

    #[test]
    fn original_packed_product_is_checked_only_in_reached_branches() {
        for (UPLO, TRANS) in [(b'U', b'N'), (b'L', b'T'), (b'L', b'C')] {
            assert_eq!(
                DTPSV(UPLO, TRANS, b'U', 65_535, &[], &mut [], 1),
                Err(MatrixError::IntegerOverflow)
            );
        }
        for (UPLO, TRANS) in [(b'L', b'N'), (b'U', b'T'), (b'U', b'C')] {
            assert!(matches!(
                DTPSV(UPLO, TRANS, b'U', 65_535, &[], &mut [], 1),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 1,
                    actual: 0
                })
            ));
        }
        assert!(matches!(
            DTPSV(b'U', b'N', b'U', 46_340, &[], &mut [], 1),
            Err(MatrixError::InsufficientStorage {
                array: "X",
                required: 46_340,
                actual: 0
            })
        ));
    }

    #[test]
    fn reached_start_and_post_store_stride_overflows_preserve_prefix() {
        let mut X = [2.0, 6.0];
        let before = X.map(f64::to_bits);
        assert_eq!(
            DTPSV(b'U', b'N', b'U', 2, &[], &mut X, i32::MIN),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(X.map(f64::to_bits), before);
        for (UPLO, TRANS, INCX) in [
            (b'L', b'N', i32::MAX),
            (b'U', b'N', i32::MIN),
            (b'U', b'T', i32::MAX),
            (b'L', b'T', i32::MIN),
        ] {
            let mut X = [2.0];
            assert_eq!(
                DTPSV(UPLO, TRANS, b'N', 1, &[2.0], &mut X, INCX),
                Err(MatrixError::IntegerOverflow)
            );
            assert_eq!(X, [1.0]);
        }
    }

    #[test]
    fn singular_packed_diagonal_keeps_skip_and_source_ieee_division() {
        let mut X = [-0.0_f64];
        DTPSV(b'U', b'N', b'N', 1, &[0.0], &mut X, 1).unwrap();
        assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
        DTPSV(b'U', b'T', b'N', 1, &[0.0], &mut X, 1).unwrap();
        assert!(X[0].is_nan());
        let mut X = [1.0];
        DTPSV(b'U', b'C', b'N', 1, &[0.0], &mut X, 1).unwrap();
        assert_eq!(X[0], f64::INFINITY);
    }
}
