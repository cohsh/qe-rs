// Derived from Reference BLAS3.7.0 BLAS/SRC/ztrmv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Complete unregistered ZTRMV source candidate.
//!
//! A is read-only and disjoint from mutable X, updated in original source
//! order without a snapshot or a replacement matrix-vector implementation.
//! All20 DO sites, UPLO/N/T/C/DIAG/stride branches, source zero skips and
//! checked reached INTEGER/access/post-step statements are retained. Unit
//! diagonals are not read. N0 validates original arguments before returning.
//! KX has no invented numeric value in the original unit-stride paths.
//!
//! Additional Rust helpers provide one-based bounds, full complex arithmetic
//! and structured XERBLA errors with earlier stores preserved. Source-explicit
//! INTEGER expressions are checked i32; matrix addresses are native-sized.
//! No eager full-array/stride-final check, unsafe, FFI, oracle, alias extension
//! or computed golden is introduced. Actual GNU complex lowering, special
//! values/FP flags, native ABI, mutable aliases and device/parallel behavior
//! await ordinary fixed-profile validation, with no added theorem gate.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::collapsible_else_if,
    reason = "Preserve upstream declarations, branches and reached statement order"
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
        .and_then(|offset| offset.checked_add(row))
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

fn negative_start(N: i32, INCX: i32) -> Result<i32, MatrixError> {
    N.checked_sub(1)
        .and_then(|value| value.checked_mul(INCX))
        .and_then(|value| 1_i32.checked_sub(value))
        .ok_or(MatrixError::IntegerOverflow)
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
        event: XERBLA(b"ZTRMV ", INFO),
    }
}

fn source_assigned(value: Option<i32>) -> i32 {
    value.expect("original KX assigned before the reached nonunit branch")
}

macro_rules! source_do {
    ($index:ident, $first:expr, $last:expr, $step:expr, $body:block) => {{
        let source_first = $first;
        let source_last = $last;
        let source_step = $step;
        $index = source_first;
        while if source_step > 0 {
            $index <= source_last
        } else {
            $index >= source_last
        } {
            $body
            $index = $index
                .checked_add(source_step)
                .ok_or(MatrixError::IntegerOverflow)?;
        }
    }};
}

/// Original triangular in-place multiply, all N/T/C and unit/stride paths.
pub fn ZTRMV(
    UPLO: u8,
    TRANS: u8,
    DIAG: u8,
    N: i32,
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
    } else if LDA < 1.max(N) {
        INFO = 6;
    } else if INCX == 0 {
        INFO = 8;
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
        KX = Some(negative_start(N, INCX)?);
    } else if INCX != 1 {
        KX = Some(1_i32);
    } else {
        KX = None;
    }

    if LSAME(TRANS, b'N') {
        if LSAME(UPLO, b'U') {
            if INCX == 1 {
                source_do!(J, 1_i32, N, 1_i32, {
                    if vector_get(X, J)? != ZERO {
                        TEMP = vector_get(X, J)?;
                        source_do!(
                            I,
                            1_i32,
                            J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                            1_i32,
                            {
                                let value = complex_sum(
                                    vector_get(X, I)?,
                                    complex_product(TEMP, matrix_get(A, I, J, LDA)?),
                                );
                                vector_set(X, I, value)?;
                            }
                        );
                        if NOUNIT {
                            let value =
                                complex_product(vector_get(X, J)?, matrix_get(A, J, J, LDA)?);
                            vector_set(X, J, value)?;
                        }
                    }
                });
            } else {
                JX = source_assigned(KX);
                source_do!(J, 1_i32, N, 1_i32, {
                    if vector_get(X, JX)? != ZERO {
                        TEMP = vector_get(X, JX)?;
                        IX = source_assigned(KX);
                        source_do!(
                            I,
                            1_i32,
                            J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                            1_i32,
                            {
                                let value = complex_sum(
                                    vector_get(X, IX)?,
                                    complex_product(TEMP, matrix_get(A, I, J, LDA)?),
                                );
                                vector_set(X, IX, value)?;
                                IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                            }
                        );
                        if NOUNIT {
                            let value =
                                complex_product(vector_get(X, JX)?, matrix_get(A, J, J, LDA)?);
                            vector_set(X, JX, value)?;
                        }
                    }
                    JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
        } else {
            if INCX == 1 {
                source_do!(J, N, 1_i32, -1_i32, {
                    if vector_get(X, J)? != ZERO {
                        TEMP = vector_get(X, J)?;
                        source_do!(
                            I,
                            N,
                            J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                            -1_i32,
                            {
                                let value = complex_sum(
                                    vector_get(X, I)?,
                                    complex_product(TEMP, matrix_get(A, I, J, LDA)?),
                                );
                                vector_set(X, I, value)?;
                            }
                        );
                        if NOUNIT {
                            let value =
                                complex_product(vector_get(X, J)?, matrix_get(A, J, J, LDA)?);
                            vector_set(X, J, value)?;
                        }
                    }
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
                source_do!(J, N, 1_i32, -1_i32, {
                    if vector_get(X, JX)? != ZERO {
                        TEMP = vector_get(X, JX)?;
                        IX = source_assigned(KX);
                        source_do!(
                            I,
                            N,
                            J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                            -1_i32,
                            {
                                let value = complex_sum(
                                    vector_get(X, IX)?,
                                    complex_product(TEMP, matrix_get(A, I, J, LDA)?),
                                );
                                vector_set(X, IX, value)?;
                                IX = IX.checked_sub(INCX).ok_or(MatrixError::IntegerOverflow)?;
                            }
                        );
                        if NOUNIT {
                            let value =
                                complex_product(vector_get(X, JX)?, matrix_get(A, J, J, LDA)?);
                            vector_set(X, JX, value)?;
                        }
                    }
                    JX = JX.checked_sub(INCX).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
        }
    } else {
        if LSAME(UPLO, b'U') {
            if INCX == 1 {
                source_do!(J, N, 1_i32, -1_i32, {
                    TEMP = vector_get(X, J)?;
                    if NOCONJ {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, matrix_get(A, J, J, LDA)?);
                        }
                        source_do!(
                            I,
                            J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                            1_i32,
                            -1_i32,
                            {
                                TEMP = complex_sum(
                                    TEMP,
                                    complex_product(matrix_get(A, I, J, LDA)?, vector_get(X, I)?),
                                );
                            }
                        );
                    } else {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, DCONJG(matrix_get(A, J, J, LDA)?));
                        }
                        source_do!(
                            I,
                            J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                            1_i32,
                            -1_i32,
                            {
                                TEMP = complex_sum(
                                    TEMP,
                                    complex_product(
                                        DCONJG(matrix_get(A, I, J, LDA)?),
                                        vector_get(X, I)?,
                                    ),
                                );
                            }
                        );
                    }
                    vector_set(X, J, TEMP)?;
                });
            } else {
                JX = source_assigned(KX)
                    .checked_add(
                        N.checked_sub(1)
                            .and_then(|value| value.checked_mul(INCX))
                            .ok_or(MatrixError::IntegerOverflow)?,
                    )
                    .ok_or(MatrixError::IntegerOverflow)?;
                source_do!(J, N, 1_i32, -1_i32, {
                    TEMP = vector_get(X, JX)?;
                    IX = JX;
                    if NOCONJ {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, matrix_get(A, J, J, LDA)?);
                        }
                        source_do!(
                            I,
                            J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                            1_i32,
                            -1_i32,
                            {
                                IX = IX.checked_sub(INCX).ok_or(MatrixError::IntegerOverflow)?;
                                TEMP = complex_sum(
                                    TEMP,
                                    complex_product(matrix_get(A, I, J, LDA)?, vector_get(X, IX)?),
                                );
                            }
                        );
                    } else {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, DCONJG(matrix_get(A, J, J, LDA)?));
                        }
                        source_do!(
                            I,
                            J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                            1_i32,
                            -1_i32,
                            {
                                IX = IX.checked_sub(INCX).ok_or(MatrixError::IntegerOverflow)?;
                                TEMP = complex_sum(
                                    TEMP,
                                    complex_product(
                                        DCONJG(matrix_get(A, I, J, LDA)?),
                                        vector_get(X, IX)?,
                                    ),
                                );
                            }
                        );
                    }
                    vector_set(X, JX, TEMP)?;
                    JX = JX.checked_sub(INCX).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
        } else {
            if INCX == 1 {
                source_do!(J, 1_i32, N, 1_i32, {
                    TEMP = vector_get(X, J)?;
                    if NOCONJ {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, matrix_get(A, J, J, LDA)?);
                        }
                        source_do!(
                            I,
                            J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                            N,
                            1_i32,
                            {
                                TEMP = complex_sum(
                                    TEMP,
                                    complex_product(matrix_get(A, I, J, LDA)?, vector_get(X, I)?),
                                );
                            }
                        );
                    } else {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, DCONJG(matrix_get(A, J, J, LDA)?));
                        }
                        source_do!(
                            I,
                            J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                            N,
                            1_i32,
                            {
                                TEMP = complex_sum(
                                    TEMP,
                                    complex_product(
                                        DCONJG(matrix_get(A, I, J, LDA)?),
                                        vector_get(X, I)?,
                                    ),
                                );
                            }
                        );
                    }
                    vector_set(X, J, TEMP)?;
                });
            } else {
                JX = source_assigned(KX);
                source_do!(J, 1_i32, N, 1_i32, {
                    TEMP = vector_get(X, JX)?;
                    IX = JX;
                    if NOCONJ {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, matrix_get(A, J, J, LDA)?);
                        }
                        source_do!(
                            I,
                            J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                            N,
                            1_i32,
                            {
                                IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                                TEMP = complex_sum(
                                    TEMP,
                                    complex_product(matrix_get(A, I, J, LDA)?, vector_get(X, IX)?),
                                );
                            }
                        );
                    } else {
                        if NOUNIT {
                            TEMP = complex_product(TEMP, DCONJG(matrix_get(A, J, J, LDA)?));
                        }
                        source_do!(
                            I,
                            J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                            N,
                            1_i32,
                            {
                                IX = IX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                                TEMP = complex_sum(
                                    TEMP,
                                    complex_product(
                                        DCONJG(matrix_get(A, I, J, LDA)?),
                                        vector_get(X, IX)?,
                                    ),
                                );
                            }
                        );
                    }
                    vector_set(X, JX, TEMP)?;
                    JX = JX.checked_add(INCX).ok_or(MatrixError::IntegerOverflow)?;
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };

    fn bits(value: Complex64) -> [u64; 2] {
        [value.re.to_bits(), value.im.to_bits()]
    }

    fn poison() -> Complex64 {
        Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0042),
            im: f64::from_bits(0xfff8_0000_0000_0024),
        }
    }

    #[test]
    fn argument_priority_and_empty_return_precede_storage_or_starts() {
        for (UPLO, TRANS, DIAG, N, LDA, INCX, INFO) in [
            (b'?', b'?', b'?', -1, 0, 0, 1),
            (b'U', b'?', b'?', -1, 0, 0, 2),
            (b'L', b'N', b'?', -1, 0, 0, 3),
            (b'U', b'C', b'U', -1, 0, 0, 4),
            (b'L', b'T', b'N', 0, 0, 0, 6),
            (b'U', b'N', b'U', 0, 1, 0, 8),
        ] {
            assert_eq!(
                ZTRMV(UPLO, TRANS, DIAG, N, &[], LDA, &mut [], INCX),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZTRMV ", INFO)
                })
            );
        }
        let mut X = [poison()];
        let old = bits(X[0]);
        ZTRMV(b'l', b'c', b'u', 0, &[], 1, &mut X, i32::MIN).unwrap();
        assert_eq!(bits(X[0]), old);
    }

    #[test]
    fn unit_singletons_preserve_raw_words_without_any_matrix_storage() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1, 2, -2] {
                    for input in [poison(), Complex64 { re: -0.0, im: 0.0 }] {
                        let mut X = [poison(), input, poison(), poison()];
                        let old = X.map(bits);
                        ZTRMV(UPLO, TRANS, b'U', 1, &[], 1, &mut X[1..], INCX).unwrap();
                        assert_eq!(X.map(bits), old);
                    }
                }
            }
        }
    }

    #[test]
    fn all_six_operations_and_diag_stride_paths_keep_triangle_and_holes() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for DIAG in *b"UN" {
                    let mut A = [poison(); 8];
                    if DIAG == b'N' {
                        A[0] = Complex64 { re: 2.0, im: 0.0 };
                        A[4] = Complex64 { re: 3.0, im: 0.0 };
                    }
                    A[if UPLO == b'U' { 3 } else { 1 }] = Complex64 {
                        re: 0.0,
                        im: if UPLO == b'U' { 1.0 } else { -1.0 },
                    };
                    let old_A = A.map(bits);
                    for (INCX, positions) in [(1, [0, 1]), (2, [0, 2]), (-2, [2, 0]), (3, [0, 3])] {
                        let mut X = [poison(); 7];
                        X[positions[0]] = ONE;
                        X[positions[1]] = Complex64 { re: 2.0, im: 0.0 };
                        let old_X = X.map(bits);
                        ZTRMV(UPLO, TRANS, DIAG, 2, &A, 3, &mut X, INCX).unwrap();
                        let (real1, real2) = if DIAG == b'N' { (2.0, 6.0) } else { (1.0, 2.0) };
                        let (imag1, imag2) = match (UPLO, TRANS) {
                            (b'U', b'N') => (2.0, 0.0),
                            (b'U', b'T') => (0.0, 1.0),
                            (b'U', b'C') => (0.0, -1.0),
                            (b'L', b'N') => (0.0, -1.0),
                            (b'L', b'T') => (-2.0, 0.0),
                            (b'L', b'C') => (2.0, 0.0),
                            _ => unreachable!(),
                        };
                        assert_eq!(
                            bits(X[positions[0]]),
                            bits(Complex64 {
                                re: real1,
                                im: imag1
                            })
                        );
                        assert_eq!(
                            bits(X[positions[1]]),
                            bits(Complex64 {
                                re: real2,
                                im: imag2
                            })
                        );
                        for (index, value) in X.into_iter().enumerate() {
                            if !positions.contains(&index) {
                                assert_eq!(bits(value), old_X[index]);
                            }
                        }
                        assert_eq!(A.map(bits), old_A);
                    }
                }
            }
        }
    }

    #[test]
    fn no_transpose_zero_skip_does_not_become_a_transpose_shortcut() {
        for UPLO in *b"UL" {
            for INCX in [1, 2, -2] {
                let mut X = [Complex64 { re: -0.0, im: 0.0 }];
                let old = bits(X[0]);
                ZTRMV(UPLO, b'N', b'N', 1, &[], 1, &mut X, INCX).unwrap();
                assert_eq!(bits(X[0]), old);
            }
            for TRANS in *b"TC" {
                let A = [Complex64 {
                    re: f64::INFINITY,
                    im: 0.0,
                }];
                let mut X = [Complex64 { re: -0.0, im: 0.0 }];
                ZTRMV(UPLO, TRANS, b'N', 1, &A, 1, &mut X, 1).unwrap();
                assert!(X[0].re.is_nan());
                assert!(X[0].im.is_nan());
            }
        }
    }

    #[test]
    fn reached_short_matrix_keeps_in_place_and_deferred_store_prefixes() {
        for (INCX, positions) in [(1, [0, 1, 2]), (2, [0, 2, 4]), (-2, [4, 2, 0])] {
            let mut A = [poison(); 4];
            A[3] = ONE;
            let mut X = [poison(); 7];
            for (position, real) in positions.into_iter().zip([1.0, 2.0, 3.0]) {
                X[position] = Complex64 { re: real, im: 0.0 };
            }
            let old = X.map(bits);
            assert_eq!(
                ZTRMV(b'U', b'N', b'U', 3, &A, 3, &mut X, INCX),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required: 7,
                    actual: 4
                })
            );
            assert_eq!(bits(X[positions[0]]), bits(Complex64 { re: 3.0, im: 0.0 }));
            for (index, value) in X.into_iter().enumerate() {
                if index != positions[0] {
                    assert_eq!(bits(value), old[index]);
                }
            }
            for TRANS in *b"TC" {
                let mut X = [poison(); 7];
                for (position, real) in positions.into_iter().zip([1.0, 2.0, 3.0]) {
                    X[position] = Complex64 { re: real, im: 0.0 };
                }
                let old = X.map(bits);
                assert_eq!(
                    ZTRMV(b'U', TRANS, b'U', 3, &A, 3, &mut X, INCX),
                    Err(MatrixError::InsufficientStorage {
                        array: "A",
                        required: 8,
                        actual: 4
                    })
                );
                assert_eq!(X.map(bits), old);
                let A = [poison(), ONE, Complex64 { re: 0.0, im: 0.0 }];
                assert_eq!(
                    ZTRMV(b'L', TRANS, b'U', 3, &A, 3, &mut X, INCX),
                    Err(MatrixError::InsufficientStorage {
                        array: "A",
                        required: 6,
                        actual: 3
                    })
                );
                assert_eq!(bits(X[positions[0]]), bits(Complex64 { re: 3.0, im: 0.0 }));
                for (index, value) in X.into_iter().enumerate() {
                    if index != positions[0] {
                        assert_eq!(bits(value), old[index]);
                    }
                }
            }
        }
    }

    #[test]
    fn nonunit_diagonal_failure_retains_prior_offdiagonal_stores() {
        for (INCX, positions) in [(1, [0, 1]), (2, [0, 2]), (-2, [2, 0])] {
            let A = [ONE, poison(), ONE];
            let mut X = [poison(); 5];
            X[positions[0]] = ONE;
            X[positions[1]] = Complex64 { re: 2.0, im: 0.0 };
            let old = X.map(bits);
            assert_eq!(
                ZTRMV(b'U', b'N', b'N', 2, &A, 2, &mut X, INCX),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required: 4,
                    actual: 3
                })
            );
            assert_eq!(bits(X[positions[0]]), bits(Complex64 { re: 3.0, im: 0.0 }));
            for (index, value) in X.into_iter().enumerate() {
                if index != positions[0] {
                    assert_eq!(bits(value), old[index]);
                }
            }
        }
    }

    #[test]
    fn starts_and_post_store_stride_errors_are_reached_in_source_order() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                let mut X = [poison(); 2];
                let old = X.map(bits);
                assert_eq!(
                    ZTRMV(UPLO, TRANS, b'U', 2, &[], 2, &mut X, i32::MIN),
                    Err(MatrixError::IntegerOverflow)
                );
                assert_eq!(X.map(bits), old);
            }
        }
        let A = [Complex64 { re: 2.0, im: 0.0 }];
        for INCX in [i32::MAX, i32::MIN] {
            for (UPLO, TRANS, ascending) in [
                (b'U', b'N', true),
                (b'L', b'T', true),
                (b'L', b'C', true),
                (b'L', b'N', false),
                (b'U', b'T', false),
                (b'U', b'C', false),
            ] {
                let mut X = [Complex64 { re: 2.0, im: 0.0 }];
                let result = ZTRMV(UPLO, TRANS, b'N', 1, &A, 1, &mut X, INCX);
                if (INCX == i32::MAX) == ascending {
                    assert_eq!(result, Err(MatrixError::IntegerOverflow));
                } else {
                    assert_eq!(result, Ok(()));
                }
                assert_eq!(bits(X[0]), bits(Complex64 { re: 4.0, im: 0.0 }));
            }
        }
    }
}
