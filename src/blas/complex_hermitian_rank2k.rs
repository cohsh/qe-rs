// Derived from Reference BLAS3.7.0 BLAS/SRC/zher2k.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Complete unregistered source candidate for ZHER2K.
//!
//! C is column major and disjoint from read-only A/B; ALPHA/BETA are copied.
//! Read-only A/B views may overlap. Original argument/local names, INFO order,
//! all24 DO sites, reached bounds/stores and N/C upper/lower branches remain.
//! BETA is real: real*complex promotes (BETA,+0) before the complete product,
//! while real*DBLE is real arithmetic. Every real diagonal assignment gets
//! positive-zero imaginary; global quick returns do not project diagonals.
//! Source zero-column skips occur only in TRANS=N. K0 is not replaced by a
//! generic beta pass: TRANS=C still evaluates the original ALPHA*ZERO terms.
//!
//! Checked one-based addressing and source_do are additional Rust helpers.
//! Safe storage/default-INTEGER errors retain earlier completed stores, with
//! no eager full-matrix requirement, source snapshots, unsafe, FFI or oracle.
//! Four-product complex arithmetic preserves source operands/grouping; actual
//! GNU lowering, NaN/Inf recovery, signed-zero/subnormal/FP flags, native ABI,
//! mutable-dummy aliases and device/parallel behavior remain unqualified.
//! Ordinary future strict-profile differential tests retain mismatches; no
//! provider/IFUNC/all-domain theorem gate is added by this candidate.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::collapsible_else_if,
    reason = "Retain original declarations, branches and reached statement order"
)]

use super::matrix::{LSAME, MatrixError};
use crate::fortran::Complex64;
use crate::lapack::XERBLA;

fn matrix_index(row: i32, column: i32, leading: i32) -> Result<usize, MatrixError> {
    let row = usize::try_from(row.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)?;
    let column = usize::try_from(column.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?)
        .map_err(|_| MatrixError::IntegerOverflow)?;
    let leading = usize::try_from(leading).map_err(|_| MatrixError::IntegerOverflow)?;
    // Native array addressing is separate from explicit source INTEGER math.
    column
        .checked_mul(leading)
        .and_then(|offset| offset.checked_add(row))
        .ok_or(MatrixError::IntegerOverflow)
}

fn matrix_get(
    values: &[Complex64],
    row: i32,
    column: i32,
    leading: i32,
    array: &'static str,
) -> Result<Complex64, MatrixError> {
    let index = matrix_index(row, column, leading)?;
    values
        .get(index)
        .copied()
        .ok_or(MatrixError::InsufficientStorage {
            array,
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual: values.len(),
        })
}

fn matrix_set(
    values: &mut [Complex64],
    row: i32,
    column: i32,
    leading: i32,
    value: Complex64,
) -> Result<(), MatrixError> {
    let index = matrix_index(row, column, leading)?;
    let actual = values.len();
    let target = values
        .get_mut(index)
        .ok_or(MatrixError::InsufficientStorage {
            array: "C",
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual,
        })?;
    *target = value;
    Ok(())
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

fn real_complex_product(left: f64, right: Complex64) -> Complex64 {
    // Source REAL*COMPLEX promotion; actual ZHER2K lowering is unmeasured.
    complex_product(Complex64 { re: left, im: 0.0 }, right)
}

fn complex_from_real(value: f64) -> Complex64 {
    Complex64 { re: value, im: 0.0 }
}

fn DBLE(value: Complex64) -> f64 {
    value.re
}

fn DCONJG(value: Complex64) -> Complex64 {
    Complex64 {
        re: value.re,
        im: -value.im,
    }
}

fn illegal(INFO: i32) -> MatrixError {
    MatrixError::Xerbla {
        event: XERBLA(b"ZHER2K", INFO),
    }
}

// Preserve source evaluated starts/limits, empty loops and final i32 increments.
macro_rules! source_do {
    ($index:ident, $first:expr, $upper:expr, $body:block) => {{
        let source_first = $first;
        let source_upper = $upper;
        $index = source_first;
        while $index <= source_upper {
            $body
            $index = $index
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?;
        }
    }};
}

/// Original Hermitian rank2k update; complex ALPHA and real BETA.
pub fn ZHER2K(
    UPLO: u8,
    TRANS: u8,
    N: i32,
    K: i32,
    ALPHA: Complex64,
    A: &[Complex64],
    LDA: i32,
    B: &[Complex64],
    LDB: i32,
    BETA: f64,
    C: &mut [Complex64],
    LDC: i32,
) -> Result<(), MatrixError> {
    let mut TEMP1;
    let mut TEMP2;
    let mut I;
    let mut INFO;
    let mut J;
    let mut L;
    let NROWA;
    let UPPER;
    const ONE: f64 = 1.0;
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };

    if LSAME(TRANS, b'N') {
        NROWA = N;
    } else {
        NROWA = K;
    }
    UPPER = LSAME(UPLO, b'U');
    INFO = 0;
    if !UPPER && !LSAME(UPLO, b'L') {
        INFO = 1;
    } else if !LSAME(TRANS, b'N') && !LSAME(TRANS, b'C') {
        INFO = 2;
    } else if N < 0 {
        INFO = 3;
    } else if K < 0 {
        INFO = 4;
    } else if LDA < 1.max(NROWA) {
        INFO = 7;
    } else if LDB < 1.max(NROWA) {
        INFO = 9;
    } else if LDC < 1.max(N) {
        INFO = 12;
    }
    if INFO != 0 {
        return Err(illegal(INFO));
    }
    if N == 0 || ((ALPHA == ZERO || K == 0) && BETA == ONE) {
        return Ok(());
    }

    if ALPHA == ZERO {
        if UPPER {
            if BETA == DBLE(ZERO) {
                source_do!(J, 1_i32, N, {
                    source_do!(I, 1_i32, J, {
                        matrix_set(C, I, J, LDC, ZERO)?;
                    });
                });
            } else {
                source_do!(J, 1_i32, N, {
                    source_do!(
                        I,
                        1_i32,
                        J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        {
                            let value = real_complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                            matrix_set(C, I, J, LDC, value)?;
                        }
                    );
                    let value = BETA * DBLE(matrix_get(C, J, J, LDC, "C")?);
                    matrix_set(C, J, J, LDC, complex_from_real(value))?;
                });
            }
        } else {
            if BETA == DBLE(ZERO) {
                source_do!(J, 1_i32, N, {
                    source_do!(I, J, N, {
                        matrix_set(C, I, J, LDC, ZERO)?;
                    });
                });
            } else {
                source_do!(J, 1_i32, N, {
                    let value = BETA * DBLE(matrix_get(C, J, J, LDC, "C")?);
                    matrix_set(C, J, J, LDC, complex_from_real(value))?;
                    source_do!(
                        I,
                        J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                        N,
                        {
                            let value = real_complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                            matrix_set(C, I, J, LDC, value)?;
                        }
                    );
                });
            }
        }
        return Ok(());
    }

    if LSAME(TRANS, b'N') {
        if UPPER {
            source_do!(J, 1_i32, N, {
                if BETA == DBLE(ZERO) {
                    source_do!(I, 1_i32, J, {
                        matrix_set(C, I, J, LDC, ZERO)?;
                    });
                } else if BETA != ONE {
                    source_do!(
                        I,
                        1_i32,
                        J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        {
                            let value = real_complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                            matrix_set(C, I, J, LDC, value)?;
                        }
                    );
                    let value = BETA * DBLE(matrix_get(C, J, J, LDC, "C")?);
                    matrix_set(C, J, J, LDC, complex_from_real(value))?;
                } else {
                    let value = DBLE(matrix_get(C, J, J, LDC, "C")?);
                    matrix_set(C, J, J, LDC, complex_from_real(value))?;
                }
                source_do!(L, 1_i32, K, {
                    if matrix_get(A, J, L, LDA, "A")? != ZERO
                        || matrix_get(B, J, L, LDB, "B")? != ZERO
                    {
                        TEMP1 = complex_product(ALPHA, DCONJG(matrix_get(B, J, L, LDB, "B")?));
                        TEMP2 = DCONJG(complex_product(ALPHA, matrix_get(A, J, L, LDA, "A")?));
                        source_do!(
                            I,
                            1_i32,
                            J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                            {
                                let value = complex_sum(
                                    complex_sum(
                                        matrix_get(C, I, J, LDC, "C")?,
                                        complex_product(matrix_get(A, I, L, LDA, "A")?, TEMP1),
                                    ),
                                    complex_product(matrix_get(B, I, L, LDB, "B")?, TEMP2),
                                );
                                matrix_set(C, I, J, LDC, value)?;
                            }
                        );
                        let value = DBLE(matrix_get(C, J, J, LDC, "C")?)
                            + DBLE(complex_sum(
                                complex_product(matrix_get(A, J, L, LDA, "A")?, TEMP1),
                                complex_product(matrix_get(B, J, L, LDB, "B")?, TEMP2),
                            ));
                        matrix_set(C, J, J, LDC, complex_from_real(value))?;
                    }
                });
            });
        } else {
            source_do!(J, 1_i32, N, {
                if BETA == DBLE(ZERO) {
                    source_do!(I, J, N, {
                        matrix_set(C, I, J, LDC, ZERO)?;
                    });
                } else if BETA != ONE {
                    source_do!(
                        I,
                        J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                        N,
                        {
                            let value = real_complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                            matrix_set(C, I, J, LDC, value)?;
                        }
                    );
                    let value = BETA * DBLE(matrix_get(C, J, J, LDC, "C")?);
                    matrix_set(C, J, J, LDC, complex_from_real(value))?;
                } else {
                    let value = DBLE(matrix_get(C, J, J, LDC, "C")?);
                    matrix_set(C, J, J, LDC, complex_from_real(value))?;
                }
                source_do!(L, 1_i32, K, {
                    if matrix_get(A, J, L, LDA, "A")? != ZERO
                        || matrix_get(B, J, L, LDB, "B")? != ZERO
                    {
                        TEMP1 = complex_product(ALPHA, DCONJG(matrix_get(B, J, L, LDB, "B")?));
                        TEMP2 = DCONJG(complex_product(ALPHA, matrix_get(A, J, L, LDA, "A")?));
                        source_do!(
                            I,
                            J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                            N,
                            {
                                let value = complex_sum(
                                    complex_sum(
                                        matrix_get(C, I, J, LDC, "C")?,
                                        complex_product(matrix_get(A, I, L, LDA, "A")?, TEMP1),
                                    ),
                                    complex_product(matrix_get(B, I, L, LDB, "B")?, TEMP2),
                                );
                                matrix_set(C, I, J, LDC, value)?;
                            }
                        );
                        let value = DBLE(matrix_get(C, J, J, LDC, "C")?)
                            + DBLE(complex_sum(
                                complex_product(matrix_get(A, J, L, LDA, "A")?, TEMP1),
                                complex_product(matrix_get(B, J, L, LDB, "B")?, TEMP2),
                            ));
                        matrix_set(C, J, J, LDC, complex_from_real(value))?;
                    }
                });
            });
        }
    } else {
        if UPPER {
            source_do!(J, 1_i32, N, {
                source_do!(I, 1_i32, J, {
                    TEMP1 = ZERO;
                    TEMP2 = ZERO;
                    source_do!(L, 1_i32, K, {
                        TEMP1 = complex_sum(
                            TEMP1,
                            complex_product(
                                DCONJG(matrix_get(A, L, I, LDA, "A")?),
                                matrix_get(B, L, J, LDB, "B")?,
                            ),
                        );
                        TEMP2 = complex_sum(
                            TEMP2,
                            complex_product(
                                DCONJG(matrix_get(B, L, I, LDB, "B")?),
                                matrix_get(A, L, J, LDA, "A")?,
                            ),
                        );
                    });
                    if I == J {
                        if BETA == DBLE(ZERO) {
                            let value = DBLE(complex_sum(
                                complex_product(ALPHA, TEMP1),
                                complex_product(DCONJG(ALPHA), TEMP2),
                            ));
                            matrix_set(C, J, J, LDC, complex_from_real(value))?;
                        } else {
                            let value = BETA * DBLE(matrix_get(C, J, J, LDC, "C")?)
                                + DBLE(complex_sum(
                                    complex_product(ALPHA, TEMP1),
                                    complex_product(DCONJG(ALPHA), TEMP2),
                                ));
                            matrix_set(C, J, J, LDC, complex_from_real(value))?;
                        }
                    } else {
                        if BETA == DBLE(ZERO) {
                            let value = complex_sum(
                                complex_product(ALPHA, TEMP1),
                                complex_product(DCONJG(ALPHA), TEMP2),
                            );
                            matrix_set(C, I, J, LDC, value)?;
                        } else {
                            let value = complex_sum(
                                complex_sum(
                                    real_complex_product(BETA, matrix_get(C, I, J, LDC, "C")?),
                                    complex_product(ALPHA, TEMP1),
                                ),
                                complex_product(DCONJG(ALPHA), TEMP2),
                            );
                            matrix_set(C, I, J, LDC, value)?;
                        }
                    }
                });
            });
        } else {
            source_do!(J, 1_i32, N, {
                source_do!(I, J, N, {
                    TEMP1 = ZERO;
                    TEMP2 = ZERO;
                    source_do!(L, 1_i32, K, {
                        TEMP1 = complex_sum(
                            TEMP1,
                            complex_product(
                                DCONJG(matrix_get(A, L, I, LDA, "A")?),
                                matrix_get(B, L, J, LDB, "B")?,
                            ),
                        );
                        TEMP2 = complex_sum(
                            TEMP2,
                            complex_product(
                                DCONJG(matrix_get(B, L, I, LDB, "B")?),
                                matrix_get(A, L, J, LDA, "A")?,
                            ),
                        );
                    });
                    if I == J {
                        if BETA == DBLE(ZERO) {
                            let value = DBLE(complex_sum(
                                complex_product(ALPHA, TEMP1),
                                complex_product(DCONJG(ALPHA), TEMP2),
                            ));
                            matrix_set(C, J, J, LDC, complex_from_real(value))?;
                        } else {
                            let value = BETA * DBLE(matrix_get(C, J, J, LDC, "C")?)
                                + DBLE(complex_sum(
                                    complex_product(ALPHA, TEMP1),
                                    complex_product(DCONJG(ALPHA), TEMP2),
                                ));
                            matrix_set(C, J, J, LDC, complex_from_real(value))?;
                        }
                    } else {
                        if BETA == DBLE(ZERO) {
                            let value = complex_sum(
                                complex_product(ALPHA, TEMP1),
                                complex_product(DCONJG(ALPHA), TEMP2),
                            );
                            matrix_set(C, I, J, LDC, value)?;
                        } else {
                            let value = complex_sum(
                                complex_sum(
                                    real_complex_product(BETA, matrix_get(C, I, J, LDC, "C")?),
                                    complex_product(ALPHA, TEMP1),
                                ),
                                complex_product(DCONJG(ALPHA), TEMP2),
                            );
                            matrix_set(C, I, J, LDC, value)?;
                        }
                    }
                });
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };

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
    fn original_argument_priority_precedes_empty_and_scalar_quicks() {
        for (UPLO, TRANS, N, K, LDA, LDB, LDC, INFO) in [
            (b'?', b'T', -1, -1, 0, 0, 0, 1),
            (b'U', b'T', -1, -1, 0, 0, 0, 2),
            (b'L', b'N', -1, -1, 0, 0, 0, 3),
            (b'U', b'C', 0, -1, 0, 0, 0, 4),
            (b'U', b'N', 2, 1, 1, 2, 2, 7),
            (b'L', b'C', 2, 3, 3, 2, 2, 9),
            (b'U', b'N', 2, 1, 2, 2, 1, 12),
        ] {
            assert_eq!(
                ZHER2K(
                    UPLO,
                    TRANS,
                    N,
                    K,
                    ZERO,
                    &[],
                    LDA,
                    &[],
                    LDB,
                    1.0,
                    &mut [],
                    LDC
                ),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZHER2K", INFO)
                })
            );
        }
    }

    #[test]
    fn global_quicks_preserve_raw_diagonals_and_unused_storage() {
        for UPLO in *b"Ul" {
            for TRANS in *b"Nc" {
                let mut C = [poison()];
                let old = bits(C[0]);
                ZHER2K(
                    UPLO,
                    TRANS,
                    0,
                    i32::MAX,
                    poison(),
                    &[],
                    i32::MAX,
                    &[],
                    i32::MAX,
                    f64::NAN,
                    &mut C,
                    1,
                )
                .unwrap();
                assert_eq!(bits(C[0]), old);
                ZHER2K(
                    UPLO,
                    TRANS,
                    i32::MAX,
                    0,
                    ONE,
                    &[],
                    i32::MAX,
                    &[],
                    i32::MAX,
                    1.0,
                    &mut C,
                    i32::MAX,
                )
                .unwrap();
                assert_eq!(bits(C[0]), old);
                ZHER2K(UPLO, TRANS, 1, 1, ZERO, &[], 1, &[], 1, 1.0, &mut C, 1).unwrap();
                assert_eq!(bits(C[0]), old);
            }
        }
    }

    #[test]
    fn alpha_zero_uses_real_diagonals_and_promoted_complex_offdiagonals() {
        for UPLO in *b"UL" {
            for TRANS in *b"NC" {
                let off = if UPLO == b'U' { 3 } else { 1 };
                let mut C = [poison(); 8];
                C[0] = Complex64 {
                    re: f64::INFINITY,
                    im: f64::INFINITY,
                };
                C[4] = C[0];
                C[off] = Complex64 {
                    re: f64::INFINITY,
                    im: 0.0,
                };
                let old = C.map(bits);
                ZHER2K(UPLO, TRANS, 2, 1, ZERO, &[], 2, &[], 2, 2.0, &mut C, 3).unwrap();
                for index in [0, 4] {
                    assert_eq!(C[index].re, f64::INFINITY);
                    assert_eq!(C[index].im.to_bits(), 0);
                }
                assert_eq!(C[off].re, f64::INFINITY);
                assert!(C[off].im.is_nan());
                for (index, value) in C.iter().copied().enumerate() {
                    if ![0, 4, off].contains(&index) {
                        assert_eq!(bits(value), old[index]);
                    }
                }
                ZHER2K(UPLO, TRANS, 2, 1, ZERO, &[], 2, &[], 2, -0.0, &mut C, 3).unwrap();
                for index in [0, 4, off] {
                    assert_eq!(bits(C[index]), bits(ZERO));
                }
                for (index, value) in C.iter().copied().enumerate() {
                    if ![0, 4, off].contains(&index) {
                        assert_eq!(bits(value), old[index]);
                    }
                }
            }
        }
    }

    #[test]
    fn all_four_main_paths_keep_conjugations_triangle_and_padding() {
        for UPLO in *b"UL" {
            for TRANS in *b"NC" {
                let mut A = [poison(); 4];
                let mut B = [poison(); 4];
                A[0] = ONE;
                B[0] = ZERO;
                let second = if TRANS == b'N' { 1 } else { 2 };
                A[second] = ZERO;
                B[second] = ONE;
                let old_A = A.map(bits);
                let old_B = B.map(bits);
                let mut C = [poison(); 8];
                let old_C = C.map(bits);
                ZHER2K(
                    UPLO,
                    TRANS,
                    2,
                    1,
                    Complex64 { re: 0.0, im: 1.0 },
                    &A,
                    2,
                    &B,
                    2,
                    0.0,
                    &mut C,
                    3,
                )
                .unwrap();
                let off = if UPLO == b'U' { 3 } else { 1 };
                assert_eq!(C[off].re, 0.0);
                assert_eq!(C[off].im, if UPLO == b'U' { 1.0 } else { -1.0 });
                for index in [0, 4] {
                    assert_eq!(C[index].re, 0.0);
                    assert_eq!(C[index].im.to_bits(), 0);
                }
                for (index, value) in C.iter().copied().enumerate() {
                    if ![0, 4, off].contains(&index) {
                        assert_eq!(bits(value), old_C[index]);
                    }
                }
                assert_eq!(A.map(bits), old_A);
                assert_eq!(B.map(bits), old_B);
            }
        }
    }

    #[test]
    fn no_transpose_zero_columns_skip_alpha_but_project_beta_one_diagonals() {
        for UPLO in *b"UL" {
            let off = if UPLO == b'U' { 3 } else { 1 };
            let mut C = [poison(); 8];
            C[0].re = 3.0;
            C[4].re = -2.0;
            C[off] = Complex64 { re: 5.0, im: 6.0 };
            let old = C.map(bits);
            ZHER2K(
                UPLO,
                b'N',
                2,
                1,
                poison(),
                &[ZERO; 2],
                2,
                &[ZERO; 2],
                2,
                1.0,
                &mut C,
                3,
            )
            .unwrap();
            assert_eq!(bits(C[0]), bits(Complex64 { re: 3.0, im: 0.0 }));
            assert_eq!(bits(C[4]), bits(Complex64 { re: -2.0, im: 0.0 }));
            for (index, value) in C.iter().copied().enumerate() {
                if index != 0 && index != 4 {
                    assert_eq!(bits(value), old[index]);
                }
            }
        }
    }

    #[test]
    fn k_zero_keeps_transpose_specific_alpha_times_zero_evaluation() {
        for UPLO in *b"UL" {
            let ALPHA = Complex64 {
                re: f64::INFINITY,
                im: 0.0,
            };
            let mut C = [poison()];
            ZHER2K(UPLO, b'N', 1, 0, ALPHA, &[], 1, &[], 1, 0.0, &mut C, 1).unwrap();
            assert_eq!(bits(C[0]), bits(ZERO));
            ZHER2K(UPLO, b'C', 1, 0, ALPHA, &[], 1, &[], 1, 0.0, &mut C, 1).unwrap();
            assert!(C[0].re.is_nan());
            assert_eq!(C[0].im.to_bits(), 0);
        }
    }

    #[test]
    fn reached_errors_keep_source_scaling_and_lower_statement_prefixes() {
        for UPLO in *b"UL" {
            for TRANS in *b"NC" {
                let mut C = [Complex64 {
                    re: 3.0,
                    im: poison().im,
                }];
                let old = bits(C[0]);
                assert_eq!(
                    ZHER2K(UPLO, TRANS, 1, 1, ONE, &[], 1, &[], 1, 2.0, &mut C, 1),
                    Err(MatrixError::InsufficientStorage {
                        array: "A",
                        required: 1,
                        actual: 0
                    })
                );
                assert_eq!(
                    bits(C[0]),
                    if TRANS == b'N' {
                        bits(Complex64 { re: 6.0, im: 0.0 })
                    } else {
                        old
                    }
                );
            }
        }
        let mut C = [Complex64 {
            re: 3.0,
            im: poison().im,
        }];
        let old = bits(C[0]);
        assert_eq!(
            ZHER2K(b'L', b'N', 2, 0, ONE, &[], 2, &[], 2, 2.0, &mut C, 2),
            Err(MatrixError::InsufficientStorage {
                array: "C",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(bits(C[0]), old);
        assert_eq!(
            ZHER2K(b'L', b'N', 2, 0, ZERO, &[], 2, &[], 2, 2.0, &mut C, 2),
            Err(MatrixError::InsufficientStorage {
                array: "C",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(bits(C[0]), bits(Complex64 { re: 6.0, im: 0.0 }));
    }
}
