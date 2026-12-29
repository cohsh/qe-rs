// Derived from Reference BLAS3.7.0 BLAS/SRC/zsyr2k.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Complete unregistered ZSYR2K source candidate, with complex ALPHA/BETA.
//!
//! C is column major, updated in place and disjoint from read-only A/B.
//! Read-only A/B may overlap; coefficients are copied. Original names, all24
//! DO sites, INFO checks, N/T domain, empty loops and reached accesses remain.
//! Every selected C element, including the diagonal, stays fully complex.
//! No conjugation, real projection, Hermitian diagonal reset or factored
//! accumulation is introduced. The N branch alone skips zero A/B columns.
//! K0 remains branch-specific: T evaluates its ALPHA*ZERO terms unless the
//! original global quick or ALPHA0 path returned first.
//!
//! Additional Rust helpers perform checked reached INTEGER32 statements and
//! native-sized addresses, returning structured errors with prior C stores
//! preserved. No eager whole-array check, snapshot, unsafe, FFI or oracle.
//! Four-product complex arithmetic follows written operands/grouping; actual
//! GNU nonfinite lowering, FP flags/modes, native ABI, mutable-dummy aliases
//! and device/parallel behavior remain unvalidated. Future normal profile
//! comparisons must keep mismatches, with no added all-domain proof gate.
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

fn illegal(INFO: i32) -> MatrixError {
    MatrixError::Xerbla {
        event: XERBLA(b"ZSYR2K", INFO),
    }
}

macro_rules! source_do {
    ($index:ident, $first:expr, $last:expr, $body:block) => {{
        let source_first = $first;
        let source_last = $last;
        $index = source_first;
        while $index <= source_last {
            $body
            $index = $index
                .checked_add(1)
                .ok_or(MatrixError::IntegerOverflow)?;
        }
    }};
}

/// Original symmetric rank2k update, accepting only TRANS=N/T.
pub fn ZSYR2K(
    UPLO: u8,
    TRANS: u8,
    N: i32,
    K: i32,
    ALPHA: Complex64,
    A: &[Complex64],
    LDA: i32,
    B: &[Complex64],
    LDB: i32,
    BETA: Complex64,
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
    const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };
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
    } else if !LSAME(TRANS, b'N') && !LSAME(TRANS, b'T') {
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
            if BETA == ZERO {
                source_do!(J, 1_i32, N, {
                    source_do!(I, 1_i32, J, {
                        matrix_set(C, I, J, LDC, ZERO)?;
                    });
                });
            } else {
                source_do!(J, 1_i32, N, {
                    source_do!(I, 1_i32, J, {
                        let value = complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                        matrix_set(C, I, J, LDC, value)?;
                    });
                });
            }
        } else {
            if BETA == ZERO {
                source_do!(J, 1_i32, N, {
                    source_do!(I, J, N, {
                        matrix_set(C, I, J, LDC, ZERO)?;
                    });
                });
            } else {
                source_do!(J, 1_i32, N, {
                    source_do!(I, J, N, {
                        let value = complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                        matrix_set(C, I, J, LDC, value)?;
                    });
                });
            }
        }
        return Ok(());
    }

    if LSAME(TRANS, b'N') {
        if UPPER {
            source_do!(J, 1_i32, N, {
                if BETA == ZERO {
                    source_do!(I, 1_i32, J, {
                        matrix_set(C, I, J, LDC, ZERO)?;
                    });
                } else if BETA != ONE {
                    source_do!(I, 1_i32, J, {
                        let value = complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                        matrix_set(C, I, J, LDC, value)?;
                    });
                }
                source_do!(L, 1_i32, K, {
                    if matrix_get(A, J, L, LDA, "A")? != ZERO
                        || matrix_get(B, J, L, LDB, "B")? != ZERO
                    {
                        TEMP1 = complex_product(ALPHA, matrix_get(B, J, L, LDB, "B")?);
                        TEMP2 = complex_product(ALPHA, matrix_get(A, J, L, LDA, "A")?);
                        source_do!(I, 1_i32, J, {
                            let value = complex_sum(
                                complex_sum(
                                    matrix_get(C, I, J, LDC, "C")?,
                                    complex_product(matrix_get(A, I, L, LDA, "A")?, TEMP1),
                                ),
                                complex_product(matrix_get(B, I, L, LDB, "B")?, TEMP2),
                            );
                            matrix_set(C, I, J, LDC, value)?;
                        });
                    }
                });
            });
        } else {
            source_do!(J, 1_i32, N, {
                if BETA == ZERO {
                    source_do!(I, J, N, {
                        matrix_set(C, I, J, LDC, ZERO)?;
                    });
                } else if BETA != ONE {
                    source_do!(I, J, N, {
                        let value = complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                        matrix_set(C, I, J, LDC, value)?;
                    });
                }
                source_do!(L, 1_i32, K, {
                    if matrix_get(A, J, L, LDA, "A")? != ZERO
                        || matrix_get(B, J, L, LDB, "B")? != ZERO
                    {
                        TEMP1 = complex_product(ALPHA, matrix_get(B, J, L, LDB, "B")?);
                        TEMP2 = complex_product(ALPHA, matrix_get(A, J, L, LDA, "A")?);
                        source_do!(I, J, N, {
                            let value = complex_sum(
                                complex_sum(
                                    matrix_get(C, I, J, LDC, "C")?,
                                    complex_product(matrix_get(A, I, L, LDA, "A")?, TEMP1),
                                ),
                                complex_product(matrix_get(B, I, L, LDB, "B")?, TEMP2),
                            );
                            matrix_set(C, I, J, LDC, value)?;
                        });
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
                                matrix_get(A, L, I, LDA, "A")?,
                                matrix_get(B, L, J, LDB, "B")?,
                            ),
                        );
                        TEMP2 = complex_sum(
                            TEMP2,
                            complex_product(
                                matrix_get(B, L, I, LDB, "B")?,
                                matrix_get(A, L, J, LDA, "A")?,
                            ),
                        );
                    });
                    if BETA == ZERO {
                        let value = complex_sum(
                            complex_product(ALPHA, TEMP1),
                            complex_product(ALPHA, TEMP2),
                        );
                        matrix_set(C, I, J, LDC, value)?;
                    } else {
                        let value = complex_sum(
                            complex_sum(
                                complex_product(BETA, matrix_get(C, I, J, LDC, "C")?),
                                complex_product(ALPHA, TEMP1),
                            ),
                            complex_product(ALPHA, TEMP2),
                        );
                        matrix_set(C, I, J, LDC, value)?;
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
                                matrix_get(A, L, I, LDA, "A")?,
                                matrix_get(B, L, J, LDB, "B")?,
                            ),
                        );
                        TEMP2 = complex_sum(
                            TEMP2,
                            complex_product(
                                matrix_get(B, L, I, LDB, "B")?,
                                matrix_get(A, L, J, LDA, "A")?,
                            ),
                        );
                    });
                    if BETA == ZERO {
                        let value = complex_sum(
                            complex_product(ALPHA, TEMP1),
                            complex_product(ALPHA, TEMP2),
                        );
                        matrix_set(C, I, J, LDC, value)?;
                    } else {
                        let value = complex_sum(
                            complex_sum(
                                complex_product(BETA, matrix_get(C, I, J, LDC, "C")?),
                                complex_product(ALPHA, TEMP1),
                            ),
                            complex_product(ALPHA, TEMP2),
                        );
                        matrix_set(C, I, J, LDC, value)?;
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

    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };
    const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };
    const IMAG: Complex64 = Complex64 { re: 0.0, im: 1.0 };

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
    fn argument_priority_and_nt_domain_precede_source_quick_returns() {
        for (UPLO, TRANS, N, K, LDA, LDB, LDC, INFO) in [
            (b'?', b'C', -1, -1, 0, 0, 0, 1),
            (b'U', b'C', 0, 0, 1, 1, 1, 2),
            (b'L', b'N', -1, -1, 0, 0, 0, 3),
            (b'U', b'T', 0, -1, 0, 0, 0, 4),
            (b'U', b'N', 2, 0, 1, 0, 0, 7),
            (b'L', b'T', 0, 2, 2, 1, 0, 9),
            (b'U', b'N', 0, 0, 1, 1, 0, 12),
        ] {
            assert_eq!(
                ZSYR2K(
                    UPLO,
                    TRANS,
                    N,
                    K,
                    ZERO,
                    &[],
                    LDA,
                    &[],
                    LDB,
                    ONE,
                    &mut [],
                    LDC
                ),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZSYR2K", INFO)
                })
            );
        }
    }

    #[test]
    fn global_quicks_preserve_raw_diagonals_and_skip_unreached_extents() {
        for UPLO in *b"ul" {
            for TRANS in *b"nt" {
                let mut C = [poison(), Complex64 { re: -0.0, im: -0.0 }];
                let old = C.map(bits);
                let row = if TRANS == b'n' { 1 } else { i32::MAX };
                ZSYR2K(
                    UPLO,
                    TRANS,
                    0,
                    i32::MAX,
                    poison(),
                    &[],
                    row,
                    &[],
                    row,
                    poison(),
                    &mut C,
                    1,
                )
                .unwrap();
                assert_eq!(C.map(bits), old);
                ZSYR2K(
                    UPLO,
                    TRANS,
                    i32::MAX,
                    i32::MAX,
                    ZERO,
                    &[],
                    i32::MAX,
                    &[],
                    i32::MAX,
                    ONE,
                    &mut C,
                    i32::MAX,
                )
                .unwrap();
                assert_eq!(C.map(bits), old);
                let row = if TRANS == b'n' { i32::MAX } else { 1 };
                ZSYR2K(
                    UPLO,
                    TRANS,
                    i32::MAX,
                    0,
                    poison(),
                    &[],
                    row,
                    &[],
                    row,
                    ONE,
                    &mut C,
                    i32::MAX,
                )
                .unwrap();
                assert_eq!(C.map(bits), old);
            }
        }
    }

    #[test]
    fn alpha_zero_scales_full_complex_diagonals_or_writes_literal_zero() {
        for UPLO in *b"UL" {
            for TRANS in *b"NT" {
                for BETA in [ZERO, IMAG] {
                    let mut C = [poison(); 9];
                    let selected = if UPLO == b'U' { [1, 4, 5] } else { [1, 2, 5] };
                    if BETA == IMAG {
                        for index in selected {
                            C[index] = Complex64 { re: 1.0, im: 2.0 };
                        }
                    }
                    let old = C.map(bits);
                    let row = if TRANS == b'N' { 2 } else { i32::MAX };
                    ZSYR2K(
                        UPLO,
                        TRANS,
                        2,
                        i32::MAX,
                        ZERO,
                        &[],
                        row,
                        &[],
                        row,
                        BETA,
                        &mut C[1..],
                        3,
                    )
                    .unwrap();
                    for (index, value) in C.into_iter().enumerate() {
                        if selected.contains(&index) {
                            assert_eq!(
                                bits(value),
                                bits(if BETA == ZERO {
                                    ZERO
                                } else {
                                    Complex64 { re: -2.0, im: 1.0 }
                                })
                            );
                        } else {
                            assert_eq!(bits(value), old[index]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn all_four_main_paths_keep_complex_alpha_beta_without_conjugation() {
        let A = [
            Complex64 { re: 1.0, im: 1.0 },
            Complex64 { re: 1.0, im: -1.0 },
        ];
        let B = [
            Complex64 { re: 2.0, im: -1.0 },
            Complex64 { re: -1.0, im: 2.0 },
        ];
        let old_A = A.map(bits);
        let old_B = B.map(bits);
        for UPLO in *b"UL" {
            for TRANS in *b"NT" {
                for K in [1, 2] {
                    for BETA in [ZERO, IMAG] {
                        let mut C = [Complex64 { re: 3.0, im: 4.0 }];
                        let row = if TRANS == b'N' { 1 } else { K };
                        ZSYR2K(
                            UPLO,
                            TRANS,
                            1,
                            K,
                            IMAG,
                            &A[..K as usize],
                            row,
                            &B[..K as usize],
                            row,
                            BETA,
                            &mut C,
                            1,
                        )
                        .unwrap();
                        let expected = match (K, BETA == ZERO) {
                            (1, true) => Complex64 { re: -2.0, im: 6.0 },
                            (1, false) => Complex64 { re: -6.0, im: 9.0 },
                            (2, true) => Complex64 { re: -8.0, im: 8.0 },
                            (2, false) => Complex64 {
                                re: -12.0,
                                im: 11.0,
                            },
                            _ => unreachable!(),
                        };
                        assert_eq!(bits(C[0]), bits(expected));
                    }
                }
            }
        }
        assert_eq!(A.map(bits), old_A);
        assert_eq!(B.map(bits), old_B);
    }

    #[test]
    fn selected_triangle_padding_and_readonly_input_overlap_are_preserved() {
        for UPLO in *b"UL" {
            for TRANS in *b"NT" {
                let mut AB = [poison(); 9];
                for index in if TRANS == b'N' { [1, 2] } else { [1, 4] } {
                    AB[index] = ONE;
                }
                let old_AB = AB.map(bits);
                let mut C = [poison(); 9];
                let old = C.map(bits);
                ZSYR2K(
                    UPLO,
                    TRANS,
                    2,
                    1,
                    ONE,
                    &AB[1..],
                    3,
                    &AB[1..],
                    3,
                    ZERO,
                    &mut C[1..],
                    3,
                )
                .unwrap();
                let selected = if UPLO == b'U' { [1, 4, 5] } else { [1, 2, 5] };
                for (index, value) in C.into_iter().enumerate() {
                    if selected.contains(&index) {
                        assert_eq!(bits(value), bits(Complex64 { re: 2.0, im: 0.0 }));
                    } else {
                        assert_eq!(bits(value), old[index]);
                    }
                }
                assert_eq!(AB.map(bits), old_AB);
            }
        }
    }

    #[test]
    fn no_transpose_zero_columns_skip_alpha_without_projecting_diagonals() {
        let ALPHA = Complex64 {
            re: f64::INFINITY,
            im: 0.0,
        };
        let A = [ZERO; 2];
        let B = [ZERO; 2];
        for UPLO in *b"UL" {
            let mut C = [poison(); 6];
            let old = C.map(bits);
            ZSYR2K(UPLO, b'N', 2, 1, ALPHA, &A, 2, &B, 2, ONE, &mut C, 3).unwrap();
            assert_eq!(C.map(bits), old);
            for TRANS in *b"NT" {
                let mut C = [poison(); 6];
                let old = C.map(bits);
                let row = if TRANS == b'N' { 2 } else { 1 };
                ZSYR2K(UPLO, TRANS, 2, 1, ALPHA, &A, row, &B, row, ZERO, &mut C, 3).unwrap();
                let selected = if UPLO == b'U' { [0, 3, 4] } else { [0, 1, 4] };
                for (index, value) in C.into_iter().enumerate() {
                    if selected.contains(&index) {
                        if TRANS == b'N' {
                            assert_eq!(bits(value), bits(ZERO));
                        } else {
                            assert!(value.re.is_nan() && value.im.is_nan());
                        }
                    } else {
                        assert_eq!(bits(value), old[index]);
                    }
                }
            }
        }
    }

    #[test]
    fn k_zero_keeps_n_and_t_alpha_zero_product_evaluation_distinct() {
        let ALPHA = Complex64 {
            re: f64::INFINITY,
            im: 0.0,
        };
        for UPLO in *b"UL" {
            for TRANS in *b"NT" {
                for BETA in [ZERO, IMAG, ONE] {
                    let mut C = [Complex64 { re: 1.0, im: 2.0 }];
                    let old = bits(C[0]);
                    ZSYR2K(UPLO, TRANS, 1, 0, ALPHA, &[], 1, &[], 1, BETA, &mut C, 1).unwrap();
                    if BETA == ONE {
                        assert_eq!(bits(C[0]), old);
                    } else if TRANS == b'T' {
                        assert!(C[0].re.is_nan() && C[0].im.is_nan());
                    } else {
                        assert_eq!(
                            bits(C[0]),
                            bits(if BETA == ZERO {
                                ZERO
                            } else {
                                Complex64 { re: -2.0, im: 1.0 }
                            })
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn reached_errors_keep_n_prescaling_and_t_deferred_store_prefixes() {
        let A = [ONE];
        let B = [ONE; 2];
        for UPLO in *b"UL" {
            for TRANS in *b"NT" {
                let mut C = [poison(); 6];
                let old = C.map(bits);
                let row = if TRANS == b'N' { 2 } else { 1 };
                assert_eq!(
                    ZSYR2K(UPLO, TRANS, 2, 1, ONE, &A, row, &B, row, ZERO, &mut C, 3),
                    Err(MatrixError::InsufficientStorage {
                        array: "A",
                        required: 2,
                        actual: 1
                    })
                );
                assert_eq!(bits(C[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
                for (index, value) in C.into_iter().enumerate().skip(1) {
                    let prescaled = TRANS == b'N'
                        && if UPLO == b'U' {
                            [3, 4].contains(&index)
                        } else {
                            index == 1
                        };
                    assert_eq!(bits(value), if prescaled { bits(ZERO) } else { old[index] });
                }
            }
        }
    }

    #[test]
    fn transpose_beta_one_keeps_full_complex_multiplication_of_old_c() {
        for UPLO in *b"UL" {
            for TRANS in *b"NT" {
                for BETA in [ZERO, ONE] {
                    let mut C = [Complex64 {
                        re: f64::INFINITY,
                        im: 0.0,
                    }];
                    ZSYR2K(
                        UPLO,
                        TRANS,
                        1,
                        1,
                        ONE,
                        &[ONE],
                        1,
                        &[ONE],
                        1,
                        BETA,
                        &mut C,
                        1,
                    )
                    .unwrap();
                    if BETA == ZERO {
                        assert_eq!(bits(C[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
                    } else {
                        assert!(C[0].re.is_infinite() && C[0].re.is_sign_positive());
                        if TRANS == b'N' {
                            assert_eq!(C[0].im.to_bits(), 0);
                        } else {
                            assert!(C[0].im.is_nan());
                        }
                    }
                }
            }
        }
    }
}
