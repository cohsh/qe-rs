// Derived from Reference BLAS 3.7.0 BLAS/SRC/zherk.f at QE7.6 LAPACK gitlink
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Original12226B SHA256
// d389027837afaa83ba8825982122c0d7fca95a602c8e8eb8854a4cd910b45359.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Unregistered complete source candidate for original ZHERK.
//!
//! Read-only A and copied real ALPHA/BETA are disjoint from mutable C. Preserve
//! both UPLO and N/C paths, source zero-column skips, real diagonal assignments,
//! empty DO values and reached storage/INTEGER errors without rolling back
//! prior stores. No eager full-array check or Hermitian normalization is used.
//! In particular global quicks leave diagonal imaginary words untouched, and
//! K0 in the N and C branches retains different ALPHA-times-zero evaluation.
//!
//! Mixed real/complex expressions promote the real operand to complex(real,+0)
//! before full arithmetic; real-by-real diagonal expressions stay real. The
//! complex RHS assigned to RTEMP is evaluated before its real projection.
//! Additional Rust helpers implement checked storage, arithmetic and source DO.
//! DBLE/DCMPLX/DCONJG retain intrinsic spelling, not extra BLAS procedures.
//! This candidate has no native/type/numerical/ABI qualification. GNU lowering,
//! nonfinite recovery, FP flags/traps, alias extensions and parallel/device
//! configurations remain unvalidated. Ordinary fixed-profile differential
//! comparisons may test these limits; no extra theorem gate is introduced.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    reason = "Retain original argument/local names, source branches and statement order"
)]

use super::matrix::{LSAME, MatrixError};
use crate::fortran::Complex64;
use crate::lapack::{XERBLA, XerblaOutput};

// Additional Rust addressing uses native-sized array offsets, separate from
// explicit default-INTEGER source loop/bound arithmetic.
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
    array: &'static str,
    value: Complex64,
) -> Result<(), MatrixError> {
    let index = matrix_index(row, column, leading)?;
    let actual = values.len();
    let target = values
        .get_mut(index)
        .ok_or(MatrixError::InsufficientStorage {
            array,
            required: index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
            actual,
        })?;
    *target = value;
    Ok(())
}

fn complex_from_real(value: f64) -> Complex64 {
    Complex64 { re: value, im: 0.0 }
}

fn complex_product(left: Complex64, right: Complex64) -> Complex64 {
    Complex64 {
        re: left.re * right.re - left.im * right.im,
        im: left.re * right.im + left.im * right.re,
    }
}

fn real_complex_product(left: f64, right: Complex64) -> Complex64 {
    complex_product(complex_from_real(left), right)
}

fn complex_sum(left: Complex64, right: Complex64) -> Complex64 {
    Complex64 {
        re: left.re + right.re,
        im: left.im + right.im,
    }
}

fn DBLE(value: Complex64) -> f64 {
    value.re
}

fn DCMPLX(value: f64) -> Complex64 {
    complex_from_real(value)
}

fn DCONJG(value: Complex64) -> Complex64 {
    Complex64 {
        re: value.re,
        im: -value.im,
    }
}

fn illegal(INFO: i32) -> MatrixError {
    let event: XerblaOutput = XERBLA(b"ZHERK ", INFO);
    MatrixError::Xerbla { event }
}

// Preserve evaluated first/upper values, empty-loop control assignments and
// checked final default-INTEGER increments. In N/upper the original I after
// its inner DO is used by the following diagonal A(I,L) expression.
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

/// Complete original `C := ALPHA*A*A**H + BETA*C` or `ALPHA*A**H*A + BETA*C`.
/// Only the selected triangle is stored. Additional safe errors retain every
/// preceding source store; argument INFO validation always precedes quicks.
pub fn ZHERK(
    UPLO: u8,
    TRANS: u8,
    N: i32,
    K: i32,
    ALPHA: f64,
    A: &[Complex64],
    LDA: i32,
    BETA: f64,
    C: &mut [Complex64],
    LDC: i32,
) -> Result<(), MatrixError> {
    const ONE: f64 = 1.0;
    const ZERO: f64 = 0.0;
    let mut TEMP;
    let mut RTEMP;
    let mut I;
    let mut INFO;
    let mut J;
    let mut L;
    let NROWA;
    let UPPER;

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
    } else if LDC < 1.max(N) {
        INFO = 10;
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
                        matrix_set(C, I, J, LDC, "C", complex_from_real(ZERO))?;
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
                            matrix_set(C, I, J, LDC, "C", value)?;
                        }
                    );
                    let value = BETA * DBLE(matrix_get(C, J, J, LDC, "C")?);
                    matrix_set(C, J, J, LDC, "C", complex_from_real(value))?;
                });
            }
        } else if BETA == ZERO {
            source_do!(J, 1_i32, N, {
                source_do!(I, J, N, {
                    matrix_set(C, I, J, LDC, "C", complex_from_real(ZERO))?;
                });
            });
        } else {
            source_do!(J, 1_i32, N, {
                let value = BETA * DBLE(matrix_get(C, J, J, LDC, "C")?);
                matrix_set(C, J, J, LDC, "C", complex_from_real(value))?;
                source_do!(
                    I,
                    J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                    N,
                    {
                        let value = real_complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                        matrix_set(C, I, J, LDC, "C", value)?;
                    }
                );
            });
        }
        return Ok(());
    }

    if LSAME(TRANS, b'N') {
        if UPPER {
            source_do!(J, 1_i32, N, {
                if BETA == ZERO {
                    source_do!(I, 1_i32, J, {
                        matrix_set(C, I, J, LDC, "C", complex_from_real(ZERO))?;
                    });
                } else if BETA != ONE {
                    source_do!(
                        I,
                        1_i32,
                        J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                        {
                            let value = real_complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                            matrix_set(C, I, J, LDC, "C", value)?;
                        }
                    );
                    let value = BETA * DBLE(matrix_get(C, J, J, LDC, "C")?);
                    matrix_set(C, J, J, LDC, "C", complex_from_real(value))?;
                } else {
                    let value = DBLE(matrix_get(C, J, J, LDC, "C")?);
                    matrix_set(C, J, J, LDC, "C", complex_from_real(value))?;
                }
                source_do!(L, 1_i32, K, {
                    if matrix_get(A, J, L, LDA, "A")? != DCMPLX(ZERO) {
                        TEMP = real_complex_product(ALPHA, DCONJG(matrix_get(A, J, L, LDA, "A")?));
                        source_do!(
                            I,
                            1_i32,
                            J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                            {
                                let value = complex_sum(
                                    matrix_get(C, I, J, LDC, "C")?,
                                    complex_product(TEMP, matrix_get(A, I, L, LDA, "A")?),
                                );
                                matrix_set(C, I, J, LDC, "C", value)?;
                            }
                        );
                        let value = DBLE(matrix_get(C, J, J, LDC, "C")?)
                            + DBLE(complex_product(TEMP, matrix_get(A, I, L, LDA, "A")?));
                        matrix_set(C, J, J, LDC, "C", complex_from_real(value))?;
                    }
                });
            });
        } else {
            source_do!(J, 1_i32, N, {
                if BETA == ZERO {
                    source_do!(I, J, N, {
                        matrix_set(C, I, J, LDC, "C", complex_from_real(ZERO))?;
                    });
                } else if BETA != ONE {
                    let value = BETA * DBLE(matrix_get(C, J, J, LDC, "C")?);
                    matrix_set(C, J, J, LDC, "C", complex_from_real(value))?;
                    source_do!(
                        I,
                        J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                        N,
                        {
                            let value = real_complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                            matrix_set(C, I, J, LDC, "C", value)?;
                        }
                    );
                } else {
                    let value = DBLE(matrix_get(C, J, J, LDC, "C")?);
                    matrix_set(C, J, J, LDC, "C", complex_from_real(value))?;
                }
                source_do!(L, 1_i32, K, {
                    if matrix_get(A, J, L, LDA, "A")? != DCMPLX(ZERO) {
                        TEMP = real_complex_product(ALPHA, DCONJG(matrix_get(A, J, L, LDA, "A")?));
                        let value = DBLE(matrix_get(C, J, J, LDC, "C")?)
                            + DBLE(complex_product(TEMP, matrix_get(A, J, L, LDA, "A")?));
                        matrix_set(C, J, J, LDC, "C", complex_from_real(value))?;
                        source_do!(
                            I,
                            J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                            N,
                            {
                                let value = complex_sum(
                                    matrix_get(C, I, J, LDC, "C")?,
                                    complex_product(TEMP, matrix_get(A, I, L, LDA, "A")?),
                                );
                                matrix_set(C, I, J, LDC, "C", value)?;
                            }
                        );
                    }
                });
            });
        }
    } else if UPPER {
        source_do!(J, 1_i32, N, {
            source_do!(
                I,
                1_i32,
                J.checked_sub(1).ok_or(MatrixError::IntegerOverflow)?,
                {
                    TEMP = complex_from_real(ZERO);
                    source_do!(L, 1_i32, K, {
                        TEMP = complex_sum(
                            TEMP,
                            complex_product(
                                DCONJG(matrix_get(A, L, I, LDA, "A")?),
                                matrix_get(A, L, J, LDA, "A")?,
                            ),
                        );
                    });
                    if BETA == ZERO {
                        let value = real_complex_product(ALPHA, TEMP);
                        matrix_set(C, I, J, LDC, "C", value)?;
                    } else {
                        let value = complex_sum(
                            real_complex_product(ALPHA, TEMP),
                            real_complex_product(BETA, matrix_get(C, I, J, LDC, "C")?),
                        );
                        matrix_set(C, I, J, LDC, "C", value)?;
                    }
                }
            );
            RTEMP = ZERO;
            source_do!(L, 1_i32, K, {
                RTEMP = DBLE(complex_sum(
                    complex_from_real(RTEMP),
                    complex_product(
                        DCONJG(matrix_get(A, L, J, LDA, "A")?),
                        matrix_get(A, L, J, LDA, "A")?,
                    ),
                ));
            });
            if BETA == ZERO {
                let value = ALPHA * RTEMP;
                matrix_set(C, J, J, LDC, "C", complex_from_real(value))?;
            } else {
                let value = ALPHA * RTEMP + BETA * DBLE(matrix_get(C, J, J, LDC, "C")?);
                matrix_set(C, J, J, LDC, "C", complex_from_real(value))?;
            }
        });
    } else {
        source_do!(J, 1_i32, N, {
            RTEMP = ZERO;
            source_do!(L, 1_i32, K, {
                RTEMP = DBLE(complex_sum(
                    complex_from_real(RTEMP),
                    complex_product(
                        DCONJG(matrix_get(A, L, J, LDA, "A")?),
                        matrix_get(A, L, J, LDA, "A")?,
                    ),
                ));
            });
            if BETA == ZERO {
                let value = ALPHA * RTEMP;
                matrix_set(C, J, J, LDC, "C", complex_from_real(value))?;
            } else {
                let value = ALPHA * RTEMP + BETA * DBLE(matrix_get(C, J, J, LDC, "C")?);
                matrix_set(C, J, J, LDC, "C", complex_from_real(value))?;
            }
            source_do!(
                I,
                J.checked_add(1).ok_or(MatrixError::IntegerOverflow)?,
                N,
                {
                    TEMP = complex_from_real(ZERO);
                    source_do!(L, 1_i32, K, {
                        TEMP = complex_sum(
                            TEMP,
                            complex_product(
                                DCONJG(matrix_get(A, L, I, LDA, "A")?),
                                matrix_get(A, L, J, LDA, "A")?,
                            ),
                        );
                    });
                    if BETA == ZERO {
                        let value = real_complex_product(ALPHA, TEMP);
                        matrix_set(C, I, J, LDC, "C", value)?;
                    } else {
                        let value = complex_sum(
                            real_complex_product(ALPHA, TEMP),
                            real_complex_product(BETA, matrix_get(C, I, J, LDC, "C")?),
                        );
                        matrix_set(C, I, J, LDC, "C", value)?;
                    }
                }
            );
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(value: Complex64) -> (u64, u64) {
        (value.re.to_bits(), value.im.to_bits())
    }

    fn poison() -> Complex64 {
        Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0042),
            im: f64::from_bits(0xfff8_0000_0000_0071),
        }
    }

    fn info(result: Result<(), MatrixError>) -> i32 {
        match result {
            Err(MatrixError::Xerbla { event }) => {
                assert!(event.stop);
                assert_eq!(event.routine, b"ZHERK");
                event.argument
            }
            other => panic!("expected source XERBLA, got {other:?}"),
        }
    }

    #[test]
    fn argument_priority_and_transpose_domain_precede_quick_returns() {
        assert_eq!(
            info(ZHERK(b'?', b'?', -1, -1, 0.0, &[], 0, 1.0, &mut [], 0)),
            1
        );
        assert_eq!(
            info(ZHERK(b'U', b'T', -1, -1, 0.0, &[], 0, 1.0, &mut [], 0)),
            2
        );
        assert_eq!(
            info(ZHERK(b'U', b'N', -1, -1, 0.0, &[], 0, 1.0, &mut [], 0)),
            3
        );
        assert_eq!(
            info(ZHERK(b'U', b'N', 0, -1, 0.0, &[], 0, 1.0, &mut [], 0)),
            4
        );
        assert_eq!(
            info(ZHERK(b'U', b'C', 0, 2, 0.0, &[], 1, 1.0, &mut [], 0)),
            7
        );
        assert_eq!(
            info(ZHERK(b'U', b'N', 0, 0, 0.0, &[], 1, 1.0, &mut [], 0)),
            10
        );
    }

    #[test]
    fn global_quicks_preserve_even_poison_diagonal_words() {
        for UPLO in *b"UL" {
            for TRANS in *b"NC" {
                let mut C = [poison()];
                let before = bits(C[0]);
                ZHERK(UPLO, TRANS, 1, 1, -0.0, &[], 1, 1.0, &mut C, 1).unwrap();
                assert_eq!(bits(C[0]), before);
                ZHERK(UPLO, TRANS, 1, 0, f64::NAN, &[], 1, 1.0, &mut C, 1).unwrap();
                assert_eq!(bits(C[0]), before);
            }
        }
        assert_eq!(
            ZHERK(
                b'L',
                b'C',
                0,
                i32::MAX,
                f64::NAN,
                &[],
                i32::MAX,
                0.0,
                &mut [],
                1
            ),
            Ok(())
        );
    }

    #[test]
    fn zero_alpha_scaling_projects_only_active_diagonals() {
        for UPLO in *b"Ul" {
            let mut C = [poison(); 7];
            C[0] = Complex64 {
                re: 3.0,
                im: f64::NAN,
            };
            C[4] = Complex64 {
                re: 5.0,
                im: f64::INFINITY,
            };
            let off = if LSAME(UPLO, b'U') { 3 } else { 1 };
            C[off] = Complex64 { re: 2.0, im: 3.0 };
            let before = C.map(bits);
            ZHERK(UPLO, b'N', 2, 3, -0.0, &[], 2, -2.0, &mut C, 3).unwrap();
            assert_eq!(bits(C[0]), bits(Complex64 { re: -6.0, im: 0.0 }));
            assert_eq!(bits(C[4]), bits(Complex64 { re: -10.0, im: 0.0 }));
            assert_eq!(bits(C[off]), bits(Complex64 { re: -4.0, im: -6.0 }));
            for (index, value) in C.iter().enumerate() {
                if ![0, 4, off].contains(&index) {
                    assert_eq!(bits(*value), before[index]);
                }
            }
        }
    }

    #[test]
    fn zero_beta_zero_alpha_writes_literal_triangle_without_a_reads() {
        for UPLO in *b"UL" {
            for TRANS in *b"NC" {
                let mut C = [poison(); 7];
                let before = C.map(bits);
                ZHERK(
                    UPLO,
                    TRANS,
                    2,
                    3,
                    0.0,
                    &[],
                    if TRANS == b'N' { 2 } else { 3 },
                    -0.0,
                    &mut C,
                    3,
                )
                .unwrap();
                let off = if UPLO == b'U' { 3 } else { 1 };
                for (index, value) in C.iter().enumerate() {
                    assert_eq!(
                        bits(*value),
                        if [0, 4, off].contains(&index) {
                            (0, 0)
                        } else {
                            before[index]
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn four_active_paths_keep_conjugation_triangle_and_padding() {
        for UPLO in *b"UL" {
            for TRANS in *b"NC" {
                let (A, LDA) = if TRANS == b'N' {
                    (
                        vec![
                            Complex64 { re: 1.0, im: 2.0 },
                            Complex64 { re: 3.0, im: 4.0 },
                            poison(),
                        ],
                        3,
                    )
                } else {
                    (
                        vec![
                            Complex64 { re: 1.0, im: 2.0 },
                            poison(),
                            Complex64 { re: 3.0, im: 4.0 },
                            poison(),
                        ],
                        2,
                    )
                };
                let before_a: Vec<_> = A.iter().copied().map(bits).collect();
                let mut C = [poison(); 7];
                let before = C.map(bits);
                ZHERK(UPLO, TRANS, 2, 1, 1.0, &A, LDA, 0.0, &mut C, 3).unwrap();
                assert_eq!(bits(C[0]), bits(Complex64 { re: 5.0, im: 0.0 }));
                assert_eq!(bits(C[4]), bits(Complex64 { re: 25.0, im: 0.0 }));
                let off = if UPLO == b'U' { 3 } else { 1 };
                let positive = (UPLO == b'U') == (TRANS == b'N');
                assert_eq!(
                    bits(C[off]),
                    bits(Complex64 {
                        re: 11.0,
                        im: if positive { 2.0 } else { -2.0 }
                    })
                );
                for (index, value) in C.iter().enumerate() {
                    if ![0, 4, off].contains(&index) {
                        assert_eq!(bits(*value), before[index]);
                    }
                }
                assert_eq!(A.iter().copied().map(bits).collect::<Vec<_>>(), before_a);
            }
        }
    }

    #[test]
    fn reached_errors_preserve_scaling_and_completed_updates() {
        for UPLO in *b"UL" {
            let mut C = [poison(); 5];
            let before = C.map(bits);
            assert_eq!(
                ZHERK(
                    UPLO,
                    b'N',
                    2,
                    1,
                    1.0,
                    &[Complex64 { re: 1.0, im: 0.0 }],
                    2,
                    0.0,
                    &mut C,
                    3
                ),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(bits(C[0]), bits(Complex64 { re: 1.0, im: 0.0 }));
            if UPLO == b'U' {
                assert_eq!(bits(C[3]), (0, 0));
                assert_eq!(bits(C[4]), (0, 0));
                assert_eq!(bits(C[1]), before[1]);
            } else {
                assert_eq!(bits(C[1]), (0, 0));
                assert_eq!(bits(C[3]), before[3]);
                assert_eq!(bits(C[4]), before[4]);
            }
            assert_eq!(bits(C[2]), before[2]);
        }
        let mut C = [poison()];
        assert_eq!(
            ZHERK(b'U', b'N', 2, 0, 0.0, &[], 2, 0.0, &mut C, 2),
            Err(MatrixError::InsufficientStorage {
                array: "C",
                required: 3,
                actual: 1
            })
        );
        assert_eq!(bits(C[0]), (0, 0));
    }

    #[test]
    fn n_branch_skips_zero_columns_but_still_projects_diagonal() {
        let A = [Complex64 { re: -0.0, im: 0.0 }; 2];
        for UPLO in *b"UL" {
            let mut C = [poison(); 5];
            C[0].re = 3.0;
            C[4].re = 5.0;
            let before = C.map(bits);
            ZHERK(UPLO, b'N', 2, 1, f64::INFINITY, &A, 2, 1.0, &mut C, 3).unwrap();
            assert_eq!(bits(C[0]), bits(Complex64 { re: 3.0, im: 0.0 }));
            assert_eq!(bits(C[4]), bits(Complex64 { re: 5.0, im: 0.0 }));
            for (index, value) in C.iter().enumerate() {
                if ![0, 4].contains(&index) {
                    assert_eq!(bits(*value), before[index]);
                }
            }
        }
    }

    #[test]
    fn k_zero_keeps_n_and_c_evaluation_distinct() {
        for UPLO in *b"UL" {
            let mut normal = [poison(); 5];
            let mut conjugate = normal;
            ZHERK(UPLO, b'N', 2, 0, f64::INFINITY, &[], 2, 0.0, &mut normal, 3).unwrap();
            ZHERK(
                UPLO,
                b'C',
                2,
                0,
                f64::INFINITY,
                &[],
                1,
                0.0,
                &mut conjugate,
                3,
            )
            .unwrap();
            let off = if UPLO == b'U' { 3 } else { 1 };
            for index in [0, 4, off] {
                assert_eq!(bits(normal[index]), (0, 0));
                assert!(conjugate[index].re.is_nan());
            }
            assert!(conjugate[off].im.is_nan());
            assert_eq!(conjugate[0].im.to_bits(), 0);
            assert_eq!(conjugate[4].im.to_bits(), 0);
        }
    }

    #[test]
    fn promotion_and_source_do_exit_values_are_retained() {
        fn empty_exit() -> Result<i32, MatrixError> {
            let mut I;
            source_do!(I, 1_i32, 0_i32, {});
            Ok(I)
        }
        fn final_overflow(value: &mut i32) -> Result<(), MatrixError> {
            let mut I;
            source_do!(I, i32::MAX, i32::MAX, {
                *value = I;
            });
            Ok(())
        }
        assert_eq!(empty_exit(), Ok(1));
        let mut value = 0;
        assert_eq!(
            final_overflow(&mut value),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(value, i32::MAX);
        let TEMP = real_complex_product(
            1.0,
            Complex64 {
                re: f64::NEG_INFINITY,
                im: -0.0,
            },
        );
        assert_eq!(TEMP.re, f64::NEG_INFINITY);
        assert!(TEMP.im.is_nan());
        let mut C = [poison()];
        ZHERK(
            b'U',
            b'N',
            1,
            1,
            1.0,
            &[Complex64 {
                re: f64::NEG_INFINITY,
                im: 0.0,
            }],
            1,
            0.0,
            &mut C,
            1,
        )
        .unwrap();
        assert!(C[0].re.is_nan());
        assert_eq!(C[0].im.to_bits(), 0);
    }
}
