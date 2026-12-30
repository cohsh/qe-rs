// CSYR2K added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS3.7.0 BLAS/SRC/zsyr2k.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! ZSYR2K with complex coefficients. The selected triangle includes the
//! full complex diagonal. The T path retains the two separate dot products.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::collapsible_else_if,
    reason = "Retain original declarations, branches and reached statement order"
)]

use super::access::*;

// Original symmetric rank2k update, accepting only TRANS=N/T.
super::access::matrix_kernel! {
fn zsyr2k_kernel<R:Real>(UPLO, TRANS, N, K, ALPHA, A, LDA, B, LDB, BETA, C:out, LDC) [Complex<R>] {
    super::symmetric_rankk::symmetric_rank_k(UPLO, TRANS, N, K, ALPHA, A, LDA, Some((B,LDB)), BETA, C, LDC)
}
}

super::access::matrix_entries! {
    pub fn ZSYR2K(UPLO, TRANS, N, K, ALPHA, A, LDA, B, LDB, BETA, C:out, LDC) { "zsyr2k.f", Complex64, zsyr2k_kernel }
    pub fn CSYR2K(UPLO, TRANS, N, K, ALPHA, A, LDA, B, LDB, BETA, C:out, LDC) { "csyr2k.f", Complex32, zsyr2k_kernel }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMAG: Complex64 = Complex64 { re: 0.0, im: 1.0 };

    use super::component_bits as bits;

    use super::poison_rank as poison;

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
