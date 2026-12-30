// Derived from Reference BLAS 3.7.0 BLAS/SRC/dsyrk.f at QE7.6 LAPACK
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Original 10798 B, SHA256
// 5b24ecc9171bf4b31ac01e567508a7169291751e36be795617027100ef39b3b3.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Complete unregistered source candidate for the original DSYRK body.
//!
//! Preserve real ALPHA/BETA and every upper/lower TRANS=N/T/C source path.
//! Only the selected triangle of C is accessed. The N zero-column skip and
//! BETA=ONE setup no-store remain distinct from the transpose dot path,
//! including its ALPHA*ZERO evaluation for an empty K loop.
//! A is readonly, C is disjoint mutable storage, and coefficients are copied.
//! Original dummy/scalar aliases outside this safe API are not claimed.
//! No eager full-matrix check, snapshot, arithmetic model, FFI or oracle call
//! replaces source operations. Reached errors retain completed C stores.
//!
//! Original DSYRK, ten arguments, seven locals and real ONE/ZERO retain
//! declaration spelling. Matrix/error/DO helpers are additional Rust safety
//! names. Every reached source INTEGER32 DO post-final step is checked.
//! Native type/Clippy/tests, numerical profiles, FP flags/traps, ABI and build
//! configuration compatibility are pending. No numerical/full-QE acceptance
//! follows from this unregistered source candidate.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::collapsible_else_if,
    clippy::assign_op_pattern,
    reason = "Retain original arguments, declarations, branches and operand order"
)]

#[cfg(test)]
use super::access::XERBLA;
use super::access::{LSAME, MatrixError, a_get, c_set, illegal, matrix_get, source_do};

/// Original C := ALPHA*A*A**T+BETA*C or ALPHA*A**T*A+BETA*C.
/// TRANS=T and TRANS=C use the same real transpose branch.
/// Invalid arguments return the existing structured XERBLA event.
pub fn DSYRK(
    UPLO: u8,
    TRANS: u8,
    N: i32,
    K: i32,
    ALPHA: f64,
    A: &[f64],
    LDA: i32,
    BETA: f64,
    C: &mut [f64],
    LDC: i32,
) -> Result<(), MatrixError> {
    symmetric_rank_k(UPLO, TRANS, N, K, ALPHA, A, LDA, None, BETA, C, LDC)
}

// DSYR2K supplies a second matrix. Both kernels visit the same triangle
// with the same bounds, skipping zero columns only in the nontransposed case.
pub(super) fn symmetric_rank_k(
    UPLO: u8,
    TRANS: u8,
    N: i32,
    K: i32,
    ALPHA: f64,
    A: &[f64],
    LDA: i32,
    second: Option<(&[f64], i32)>,
    BETA: f64,
    C: &mut [f64],
    LDC: i32,
) -> Result<(), MatrixError> {
    let nota = LSAME(TRANS, b'N');
    let NROWA = if nota { N } else { K };
    let UPPER = LSAME(UPLO, b'U');
    let INFO = if !UPPER && !LSAME(UPLO, b'L') {
        1
    } else if !nota && !LSAME(TRANS, b'T') && !LSAME(TRANS, b'C') {
        2
    } else if N < 0 {
        3
    } else if K < 0 {
        4
    } else if LDA < 1.max(NROWA) {
        7
    } else if second.is_some_and(|(_, ld)| ld < 1.max(NROWA)) {
        9
    } else if LDC < 1.max(N) {
        if second.is_some() { 12 } else { 10 }
    } else {
        0
    };
    if INFO != 0 {
        return Err(illegal(
            if second.is_some() {
                b"DSYR2K"
            } else {
                b"DSYRK "
            },
            INFO,
        ));
    }
    if N == 0 || ((ALPHA == 0.0 || K == 0) && BETA == 1.0) {
        return Ok(());
    }
    let (mut I, mut J, mut L);
    source_do!(J, N, {
        let (first, last) = if UPPER { (1, J) } else { (J, N) };
        if ALPHA == 0.0 || nota {
            if BETA != 1.0 {
                source_do!(I, first, last, {
                    let value = if BETA == 0.0 {
                        0.0
                    } else {
                        BETA * matrix_get(C, I, J, LDC, "C")?
                    };
                    c_set(C, I, J, LDC, value)?;
                });
            }
            if ALPHA != 0.0 {
                source_do!(L, K, {
                    let aj = a_get(A, J, L, LDA)?;
                    if let Some((B, LDB)) = second {
                        let bj = matrix_get(B, J, L, LDB, "B")?;
                        if aj != 0.0 || bj != 0.0 {
                            let TEMP1 = ALPHA * bj;
                            let TEMP2 = ALPHA * aj;
                            source_do!(I, first, last, {
                                let value = matrix_get(C, I, J, LDC, "C")?
                                    + a_get(A, I, L, LDA)? * TEMP1
                                    + matrix_get(B, I, L, LDB, "B")? * TEMP2;
                                c_set(C, I, J, LDC, value)?;
                            });
                        }
                    } else if aj != 0.0 {
                        let TEMP = ALPHA * aj;
                        source_do!(I, first, last, {
                            let value =
                                matrix_get(C, I, J, LDC, "C")? + TEMP * a_get(A, I, L, LDA)?;
                            c_set(C, I, J, LDC, value)?;
                        });
                    }
                });
            }
        } else {
            source_do!(I, first, last, {
                // The two-input form adds BETA*C first, while DSYRK adds it last.
                let value = if let Some((B, LDB)) = second {
                    let (mut TEMP1, mut TEMP2) = (0.0, 0.0);
                    source_do!(L, K, {
                        TEMP1 += a_get(A, L, I, LDA)? * matrix_get(B, L, J, LDB, "B")?;
                        TEMP2 += matrix_get(B, L, I, LDB, "B")? * a_get(A, L, J, LDA)?;
                    });
                    if BETA == 0.0 {
                        ALPHA * TEMP1 + ALPHA * TEMP2
                    } else {
                        BETA * matrix_get(C, I, J, LDC, "C")? + ALPHA * TEMP1 + ALPHA * TEMP2
                    }
                } else {
                    let mut TEMP = 0.0;
                    source_do!(L, K, {
                        TEMP += a_get(A, L, I, LDA)? * a_get(A, L, J, LDA)?;
                    });
                    if BETA == 0.0 {
                        ALPHA * TEMP
                    } else {
                        ALPHA * TEMP + BETA * matrix_get(C, I, J, LDC, "C")?
                    }
                };
                c_set(C, I, J, LDC, value)?;
            });
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poison() -> f64 {
        f64::from_bits(0x7ff0_0000_0000_0042)
    }

    #[test]
    fn original_info_priority_and_n_t_c_domain_precede_quicks() {
        for (UPLO, TRANS, N, K, LDA, LDC, INFO) in [
            (b'?', b'?', -1, -1, 0, 0, 1),
            (b'U', b'?', -1, -1, 0, 0, 2),
            (b'L', b'N', -1, -1, 0, 0, 3),
            (b'U', b'C', 0, -1, 0, 0, 4),
            (b'U', b'T', 0, 2, 1, 1, 7),
            (b'L', b'N', 2, 0, 1, 2, 7),
            (b'U', b'N', 0, 0, 1, 0, 10),
        ] {
            assert_eq!(
                DSYRK(UPLO, TRANS, N, K, 0.0, &[], LDA, 1.0, &mut [], LDC),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"DSYRK ", INFO)
                })
            );
        }
    }

    #[test]
    fn global_quicks_preserve_raw_storage_and_unreached_extents() {
        for UPLO in *b"Ul" {
            for TRANS in *b"Ntc" {
                let mut C = [poison()];
                let before = C[0].to_bits();
                DSYRK(
                    UPLO,
                    TRANS,
                    0,
                    i32::MAX,
                    poison(),
                    &[],
                    if TRANS == b'N' { 1 } else { i32::MAX },
                    poison(),
                    &mut C,
                    1,
                )
                .unwrap();
                DSYRK(
                    UPLO,
                    TRANS,
                    i32::MAX,
                    i32::MAX,
                    -0.0,
                    &[],
                    i32::MAX,
                    1.0,
                    &mut C,
                    i32::MAX,
                )
                .unwrap();
                DSYRK(
                    UPLO,
                    TRANS,
                    i32::MAX,
                    0,
                    poison(),
                    &[],
                    if TRANS == b'N' { i32::MAX } else { 1 },
                    1.0,
                    &mut C,
                    i32::MAX,
                )
                .unwrap();
                assert_eq!(C[0].to_bits(), before);
            }
        }
    }

    #[test]
    fn alpha_zero_scales_or_zeros_only_the_selected_triangle() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                let active = if UPLO == b'U' { [0, 3, 4] } else { [0, 1, 4] };
                for (BETA, expected) in [(-0.0, 0.0_f64), (-2.0, -6.0_f64)] {
                    let mut C = [poison(); 7];
                    if BETA != 0.0 {
                        for i in active {
                            C[i] = 3.0;
                        }
                    }
                    DSYRK(
                        UPLO,
                        TRANS,
                        2,
                        i32::MAX,
                        -0.0,
                        &[],
                        if TRANS == b'N' { 2 } else { i32::MAX },
                        BETA,
                        &mut C,
                        3,
                    )
                    .unwrap();
                    for (i, value) in C.into_iter().enumerate() {
                        assert_eq!(
                            value.to_bits(),
                            if active.contains(&i) {
                                expected.to_bits()
                            } else {
                                poison().to_bits()
                            }
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn all_six_main_paths_update_the_triangle_and_preserve_guards() {
        for UPLO in *b"Ul" {
            for TRANS in *b"Ntc" {
                let (A, LDA) = if TRANS == b'N' {
                    (vec![1.0, 2.0, poison()], 3)
                } else {
                    (vec![1.0, poison(), 2.0, poison()], 2)
                };
                let before_A: Vec<_> = A.iter().copied().map(f64::to_bits).collect();
                let active = if UPLO == b'U' { [0, 3, 4] } else { [0, 1, 4] };
                for (ALPHA, BETA, expected) in
                    [(1.0, 0.0, [1.0, 2.0, 4.0]), (2.0, -1.0, [-1.0, 1.0, 5.0])]
                {
                    let mut C = [poison(); 7];
                    if BETA != 0.0 {
                        for i in active {
                            C[i] = 3.0;
                        }
                    }
                    DSYRK(UPLO, TRANS, 2, 1, ALPHA, &A, LDA, BETA, &mut C, 3).unwrap();
                    for (i, wanted) in active.into_iter().zip(expected) {
                        assert_eq!(C[i], wanted);
                    }
                    for (i, value) in C.into_iter().enumerate() {
                        if !active.contains(&i) {
                            assert_eq!(value.to_bits(), poison().to_bits());
                        }
                    }
                    assert_eq!(
                        A.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
                        before_A
                    );
                }
            }
        }
    }

    #[test]
    fn n_zero_columns_skip_c_storage_but_t_and_c_do_not() {
        let A = [0.0; 4];
        for UPLO in *b"UL" {
            DSYRK(UPLO, b'N', 2, 2, poison(), &A, 2, 1.0, &mut [], 2).unwrap();
            for TRANS in *b"TC" {
                assert_eq!(
                    DSYRK(UPLO, TRANS, 2, 2, poison(), &A, 2, 1.0, &mut [], 2),
                    Err(MatrixError::InsufficientStorage {
                        array: "C",
                        required: 1,
                        actual: 0
                    })
                );
            }
        }
    }

    #[test]
    fn k_zero_keeps_n_literal_stores_and_transpose_alpha_times_zero_distinct() {
        for UPLO in *b"UL" {
            let mut C = [poison()];
            DSYRK(UPLO, b'N', 1, 0, f64::INFINITY, &[], 1, 0.0, &mut C, 1).unwrap();
            assert_eq!(C[0].to_bits(), 0.0_f64.to_bits());
            for TRANS in *b"TC" {
                let mut C = [poison()];
                DSYRK(UPLO, TRANS, 1, 0, f64::INFINITY, &[], 1, 0.0, &mut C, 1).unwrap();
                assert!(C[0].is_nan());
            }
        }
    }

    #[test]
    fn reached_short_a_retains_column_initialization_and_prior_updates() {
        let A = [1.0];
        for (UPLO, TRANS, LDA, expected) in [
            (b'U', b'N', 2, [1.0, poison(), 0.0, 0.0]),
            (b'L', b'N', 2, [1.0, 0.0, poison(), poison()]),
            (b'U', b'T', 1, [1.0, poison(), poison(), poison()]),
            (b'L', b'T', 1, [1.0, poison(), poison(), poison()]),
            (b'U', b'C', 1, [1.0, poison(), poison(), poison()]),
            (b'L', b'C', 1, [1.0, poison(), poison(), poison()]),
        ] {
            let mut C = [poison(); 4];
            assert_eq!(
                DSYRK(UPLO, TRANS, 2, 1, 1.0, &A, LDA, 0.0, &mut C, 2),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required: 2,
                    actual: 1
                })
            );
            assert_eq!(C.map(f64::to_bits), expected.map(f64::to_bits));
        }
    }

    #[test]
    fn source_do_empty_and_post_final_integer_values_are_preserved() {
        fn last_step(updates: &mut usize) -> Result<(), MatrixError> {
            let mut I;
            source_do!(I, i32::MAX, i32::MAX, {
                *updates += 1;
            });
            Ok(())
        }
        fn empty(updates: &mut usize) -> Result<(), MatrixError> {
            let mut L;
            source_do!(L, 1_i32, 0_i32, {
                *updates += 1;
            });
            assert_eq!(L, 1);
            Ok(())
        }
        let mut updates = 0;
        assert_eq!(last_step(&mut updates), Err(MatrixError::IntegerOverflow));
        assert_eq!(updates, 1);
        updates = 0;
        empty(&mut updates).unwrap();
        assert_eq!(updates, 0);
    }

    #[test]
    fn n_and_transpose_keep_source_product_grouping_at_underflow() {
        let tiny = f64::from_bits(0x0008_0000_0000_0000);
        let large = f64::from_bits(0x7fe0_0000_0000_0000);
        let A = [tiny];
        for UPLO in *b"UL" {
            let mut C = [poison()];
            DSYRK(UPLO, b'N', 1, 1, large, &A, 1, 0.0, &mut C, 1).unwrap();
            assert_eq!(C[0].to_bits(), tiny.to_bits());
            for TRANS in *b"TC" {
                let mut C = [poison()];
                DSYRK(UPLO, TRANS, 1, 1, large, &A, 1, 0.0, &mut C, 1).unwrap();
                assert_eq!(C[0].to_bits(), 0.0_f64.to_bits());
            }
        }
    }
}
