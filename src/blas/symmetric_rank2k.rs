// Derived from Reference BLAS 3.7.0 BLAS/SRC/dsyr2k.f at QE7.6 LAPACK
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Original 12494 B, SHA256
// 2fd0b81856753803792ba9150a18e23981a0b7fdd9c24b5d83e230baca032e81.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Complete unregistered source candidate for the original DSYR2K body.
//!
//! Real ALPHA/BETA, UPLO and TRANS=N/T/C preserve the original paths and
//! source operand/grouping order. The N branch alone skips columns where
//! both A(J,L) and B(J,L) are zero, and rereads the source values for TEMP1/2.
//! T/C retains two independent dot accumulators and its BETA*C-first sum.
//! Empty K loops retain branch-specific ALPHA*ZERO evaluation.
//!
//! Readonly A/B may overlap each other; mutable C is disjoint, coefficients
//! are copied. Original mutable dummy/scalar aliases outside this safe API
//! are not claimed. There is no eager full-array check or input snapshot.
//! Original DSYR2K, twelve arguments, eight locals and real ONE/ZERO retain
//! declaration spelling. Private matrix/error/DO helpers are Rust additions.
//! Reached INTEGER32 post-final steps and native-sized array addresses are
//! checked; completed stores survive errors. No unsafe, FFI or oracle is used.
//! Type/Clippy/tests, numerical profiles, FP flags/traps, ABI/configurations
//! and full-QE compatibility remain pending; this candidate is unregistered.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::collapsible_else_if,
    clippy::assign_op_pattern,
    reason = "Retain original arguments, declarations, branches and operand order"
)]

use super::matrix::{LSAME, MatrixError};
use crate::lapack::{XERBLA, XerblaOutput};

// Array offset arithmetic is native-sized, distinct from explicit source i32
// loop bounds and postincrements. Reads/stores are checked only when reached.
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
    values: &[f64],
    row: i32,
    column: i32,
    leading: i32,
    array: &'static str,
) -> Result<f64, MatrixError> {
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
    values: &mut [f64],
    row: i32,
    column: i32,
    leading: i32,
    array: &'static str,
    value: f64,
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

fn illegal(INFO: i32) -> MatrixError {
    let event: XerblaOutput = XERBLA(b"DSYR2K", INFO);
    MatrixError::Xerbla { event }
}

// Additional ascending source DO adaptation. Evaluate first/bound once and
// retain each named source i32 counter's empty and post-final values.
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

/// Original symmetric rank2k update with real ALPHA/BETA and TRANS=N/T/C.
/// Only the selected triangle of C is accessed and updated.
/// Invalid arguments return the existing structured XERBLA event.
pub fn DSYR2K(
    UPLO: u8,
    TRANS: u8,
    N: i32,
    K: i32,
    ALPHA: f64,
    A: &[f64],
    LDA: i32,
    B: &[f64],
    LDB: i32,
    BETA: f64,
    C: &mut [f64],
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
    const ZERO: f64 = 0.0;

    if LSAME(TRANS, b'N') {
        NROWA = N;
    } else {
        NROWA = K;
    }
    UPPER = LSAME(UPLO, b'U');
    INFO = 0;
    if !UPPER && !LSAME(UPLO, b'L') {
        INFO = 1;
    } else if !LSAME(TRANS, b'N') && !LSAME(TRANS, b'T') && !LSAME(TRANS, b'C') {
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
                        matrix_set(C, I, J, LDC, "C", ZERO)?;
                    });
                });
            } else {
                source_do!(J, 1_i32, N, {
                    source_do!(I, 1_i32, J, {
                        let value = BETA * matrix_get(C, I, J, LDC, "C")?;
                        matrix_set(C, I, J, LDC, "C", value)?;
                    });
                });
            }
        } else {
            if BETA == ZERO {
                source_do!(J, 1_i32, N, {
                    source_do!(I, J, N, {
                        matrix_set(C, I, J, LDC, "C", ZERO)?;
                    });
                });
            } else {
                source_do!(J, 1_i32, N, {
                    source_do!(I, J, N, {
                        let value = BETA * matrix_get(C, I, J, LDC, "C")?;
                        matrix_set(C, I, J, LDC, "C", value)?;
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
                        matrix_set(C, I, J, LDC, "C", ZERO)?;
                    });
                } else if BETA != ONE {
                    source_do!(I, 1_i32, J, {
                        let value = BETA * matrix_get(C, I, J, LDC, "C")?;
                        matrix_set(C, I, J, LDC, "C", value)?;
                    });
                }
                source_do!(L, 1_i32, K, {
                    if matrix_get(A, J, L, LDA, "A")? != ZERO
                        || matrix_get(B, J, L, LDB, "B")? != ZERO
                    {
                        TEMP1 = ALPHA * matrix_get(B, J, L, LDB, "B")?;
                        TEMP2 = ALPHA * matrix_get(A, J, L, LDA, "A")?;
                        source_do!(I, 1_i32, J, {
                            let value = matrix_get(C, I, J, LDC, "C")?
                                + matrix_get(A, I, L, LDA, "A")? * TEMP1
                                + matrix_get(B, I, L, LDB, "B")? * TEMP2;
                            matrix_set(C, I, J, LDC, "C", value)?;
                        });
                    }
                });
            });
        } else {
            source_do!(J, 1_i32, N, {
                if BETA == ZERO {
                    source_do!(I, J, N, {
                        matrix_set(C, I, J, LDC, "C", ZERO)?;
                    });
                } else if BETA != ONE {
                    source_do!(I, J, N, {
                        let value = BETA * matrix_get(C, I, J, LDC, "C")?;
                        matrix_set(C, I, J, LDC, "C", value)?;
                    });
                }
                source_do!(L, 1_i32, K, {
                    if matrix_get(A, J, L, LDA, "A")? != ZERO
                        || matrix_get(B, J, L, LDB, "B")? != ZERO
                    {
                        TEMP1 = ALPHA * matrix_get(B, J, L, LDB, "B")?;
                        TEMP2 = ALPHA * matrix_get(A, J, L, LDA, "A")?;
                        source_do!(I, J, N, {
                            let value = matrix_get(C, I, J, LDC, "C")?
                                + matrix_get(A, I, L, LDA, "A")? * TEMP1
                                + matrix_get(B, I, L, LDB, "B")? * TEMP2;
                            matrix_set(C, I, J, LDC, "C", value)?;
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
                        TEMP1 =
                            TEMP1 + matrix_get(A, L, I, LDA, "A")? * matrix_get(B, L, J, LDB, "B")?;
                        TEMP2 =
                            TEMP2 + matrix_get(B, L, I, LDB, "B")? * matrix_get(A, L, J, LDA, "A")?;
                    });
                    if BETA == ZERO {
                        let value = ALPHA * TEMP1 + ALPHA * TEMP2;
                        matrix_set(C, I, J, LDC, "C", value)?;
                    } else {
                        let value =
                            BETA * matrix_get(C, I, J, LDC, "C")? + ALPHA * TEMP1 + ALPHA * TEMP2;
                        matrix_set(C, I, J, LDC, "C", value)?;
                    }
                });
            });
        } else {
            source_do!(J, 1_i32, N, {
                source_do!(I, J, N, {
                    TEMP1 = ZERO;
                    TEMP2 = ZERO;
                    source_do!(L, 1_i32, K, {
                        TEMP1 =
                            TEMP1 + matrix_get(A, L, I, LDA, "A")? * matrix_get(B, L, J, LDB, "B")?;
                        TEMP2 =
                            TEMP2 + matrix_get(B, L, I, LDB, "B")? * matrix_get(A, L, J, LDA, "A")?;
                    });
                    if BETA == ZERO {
                        let value = ALPHA * TEMP1 + ALPHA * TEMP2;
                        matrix_set(C, I, J, LDC, "C", value)?;
                    } else {
                        let value =
                            BETA * matrix_get(C, I, J, LDC, "C")? + ALPHA * TEMP1 + ALPHA * TEMP2;
                        matrix_set(C, I, J, LDC, "C", value)?;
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

    fn poison() -> f64 {
        f64::from_bits(0x7ff0_0000_0000_0042)
    }

    #[test]
    fn argument_priority_and_n_t_c_domain_precede_quicks() {
        for (UPLO, TRANS, N, K, LDA, LDB, LDC, INFO) in [
            (b'?', b'C', -1, -1, 0, 0, 0, 1),
            (b'U', b'?', 0, 0, 1, 1, 1, 2),
            (b'L', b'N', -1, -1, 0, 0, 0, 3),
            (b'U', b'C', 0, -1, 0, 0, 0, 4),
            (b'U', b'N', 2, 0, 1, 0, 0, 7),
            (b'L', b'T', 0, 2, 2, 1, 0, 9),
            (b'U', b'N', 0, 0, 1, 1, 0, 12),
        ] {
            assert_eq!(
                DSYR2K(
                    UPLO,
                    TRANS,
                    N,
                    K,
                    0.0,
                    &[],
                    LDA,
                    &[],
                    LDB,
                    1.0,
                    &mut [],
                    LDC
                ),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"DSYR2K", INFO)
                })
            );
        }
    }

    #[test]
    fn global_quicks_preserve_raw_storage_and_unreached_extents() {
        for UPLO in *b"ul" {
            for TRANS in *b"ntc" {
                let mut C = [poison(), -0.0];
                let old = C.map(f64::to_bits);
                let row = if TRANS == b'n' { 1 } else { i32::MAX };
                DSYR2K(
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
                assert_eq!(C.map(f64::to_bits), old);
                DSYR2K(
                    UPLO,
                    TRANS,
                    i32::MAX,
                    i32::MAX,
                    -0.0,
                    &[],
                    i32::MAX,
                    &[],
                    i32::MAX,
                    1.0,
                    &mut C,
                    i32::MAX,
                )
                .unwrap();
                assert_eq!(C.map(f64::to_bits), old);
                let row = if TRANS == b'n' { i32::MAX } else { 1 };
                DSYR2K(
                    UPLO,
                    TRANS,
                    i32::MAX,
                    0,
                    poison(),
                    &[],
                    row,
                    &[],
                    row,
                    1.0,
                    &mut C,
                    i32::MAX,
                )
                .unwrap();
                assert_eq!(C.map(f64::to_bits), old);
            }
        }
    }

    #[test]
    fn alpha_zero_scales_or_writes_positive_zero_only_in_the_triangle() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for BETA in [-0.0, -2.0] {
                    let mut C = [poison(); 9];
                    let selected = if UPLO == b'U' { [1, 4, 5] } else { [1, 2, 5] };
                    if BETA != 0.0 {
                        for index in selected {
                            C[index] = 3.0;
                        }
                    }
                    let old = C.map(f64::to_bits);
                    let row = if TRANS == b'N' { 2 } else { i32::MAX };
                    DSYR2K(
                        UPLO,
                        TRANS,
                        2,
                        i32::MAX,
                        0.0,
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
                        assert_eq!(
                            value.to_bits(),
                            if selected.contains(&index) {
                                if BETA == 0.0 { 0.0_f64 } else { -6.0_f64 }.to_bits()
                            } else {
                                old[index]
                            }
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn all_six_main_paths_keep_two_source_accumulators_and_real_coefficients() {
        let A = [1.0, 2.0];
        let B = [3.0, -1.0];
        let old_A = A.map(f64::to_bits);
        let old_B = B.map(f64::to_bits);
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for K in [1, 2] {
                    for BETA in [0.0, -1.0] {
                        let mut C = [5.0];
                        let row = if TRANS == b'N' { 1 } else { K };
                        DSYR2K(
                            UPLO,
                            TRANS,
                            1,
                            K,
                            2.0,
                            &A[..K as usize],
                            row,
                            &B[..K as usize],
                            row,
                            BETA,
                            &mut C,
                            1,
                        )
                        .unwrap();
                        let expected = match (K, BETA == 0.0) {
                            (1, true) => 12.0_f64,
                            (1, false) => 7.0_f64,
                            (2, true) => 4.0_f64,
                            (2, false) => -1.0_f64,
                            _ => unreachable!(),
                        };
                        assert_eq!(C[0].to_bits(), expected.to_bits());
                    }
                }
            }
        }
        assert_eq!(A.map(f64::to_bits), old_A);
        assert_eq!(B.map(f64::to_bits), old_B);
    }

    #[test]
    fn selected_triangle_guards_and_readonly_input_overlap_are_preserved() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                let mut AB = [poison(); 9];
                for index in if TRANS == b'N' { [1, 2] } else { [1, 4] } {
                    AB[index] = 1.0;
                }
                let old_AB = AB.map(f64::to_bits);
                let mut C = [poison(); 9];
                let old = C.map(f64::to_bits);
                DSYR2K(
                    UPLO,
                    TRANS,
                    2,
                    1,
                    1.0,
                    &AB[1..],
                    3,
                    &AB[1..],
                    3,
                    0.0,
                    &mut C[1..],
                    3,
                )
                .unwrap();
                let selected = if UPLO == b'U' { [1, 4, 5] } else { [1, 2, 5] };
                for (index, value) in C.into_iter().enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        if selected.contains(&index) {
                            2.0_f64.to_bits()
                        } else {
                            old[index]
                        }
                    );
                }
                assert_eq!(AB.map(f64::to_bits), old_AB);
            }
        }
    }

    #[test]
    fn n_zero_pair_skips_but_either_nonzero_operand_reaches_the_products() {
        let A = [0.0; 2];
        let B = [0.0; 2];
        for UPLO in *b"UL" {
            let mut C = [poison(); 6];
            let old = C.map(f64::to_bits);
            DSYR2K(
                UPLO,
                b'N',
                2,
                1,
                f64::INFINITY,
                &A,
                2,
                &B,
                2,
                1.0,
                &mut C,
                3,
            )
            .unwrap();
            assert_eq!(C.map(f64::to_bits), old);
            for TRANS in *b"NTC" {
                let mut C = [poison(); 6];
                let old = C.map(f64::to_bits);
                let row = if TRANS == b'N' { 2 } else { 1 };
                DSYR2K(
                    UPLO,
                    TRANS,
                    2,
                    1,
                    f64::INFINITY,
                    &A,
                    row,
                    &B,
                    row,
                    0.0,
                    &mut C,
                    3,
                )
                .unwrap();
                let selected = if UPLO == b'U' { [0, 3, 4] } else { [0, 1, 4] };
                for (index, value) in C.into_iter().enumerate() {
                    if selected.contains(&index) {
                        if TRANS == b'N' {
                            assert_eq!(value.to_bits(), 0.0_f64.to_bits());
                        } else {
                            assert!(value.is_nan());
                        }
                    } else {
                        assert_eq!(value.to_bits(), old[index]);
                    }
                }
            }
            for (a, b) in [(0.0, 1.0), (1.0, 0.0)] {
                let mut C = [poison()];
                DSYR2K(
                    UPLO,
                    b'N',
                    1,
                    1,
                    f64::INFINITY,
                    &[a],
                    1,
                    &[b],
                    1,
                    0.0,
                    &mut C,
                    1,
                )
                .unwrap();
                assert!(C[0].is_nan());
            }
        }
    }

    #[test]
    fn k_zero_keeps_n_and_transpose_alpha_zero_evaluation_distinct() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for BETA in [0.0, -2.0, 1.0] {
                    let mut C = [3.0_f64];
                    let old = C[0].to_bits();
                    DSYR2K(
                        UPLO,
                        TRANS,
                        1,
                        0,
                        f64::INFINITY,
                        &[],
                        1,
                        &[],
                        1,
                        BETA,
                        &mut C,
                        1,
                    )
                    .unwrap();
                    if BETA == 1.0 {
                        assert_eq!(C[0].to_bits(), old);
                    } else if TRANS != b'N' {
                        assert!(C[0].is_nan());
                    } else {
                        assert_eq!(
                            C[0].to_bits(),
                            if BETA == 0.0 { 0.0_f64 } else { -6.0_f64 }.to_bits()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn reached_short_inputs_keep_n_initialization_and_transpose_store_prefixes() {
        let full = [1.0; 2];
        let short = [1.0];
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for (array, A, B) in [("A", &short[..], &full[..]), ("B", &full[..], &short[..])] {
                    let mut C = [poison(); 6];
                    let old = C.map(f64::to_bits);
                    let row = if TRANS == b'N' { 2 } else { 1 };
                    assert_eq!(
                        DSYR2K(UPLO, TRANS, 2, 1, 1.0, A, row, B, row, 0.0, &mut C, 3),
                        Err(MatrixError::InsufficientStorage {
                            array,
                            required: 2,
                            actual: 1
                        })
                    );
                    assert_eq!(C[0].to_bits(), 2.0_f64.to_bits());
                    for (index, value) in C.into_iter().enumerate().skip(1) {
                        let initialized = TRANS == b'N'
                            && if UPLO == b'U' {
                                [3, 4].contains(&index)
                            } else {
                                index == 1
                            };
                        assert_eq!(
                            value.to_bits(),
                            if initialized {
                                0.0_f64.to_bits()
                            } else {
                                old[index]
                            }
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn source_left_association_and_post_final_steps_are_preserved() {
        // Under round-to-nearest, beta*C+x+x gives 1, whereas beta*C+(x+x)
        // gives 2 for x=-(2^53-1). Do not factor the two ALPHA terms.
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                let mut C = [f64::from_bits(0x4350_0000_0000_0000)];
                DSYR2K(
                    UPLO,
                    TRANS,
                    1,
                    1,
                    1.0,
                    &[1.0],
                    1,
                    &[-9_007_199_254_740_991.0],
                    1,
                    1.0,
                    &mut C,
                    1,
                )
                .unwrap();
                assert_eq!(C[0].to_bits(), 1.0_f64.to_bits());
            }
        }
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
}
