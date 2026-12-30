// CSYMM added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS 3.7.0 BLAS/SRC/zsymm.f at QE7.6 LAPACK
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Original11169B SHA256
// 616b8038f605c0de9049f7a1876139581ba7e5d7c28f9efd1b3b4e06451dd6df.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! ZSYMM shares matrix traversal with ZHEMM. The mirrored triangle is
//! read without conjugation and the complete complex diagonal participates.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::collapsible_else_if,
    reason = "Retain original arguments, declarations, branches and expression grouping"
)]

use super::access::*;

// Original C := ALPHA*A*B+BETA*C or ALPHA*B*A+BETA*C.
// UPLO selects complex symmetric A; diagonal imaginary parts participate.
// Original invalid arguments produce the existing structured XERBLA event.
use super::complex_hermitian_mm::structured_mm;

super::access::matrix_entries! {
    pub fn ZSYMM(SIDE, UPLO, M, N, ALPHA, A, LDA, B, LDB, BETA, C:out, LDC) { "zsymm.f", Complex64, structured_mm(false) }
    pub fn CSYMM(SIDE, UPLO, M, N, ALPHA, A, LDA, B, LDB, BETA, C:out, LDC) { "csymm.f", Complex32, structured_mm(false) }
}

#[cfg(test)]
mod tests {
    use super::{bit_pair as raw, poison_matrix as poison, test_value as value, *};

    #[test]
    fn all_side_uplo_paths_use_complex_symmetric_entries_without_conjugation() {
        for SIDE in *b"Lr" {
            for UPLO in *b"Ul" {
                let mut A = [poison(); 7];
                A[0] = value(2.0, 3.0);
                A[4] = value(-1.0, 4.0);
                A[if UPLO == b'U' { 3 } else { 1 }] = value(5.0, -2.0);
                let before_A = A.map(raw);
                let B = padded_identity();
                let before_B = B.map(raw);
                for (BETA, expected) in [
                    (
                        ZERO,
                        [
                            value(2.0, 3.0),
                            value(5.0, -2.0),
                            value(5.0, -2.0),
                            value(-1.0, 4.0),
                        ],
                    ),
                    (
                        ONE,
                        [
                            value(3.0, 3.0),
                            value(6.0, -2.0),
                            value(6.0, -2.0),
                            value(0.0, 4.0),
                        ],
                    ),
                ] {
                    let mut C = [poison(); 7];
                    if BETA != ZERO {
                        for index in [0, 1, 3, 4] {
                            C[index] = ONE;
                        }
                    }
                    ZSYMM(SIDE, UPLO, 2, 2, ONE, &A, 3, &B, 4, BETA, &mut C, 3).unwrap();
                    for (position, wanted) in [0, 1, 3, 4].into_iter().zip(expected) {
                        assert_eq!(C[position], wanted);
                    }
                    for position in [2, 5, 6] {
                        assert_eq!(raw(C[position]), raw(poison()));
                    }
                    assert_eq!(A.map(raw), before_A);
                    assert_eq!(B.map(raw), before_B);
                }
            }
        }
    }

    #[test]
    fn diagonal_imaginary_component_participates_in_both_sides() {
        for SIDE in *b"LR" {
            for UPLO in *b"UL" {
                let mut C = [poison()];
                ZSYMM(
                    SIDE,
                    UPLO,
                    1,
                    1,
                    ONE,
                    &[value(0.0, 1.0)],
                    1,
                    &[value(1.0, 1.0)],
                    1,
                    ZERO,
                    &mut C,
                    1,
                )
                .unwrap();
                assert_eq!(C[0], value(-1.0, 1.0));
            }
        }
    }

    #[test]
    fn reached_short_a_retains_side_and_triangle_store_prefixes() {
        let A = [ONE, poison(), value(2.0, 0.0)];
        let mut C = [poison(); 2];
        assert_eq!(
            ZSYMM(
                b'L',
                b'U',
                2,
                1,
                ONE,
                &A,
                2,
                &[ONE, ONE],
                2,
                ZERO,
                &mut C,
                2
            ),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(C[0], value(3.0, 0.0));
        assert_eq!(raw(C[1]), raw(poison()));
        let mut C = [poison(); 2];
        assert_eq!(
            ZSYMM(
                b'L',
                b'L',
                2,
                1,
                ONE,
                &A,
                2,
                &[ONE, ONE],
                2,
                ZERO,
                &mut C,
                2
            ),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(C.map(raw), [raw(poison()); 2]);
        let mut C = [poison(); 4];
        assert_eq!(
            ZSYMM(
                b'R',
                b'U',
                2,
                2,
                ONE,
                &A,
                2,
                &[ONE, ZERO, ZERO, ONE],
                2,
                ZERO,
                &mut C,
                2
            ),
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 4,
                actual: 3
            })
        );
        assert_eq!(C[0], ONE);
        assert_eq!(C[1], value(2.0, 0.0));
        assert_eq!(raw(C[2]), raw(poison()));
        assert_eq!(raw(C[3]), raw(poison()));
    }

    #[test]
    fn reached_short_b_and_c_preserve_earlier_completed_stores() {
        let A = [ONE, poison(), ONE, ONE];
        let mut C = [poison(); 2];
        assert_eq!(
            ZSYMM(b'L', b'U', 2, 1, ONE, &A, 2, &[ONE], 2, ZERO, &mut C, 2),
            Err(MatrixError::InsufficientStorage {
                array: "B",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(C[0], ONE);
        assert_eq!(raw(C[1]), raw(poison()));
        let mut C = [poison()];
        assert_eq!(
            ZSYMM(
                b'L',
                b'U',
                2,
                1,
                ONE,
                &A,
                2,
                &[ONE, ONE],
                2,
                ZERO,
                &mut C,
                2
            ),
            Err(MatrixError::InsufficientStorage {
                array: "C",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(C[0], value(2.0, 0.0));
        let mut C = [poison(); 2];
        assert_eq!(
            ZSYMM(b'R', b'U', 2, 1, ONE, &[ONE], 1, &[ONE], 2, ZERO, &mut C, 2),
            Err(MatrixError::InsufficientStorage {
                array: "B",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(C[0], ONE);
        assert_eq!(raw(C[1]), raw(poison()));
    }

    #[test]
    fn zero_entries_do_not_introduce_a_or_b_skip() {
        for SIDE in *b"LR" {
            for UPLO in *b"UL" {
                let mut C = [poison()];
                ZSYMM(
                    SIDE,
                    UPLO,
                    1,
                    1,
                    ONE,
                    &[value(f64::INFINITY, 0.0)],
                    1,
                    &[ZERO],
                    1,
                    ZERO,
                    &mut C,
                    1,
                )
                .unwrap();
                assert!(C[0].re.is_nan());
                assert!(C[0].im.is_nan());
                let mut C = [poison()];
                let array = if SIDE == b'L' { "B" } else { "A" };
                assert_eq!(
                    ZSYMM(SIDE, UPLO, 1, 1, ONE, &[], 1, &[], 1, ZERO, &mut C, 1),
                    Err(MatrixError::InsufficientStorage {
                        array,
                        required: 1,
                        actual: 0
                    })
                );
                assert_eq!(raw(C[0]), raw(poison()));
            }
        }
    }

    #[test]
    fn source_loops_check_empty_bounds_and_final_steps_after_body() {
        fn final_step(updates: &mut usize) -> Result<(), MatrixError> {
            let mut I;
            source_do!(I, i32::MAX, i32::MAX, 1_i32, {
                *updates += 1;
            });
            Ok(())
        }
        fn empty_and_descending(updates: &mut usize) -> Result<(), MatrixError> {
            let mut I;
            source_do!(I, 2_i32, 1_i32, 1_i32, {
                *updates += 1;
            });
            assert_eq!(I, 2);
            source_do!(I, 1_i32, 1_i32, -1_i32, {
                *updates += 1;
            });
            assert_eq!(I, 0);
            Ok(())
        }
        let mut updates = 0;
        assert_eq!(final_step(&mut updates), Err(MatrixError::IntegerOverflow));
        assert_eq!(updates, 1);
        updates = 0;
        empty_and_descending(&mut updates).unwrap();
        assert_eq!(updates, 1);
    }
}
