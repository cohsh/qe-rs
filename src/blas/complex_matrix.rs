// Derived from Reference BLAS 3.7.0 BLAS/SRC/zgemm.f at QE7.6 LAPACK gitlink
// 12d825396fcef1e0a1b27be9f119f9e554621e55. Original14333B SHA256
// bc3ae4617f81b9558843010a3cad6ed5e0a855cb2ee5a9aed813aea02d118e44.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! ZGEMM for all nine combinations of N, T and C.
//!
//! The two loop orders depend on whether A is transposed. The transposed
//! paths accumulate each entry in TEMP, including the empty inner product
//! when K is zero. The other paths apply BETA before updating a column.
//! Only reached addresses and explicit default-integer operations are
//! checked. An error retains the preceding stores. Read-only inputs may
//! overlap each other. The mutable destination must be disjoint.
#![allow(non_snake_case)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_late_init,
    clippy::collapsible_else_if,
    reason = "Retain original argument/declaration order and all nine source branches"
)]

use super::access::*;

/// Original `C := ALPHA*op(A)*op(B) + BETA*C`, all N/T/C branches.
/// Argument validation precedes quick return. K0 is not replaced by generic
/// beta scaling: transposed-A paths still evaluate ALPHA*ZERO when BETA!=ONE.
#[allow(
    unused_variables,
    unused_assignments,
    reason = "The original NCOLA local is assigned in both branches but never read"
)]
pub fn ZGEMM(
    TRANSA: u8,
    TRANSB: u8,
    M: i32,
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
    const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };
    const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };
    let mut TEMP;
    let mut I;
    let mut INFO;
    let mut J;
    let mut L;
    let NCOLA;
    let NROWA;
    let NROWB;
    let CONJA;
    let CONJB;
    let NOTA;
    let NOTB;

    NOTA = LSAME(TRANSA, b'N');
    NOTB = LSAME(TRANSB, b'N');
    CONJA = LSAME(TRANSA, b'C');
    CONJB = LSAME(TRANSB, b'C');
    if NOTA {
        NROWA = M;
        NCOLA = K;
    } else {
        NROWA = K;
        NCOLA = M;
    }
    if NOTB {
        NROWB = K;
    } else {
        NROWB = N;
    }

    INFO = 0;
    if !NOTA && !CONJA && !LSAME(TRANSA, b'T') {
        INFO = 1;
    } else if !NOTB && !CONJB && !LSAME(TRANSB, b'T') {
        INFO = 2;
    } else if M < 0 {
        INFO = 3;
    } else if N < 0 {
        INFO = 4;
    } else if K < 0 {
        INFO = 5;
    } else if LDA < 1.max(NROWA) {
        INFO = 8;
    } else if LDB < 1.max(NROWB) {
        INFO = 10;
    } else if LDC < 1.max(M) {
        INFO = 13;
    }
    if INFO != 0 {
        return Err(illegal(b"ZGEMM ", INFO));
    }
    if M == 0 || N == 0 || ((ALPHA == ZERO || K == 0) && BETA == ONE) {
        return Ok(());
    }

    if ALPHA == ZERO {
        if BETA == ZERO {
            source_do!(J, N, {
                source_do!(I, M, {
                    matrix_set(C, I, J, LDC, "C", ZERO)?;
                });
            });
        } else {
            source_do!(J, N, {
                source_do!(I, M, {
                    let value = complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                    matrix_set(C, I, J, LDC, "C", value)?;
                });
            });
        }
        return Ok(());
    }

    // The right operand is always read at logical (L,J). Only the
    // transposed-A cases reduce into TEMP before updating C.
    let op_b = |l, j| {
        if NOTB {
            matrix_get(B, l, j, LDB, "B")
        } else {
            let b = matrix_get(B, j, l, LDB, "B")?;
            Ok(if CONJB { DCONJG(b) } else { b })
        }
    };
    source_do!(J, N, {
        if NOTA {
            if BETA == ZERO {
                source_do!(I, M, {
                    c_set(C, I, J, LDC, ZERO)?;
                });
            } else if BETA != ONE {
                source_do!(I, M, {
                    let value = complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
                    c_set(C, I, J, LDC, value)?;
                });
            }
            source_do!(L, K, {
                TEMP = complex_product(ALPHA, op_b(L, J)?);
                source_do!(I, M, {
                    let value = complex_sum(
                        matrix_get(C, I, J, LDC, "C")?,
                        complex_product(TEMP, a_get(A, I, L, LDA)?),
                    );
                    c_set(C, I, J, LDC, value)?;
                });
            });
        } else {
            source_do!(I, M, {
                TEMP = ZERO;
                source_do!(L, K, {
                    let a = a_get(A, L, I, LDA)?;
                    let left = if CONJA { DCONJG(a) } else { a };
                    TEMP = complex_sum(TEMP, complex_product(left, op_b(L, J)?));
                });
                update_c(C, I, J, LDC, complex_product(ALPHA, TEMP), BETA)?;
            });
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{bit_pair as bits, *};

    #[test]
    fn argument_errors_precede_quickreturns_and_preserve_xerbla() {
        let cases = [
            (b'?', b'?', -1, -1, -1, 0, 0, 0, 1),
            (b'N', b'?', -1, -1, -1, 0, 0, 0, 2),
            (b'N', b'N', -1, -1, -1, 0, 0, 0, 3),
            (b'N', b'N', 0, -1, -1, 0, 0, 0, 4),
            (b'N', b'N', 0, 0, -1, 0, 0, 0, 5),
            (b'N', b'N', 0, 0, 0, 0, 0, 0, 8),
            (b'N', b'N', 0, 0, 0, 1, 0, 0, 10),
            (b'N', b'N', 0, 0, 0, 1, 1, 0, 13),
        ];
        for (ta, tb, m, n, k, lda, ldb, ldc, info) in cases {
            let result = ZGEMM(ta, tb, m, n, k, ZERO, &[], lda, &[], ldb, ONE, &mut [], ldc);
            match result {
                Err(MatrixError::Xerbla { event }) => {
                    assert_eq!(event, XERBLA(b"ZGEMM ", info));
                    assert!(event.stop);
                }
                other => panic!("expected original XERBLA {info}, got {other:?}"),
            }
        }
    }

    #[test]
    fn source_quickreturns_do_not_require_any_matrix_storage() {
        assert_eq!(
            ZGEMM(b'n', b'n', 2, 3, 4, ZERO, &[], 2, &[], 4, ONE, &mut [], 2),
            Ok(())
        );
        assert_eq!(
            ZGEMM(
                b'C',
                b'T',
                2,
                3,
                0,
                Complex64 {
                    re: f64::NAN,
                    im: f64::INFINITY
                },
                &[],
                1,
                &[],
                3,
                ONE,
                &mut [],
                2,
            ),
            Ok(())
        );
        assert_eq!(
            ZGEMM(
                b'N',
                b'N',
                0,
                i32::MAX,
                i32::MAX,
                ONE,
                &[],
                1,
                &[],
                i32::MAX,
                ZERO,
                &mut [],
                1
            ),
            Ok(())
        );
    }

    #[test]
    fn zero_alpha_beta_stores_positive_zero_and_keeps_padding() {
        let poison = Complex64 {
            re: f64::from_bits(0x7ff0_0000_0000_0042),
            im: -0.0,
        };
        let mut C = [poison; 7];
        ZGEMM(
            b'N',
            b'N',
            2,
            2,
            3,
            Complex64 { re: -0.0, im: -0.0 },
            &[],
            2,
            &[],
            3,
            ZERO,
            &mut C,
            3,
        )
        .unwrap();
        for index in [0, 1, 3, 4] {
            assert_eq!(bits(C[index]), (0, 0));
        }
        for index in [2, 5, 6] {
            assert_eq!(bits(C[index]), bits(poison));
        }
    }

    #[test]
    fn reached_short_input_keeps_scaling_and_earlier_updates() {
        let mut C = [Complex64 {
            re: f64::NAN,
            im: f64::NAN,
        }; 2];
        let result = ZGEMM(
            b'N',
            b'N',
            2,
            1,
            1,
            ONE,
            &[ONE],
            2,
            &[Complex64 { re: 2.0, im: 0.0 }],
            1,
            ZERO,
            &mut C,
            2,
        );
        assert_eq!(
            result,
            Err(MatrixError::InsufficientStorage {
                array: "A",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(bits(C[0]), bits(Complex64 { re: 2.0, im: 0.0 }));
        assert_eq!(bits(C[1]), (0, 0));
    }

    #[test]
    fn all_nine_branches_use_conjugation_and_padded_leading_dimensions() {
        let pad = Complex64 {
            re: f64::NAN,
            im: f64::INFINITY,
        };
        let expected = [
            Complex64 { re: 5.0, im: 5.0 },
            Complex64 { re: 5.0, im: -5.0 },
            Complex64 { re: -4.0, im: -3.0 },
            Complex64 { re: -3.0, im: 4.0 },
        ];
        for ta in *b"NTC" {
            for tb in *b"NTC" {
                let (A, LDA) = match ta {
                    b'N' => (
                        vec![
                            Complex64 { re: 1.0, im: 2.0 },
                            Complex64 { re: 2.0, im: -1.0 },
                            pad,
                        ],
                        3,
                    ),
                    b'T' => (
                        vec![
                            Complex64 { re: 1.0, im: 2.0 },
                            pad,
                            Complex64 { re: 2.0, im: -1.0 },
                            pad,
                        ],
                        2,
                    ),
                    _ => (
                        vec![
                            Complex64 { re: 1.0, im: -2.0 },
                            pad,
                            Complex64 { re: 2.0, im: 1.0 },
                            pad,
                        ],
                        2,
                    ),
                };
                let (B, LDB) = match tb {
                    b'N' => (
                        vec![
                            Complex64 { re: 3.0, im: -1.0 },
                            pad,
                            Complex64 { re: -2.0, im: 1.0 },
                            pad,
                        ],
                        2,
                    ),
                    b'T' => (
                        vec![
                            Complex64 { re: 3.0, im: -1.0 },
                            Complex64 { re: -2.0, im: 1.0 },
                            pad,
                        ],
                        3,
                    ),
                    _ => (
                        vec![
                            Complex64 { re: 3.0, im: 1.0 },
                            Complex64 { re: -2.0, im: -1.0 },
                            pad,
                        ],
                        3,
                    ),
                };
                let mut C = [pad; 7];
                ZGEMM(ta, tb, 2, 2, 1, ONE, &A, LDA, &B, LDB, ZERO, &mut C, 3).unwrap();
                for (index, wanted) in [0, 1, 3, 4].into_iter().zip(expected) {
                    assert_eq!(
                        bits(C[index]),
                        bits(wanted),
                        "{}{}",
                        char::from(ta),
                        char::from(tb)
                    );
                }
                for index in [2, 5, 6] {
                    assert_eq!(bits(C[index]), bits(pad));
                }
            }
        }
    }

    #[test]
    fn k_zero_keeps_branch_specific_alpha_times_zero_evaluation() {
        let alpha = Complex64 {
            re: f64::NAN,
            im: 0.0,
        };
        let mut normal = [ONE];
        ZGEMM(
            b'N',
            b'N',
            1,
            1,
            0,
            alpha,
            &[],
            1,
            &[],
            1,
            ZERO,
            &mut normal,
            1,
        )
        .unwrap();
        assert_eq!(bits(normal[0]), (0, 0));
        for ta in *b"TC" {
            let mut transposed = [ONE];
            ZGEMM(
                ta,
                b'N',
                1,
                1,
                0,
                alpha,
                &[],
                1,
                &[],
                1,
                ZERO,
                &mut transposed,
                1,
            )
            .unwrap();
            assert!(transposed[0].re.is_nan() && transposed[0].im.is_nan());
        }
    }
}
