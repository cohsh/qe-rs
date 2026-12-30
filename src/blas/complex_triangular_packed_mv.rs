// CTPMV added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS3.7.0 BLAS/SRC/ztpmv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! The shared triangular traversal preserves each reached integer
//! expression and store, including zero skips and implicit unit diagonals.
use super::access::*;
use super::complex_triangular_mv::triangular_entry;

triangular_entry! {
    /// Replace X by op(A)*X using the original in-place packed triangular loops.
    pub fn ZTPMV(UPLO, TRANS, DIAG, N, AP: &[Complex64], X, INCX) { Multiply, b"ZTPMV " }
}
triangular_entry! {
    pub fn CTPMV(UPLO, TRANS, DIAG, N, AP: &[Complex32], X, INCX) { Multiply, b"CTPMV " }
}

#[cfg(test)]
mod tests {
    use super::{bit_pair as bits, test_value as c, *};

    #[test]
    fn triangles_transpose_conjugation_diagonals_and_signed_strides_keep_guards() {
        let AP = [c(2.0, 1.0), c(3.0, -2.0), c(5.0, -1.0)];
        let before: Vec<_> = AP.iter().copied().map(bits).collect();
        for UPLO in *b"ul" {
            for TRANS in *b"ntc" {
                for DIAG in *b"un" {
                    let expected = match (DIAG, UPLO, TRANS) {
                        (b'n', b'u', b'n') | (b'n', b'l', b't') => [c(39.0, -20.0), c(52.0, -26.0)],
                        (b'n', b'l', b'n') | (b'n', b'u', b't') => [c(12.0, 11.0), c(77.0, -34.0)],
                        (b'n', b'u', b'c') => [c(16.0, -3.0), c(75.0, 16.0)],
                        (b'n', b'l', b'c') => [c(55.0, 10.0), c(58.0, -4.0)],
                        (b'u', b'u', b'n') | (b'u', b'l', b't') => [c(34.0, -29.0), c(11.0, -3.0)],
                        (b'u', b'l', b'n') | (b'u', b'u', b't') => [c(7.0, 2.0), c(36.0, -11.0)],
                        (b'u', b'u', b'c') => [c(7.0, 2.0), c(28.0, 17.0)],
                        (b'u', b'l', b'c') => [c(46.0, 15.0), c(11.0, -3.0)],
                        _ => unreachable!(),
                    };
                    for INCX in [1_i32, 2, -1, -3] {
                        let last = INCX.unsigned_abs() as usize;
                        let (first, second) = if INCX > 0 { (0, last) } else { (last, 0) };
                        let guard = c(f64::from_bits(0x7ff0_0000_0000_02a5), -0.0);
                        let mut X = vec![guard; last + 3];
                        X[first] = c(7.0, 2.0);
                        X[second] = c(11.0, -3.0);
                        let X_before: Vec<_> = X.iter().copied().map(bits).collect();
                        ZTPMV(UPLO, TRANS, DIAG, 2, &AP, &mut X, INCX).unwrap();
                        assert_eq!(bits(X[first]), bits(expected[0]));
                        assert_eq!(bits(X[second]), bits(expected[1]));
                        assert_eq!(AP.iter().copied().map(bits).collect::<Vec<_>>(), before);
                        for (index, value) in X.iter().copied().enumerate() {
                            if index != first && index != second {
                                assert_eq!(bits(value), X_before[index]);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn info_priority_precedes_empty_return_and_empty_skips_starts() {
        for (UPLO, TRANS, DIAG, N, INCX, INFO) in [
            (b'?', b'?', b'?', -1, 0, 1),
            (b'U', b'?', b'?', -1, 0, 2),
            (b'U', b'N', b'?', -1, 0, 3),
            (b'U', b'N', b'U', -1, 0, 4),
            (b'U', b'N', b'U', 0, 0, 7),
        ] {
            assert_eq!(
                ZTPMV(UPLO, TRANS, DIAG, N, &[], &mut [], INCX),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZTPMV ", INFO)
                })
            );
        }
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1, i32::MIN, i32::MAX] {
                    ZTPMV(UPLO, TRANS, b'U', 0, &[], &mut [], INCX).unwrap();
                }
            }
        }
    }

    #[test]
    fn unit_singleton_transports_both_raw_components_without_diagonal_reads() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1, 2, -1, -3] {
                    for word in [
                        0,
                        0x8000_0000_0000_0000,
                        0x7ff8_0000_0000_00a5,
                        0xfff0_0000_0000_00b6,
                    ] {
                        let mut X = [c(
                            f64::from_bits(word),
                            f64::from_bits(word ^ (1_u64 << 63)),
                        )];
                        let before = bits(X[0]);
                        ZTPMV(UPLO, TRANS, b'U', 1, &[], &mut X, INCX).unwrap();
                        assert_eq!(bits(X[0]), before);
                    }
                }
            }
        }
    }

    #[test]
    fn nontranspose_complex_zero_columns_skip_all_packed_reads() {
        for UPLO in *b"UL" {
            for INCX in [1_i32, 2, -1, -3] {
                let len = 1 + 2 * INCX.unsigned_abs() as usize;
                let mut X = vec![c(-0.0, 0.0); len];
                let before: Vec<_> = X.iter().copied().map(bits).collect();
                ZTPMV(UPLO, b'N', b'N', 3, &[], &mut X, INCX).unwrap();
                assert_eq!(X.iter().copied().map(bits).collect::<Vec<_>>(), before);
            }
        }
    }

    #[test]
    fn transpose_and_conjugate_zero_still_read_nonunit_diagonals() {
        for UPLO in *b"UL" {
            for TRANS in *b"TC" {
                let mut X = [c(-0.0, 0.0)];
                assert_eq!(
                    ZTPMV(UPLO, TRANS, b'N', 1, &[], &mut X, 1),
                    Err(MatrixError::InsufficientStorage {
                        array: "AP",
                        required: 1,
                        actual: 0
                    })
                );
                assert_eq!(bits(X[0]), bits(c(-0.0, 0.0)));
            }
        }
    }

    #[test]
    fn reached_missing_diagonal_retains_prior_complex_offdiagonal_store() {
        let mut X = [c(3.0, 1.0), c(2.0, -1.0)];
        assert_eq!(
            ZTPMV(b'U', b'N', b'N', 2, &[c(1.0, 0.0), c(5.0, 2.0)], &mut X, 1),
            Err(MatrixError::InsufficientStorage {
                array: "AP",
                required: 3,
                actual: 2
            })
        );
        assert_eq!(X, [c(15.0, 0.0), c(2.0, -1.0)]);
    }

    #[test]
    fn packed_integer_multiplication_is_checked_only_in_reached_branches() {
        assert_eq!(source_packed_last(46_340), Ok(1_073_720_970));
        assert_eq!(
            source_packed_last(46_341),
            Err(MatrixError::IntegerOverflow)
        );
        for (UPLO, TRANS) in [(b'L', b'N'), (b'U', b'T'), (b'U', b'C')] {
            assert_eq!(
                ZTPMV(UPLO, TRANS, b'U', 46_341, &[], &mut [], 1),
                Err(MatrixError::IntegerOverflow)
            );
        }
        for (UPLO, TRANS) in [(b'U', b'N'), (b'L', b'T'), (b'L', b'C')] {
            assert_eq!(
                ZTPMV(UPLO, TRANS, b'U', 46_341, &[], &mut [], 1),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 1,
                    actual: 0
                })
            );
        }
    }

    #[test]
    fn terminal_stride_overflow_retains_full_complex_diagonal_store() {
        let mut X = [c(3.0, 1.0)];
        assert_eq!(
            ZTPMV(b'U', b'N', b'N', 1, &[c(2.0, -1.0)], &mut X, i32::MAX),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(X, [c(7.0, -1.0)]);
    }

    #[test]
    fn zero_imaginary_diagonal_still_uses_full_complex_multiply() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                let mut X = [c(1.0, 0.0)];
                ZTPMV(UPLO, TRANS, b'N', 1, &[c(f64::INFINITY, 0.0)], &mut X, 1).unwrap();
                assert_eq!(X[0].re, f64::INFINITY);
                assert!(X[0].im.is_nan());
                let mut X = [c(0.0, 1.0)];
                ZTPMV(UPLO, TRANS, b'N', 1, &[c(f64::INFINITY, 0.0)], &mut X, 1).unwrap();
                assert!(X[0].re.is_nan());
                assert_eq!(X[0].im, f64::INFINITY);
            }
        }
    }
}
