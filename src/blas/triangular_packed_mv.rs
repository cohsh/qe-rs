// STPMV added from the same BLAS/SRC revision, 2026-12-30.
// Derived from Reference BLAS3.7.0 BLAS/SRC/dtpmv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! The shared triangular traversal preserves each reached integer
//! expression and store, including zero skips and implicit unit diagonals.
use super::access::*;
use super::complex_triangular_mv::triangular_entry;

triangular_entry! {
    /// Replace X by op(A)*X using the original in-place packed triangular loops.
    pub fn DTPMV(UPLO, TRANS, DIAG, N, AP: &[f64], X, INCX) { Multiply, b"DTPMV " }
}
triangular_entry! {
    pub fn STPMV(UPLO, TRANS, DIAG, N, AP: &[f32], X, INCX) { Multiply, b"STPMV " }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_triangles_operations_diagonals_and_signed_strides() {
        for UPLO in *b"ul" {
            for TRANS in *b"ntc" {
                for DIAG in *b"un" {
                    // Hand-derived two-by-two products, not a second BLAS implementation.
                    let upper_product = (UPLO == b'u') == (TRANS == b'n');
                    let expected = match (DIAG == b'u', upper_product) {
                        (false, true) => [47.0_f64, 55.0],
                        (false, false) => [14.0_f64, 76.0],
                        (true, true) => [40.0_f64, 11.0],
                        (true, false) => [7.0_f64, 32.0],
                    };
                    for INCX in [1_i32, 2, -1, -3] {
                        let last = INCX.unsigned_abs() as usize;
                        let (first, second) = if INCX > 0 { (0, last) } else { (last, 0) };
                        let guard = f64::from_bits(0x7ff0_0000_0000_02a5);
                        let mut X = vec![guard; last + 3];
                        X[first] = 7.0;
                        X[second] = 11.0;
                        let before: Vec<_> = X.iter().map(|v| v.to_bits()).collect();
                        DTPMV(UPLO, TRANS, DIAG, 2, &[2.0, 3.0, 5.0], &mut X, INCX).unwrap();
                        assert_eq!(X[first].to_bits(), expected[0].to_bits());
                        assert_eq!(X[second].to_bits(), expected[1].to_bits());
                        for (index, value) in X.iter().enumerate() {
                            if index != first && index != second {
                                assert_eq!(value.to_bits(), before[index]);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn info_order_precedes_quick_return_and_storage() {
        for (UPLO, TRANS, DIAG, N, INCX, INFO) in [
            (b'?', b'?', b'?', -1, 0, 1),
            (b'U', b'?', b'?', -1, 0, 2),
            (b'U', b'N', b'?', -1, 0, 3),
            (b'U', b'N', b'U', -1, 0, 4),
            (b'U', b'N', b'U', 0, 0, 7),
        ] {
            assert_eq!(
                DTPMV(UPLO, TRANS, DIAG, N, &[], &mut [], INCX),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"DTPMV ", INFO)
                })
            );
        }
        for INCX in [1, i32::MIN, i32::MAX] {
            DTPMV(b'U', b'T', b'U', 0, &[], &mut [], INCX).unwrap();
        }
    }

    #[test]
    fn unit_singleton_transports_exact_bits_without_reading_diagonal() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1, 2, -1, -3] {
                    for bits in [
                        0x8000_0000_0000_0000,
                        0x7ff8_0000_0000_00a5,
                        0x7ff0_0000_0000_00a5,
                    ] {
                        let mut X = [f64::from_bits(bits)];
                        DTPMV(UPLO, TRANS, b'U', 1, &[], &mut X, INCX).unwrap();
                        assert_eq!(X[0].to_bits(), bits);
                    }
                }
            }
        }
    }

    #[test]
    fn nontranspose_zero_columns_skip_all_packed_reads() {
        for UPLO in *b"UL" {
            for INCX in [1_i32, 2, -1, -3] {
                let len = 1 + 2 * INCX.unsigned_abs() as usize;
                let mut X = vec![-0.0_f64; len];
                let before: Vec<_> = X.iter().map(|v| v.to_bits()).collect();
                DTPMV(UPLO, b'N', b'N', 3, &[], &mut X, INCX).unwrap();
                assert_eq!(X.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), before);
            }
        }
    }

    #[test]
    fn transpose_zero_does_not_skip_diagonal_access() {
        for UPLO in *b"UL" {
            let mut X = [-0.0_f64];
            assert_eq!(
                DTPMV(UPLO, b'T', b'N', 1, &[], &mut X, 1),
                Err(MatrixError::InsufficientStorage {
                    array: "AP",
                    required: 1,
                    actual: 0
                })
            );
            assert_eq!(X[0].to_bits(), (-0.0_f64).to_bits());
        }
    }

    #[test]
    fn reached_missing_diagonal_retains_earlier_offdiagonal_store() {
        let mut X = [3.0_f64, 2.0];
        assert_eq!(
            DTPMV(b'U', b'N', b'N', 2, &[1.0, 5.0], &mut X, 1),
            Err(MatrixError::InsufficientStorage {
                array: "AP",
                required: 3,
                actual: 2
            })
        );
        assert_eq!(X, [13.0, 2.0]);
    }

    #[test]
    fn packed_extent_multiplication_is_checked_only_in_reached_branches() {
        assert_eq!(source_packed_last(46_340), Ok(1_073_720_970));
        assert_eq!(
            source_packed_last(46_341),
            Err(MatrixError::IntegerOverflow)
        );
        for (UPLO, TRANS) in [(b'L', b'N'), (b'U', b'T')] {
            assert_eq!(
                DTPMV(UPLO, TRANS, b'U', 46_341, &[], &mut [], 1),
                Err(MatrixError::IntegerOverflow)
            );
        }
        for (UPLO, TRANS) in [(b'U', b'N'), (b'L', b'T')] {
            assert_eq!(
                DTPMV(UPLO, TRANS, b'U', 46_341, &[], &mut [], 1),
                Err(MatrixError::InsufficientStorage {
                    array: "X",
                    required: 1,
                    actual: 0
                })
            );
        }
    }

    #[test]
    fn terminal_general_stride_overflow_occurs_after_diagonal_store() {
        let mut X = [3.0_f64];
        assert_eq!(
            DTPMV(b'U', b'N', b'N', 1, &[2.0], &mut X, i32::MAX),
            Err(MatrixError::IntegerOverflow)
        );
        assert_eq!(X, [6.0]);
    }
}
