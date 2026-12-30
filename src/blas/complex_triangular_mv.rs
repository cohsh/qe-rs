// Derived from Reference BLAS3.7.0 BLAS/SRC/ztrmv.f at QE7.6
// external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Checked one-based column traversals shared by the triangular products
//! and real solves from BLAS/SRC/{ztrmv,dtbmv,ztbmv,dtpmv,ztpmv,dtrsv,
//! dtbsv,dtpsv}.f. Rust consolidation, 2026-12-30.
//!
//! Non-transposed operations test the current X entry and can update X
//! during a column. Transposed operations compute a complete scalar before
//! storing it. Unit stride has no explicit vector cursors. Keep every
//! reached index calculation, including post-loop increments.
#![allow(
    non_snake_case,
    clippy::too_many_arguments,
    reason = "Preserve BLAS names and call boundaries"
)]

use super::access::*;

#[derive(Clone, Copy)]
pub(super) enum Triangle {
    Full(i32),
    Band(i32, i32),
    Packed,
}

// Each ordering uses the same cursor rules for real and complex operands.
// Complex multiplication always evaluates all four products.
pub(super) trait Action<T> {
    const SOLVE: bool;
    const EARLY_PACKED_INDEX: bool = false;

    fn coefficient(value: T, _conjugate: bool) -> T {
        value
    }
    fn diagonal(x: T, a: T) -> T;
    fn update(acc: T, left: T, right: T) -> T;
}

pub(super) struct Multiply;
pub(super) struct Solve;

impl Action<f64> for Multiply {
    const SOLVE: bool = false;
    fn diagonal(x: f64, a: f64) -> f64 {
        x * a
    }
    fn update(acc: f64, left: f64, right: f64) -> f64 {
        acc + left * right
    }
}

impl Action<Complex64> for Multiply {
    const SOLVE: bool = false;
    // ZTPMV assigns K before the NOCONJ branch and its diagonal access.
    const EARLY_PACKED_INDEX: bool = true;
    fn coefficient(value: Complex64, conjugate: bool) -> Complex64 {
        if conjugate { DCONJG(value) } else { value }
    }
    fn diagonal(x: Complex64, a: Complex64) -> Complex64 {
        complex_product(x, a)
    }
    fn update(acc: Complex64, left: Complex64, right: Complex64) -> Complex64 {
        complex_sum(acc, complex_product(left, right))
    }
}

impl Action<f64> for Solve {
    const SOLVE: bool = true;
    fn diagonal(x: f64, a: f64) -> f64 {
        x / a
    }
    fn update(acc: f64, left: f64, right: f64) -> f64 {
        acc - left * right
    }
}

impl Triangle {
    fn check(self, UPLO: u8, TRANS: u8, DIAG: u8, N: i32, INCX: i32) -> Result<i32, MatrixError> {
        Ok(if !LSAME(UPLO, b'U') && !LSAME(UPLO, b'L') {
            1
        } else if !LSAME(TRANS, b'N') && !LSAME(TRANS, b'T') && !LSAME(TRANS, b'C') {
            2
        } else if !LSAME(DIAG, b'U') && !LSAME(DIAG, b'N') {
            3
        } else if N < 0 {
            4
        } else {
            match self {
                Self::Band(k, _) if k < 0 => 5,
                Self::Full(ld) if ld < 1.max(N) => 6,
                Self::Band(k, ld) if ld < source_add(k, 1)? => 7,
                Self::Full(_) if INCX == 0 => 8,
                Self::Packed if INCX == 0 => 7,
                Self::Band(..) if INCX == 0 => 9,
                _ => 0,
            }
        })
    }

    pub(super) fn apply<T: Copy + Default + PartialEq, O: Action<T>>(
        self,
        name: &[u8],
        _action: O,
        UPLO: u8,
        TRANS: u8,
        DIAG: u8,
        N: i32,
        A: &[T],
        X: &mut [T],
        INCX: i32,
    ) -> MatrixResult {
        let INFO = self.check(UPLO, TRANS, DIAG, N, INCX)?;
        if INFO != 0 {
            return Err(illegal(name, INFO));
        }
        if N == 0 {
            return Ok(());
        }

        let upper = LSAME(UPLO, b'U');
        let transpose = !LSAME(TRANS, b'N');
        // Multiplication without transposition and transposed solves walk
        // from the outside edge towards the diagonal. The other two start
        // on the diagonal and walk outwards.
        let inward = transpose == O::SOLVE;
        let forward = upper == inward;
        let (first, last, step) = if forward { (1, N, 1) } else { (N, 1, -1) };
        let mut KX = super::nonunit_start(N, INCX)?;
        let packed = matches!(self, Self::Packed);
        let mut KK = if packed && !forward {
            source_packed_last(N)?
        } else {
            1
        };
        if let Some(start) = KX {
            if !forward {
                // Check each intermediate in the default INTEGER kind.
                KX = Some(source_add(start, source_mul(source_sub(N, 1)?, INCX)?)?);
            }
        }
        let mut JX = KX;
        let walk = Walk {
            layout: self,
            N,
            INCX,
            upper,
            transpose,
            inward,
            step,
            nounit: LSAME(DIAG, b'N'),
            conjugate: LSAME(TRANS, b'C'),
        };
        let band = matches!(self, Self::Band(..));
        let mut J;
        source_do!(J, first, last, step, {
            // In TBSV(N), the KX update precedes even a skipped column.
            // TBMV(T/C) first fetches TEMP and then moves KX.
            let shift = band && !inward;
            if shift && !transpose {
                walk.shift(&mut KX)?;
            }
            let column = JX.unwrap_or(J);
            let TEMP = x_get(X, column)?;
            if shift && transpose {
                walk.shift(&mut KX)?;
            }
            if transpose || TEMP != T::default() {
                let IX = if band || inward { KX } else { JX };
                walk.column::<T, O>(A, X, J, column, IX, KK, TEMP)?;
            }
            walk.shift(&mut JX)?;
            if let Self::Band(K, _) = self {
                if inward && INCX != 1 && (if upper { J > K } else { source_sub(N, J)? >= K }) {
                    walk.shift(&mut KX)?;
                }
            }
            if packed {
                // Here the reference groups N-J+1 before changing KK.
                let length = if upper {
                    J
                } else {
                    source_add(source_sub(N, J)?, 1)?
                };
                KK = if forward {
                    source_add(KK, length)?
                } else {
                    source_sub(KK, length)?
                };
            }
        });
        Ok(())
    }
}

struct Walk {
    layout: Triangle,
    N: i32,
    INCX: i32,
    step: i32,
    upper: bool,
    transpose: bool,
    conjugate: bool,
    nounit: bool,
    inward: bool,
}

impl Walk {
    fn shift(&self, cursor: &mut Option<i32>) -> MatrixResult {
        if let Some(index) = *cursor {
            *cursor = if self.step > 0 {
                advance(*cursor, self.INCX)?
            } else {
                Some(source_sub(index, self.INCX)?)
            };
        }
        Ok(())
    }

    // A nonunit packed loop uses K as its DO variable. Keep the original
    // grouped expressions, including the empty-loop bounds.
    fn bounds(&self, J: i32, KK: i32) -> Result<(i32, i32), MatrixError> {
        let N = self.N;
        if matches!(self.layout, Triangle::Packed) && self.INCX != 1 {
            return Ok(match (self.upper, self.inward) {
                (true, true) => (KK, source_sub(source_add(KK, J)?, 2)?),
                (false, true) => (KK, source_sub(KK, source_sub(N, source_add(J, 1)?)?)?),
                (true, false) => (source_sub(KK, 1)?, source_add(source_sub(KK, J)?, 1)?),
                (false, false) => (source_add(KK, 1)?, source_sub(source_add(KK, N)?, J)?),
            });
        }
        let edge = match self.layout {
            Triangle::Band(K, _) if self.upper => 1.max(source_sub(J, K)?),
            Triangle::Band(K, _) => N.min(source_add(J, K)?),
            _ if self.upper => 1,
            _ => N,
        };
        let next = if self.upper {
            source_sub(J, 1)?
        } else {
            source_add(J, 1)?
        };
        Ok(if self.inward {
            (edge, next)
        } else {
            (next, edge)
        })
    }

    fn column<T: Copy, O: Action<T>>(
        &self,
        A: &[T],
        X: &mut [T],
        J: i32,
        JX: i32,
        mut IX: Option<i32>,
        KK: i32,
        mut TEMP: T,
    ) -> MatrixResult {
        let band = matches!(self.layout, Triangle::Band(..));
        let packed_unit = matches!(self.layout, Triangle::Packed) && self.INCX == 1;
        let diag = match self.layout {
            Triangle::Band(K, _) if self.upper => source_add(K, 1)?,
            Triangle::Band(..) => 1,
            _ => J,
        };
        let L = if band { source_sub(diag, J)? } else { 0 };
        let diagonal = || -> Result<T, MatrixError> {
            let value = match self.layout {
                Triangle::Full(LDA) | Triangle::Band(_, LDA) => a_get(A, diag, J, LDA)?,
                Triangle::Packed => {
                    let index = if !self.inward {
                        KK
                    } else if self.upper {
                        source_sub(source_add(KK, J)?, 1)?
                    } else {
                        source_add(source_sub(KK, self.N)?, J)?
                    };
                    packed_get(A, index)?
                }
            };
            Ok(O::coefficient(value, self.conjugate))
        };
        let mut K = KK;
        let start_after_diag = packed_unit && !self.inward;
        if start_after_diag && O::EARLY_PACKED_INDEX {
            K = source_add(KK, self.step)?;
        }
        if !self.inward && self.nounit {
            if !self.transpose {
                TEMP = x_get(X, JX)?;
            }
            TEMP = O::diagonal(TEMP, diagonal()?);
            if !self.transpose {
                x_set(X, JX, TEMP)?;
            }
        }
        if !self.transpose {
            TEMP = x_get(X, JX)?;
        }
        if start_after_diag && !O::EARLY_PACKED_INDEX {
            K = source_add(KK, self.step)?;
        }

        let (first, last) = self.bounds(J, KK)?;
        let step_before = !self.inward && !band;
        let mut I;
        source_do!(I, first, last, self.step, {
            if step_before {
                self.shift(&mut IX)?;
            }
            let index = IX.unwrap_or(I);
            let coefficient = || -> Result<T, MatrixError> {
                let value = match self.layout {
                    Triangle::Full(LDA) => a_get(A, I, J, LDA)?,
                    Triangle::Band(_, LDA) => a_get(A, source_add(L, I)?, J, LDA)?,
                    Triangle::Packed => packed_get(A, if packed_unit { K } else { I })?,
                };
                Ok(O::coefficient(value, self.conjugate))
            };
            if self.transpose {
                TEMP = O::update(TEMP, coefficient()?, x_get(X, index)?);
            } else {
                let value = O::update(x_get(X, index)?, TEMP, coefficient()?);
                x_set(X, index, value)?;
            }
            if packed_unit {
                K = source_add(K, self.step)?;
            }
            if !step_before {
                self.shift(&mut IX)?;
            }
        });
        if self.inward && self.nounit {
            if !self.transpose {
                TEMP = x_get(X, JX)?;
            }
            TEMP = O::diagonal(TEMP, diagonal()?);
        }
        if self.transpose || (self.inward && self.nounit) {
            x_set(X, JX, TEMP)?;
        }
        Ok(())
    }
}

// The optional scalar dimensions in parentheses surround the matrix argument.
// Each entry supplies its original six-byte XERBLA label, including the blank.
macro_rules! triangular_entry {
    (@layout) => { Triangle::Packed };
    (@layout $ld:ident) => { Triangle::Full($ld) };
    (@layout $k:ident $ld:ident) => { Triangle::Band($k,$ld) };
    ($(#[$attr:meta])* pub fn $name:ident($u:ident,$t:ident,$d:ident,$n:ident,
          $(($k:ident),)? $a:ident:&[$element:ty], $(($ld:ident),)? $x:ident,$inc:ident)
          { $action:ident, $label:literal }) => {
        $(#[$attr])*
        #[allow(clippy::too_many_arguments, reason = "Preserve the BLAS arguments")]
        pub fn $name($u:u8, $t:u8, $d:u8, $n:i32, $($k:i32,)? $a:&[$element],
                     $($ld:i32,)? $x:&mut [$element], $inc:i32) -> MatrixResult {
            use $crate::blas::complex_triangular_mv::{Triangle, $action};
            let layout = triangular_entry!(@layout $($k)? $($ld)?);
            layout.apply($label,
                            $action, $u, $t, $d, $n, $a, $x, $inc)
        }
    };
}
pub(super) use triangular_entry;

triangular_entry! {
    /// Original triangular in-place multiply, all N/T/C and unit/stride paths.
    pub fn ZTRMV(UPLO, TRANS, DIAG, N, A: &[Complex64], (LDA), X, INCX) { Multiply, b"ZTRMV " }
}

#[cfg(test)]
pub(super) fn check_unit_solve(poison: f64, run: impl Fn(u8, u8, i32, &mut [f64]) -> MatrixResult) {
    for UPLO in *b"UL" {
        for TRANS in *b"NTC" {
            for INCX in [1, 2, -2] {
                for value in [poison, -0.0, f64::INFINITY] {
                    let mut X = [poison, value, poison];
                    let before = X.map(f64::to_bits);
                    run(UPLO, TRANS, INCX, &mut X[1..]).unwrap();
                    assert_eq!(X.map(f64::to_bits), before);
                }
            }
        }
    }
}

#[cfg(test)]
pub(super) fn check_empty_solve(poison: f64, run: impl Fn(u8, u8, u8, &mut [f64]) -> MatrixResult) {
    let mut X = [poison, -0.0];
    let before = X.map(f64::to_bits);
    for UPLO in *b"Ul" {
        for TRANS in *b"NtC" {
            for DIAG in *b"Un" {
                run(UPLO, TRANS, DIAG, &mut X).unwrap();
                assert_eq!(X.map(f64::to_bits), before);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{component_bits as bits, poison_rank as poison, *};

    #[test]
    fn argument_priority_and_empty_return_precede_storage_or_starts() {
        for (UPLO, TRANS, DIAG, N, LDA, INCX, INFO) in [
            (b'?', b'?', b'?', -1, 0, 0, 1),
            (b'U', b'?', b'?', -1, 0, 0, 2),
            (b'L', b'N', b'?', -1, 0, 0, 3),
            (b'U', b'C', b'U', -1, 0, 0, 4),
            (b'L', b'T', b'N', 0, 0, 0, 6),
            (b'U', b'N', b'U', 0, 1, 0, 8),
        ] {
            assert_eq!(
                ZTRMV(UPLO, TRANS, DIAG, N, &[], LDA, &mut [], INCX),
                Err(MatrixError::Xerbla {
                    event: XERBLA(b"ZTRMV ", INFO)
                })
            );
        }
        let mut X = [poison()];
        let old = bits(X[0]);
        ZTRMV(b'l', b'c', b'u', 0, &[], 1, &mut X, i32::MIN).unwrap();
        assert_eq!(bits(X[0]), old);
    }

    #[test]
    fn unit_singletons_preserve_raw_words_without_any_matrix_storage() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for INCX in [1, 2, -2] {
                    for input in [poison(), Complex64 { re: -0.0, im: 0.0 }] {
                        let mut X = [poison(), input, poison(), poison()];
                        let old = X.map(bits);
                        ZTRMV(UPLO, TRANS, b'U', 1, &[], 1, &mut X[1..], INCX).unwrap();
                        assert_eq!(X.map(bits), old);
                    }
                }
            }
        }
    }

    #[test]
    fn all_six_operations_and_diag_stride_paths_keep_triangle_and_holes() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                for DIAG in *b"UN" {
                    let mut A = [poison(); 8];
                    if DIAG == b'N' {
                        A[0] = Complex64 { re: 2.0, im: 0.0 };
                        A[4] = Complex64 { re: 3.0, im: 0.0 };
                    }
                    A[if UPLO == b'U' { 3 } else { 1 }] = Complex64 {
                        re: 0.0,
                        im: if UPLO == b'U' { 1.0 } else { -1.0 },
                    };
                    let old_A = A.map(bits);
                    for (INCX, positions) in [(1, [0, 1]), (2, [0, 2]), (-2, [2, 0]), (3, [0, 3])] {
                        let mut X = [poison(); 7];
                        X[positions[0]] = ONE;
                        X[positions[1]] = Complex64 { re: 2.0, im: 0.0 };
                        let old_X = X.map(bits);
                        ZTRMV(UPLO, TRANS, DIAG, 2, &A, 3, &mut X, INCX).unwrap();
                        let (real1, real2) = if DIAG == b'N' { (2.0, 6.0) } else { (1.0, 2.0) };
                        let (imag1, imag2) = match (UPLO, TRANS) {
                            (b'U', b'N') => (2.0, 0.0),
                            (b'U', b'T') => (0.0, 1.0),
                            (b'U', b'C') => (0.0, -1.0),
                            (b'L', b'N') => (0.0, -1.0),
                            (b'L', b'T') => (-2.0, 0.0),
                            (b'L', b'C') => (2.0, 0.0),
                            _ => unreachable!(),
                        };
                        assert_eq!(
                            bits(X[positions[0]]),
                            bits(Complex64 {
                                re: real1,
                                im: imag1
                            })
                        );
                        assert_eq!(
                            bits(X[positions[1]]),
                            bits(Complex64 {
                                re: real2,
                                im: imag2
                            })
                        );
                        for (index, value) in X.into_iter().enumerate() {
                            if !positions.contains(&index) {
                                assert_eq!(bits(value), old_X[index]);
                            }
                        }
                        assert_eq!(A.map(bits), old_A);
                    }
                }
            }
        }
    }

    #[test]
    fn no_transpose_zero_skip_does_not_become_a_transpose_shortcut() {
        for UPLO in *b"UL" {
            for INCX in [1, 2, -2] {
                let mut X = [Complex64 { re: -0.0, im: 0.0 }];
                let old = bits(X[0]);
                ZTRMV(UPLO, b'N', b'N', 1, &[], 1, &mut X, INCX).unwrap();
                assert_eq!(bits(X[0]), old);
            }
            for TRANS in *b"TC" {
                let A = [Complex64 {
                    re: f64::INFINITY,
                    im: 0.0,
                }];
                let mut X = [Complex64 { re: -0.0, im: 0.0 }];
                ZTRMV(UPLO, TRANS, b'N', 1, &A, 1, &mut X, 1).unwrap();
                assert!(X[0].re.is_nan());
                assert!(X[0].im.is_nan());
            }
        }
    }

    #[test]
    fn reached_short_matrix_keeps_in_place_and_deferred_store_prefixes() {
        for (INCX, positions) in [(1, [0, 1, 2]), (2, [0, 2, 4]), (-2, [4, 2, 0])] {
            let mut A = [poison(); 4];
            A[3] = ONE;
            let mut X = [poison(); 7];
            for (position, real) in positions.into_iter().zip([1.0, 2.0, 3.0]) {
                X[position] = Complex64 { re: real, im: 0.0 };
            }
            let old = X.map(bits);
            assert_eq!(
                ZTRMV(b'U', b'N', b'U', 3, &A, 3, &mut X, INCX),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required: 7,
                    actual: 4
                })
            );
            assert_eq!(bits(X[positions[0]]), bits(Complex64 { re: 3.0, im: 0.0 }));
            for (index, value) in X.into_iter().enumerate() {
                if index != positions[0] {
                    assert_eq!(bits(value), old[index]);
                }
            }
            for TRANS in *b"TC" {
                let mut X = [poison(); 7];
                for (position, real) in positions.into_iter().zip([1.0, 2.0, 3.0]) {
                    X[position] = Complex64 { re: real, im: 0.0 };
                }
                let old = X.map(bits);
                assert_eq!(
                    ZTRMV(b'U', TRANS, b'U', 3, &A, 3, &mut X, INCX),
                    Err(MatrixError::InsufficientStorage {
                        array: "A",
                        required: 8,
                        actual: 4
                    })
                );
                assert_eq!(X.map(bits), old);
                let A = [poison(), ONE, Complex64 { re: 0.0, im: 0.0 }];
                assert_eq!(
                    ZTRMV(b'L', TRANS, b'U', 3, &A, 3, &mut X, INCX),
                    Err(MatrixError::InsufficientStorage {
                        array: "A",
                        required: 6,
                        actual: 3
                    })
                );
                assert_eq!(bits(X[positions[0]]), bits(Complex64 { re: 3.0, im: 0.0 }));
                for (index, value) in X.into_iter().enumerate() {
                    if index != positions[0] {
                        assert_eq!(bits(value), old[index]);
                    }
                }
            }
        }
    }

    #[test]
    fn nonunit_diagonal_failure_retains_prior_offdiagonal_stores() {
        for (INCX, positions) in [(1, [0, 1]), (2, [0, 2]), (-2, [2, 0])] {
            let A = [ONE, poison(), ONE];
            let mut X = [poison(); 5];
            X[positions[0]] = ONE;
            X[positions[1]] = Complex64 { re: 2.0, im: 0.0 };
            let old = X.map(bits);
            assert_eq!(
                ZTRMV(b'U', b'N', b'N', 2, &A, 2, &mut X, INCX),
                Err(MatrixError::InsufficientStorage {
                    array: "A",
                    required: 4,
                    actual: 3
                })
            );
            assert_eq!(bits(X[positions[0]]), bits(Complex64 { re: 3.0, im: 0.0 }));
            for (index, value) in X.into_iter().enumerate() {
                if index != positions[0] {
                    assert_eq!(bits(value), old[index]);
                }
            }
        }
    }

    #[test]
    fn starts_and_post_store_stride_errors_are_reached_in_source_order() {
        for UPLO in *b"UL" {
            for TRANS in *b"NTC" {
                let mut X = [poison(); 2];
                let old = X.map(bits);
                assert_eq!(
                    ZTRMV(UPLO, TRANS, b'U', 2, &[], 2, &mut X, i32::MIN),
                    Err(MatrixError::IntegerOverflow)
                );
                assert_eq!(X.map(bits), old);
            }
        }
        let A = [Complex64 { re: 2.0, im: 0.0 }];
        for INCX in [i32::MAX, i32::MIN] {
            for (UPLO, TRANS, ascending) in [
                (b'U', b'N', true),
                (b'L', b'T', true),
                (b'L', b'C', true),
                (b'L', b'N', false),
                (b'U', b'T', false),
                (b'U', b'C', false),
            ] {
                let mut X = [Complex64 { re: 2.0, im: 0.0 }];
                let result = ZTRMV(UPLO, TRANS, b'N', 1, &A, 1, &mut X, INCX);
                if (INCX == i32::MAX) == ascending {
                    assert_eq!(result, Err(MatrixError::IntegerOverflow));
                } else {
                    assert_eq!(result, Ok(()));
                }
                assert_eq!(bits(X[0]), bits(Complex64 { re: 4.0, im: 0.0 }));
            }
        }
    }
}
