// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Upper Hessenberg, symmetric and Hermitian matrix norms. The rectangular
//! full packed routines follow LAPACK's zero-based traversal of the physical
//! rectangle. The two triangular blocks meet at adjacent diagonal entries.
#![allow(non_snake_case, reason = "Retain the LAPACK interfaces and indices")]

use super::aux_matrix::Region;
use super::norms::{
    Diagonal, Entry, Norm, NormResult, accumulate_slice, dense_norm, maximum, selector, triangle,
};
use super::storage_norms::{Stored, packed, packed_size, storage_entries, stored_band};
use super::{LapackError, storage};
use crate::blas::matrix::LSAME;
use crate::fortran::Complex;
use crate::precision::{Real, lassq_step_signed};
use std::ops::Range;

fn lanhs<R: Real, T: Entry<R>>(
    NORM: u8,
    N: i32,
    A: &[T],
    LDA: i32,
    WORK: &mut [R],
) -> NormResult<R> {
    dense_norm(
        NORM,
        N,
        N,
        A,
        LDA,
        WORK,
        Region::Hessenberg,
        Diagonal::Explicit,
    )
}

// K and N1 are ceil(N/2) and floor(N/2). IFM and ILU denote normal and
// lower storage. A transposed rectangle swaps the two physical dimensions.
struct Rfp {
    N: usize,
    K: usize,
    N1: usize,
    NOE: usize,
    LDA: usize,
    IFM: bool,
    ILU: bool,
}

impl Rfp {
    /// Physical rows occupied by the real diagonal in column J.
    fn diagonal(&self, J: usize) -> Range<usize> {
        let even = 1 - self.NOE;
        match (self.IFM, self.ILU) {
            (true, true) => (J + even).saturating_sub(1)..J + even + 1,
            (true, false) => self.N1 + J..self.LDA.min(self.N1 + J + 2),
            (false, true) if J < self.K + even => J.saturating_sub(even)..self.K.min(J + 2 - even),
            (false, false) if J >= self.N1 => {
                (J - self.N1).saturating_sub(1)..self.K.min(J - self.N1 + 1)
            }
            _ => 0..0,
        }
    }

    fn max<R: Real, T: Entry<R>>(&self, A: &[T]) -> R {
        let mut VALUE = R::ZERO;
        for (J, column) in A.chunks_exact(self.LDA).enumerate() {
            let diagonal = self.diagonal(J);
            for (I, &value) in column.iter().enumerate() {
                let TEMP = if diagonal.contains(&I) {
                    value.real().abs()
                } else {
                    value.magnitude()
                };
                maximum(&mut VALUE, TEMP);
            }
        }
        VALUE
    }

    // In normal storage the lower path initializes WORK from right to
    // left. The upper path does the opposite. The diagonal at the start
    // of the second triangle is stored before its trailing sum is added.
    fn normal_sums<R: Real, T: Entry<R>>(&self, A: &[T], WORK: &mut [R]) {
        let columns = A.chunks_exact(self.LDA).enumerate();
        if self.ILU {
            WORK[self.K..].fill(R::ZERO);
            for (J, column) in columns.rev() {
                let I = J + 1 - self.NOE;
                if I > 0 {
                    prefix(&column[..I], &mut WORK[self.K..], false);
                }
                suffix(&column[I..], &mut WORK[J..], true, true);
            }
        } else {
            WORK[..self.N1].fill(R::ZERO);
            for (J, column) in columns {
                let I = self.N1 + J + 1;
                prefix(&column[..I], WORK, true);
                if I < self.LDA {
                    suffix(&column[I..], &mut WORK[J..self.N1], true, false);
                }
            }
        }
    }

    // In transposed storage the full rectangular columns occur before
    // the upper diagonal block or after the lower block. The diagonal
    // starts the local sum of the second triangle, including its rounding.
    fn transposed_sums<R: Real, T: Entry<R>>(&self, A: &[T], WORK: &mut [R]) {
        let even = 1 - self.NOE;
        let offset = if self.ILU { self.K } else { self.N1 };
        WORK[offset..].fill(R::ZERO);
        for (J, column) in A.chunks_exact(self.LDA).enumerate() {
            if self.ILU {
                if J >= self.K + even {
                    let S = add_entries(column, WORK, R::ZERO);
                    WORK[J - even] += S;
                    continue;
                }
                let I = J + 1 - even;
                if I > 0 {
                    prefix(&column[..I], WORK, true);
                }
                if J < self.N1 {
                    suffix(&column[I..], &mut WORK[self.K + J..], false, false);
                }
            } else if J < self.N1 {
                WORK[J] = add_entries(column, &mut WORK[self.N1..], R::ZERO);
            } else {
                let I = J - self.N1;
                if I > 0 {
                    prefix(&column[..I], WORK, false);
                }
                if J < self.N {
                    suffix(&column[I..], &mut WORK[J..], false, false);
                }
            }
        }
    }

    fn frobenius<R: Real, T: Entry<R>>(&self, A: &[T], hermitian: bool) -> R {
        let mut SCALE = R::ZERO;
        let mut S = R::ONE;
        // Keep the source's order of LASSQ calls. In normal storage it
        // visits the rows below the diagonal first, then the rows above.
        // Transposed storage reverses this and inserts the full columns.
        let passes: &[Part] = if self.IFM {
            &[Part::Below, Part::Above]
        } else {
            &[Part::Above, Part::Full, Part::Below]
        };
        for part in passes {
            for (J, column) in A.chunks_exact(self.LDA).enumerate() {
                let rows = self.diagonal(J);
                let section = match part {
                    Part::Full if rows.is_empty() => column,
                    Part::Above if !rows.is_empty() => &column[..rows.start],
                    Part::Below if !rows.is_empty() => &column[rows.end..],
                    _ => continue,
                };
                accumulate_slice(section, 1, &mut SCALE, &mut S);
            }
        }
        S += S;
        if hermitian {
            // LANHF compares the signed AA with SCALE. Do not replace
            // this step with LASSQ of the magnitude. The distinction is
            // observable for negative diagonals and a zero initial scale.
            for (J, column) in A.chunks_exact(self.LDA).enumerate() {
                for &entry in &column[self.diagonal(J)] {
                    let AA = entry.real();
                    if AA != R::ZERO {
                        lassq_step_signed(AA, &mut SCALE, &mut S, false);
                    }
                }
            }
        } else {
            // LANSF runs two strided LASSQ calls, one per diagonal block.
            let blocks = if self.ILU {
                [(1 - self.NOE, 0, self.K), (0, self.NOE, self.N1)]
            } else {
                [(self.N1 + 1, 0, self.N1), (self.N1, 0, self.K)]
            };
            for (I, J, count) in blocks {
                let L = if self.IFM {
                    I + J * self.LDA
                } else {
                    J + I * self.LDA
                };
                let stride = self.LDA + 1;
                let last = L + (count - 1) * stride;
                accumulate_slice(&A[L..=last], stride, &mut SCALE, &mut S);
            }
        }
        SCALE * S.sqrt()
    }
}

enum Part {
    Above,
    Full,
    Below,
}

fn add_entries<R: Real, T: Entry<R>>(A: &[T], WORK: &mut [R], mut S: R) -> R {
    for (&entry, sum) in A.iter().zip(&mut WORK[..A.len()]) {
        let AA = entry.magnitude();
        S += AA;
        *sum += AA;
    }
    S
}

fn prefix<R: Real, T: Entry<R>>(A: &[T], WORK: &mut [R], initialize: bool) {
    let I = A.len() - 1;
    let S = add_entries(&A[..I], WORK, R::ZERO) + A[I].real().abs();
    if initialize {
        WORK[I] = S;
    } else {
        WORK[I] += S;
    }
}

fn suffix<R: Real, T: Entry<R>>(A: &[T], WORK: &mut [R], IFM: bool, initialize: bool) {
    let AA = A[0].real().abs();
    let seed = if IFM {
        if initialize {
            WORK[0] = AA;
        } else {
            WORK[0] += AA;
        }
        R::ZERO
    } else {
        AA
    };
    let S = add_entries(&A[1..], &mut WORK[1..], seed);
    WORK[0] += S;
}

fn rectangular<R: Real, T: Entry<R>>(
    NORM: u8,
    TRANSR: u8,
    UPLO: u8,
    N: i32,
    A: &[T],
    WORK: &mut [R],
    hermitian: bool,
) -> NormResult<R> {
    let required = packed_size(N)?;
    storage("a", A.len(), required)?;
    let A = &A[..required];
    if N == 0 {
        return Ok(R::ZERO);
    }
    if N == 1 {
        return Ok(A[0].real().abs());
    }
    let IFM = LSAME(TRANSR, b'N');
    if !IFM && !LSAME(TRANSR, if hermitian { b'C' } else { b'T' }) {
        return Err(LapackError::InvalidArgument("TRANSR"));
    }
    let ILU = matches!(triangle(UPLO)?, Region::Lower);
    let N = N as usize;
    let NOE = N % 2;
    let K = N.div_ceil(2);
    let LDA = if IFM { N + 1 - NOE } else { K };
    let shape = Rfp {
        N,
        K,
        N1: N / 2,
        NOE,
        LDA,
        IFM,
        ILU,
    };
    match selector(NORM)? {
        Norm::Max => Ok(shape.max(A)),
        Norm::One | Norm::Inf => {
            storage("work", WORK.len(), N)?;
            let WORK = &mut WORK[..N];
            if IFM {
                shape.normal_sums(A, WORK);
            } else {
                shape.transposed_sums(A, WORK);
            }
            let mut VALUE = WORK[0];
            for &TEMP in &WORK[1..] {
                maximum(&mut VALUE, TEMP);
            }
            Ok(VALUE)
        }
        Norm::Frobenius => Ok(shape.frobenius(A, hermitian)),
    }
}

storage_entries! {
    pub fn SLANHS([NORM],[N],[],A,[LDA],WORK) {lanhs, f32, f32}
    pub fn DLANHS([NORM],[N],[],A,[LDA],WORK) {lanhs, f64, f64}
    pub fn CLANHS([NORM],[N],[],A,[LDA],WORK) {lanhs, Complex<f32>, f32}
    pub fn ZLANHS([NORM],[N],[],A,[LDA],WORK) {lanhs, Complex<f64>, f64}
    pub fn SLANSB([NORM,UPLO],[N],[K],AB,[LDAB],WORK) {stored_band, f32, f32, Stored::Symmetric}
    pub fn DLANSB([NORM,UPLO],[N],[K],AB,[LDAB],WORK) {stored_band, f64, f64, Stored::Symmetric}
    pub fn SLANSP([NORM,UPLO],[N],[],AP,[],WORK) {packed, f32, f32, Stored::Symmetric}
    pub fn DLANSP([NORM,UPLO],[N],[],AP,[],WORK) {packed, f64, f64, Stored::Symmetric}
    pub fn SLANSF([NORM,TRANSR,UPLO],[N],[],A,[],WORK) {rectangular, f32, f32, false}
    pub fn DLANSF([NORM,TRANSR,UPLO],[N],[],A,[],WORK) {rectangular, f64, f64, false}
    pub fn CLANHF([NORM,TRANSR,UPLO],[N],[],A,[],WORK) {rectangular, Complex<f32>, f32, true}
    pub fn ZLANHF([NORM,TRANSR,UPLO],[N],[],A,[],WORK) {rectangular, Complex<f64>, f64, true}
}

// Each Hermitian routine has the same argument names and types as its
// symmetric partner. Only the treatment of the diagonal changes.
macro_rules! complex_pairs {
    ($(pub fn $sym:ident $args:tt pub fn $her:ident(..) { $kernel:ident, $r:ty })+) => {
        storage_entries! {
            $(pub fn $sym $args { $kernel, Complex<$r>, $r, Stored::Symmetric }
              pub fn $her $args { $kernel, Complex<$r>, $r, Stored::Hermitian })+
        }
    };
}

complex_pairs! {
    pub fn CLANSB([NORM,UPLO],[N],[K],AB,[LDAB],WORK) pub fn CLANHB(..) {stored_band, f32}
    pub fn ZLANSB([NORM,UPLO],[N],[K],AB,[LDAB],WORK) pub fn ZLANHB(..) {stored_band, f64}
    pub fn CLANSP([NORM,UPLO],[N],[],AP,[],WORK) pub fn CLANHP(..) {packed, f32}
    pub fn ZLANSP([NORM,UPLO],[N],[],AP,[],WORK) pub fn ZLANHP(..) {packed, f64}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hessenberg_skips_entries_below_the_first_subdiagonal() {
        let A = [1.0, 2.0, f64::NAN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut WORK = [-1.0; 4];
        assert_eq!(DLANHS(b'I', 3, &A, 3, &mut WORK), Ok(13.0));
        assert_eq!(WORK, [10.0, 13.0, 13.0, -1.0]);
    }

    #[test]
    fn packed_and_band_hermitian_norms_ignore_imaginary_diagonals() {
        let AP = [
            Complex {
                re: 3.0,
                im: f32::NAN,
            },
            Complex { re: 0.0, im: 4.0 },
            Complex {
                re: -5.0,
                im: f32::NAN,
            },
        ];
        let AB = [AP[0], AP[0], AP[1], AP[2]];
        let mut WORK = [0.0; 2];
        assert_eq!(CLANHP(b'1', b'U', 2, &AP, &mut WORK), Ok(9.0));
        assert_eq!(WORK, [7.0, 9.0]);
        assert_eq!(CLANHB(b'I', b'U', 2, 1, &AB, 2, &mut WORK), Ok(9.0));
        assert!(CLANSP(b'M', b'U', 2, &AP, &mut []).unwrap().is_nan());
    }

    #[test]
    fn odd_rectangular_packed_sums_match_both_orientations() {
        let mut WORK = [0.0; 3];
        for (TRANSR, A) in [
            (b'N', [2.0, 3.0, 1.0, 4.0, 5.0, 6.0]),
            (b'T', [2.0, 4.0, 3.0, 5.0, 1.0, 6.0]),
        ] {
            assert_eq!(DLANSF(b'O', TRANSR, b'U', 3, &A, &mut WORK), Ok(15.0));
            assert_eq!(WORK, [7.0, 10.0, 15.0]);
        }
    }

    #[test]
    fn lanhf_uses_signed_aa_at_zero_scale() {
        let mut A = [Complex { re: 0.0, im: 0.0 }; 3];
        A[0].re = -3.0;
        assert!(ZLANHF(b'F', b'N', b'L', 2, &A, &mut []).unwrap().is_nan());
        A[0].re = 3.0;
        assert_eq!(ZLANHF(b'E', b'N', b'L', 2, &A, &mut []), Ok(3.0));
    }
}
