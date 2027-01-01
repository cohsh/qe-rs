//! QE 7.6 PW/src/d_matrix.f90, Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Matrices that rotate the real spherical harmonics of one angular
//! momentum under the operations of the crystal. The original repeats the
//! statements for each momentum. The matrix for l=0 is added here, because
//! the PAW routines treat all momenta alike.

#![allow(non_upper_case_globals, reason = "Keep the original names")]

use super::electrons::Result;
use super::nonlocal::dimension;
use super::paw_symmetry::symmetrization_tensor;
use super::random_numbers::RandomNumbers;
use super::symm_base::{Symmetry, s_axis_to_cart};
use crate::blas::{DDOT, DGEMM};
use crate::cell::{cartesian_component, dot};
use crate::diagnostics::QeError;
use crate::fortran::FArray;
use crate::upf::spherical::ylmr2;
use crate::upf::upf_invmat::invmat;

/// Largest angular momentum.
const maxl: usize = 3;
/// Number of components for l=maxl, and number of points.
const maxm: usize = 2 * maxl + 1;
/// Number of harmonics up to l=maxl.
const maxlm: usize = (maxl + 1) * (maxl + 1);

/// The matrices D(m,n,isym) for l=0 to 3, where Y_m(S r) is the sum over n
/// of D(m,n,isym) Y_n(r). Those for l=1, 2 and 3 are dy1, dy2 and dy3 of the
/// original. Together they are the array D(0:3) of the PAW routines.
#[derive(Clone, Debug, PartialEq)]
pub struct DMatrices {
    d: [symmetrization_tensor; maxl + 1],
}

impl DMatrices {
    /// The elements D(:,n,isym) for the momentum l, with n and isym counted
    /// from zero.
    pub fn column(&self, l: i32, n: usize, isym: usize) -> Result<&[f64]> {
        let Some(tensor) = usize::try_from(l).ok().and_then(|l| self.d.get(l)) else {
            return Err("d_matrix: only angular momenta up to 3 are supported".into());
        };
        let size = 2 * l as usize + 1;
        let start = size * (n + size * isym);
        let column = tensor.d.get(start..start + size);
        column.ok_or_else(|| "d_matrix: a symmetry operation has no D matrix".into())
    }
}

/// The harmonics of the momentum l at the first 2l+1 points as the matrix
/// yl(m,n), whose columns are the points.
fn yl(ylm: &[f64], l: usize) -> Vec<f64> {
    let size = 2 * l + 1;
    let mut yl = Vec::with_capacity(size * size);
    for n in 0..size {
        yl.extend((0..size).map(|m| ylm[n + maxm * (l * l + m)]));
    }
    yl
}

/// Calculate the D matrices of the nsym operations of the crystal.
pub fn d_matrix(symm: &Symmetry, random: &mut RandomNumbers) -> Result<DMatrices> {
    const eps: f64 = 1.0e-9;
    const MESSAGES: [&str; maxl] = [
        "D_S (l=1) for this symmetry operation is not orthogonal",
        "D_S (l=2) for this symmetry operation is not orthogonal",
        "D_S (l=3) for this symmetry operation is not orthogonal",
    ];
    // Points in random directions.
    let mut rl = [[0.0; 3]; maxm];
    for coordinate in rl.iter_mut().flatten() {
        *coordinate = random.randy(None) - 0.5;
    }
    let rrl = rl.map(|rl| dot(rl, rl));
    let harmonics = |rl: &[[f64; 3]; maxm]| -> Result<Vec<f64>> {
        let mut ylm = vec![0.0; maxm * maxlm];
        ylmr2(dimension(maxlm)?, dimension(maxm)?, rl, &rrl, &mut ylm)?;
        Ok(ylm)
    };
    // Invert the block of each momentum.
    let ylm = harmonics(&rl)?;
    let mut inverse = Vec::with_capacity(maxl);
    for l in 1..=maxl {
        let shape = [2 * l + 1; 2];
        let yl = FArray::from_vec(shape, [1; 2], yl(&ylm, l))?;
        let mut yl_inv = FArray::uninitialized(shape, [1; 2])?;
        invmat(dimension(2 * l + 1)?, &yl, &mut yl_inv)?;
        inverse.push(yl_inv);
    }
    let mut d: [symmetrization_tensor; maxl + 1] = Default::default();
    let sr = s_axis_to_cart(&symm.s[..symm.nsym], &symm.at, &symm.bg);
    for (isym, sr) in sr.iter().enumerate() {
        d[0].d.push(1.0);
        // The harmonics of the rotated points give D_S = Yl_S * Yl_inv.
        let srl = rl.map(|rl| std::array::from_fn(|ipol| cartesian_component(sr, &rl, ipol)));
        let ylms = harmonics(&srl)?;
        for l in 1..=maxl {
            let size = 2 * l + 1;
            let k = dimension(size)?;
            let (yl, yl_inv) = (yl(&ylms, l), inverse[l - 1].as_defined_slice()?);
            let mut dy = vec![0.0; size * size];
            DGEMM(b'N', b'N', k, k, k, 1.0, &yl, k, yl_inv, k, 0.0, &mut dy, k)?;
            // The matrices are orthogonal if the harmonics are correct.
            let mut capel = 0.0;
            for (m, first) in dy.chunks_exact(size).enumerate() {
                for (n, second) in dy.chunks_exact(size).enumerate() {
                    let delta = if m == n { 1.0 } else { 0.0 };
                    capel += (DDOT(k, first, 1, second, 1)? - delta).powi(2);
                }
            }
            if capel > eps {
                return Err(QeError {
                    routine: "d_matrix",
                    message: MESSAGES[l - 1],
                    code: dimension(isym + 1)?,
                }
                .into());
            }
            d[l].d.extend(dy);
        }
    }
    Ok(DMatrices { d })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cell::matmul;

    /// The operations of a cube and their D matrices.
    fn cube() -> (Vec<[[f64; 3]; 3]>, DMatrices) {
        let symm = Symmetry::cubic(&[[0.0; 3]]).unwrap();
        let d = d_matrix(&symm, &mut RandomNumbers::default()).unwrap();
        (s_axis_to_cart(&symm.s, &symm.at, &symm.bg), d)
    }

    #[test]
    fn traces_are_the_characters_of_the_rotations() {
        let (sr, d) = cube();
        for (isym, sr) in sr.iter().enumerate() {
            let determinant = dot(sr[0], crate::cell::cross_row(sr[1], sr[2], false));
            // The trace 1+2cos(phi) of the proper part of the operation. The
            // characters of the products of two momenta give the others.
            let first = determinant * (sr[0][0] + sr[1][1] + sr[2][2]);
            let second = first * first - first - 1.0;
            let third = first * second - first - second;
            for (l, character) in [(0, 1.0), (1, first), (2, second), (3, third)] {
                let trace: f64 = (0..2 * l as usize + 1)
                    .map(|m| d.column(l, m, isym).unwrap()[m])
                    .sum();
                let expected = determinant.powi(l) * character;
                assert!((trace - expected).abs() < 1.0e-9, "{isym} {l}: {trace}");
            }
        }
    }

    #[test]
    fn matrices_represent_the_group() {
        let (sr, d) = cube();
        let distance = |a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]| -> f64 {
            let pairs = a.iter().flatten().zip(b.iter().flatten());
            pairs.map(|(a, b)| (a - b).abs()).sum()
        };
        for (a, first) in sr.iter().enumerate() {
            for (b, second) in sr.iter().enumerate() {
                let product = matmul(*first, *second);
                let c = sr.iter().position(|sr| distance(sr, &product) < 1.0e-9);
                let c = c.unwrap();
                for l in 1..=3 {
                    let size = 2 * l as usize + 1;
                    for n in 0..size {
                        let expected = d.column(l, n, c).unwrap();
                        let mut column = vec![0.0; size];
                        for (k, factor) in d.column(l, n, b).unwrap().iter().enumerate() {
                            for (sum, d) in column.iter_mut().zip(d.column(l, k, a).unwrap()) {
                                *sum += d * factor;
                            }
                        }
                        for (x, y) in column.iter().zip(expected) {
                            assert!((x - y).abs() < 1.0e-9, "{a} {b} {l}: {x} {y}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn missing_matrices_are_errors() {
        let (_, d) = cube();
        assert!(d.column(4, 0, 0).is_err());
        assert!(d.column(3, 6, 47).is_ok());
        assert!(d.column(3, 0, 48).is_err());
    }
}
