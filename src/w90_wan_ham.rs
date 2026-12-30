//! Wannier Hamiltonians, band derivatives and gauge connections.
//! Wannier90 src/postw90/wan_ham.F90 at 1d6b187374a2d50b509e5e79e2cab01a79ff7ce1.
//! Copyright (c) 1996-2020 The Wannier90 Developer Group and individual
//! contributors. GPL-2.0-or-later. Rust translation, 2026-12-30.

#![allow(
    non_snake_case,
    reason = "Retain the postw90 matrix and derivative names"
)]

use crate::blas::rotations::divide;
use crate::fortran::Complex64 as Z;
use crate::precision::{complex_difference, complex_real_product, square};
use crate::w90_matrix::{Matrix, dimension};
use crate::w90_operations::{utility_rotate, utility_rotate_diag};
use crate::w90_postw90_common::{
    RealSpace, Result, check, pw90common_fourier_R_to_k_new, pw90common_get_occ, zero_matrix,
};
use crate::w90_utility::utility_diagonalize;

enum Denominator<'a> {
    Gap,
    Principal(f64),
    Occupation(&'a [f64]),
}

fn connection(delHH: &Matrix, UU: &Matrix, eig: &[f64], mode: Denominator<'_>) -> Result<Matrix> {
    let bands = eig.len();
    let rotated = utility_rotate(delHH, UU, dimension(bands)?)?;
    let values = rotated.as_defined_slice()?;
    let mut D_h = zero_matrix([bands; 2])?;
    let out = D_h.defined_prefix_mut(values.len())?;
    for m in 0..bands {
        for n in 0..bands {
            let j = n + bands * m;
            let deltaE = eig[m] - eig[n];
            out[j] = match mode {
                Denominator::Gap if n != m && deltaE.abs() >= 1.0e-7 => divide(values[j], deltaE),
                Denominator::Principal(eta) if n != m => {
                    complex_real_product(values[j], deltaE / (square(deltaE) + square(eta)))
                }
                Denominator::Occupation(occ) if occ[n] > 0.999 && occ[m] < 0.001 => {
                    divide(values[j], deltaE)
                }
                _ => Z::default(),
            };
        }
    }
    if matches!(mode, Denominator::Occupation(_)) {
        for m in 0..bands {
            for n in 0..=m {
                let (a, b) = (n + bands * m, m + bands * n);
                let (x, y) = (out[a], out[b]);
                out[a] = complex_difference(x, y.conj());
                out[b] = complex_difference(y, x.conj());
            }
        }
    }
    Ok(D_h)
}

pub fn wham_get_D_h_a(delHH_a: &Matrix, UU: &Matrix, eig: &[f64], ef: f64) -> Result<Matrix> {
    let occ = pw90common_get_occ(eig, ef);
    connection(delHH_a, UU, eig, Denominator::Occupation(&occ))
}

fn directions(
    delHH: &[Matrix; 3],
    UU: &Matrix,
    eig: &[f64],
    eta: Option<f64>,
) -> Result<Vec<Matrix>> {
    delHH
        .iter()
        .map(|d| {
            connection(
                d,
                UU,
                eig,
                eta.map_or(Denominator::Gap, Denominator::Principal),
            )
        })
        .collect()
}

pub fn wham_get_D_h(delHH: &[Matrix; 3], UU: &Matrix, eig: &[f64]) -> Result<Vec<Matrix>> {
    directions(delHH, UU, eig, None)
}

pub fn wham_get_D_h_P_value(
    delHH: &[Matrix; 3],
    UU: &Matrix,
    eig: &[f64],
    sc_eta: f64,
) -> Result<Vec<Matrix>> {
    directions(delHH, UU, eig, Some(sc_eta))
}

/// Passing degen_thr enables degenerate perturbation theory. The reference
/// groups adjacent small gaps before diagonalizing the derivative block.
pub fn wham_get_deleig_a(
    eig: &[f64],
    delHH_a: &Matrix,
    UU: &Matrix,
    degen_thr: Option<f64>,
) -> Result<Vec<f64>> {
    let n = dimension(eig.len())?;
    let Some(threshold) = degen_thr else {
        return diagonal(delHH_a, UU, n);
    };
    let rotated = utility_rotate(delHH_a, UU, n)?;
    let matrix = rotated.as_defined_slice()?;
    let mut deleig_a = Vec::with_capacity(eig.len());
    let mut i = 0;
    while i < eig.len() {
        let mut end = i + 1;
        while end < eig.len() && eig[end] - eig[end - 1] < threshold {
            end += 1;
        }
        let dim = end - i;
        if dim > 1 {
            let mut block = zero_matrix([dim; 2])?;
            for j in 0..dim {
                let start = i + (i + j) * eig.len();
                block.defined_prefix_mut(block.len())?[j * dim..(j + 1) * dim]
                    .copy_from_slice(&matrix[start..start + dim]);
            }
            deleig_a.extend(utility_diagonalize(&block, dimension(dim)?)?.0);
        } else {
            deleig_a.push(matrix[i + i * eig.len()].re);
        }
        i = end;
    }
    Ok(deleig_a)
}

pub(crate) fn diagonal(mat: &Matrix, UU: &Matrix, n: i32) -> Result<Vec<f64>> {
    Ok(utility_rotate_diag(mat, UU, n)?
        .into_iter()
        .map(|z| z.re)
        .collect())
}

pub struct Bands {
    pub eig: Vec<f64>,
    pub del_eig: Vec<[f64; 3]>,
    pub HH: Matrix,
    pub delHH: [Matrix; 3],
    pub UU: Matrix,
}

/// The supplied real-space Hamiltonian has already been loaded by get_HH_R.
pub fn wham_get_eig_deleig(
    mesh: &RealSpace<'_>,
    kpt: [f64; 3],
    HH_R: &[Matrix],
    degen_thr: Option<f64>,
) -> Result<Bands> {
    let fields = pw90common_fourier_R_to_k_new(mesh, kpt, HH_R)?;
    let HH = fields.value;
    let delHH = fields.first;
    let (eig, UU) = utility_diagonalize(&HH, dimension(HH.shape()[0])?)?;
    let mut del_eig = vec![[0.; 3]; eig.len()];
    for (i, operator) in delHH.iter().enumerate() {
        let deriv = wham_get_deleig_a(&eig, operator, &UU, degen_thr)?;
        check(deriv.len() == eig.len(), "band derivatives")?;
        for (band, value) in del_eig.iter_mut().zip(deriv) {
            band[i] = value;
        }
    }
    Ok(Bands {
        eig,
        del_eig,
        HH,
        delHH,
        UU,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn degeneracy_treatment_rotates_a_full_block() {
        let m =
            |a: [f64; 4]| Matrix::from_vec([2; 2], [1; 2], a.map(Z::from_real).to_vec()).unwrap();
        let u = m([1., 0., 0., 1.]);
        let d = m([0., 2., 2., 0.]);
        let eig = [1., 1.];
        let values = wham_get_deleig_a(&eig, &d, &u, Some(1e-6)).unwrap();
        assert!((values[0] + 2.).abs() < 1e-14 && (values[1] - 2.).abs() < 1e-14);
        assert_eq!(wham_get_deleig_a(&eig, &d, &u, None).unwrap(), [0., 0.]);
    }
}
