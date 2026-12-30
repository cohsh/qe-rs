//! Postw90 occupations, mesh spacing and real-space interpolation.
//! Wannier90 src/postw90/postw90_common.F90 at 1d6b187374a2d50b509e5e79e2cab01a79ff7ce1.
//! Copyright (c) 1996-2020 The Wannier90 Developer Group and individual
//! contributors. GPL-2.0-or-later. Rust translation, 2026-12-30.

#![allow(
    non_snake_case,
    reason = "Preserve the postw90 routine names and Cartesian derivatives"
)]

use crate::blas::rotations::divide;
use crate::cell::dot;
use crate::fortran::ArrayError;
use crate::fortran::Complex64 as Z;
use crate::ph::geometry::translation_phase;
use crate::precision::{
    complex_difference, complex_product, complex_real_product, complex_sum, real_complex_product,
};
use crate::w90_hamiltonian::{WignerSeitz, search};
use crate::w90_matrix::Matrix;
use crate::w90_operations::OperationError;
use crate::w90_utility::Lattice;
use crate::w90_ws_distance::Distances;

pub(crate) type Result<T> = std::result::Result<T, OperationError>;
pub(crate) fn check(valid: bool, reason: &'static str) -> Result<()> {
    if valid {
        Ok(())
    } else {
        Err(OperationError::Io(reason))
    }
}

pub fn pw90common_get_occ(eig: &[f64], ef: f64) -> Vec<f64> {
    eig.iter()
        .map(|&value| if value < ef { 1. } else { 0. })
        .collect()
}

pub fn kmesh_spacing_singleinteger(recip_lattice: &Lattice, num_points: i32) -> f64 {
    kmesh_spacing_mesh(recip_lattice, [num_points; 3])
}

pub fn kmesh_spacing_mesh(recip_lattice: &Lattice, mesh: [i32; 3]) -> f64 {
    recip_lattice
        .iter()
        .zip(mesh)
        .map(|(&vector, n)| dot(vector, vector).sqrt() / f64::from(n))
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Direct lattice vectors in integer and Cartesian coordinates with their
/// boundary multiplicities. Pass this mesh by reference for a common
/// translation, or attach pair-dependent shortest images with with_distances.
pub struct RealSpace<'a> {
    pub irvec: &'a [[i32; 3]],
    pub crvec: &'a [[f64; 3]],
    pub ndegen: &'a [i32],
}

/// postw90 uses a fixed 125-image search and a squared-distance cutoff.
pub fn wigner_seitz(
    mp_grid: [i32; 3],
    real_metric: &Lattice,
    count_pts: bool,
) -> Result<WignerSeitz> {
    search(
        mp_grid,
        real_metric,
        [1; 3],
        1.0e-7,
        count_pts,
        "ERROR in wigner_seitz: error in finding Wigner-Seitz points",
    )
}

pub struct FourierMesh<'a> {
    vectors: &'a RealSpace<'a>,
    distances: Option<&'a Distances>,
}

impl<'a> From<&'a RealSpace<'a>> for FourierMesh<'a> {
    fn from(vectors: &'a RealSpace<'a>) -> Self {
        Self {
            vectors,
            distances: None,
        }
    }
}

impl RealSpace<'_> {
    pub fn with_distances<'a>(&'a self, distances: &'a Distances) -> FourierMesh<'a> {
        FourierMesh {
            vectors: self,
            distances: Some(distances),
        }
    }
}

pub(crate) fn operator_shape(values: &[Matrix], count: usize) -> Result<[usize; 2]> {
    check(
        !values.is_empty() && values.len() == count,
        "operator count",
    )?;
    let shape = values[0].shape();
    check(
        shape[0] == shape[1] && shape[0] > 0 && values.iter().all(|a| a.shape() == shape),
        "operator shape",
    )?;
    Ok(shape)
}

pub(crate) fn zero_matrix(shape: [usize; 2]) -> Result<Matrix> {
    let mut mat = Matrix::uninitialized(shape, [1; 2])?;
    mat.fill(Z::default());
    Ok(mat)
}

enum Term {
    Value,
    First(usize),
    Second(usize, usize),
}

fn transform(
    selection: FourierMesh<'_>,
    kpt: [f64; 3],
    OO_R: &[Matrix],
    terms: &[Term],
) -> Result<Vec<Matrix>> {
    let mesh = selection.vectors;
    let nrpts = mesh.irvec.len();
    let shape = operator_shape(OO_R, nrpts)?;
    if let Some(cache) = selection.distances {
        check(
            cache.shape() == (nrpts, shape[0]),
            "translation cache dimensions",
        )?;
    }
    check(
        mesh.crvec.len() == nrpts
            && mesh.ndegen.len() == nrpts
            && mesh.ndegen.iter().all(|&n| n > 0),
        "real-space vectors",
    )?;
    let mut out = terms
        .iter()
        .map(|_| zero_matrix(shape))
        .collect::<Result<Vec<_>>>()?;
    let cmplx_i = Z { re: 0., im: 1. };
    let mut fields = out
        .iter_mut()
        .map(|a| a.defined_prefix_mut(a.len()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    for (ir, mat) in OO_R.iter().enumerate() {
        let input = mat.as_defined_slice()?;
        let mut accumulate =
            |index: [i32; 3], cr: [f64; 3], weight: i32, range: std::ops::Range<usize>| {
                let phase = translation_phase(kpt, index.map(f64::from), false);
                let phase_fac = divide(phase, f64::from(weight));
                for (term, output) in terms.iter().zip(&mut fields) {
                    let factor = match *term {
                        Term::Value => phase_fac,
                        Term::First(a) => {
                            complex_product(complex_real_product(cmplx_i, cr[a]), phase_fac)
                        }
                        Term::Second(a, b) => real_complex_product(cr[a] * cr[b], phase_fac),
                    };
                    for (value, &z) in output[range.clone()].iter_mut().zip(&input[range.clone()]) {
                        let product = complex_product(factor, z);
                        *value = if matches!(term, Term::Second(..)) {
                            complex_difference(*value, product)
                        } else {
                            complex_sum(*value, product)
                        };
                    }
                }
            };
        if let Some(cache) = selection.distances {
            for j in 0..shape[1] {
                for i in 0..shape[0] {
                    let images = cache.pair(ir, i, j)?;
                    let weight = mesh.ndegen[ir]
                        .checked_mul(images.len() as i32)
                        .ok_or(ArrayError::SizeOverflow)?;
                    let p = i + j * shape[0];
                    for entry in images {
                        accumulate(entry.irdist_ws, entry.crdist_ws, weight, p..p + 1);
                    }
                }
            }
        } else {
            accumulate(
                mesh.irvec[ir],
                mesh.crvec[ir],
                mesh.ndegen[ir],
                0..input.len(),
            );
        }
    }
    Ok(out)
}

pub fn pw90common_fourier_R_to_k<'a>(
    mesh: impl Into<FourierMesh<'a>>,
    kpt: [f64; 3],
    OO_R: &[Matrix],
    alpha: usize,
) -> Result<Matrix> {
    let term = match alpha {
        0 => Term::Value,
        1..=3 => Term::First(alpha - 1),
        _ => {
            return Err(OperationError::Io(
                "wrong value of alpha in pw90common_fourier_R_to_k",
            ));
        }
    };
    Ok(transform(mesh.into(), kpt, OO_R, &[term])?.remove(0))
}

pub struct Fourier {
    pub value: Matrix,
    pub first: [Matrix; 3],
    /// Second derivatives with the first Cartesian index varying fastest.
    pub second: Vec<Matrix>,
}

fn combined(
    mesh: FourierMesh<'_>,
    kpt: [f64; 3],
    OO_R: &[Matrix],
    second: bool,
) -> Result<Fourier> {
    let mut terms = vec![Term::Value, Term::First(0), Term::First(1), Term::First(2)];
    if second {
        for b in 0..3 {
            for a in 0..3 {
                terms.push(Term::Second(a, b));
            }
        }
    }
    let mut matrices = transform(mesh, kpt, OO_R, &terms)?.into_iter();
    let mut next = || matrices.next().expect("requested Fourier field");
    Ok(Fourier {
        value: next(),
        first: std::array::from_fn(|_| next()),
        second: matrices.collect(),
    })
}

pub fn pw90common_fourier_R_to_k_new<'a>(
    mesh: impl Into<FourierMesh<'a>>,
    kpt: [f64; 3],
    OO_R: &[Matrix],
) -> Result<Fourier> {
    combined(mesh.into(), kpt, OO_R, false)
}

pub fn pw90common_fourier_R_to_k_new_second_d<'a>(
    mesh: impl Into<FourierMesh<'a>>,
    kpt: [f64; 3],
    OO_R: &[Matrix],
) -> Result<Fourier> {
    combined(mesh.into(), kpt, OO_R, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fermi_surface_is_unoccupied_at_zero_temperature() {
        assert_eq!(pw90common_get_occ(&[-2., 0., 1.], 0.), [1., 0., 0.]);
    }
}
