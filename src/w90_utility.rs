//! Coordinate routines and diagonalization from Wannier90 `src/utility.F90` at
//! `1d6b187374a2d50b509e5e79e2cab01a79ff7ce1`.
//! Copyright (c) 1996-2020 The Wannier90 Developer Group and individual
//! contributors. GPL-2.0-or-later. Rust translation, 2026-12-29.
//! Determinant, reciprocal lattice, metrics and diagonalization added 2026-12-30.
//!
//! Each row stores one lattice vector. Reciprocal vectors include 2π.

use crate::cell::{cartesian_component, cross_row, dot};
use crate::constants::tpi as twopi;
use crate::fortran::{ArrayError, integer_conversion, workspace};
use crate::lapack::{hermitian::ZHPEVX, linear::ZTRTTP, storage_norms::packed_size};
use crate::w90_matrix::Matrix;
use crate::w90_operations::{OperationError, square_matrices};

/// Lattice vectors, stored by row.
pub type Lattice = [[f64; 3]; 3];

#[allow(
    non_upper_case_globals,
    reason = "Preserve the Wannier90 constant name"
)]
const eps5: f64 = 1.0e-5;

/// Signed determinant from the cofactor expansion along the first row.
#[must_use]
#[allow(non_snake_case, reason = "Preserve the Wannier90 argument spelling")]
pub fn utility_det3(A: &Lattice) -> f64 {
    dot(A[0], cross_row(A[1], A[2], false))
}

/// The cell volume falls below the Wannier90 reciprocal lattice threshold.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NearZeroVolume;

impl std::fmt::Display for NearZeroVolume {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(" Found almost zero Volume in utility_recip_lattice")
    }
}

impl std::error::Error for NearZeroVolume {}

/// Compute the reciprocal lattice with the signed volume before returning
/// the absolute volume. On error the cofactors and signed volume remain
/// available at the point where Wannier90 calls `io_error`.
pub fn utility_recip_lattice(
    real_lat: &Lattice,
    recip_lat: &mut Lattice,
    volume: &mut f64,
) -> Result<(), NearZeroVolume> {
    recip_lat[0] = cross_row(real_lat[1], real_lat[2], true);
    recip_lat[1] = cross_row(real_lat[2], real_lat[0], true);
    recip_lat[2] = cross_row(real_lat[0], real_lat[1], true);
    *volume = dot(real_lat[0], recip_lat[0]);
    if volume.abs() < eps5 {
        return Err(NearZeroVolume);
    }
    for row in recip_lat {
        for component in row {
            *component = twopi * *component / *volume;
        }
    }
    *volume = volume.abs();
    Ok(())
}

/// Symmetric metrics from the real and reciprocal lattice rows.
pub fn utility_metric(
    real_lat: &Lattice,
    recip_lat: &Lattice,
    real_metric: &mut Lattice,
    recip_metric: &mut Lattice,
) {
    *real_metric = [[0.0; 3]; 3];
    *recip_metric = [[0.0; 3]; 3];
    for j in 0..3 {
        for i in 0..=j {
            for l in 0..3 {
                real_metric[i][j] += real_lat[i][l] * real_lat[j][l];
                recip_metric[i][j] += recip_lat[i][l] * recip_lat[j][l];
            }
            if i < j {
                real_metric[j][i] = real_metric[i][j];
                recip_metric[j][i] = recip_metric[i][j];
            }
        }
    }
}

/// Convert fractional coordinates to Cartesian coordinates in real lattice units.
pub fn utility_frac_to_cart(frac: &[f64; 3], cart: &mut [f64; 3], real_lat: &Lattice) {
    *cart = std::array::from_fn(|i| cartesian_component(real_lat, frac, i));
}

/// Convert Cartesian coordinates using the reciprocal lattice.
pub fn utility_cart_to_frac(cart: &[f64; 3], frac: &mut [f64; 3], recip_lat: &Lattice) {
    *frac = recip_lat.map(|vector| dot(vector, *cart));
    for component in frac {
        *component /= twopi;
    }
}

/// Full spectrum and column eigenvectors from the upper triangle. Preserve
/// the caller's matrix while ZHPEVX overwrites the packed workspace.
pub fn utility_diagonalize(mat: &Matrix, dim: i32) -> Result<(Vec<f64>, Matrix), OperationError> {
    square_matrices(&[mat], dim)?;
    let n = mat.shape()[0];
    let mut eig = workspace(n, ArrayError::AllocationFailure)?;
    let mut rot = workspace(mat.len(), ArrayError::AllocationFailure)?;
    let error = OperationError::Io("Error in utility_diagonalize");
    if n > 0 {
        // Only the stored triangle must be defined. A lower-triangle
        // sentinel cannot affect the packing or the eigensystem.
        for (j, column) in mat.defined().chunks_exact(n).enumerate() {
            if let Some(i) = column[..=j].iter().position(|&defined| !defined) {
                return Err(ArrayError::UndefinedElement { offset: i + j * n }.into());
            }
        }
        let len = packed_size(dim).map_err(|_| ArrayError::SizeOverflow)?;
        let mut mat_pack = workspace(len, ArrayError::AllocationFailure)?;
        ZTRTTP(b'U', dim, mat.data(), dim, &mut mat_pack).map_err(|_| error.clone())?;
        let info = ZHPEVX(n, &mut mat_pack, &mut eig, &mut rot).map_err(|_| error.clone())?;
        if info != 0 {
            return Err(error);
        }
    }
    Ok((eig, Matrix::from_vec([n, n], [1; 2], rot)?))
}

/// A translation exceeds the range of the reference default INTEGER.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntegerRange {
    /// One-based index of the failing fractional coordinate.
    pub axis: usize,
}

impl std::fmt::Display for IntegerRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "utility_translate_home integer range on axis {}",
            self.axis
        )
    }
}

impl std::error::Error for IntegerRange {}

/// Translate a Cartesian vector into the home unit cell. The upper face
/// at fractional coordinate 1 is retained by the strict comparison in QE's
/// pinned Wannier90. If CEILING or INT overflows, leave the vector unchanged.
pub fn utility_translate_home(
    vec: &mut [f64; 3],
    real_lat: &Lattice,
    recip_lat: &Lattice,
) -> Result<(), IntegerRange> {
    let mut r_home = [0.0; 3];
    let mut r_frac = [0.0; 3];
    utility_cart_to_frac(vec, &mut r_frac, recip_lat);
    for (ind, component) in r_frac.iter_mut().enumerate() {
        let integer = |value| {
            integer_conversion(value, false)
                .map(f64::from)
                .ok_or(IntegerRange { axis: ind + 1 })
        };
        if *component < 0.0 {
            let shift = integer(component.abs().ceil())?;
            *component += shift;
        }
        if *component > 1.0 {
            let shift = -integer(*component)?;
            *component += shift;
        }
    }
    utility_frac_to_cart(&r_frac, &mut r_home, real_lat);
    *vec = r_home;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_diagonalization_only_reads_the_upper_triangle() {
        use crate::fortran::Complex64;
        let mut mat = Matrix::uninitialized([2; 2], [1; 2]).unwrap();
        mat.set([1, 1], Complex64::from_real(2.)).unwrap();
        mat.set([2, 2], Complex64::from_real(2.)).unwrap();
        assert!(matches!(
            utility_diagonalize(&mat, 2),
            Err(OperationError::Array(ArrayError::UndefinedElement {
                offset: 2
            }))
        ));
        mat.set([1, 2], Complex64 { re: 0., im: 1. }).unwrap();
        let (eig, rot) = utility_diagonalize(&mat, 2).unwrap();
        assert_eq!(eig, [1., 3.]);
        assert_eq!(rot.shape(), [2; 2]);
        assert_eq!(mat.defined(), &[true, false, true, true]);
    }

    const REAL: [[f64; 3]; 3] = [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
    const RECIP: [[f64; 3]; 3] = [
        [twopi, 0.0, 0.0],
        [-twopi, twopi, 0.0],
        [0.0, 0.0, twopi / 2.0],
    ];

    #[test]
    fn left_handed_cell_has_signed_determinant_and_positive_volume() {
        let mut real_lat = REAL;
        real_lat[2][2] = -2.0;
        assert_eq!(utility_det3(&real_lat), -2.0);
        let mut recip_lat = [[f64::NAN; 3]; 3];
        let mut volume = f64::NAN;
        utility_recip_lattice(&real_lat, &mut recip_lat, &mut volume).unwrap();
        assert_eq!(volume, 2.0);
        assert_eq!(recip_lat, [RECIP[0], RECIP[1], [0.0, 0.0, -twopi / 2.0]]);
    }

    #[test]
    fn strict_volume_cutoff_preserves_unscaled_cofactors_on_error() {
        let mut real_lat = REAL;
        let mut recip_lat = [[f64::NAN; 3]; 3];
        let mut volume = f64::NAN;
        let below = -f64::from_bits(eps5.to_bits() - 1);
        real_lat[2][2] = below;
        assert_eq!(
            utility_recip_lattice(&real_lat, &mut recip_lat, &mut volume),
            Err(NearZeroVolume)
        );
        assert_eq!(volume, below);
        assert_eq!(
            recip_lat,
            [[below, 0.0, 0.0], [-below, below, 0.0], [0.0, 0.0, 1.0]]
        );
        for height in [eps5, f64::from_bits(eps5.to_bits() + 1)] {
            real_lat[2][2] = height;
            utility_recip_lattice(&real_lat, &mut recip_lat, &mut volume).unwrap();
            assert_eq!(volume, height);
            assert_eq!(recip_lat[2][2], twopi / height);
        }
    }

    #[test]
    fn metrics_overwrite_both_triangles() {
        let mut real_metric = [[f64::NAN; 3]; 3];
        let mut recip_metric = [[f64::NAN; 3]; 3];
        utility_metric(&REAL, &RECIP, &mut real_metric, &mut recip_metric);
        assert_eq!(
            real_metric,
            [[2.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 4.0]]
        );
        let q = twopi * twopi;
        assert_eq!(
            recip_metric,
            [[q, -q, 0.0], [-q, 2.0 * q, 0.0], [0.0, 0.0, q / 4.0]]
        );
    }

    #[test]
    fn skew_lattice_uses_rows_for_both_bases() {
        let mut cart = [0.0; 3];
        let mut frac = [0.0; 3];
        utility_frac_to_cart(&[-0.25, 1.75, 0.5], &mut cart, &REAL);
        assert_eq!(cart, [-0.25, 1.5, 1.0]);
        utility_cart_to_frac(&cart, &mut frac, &RECIP);
        assert_eq!(frac, [-0.25, 1.75, 0.5]);
        utility_translate_home(&mut cart, &REAL, &RECIP).unwrap();
        assert_eq!(cart, [0.75, 1.5, 1.0]);
    }

    #[test]
    fn positive_unit_face_is_retained_but_other_integer_translations_fold() {
        let mut vec = [1.0, 3.0, -2.0];
        utility_translate_home(&mut vec, &REAL, &RECIP).unwrap();
        assert_eq!(vec, [1.0, 1.0, 0.0]);
    }

    #[test]
    fn excessive_integer_shifts_do_not_store_a_partial_translation() {
        for z in [-4294967295.0, 4294967296.0] {
            let original = [-0.25, 1.5, z];
            let mut vec = original;
            assert_eq!(
                utility_translate_home(&mut vec, &REAL, &RECIP),
                Err(IntegerRange { axis: 3 })
            );
            assert_eq!(vec, original);
        }
    }
}
