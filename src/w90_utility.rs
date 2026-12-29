//! Coordinate routines from Wannier90 `src/utility.F90` at
//! `1d6b187374a2d50b509e5e79e2cab01a79ff7ce1`.
//! Copyright (c) 1996-2020 The Wannier90 Developer Group and individual
//! contributors. GPL-2.0-or-later. Rust translation, 2026-12-29.
//!
//! Each row stores one lattice vector. Reciprocal vectors include 2π.

use crate::cell::{cartesian_component, dot};
use crate::constants::tpi as twopi;
use crate::fortran::integer_conversion;

/// Lattice vectors, stored by row.
pub type Lattice = [[f64; 3]; 3];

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

    const REAL: [[f64; 3]; 3] = [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
    const RECIP: [[f64; 3]; 3] = [
        [twopi, 0.0, 0.0],
        [-twopi, twopi, 0.0],
        [0.0, 0.0, twopi / 2.0],
    ];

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
