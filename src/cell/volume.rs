// Derived from Quantum ESPRESSO 7.6, Modules/volume.f90.
// Copyright (C) 2017 Quantum ESPRESSO Foundation. GPL-2.0-or-later; see License.
// Reference commit: 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.

use super::cross_component;
use crate::diagnostics::InfoMessage;

/// Cell volume and the reference routine's ordered informational diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct VolumeOutput {
    pub omega: f64,
    pub messages: Vec<InfoMessage>,
}

/// Compute QE's cell volume for vector-major lattice vectors in `alat` units.
///
/// A negative determinant is made positive before multiplication by `alat³`.
/// Consequently a negative `alat` can still yield a negative final volume.
/// Informational messages preserve QE's routine names, text, and order; their
/// printing and MPI presentation are not integrated here. NaNs retain the
/// original ordered-comparison behavior and are not treated as input errors.
#[must_use]
pub fn volume(alat: f64, vectors: [[f64; 3]; 3]) -> VolumeOutput {
    let [a1, a2, a3] = vectors;
    let mut omega = a1[0] * cross_component(a2, a3, 1, 2, false)
        - a1[1] * cross_component(a2, a3, 0, 2, false)
        + a1[2] * cross_component(a2, a3, 0, 1, false);
    let mut messages = Vec::new();
    if omega < 0.0 {
        messages.push(InfoMessage {
            routine: "volume",
            message: "axis vectors are left-handed",
        });
        omega = omega.abs();
    }
    if alat < 1.0 {
        messages.push(InfoMessage {
            routine: "volume",
            message: "strange lattice parameter",
        });
    }
    omega *= alat * alat * alat;
    VolumeOutput { omega, messages }
}
