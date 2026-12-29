// Derived from Quantum ESPRESSO 7.6, Modules/recips.f90.
// Copyright (C) 2001 PWSCF group. GPL-2.0-or-later; see License.
// Reference commit: 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.

//! Direct and reciprocal lattice operations.

use crate::cell::cross_component;

mod rgen;
pub use rgen::{RgenError, rgen};

/// Generate the reciprocal vectors `[b1, b2, b3]` from direct vectors.
///
/// Each argument and returned inner array is one three-component vector. The
/// convention follows QE's `recips`: reciprocal vectors are in units of
/// `2π/a`, so this function does not multiply its result by `2π`.
///
/// The six determinant terms, their order, and the cofactor expressions follow
/// the reference Fortran routine. In particular, the determinant remains signed
/// for left-handed cells. A singular cell is not rejected: division by zero
/// produces IEEE infinities and NaNs, as in the reference without floating-point
/// traps. Floating-point exception flags, trapping modes, and cross-platform NaN
/// payloads are not part of this Rust API's guarantee.
#[must_use]
pub fn recips(a1: [f64; 3], a2: [f64; 3], a3: [f64; 3]) -> [[f64; 3]; 3] {
    let mut den = 0.0;
    let mut i = 0;
    let mut j = 1;
    let mut k = 2;
    let mut s = 1.0;

    // The Fortran GOTO executes the three positive permutations, then the
    // three negative permutations. Keep each multiplication left-associated.
    for _ in 0..2 {
        for _ in 0..3 {
            den += s * a1[i] * a2[j] * a3[k];
            (i, j, k) = (j, k, i);
        }
        (i, j, k) = (1, 0, 2);
        s = -s;
    }

    let (mut b1, mut b2, mut b3) = ([0.0; 3], [0.0; 3], [0.0; 3]);
    (i, j, k) = (0, 1, 2);
    #[allow(
        clippy::needless_range_loop,
        reason = "Keep the reference's interleaved b1/b2/b3 component assignments"
    )]
    for ipol in 0..3 {
        b1[ipol] = cross_component(a2, a3, j, k, false) / den;
        b2[ipol] = cross_component(a3, a1, j, k, false) / den;
        b3[ipol] = cross_component(a1, a2, j, k, false) / den;
        (i, j, k) = (j, k, i);
    }
    [b1, b2, b3]
}
