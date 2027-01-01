//! QE 7.6 atomic/src/kin_e_density.f90. The file names no authors; Quantum
//! ESPRESSO is Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The kinetic energy density of the states. The point i and the state n of
//! the original have the indices i-1 and n-1. The dimension ndm of the
//! arrays is not an argument.

use super::lschps::derV;
use crate::constants::fpi;
use crate::precision::square;

/// calculate the (spherical) kinetic energy density of the two spins,
/// `tau = sum_nwf 0.5*|nabla phi|^2`, in spherical coordinates
/// `0.5*sum_nwf occ(nwf)/4pi*{[d(chi/r)/dr]^2 + (chi/r)^2*ll*(ll+1)/r^2}`.
pub fn kin_e_density(
    mesh: usize,
    nwf: usize,
    ll: &[i32],
    oc: &[f64],
    chi: &[[Vec<f64>; 2]],
    r: &[f64],
    r2: &[f64],
    dx: f64,
    tau: &mut [Vec<f64>; 2],
) {
    const fourpi: f64 = fpi;
    let mut dchi = vec![0.0; mesh];
    //
    for tau in &mut *tau {
        tau.fill(0.0);
    }
    //
    for n in 0..nwf {
        let half = f64::from(2 * ll[n] + 1);
        let nll = f64::from(ll[n] * (ll[n] + 1));
        let chi = &chi[n][0];
        deriv5pt(mesh, dx, r, chi, &mut dchi);
        let (ocup, ocdn) = if oc[n] <= half {
            (oc[n], 0.0)
        } else {
            (half, oc[n] - half)
        };
        //
        for i in 0..mesh {
            //     kinetic energy density
            let temp = square(dchi[i] - chi[i] / r[i]) + square(chi[i]) / r2[i] * nll;
            tau[0][i] += ocup * temp;
            tau[1][i] += ocdn * temp;
        }
    }
    //
    for i in 0..mesh {
        for tau in &mut *tau {
            tau[i] = tau[i] / fourpi * 0.5 / r2[i];
        }
    }
}

/// numerical derivative using 5-point formula - error: O(dx^5)
/// Assumes a logarithmic grid  r_i = r_0 exp((i-1)dx)
/// output:  dv = dv/dr = (1/r) dv/dx
///
/// The numerators and denominators are one half of those in derV, so that
/// the quotients are the same.
pub fn deriv5pt(mesh: usize, dx: f64, r: &[f64], v: &[f64], dv: &mut [f64]) {
    derV(mesh, dx, r, v, dv);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomic::ld1inc::{points, tests::coulomb_grid};
    use crate::constants::pi;

    #[test]
    fn the_hydrogen_atom_has_the_kinetic_energy_density_of_its_exponential() {
        let grid = coulomb_grid(1.0);
        let grid = points(&grid).unwrap();
        let u: Vec<_> = grid.r.iter().map(|r| 2.0 * r * (-r).exp()).collect();
        let p: Vec<_> = grid.r.iter().map(|r| r * r * (-r).exp()).collect();
        let states = [[u, vec![]], [p, vec![]]];
        let mut tau = [vec![1.0; grid.mesh], vec![1.0; grid.mesh]];
        // Two electrons in 1s, one of them with the spin down.
        kin_e_density(
            grid.mesh,
            1,
            &[0, 1],
            &[2.0, 1.0],
            &states,
            &grid.r,
            &grid.r2,
            grid.dx,
            &mut tau,
        );
        for i in (2..900).step_by(100) {
            let exact = (-2.0 * grid.r[i]).exp() / (2.0 * pi);
            assert!((tau[0][i] / exact - 1.0).abs() < 1.0e-6);
            assert_eq!(tau[0][i], tau[1][i]);
        }
        // One electron with u = r**2 exp(-r) and l = 1.
        kin_e_density(
            grid.mesh,
            1,
            &[1],
            &[1.0],
            &states[1..],
            &grid.r,
            &grid.r2,
            grid.dx,
            &mut tau,
        );
        for i in (2..900).step_by(100) {
            let r = grid.r[i];
            let exact = ((1.0 - r) * (1.0 - r) + 2.0) * (-2.0 * r).exp() / (8.0 * pi);
            assert!((tau[0][i] / exact - 1.0).abs() < 1.0e-6);
            assert_eq!(tau[1][i], 0.0);
        }
    }
}
