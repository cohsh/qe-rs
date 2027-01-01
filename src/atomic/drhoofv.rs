//! QE 7.6 atomic/src/drhoofv.f90. The file names no authors; Quantum
//! ESPRESSO is Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The first-order change of the density for a change of the potential. The
//! point i and the state nu of the original have the indices i-1 and nu-1.
//! The step for one state, which drho0ofvx repeats in the original, is
//! written once, in state_response.

use super::green::green;
use super::int_0_inf_dr::int_0_inf_dr;
use super::ld1inc::{Ld1inc, points};
use crate::constants::e2;
use crate::fortran::stream::Result;
use std::io::Write;

/// The change drho of the density for the change v of the potential.
pub fn drhoofv(
    drho: &mut [Vec<f64>; 2],
    v: &[Vec<f64>; 2],
    ld1: &Ld1inc,
    output: &mut impl Write,
) -> Result<()> {
    let mesh = points(&ld1.grid)?.mesh;
    drho.iter_mut().for_each(|drho| drho.fill(0.0));

    for nu in 0..ld1.nwf {
        let is = ld1.isw[nu] - 1;
        let mut dvy = vec![0.0; mesh];
        for i in 0..mesh {
            dvy[i] = v[is][i] * ld1.psi[nu][0][i];
        }
        state_response(nu, &mut dvy, drho, ld1, output)?;
    }
    //
    Ok(())
}

/// Add the contribution of the state nu to drho. On input dvy is the change
/// of the potential times the wavefunction.
pub(super) fn state_response(
    nu: usize,
    dvy: &mut [f64],
    drho: &mut [Vec<f64>; 2],
    ld1: &Ld1inc,
    output: &mut impl Write,
) -> Result<()> {
    let mesh = points(&ld1.grid)?.mesh;
    let ze2 = -ld1.zed * e2;
    let (is, lam, psi) = (ld1.isw[nu] - 1, ld1.ll[nu], &ld1.psi[nu][0]);
    let (mut dchi, mut wrk) = (vec![0.0; mesh], vec![0.0; mesh]);
    for i in 0..mesh {
        wrk[i] = dvy[i] * psi[i];
    }
    let fac = int_0_inf_dr(&wrk, &ld1.grid, mesh, 2 * lam + 2)?;
    for i in 0..mesh {
        dvy[i] -= fac * psi[i];
    }
    green(
        &mut dchi,
        lam,
        ld1.enl[nu],
        dvy,
        psi,
        &ld1.vpot[is],
        ze2,
        &ld1.grid,
        output,
    )?;
    for i in 0..mesh {
        drho[is][i] += 2.0 * ld1.oc[nu] * psi[i] * dchi[i];
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::ld1inc::tests::{bare_atom, close};
    use super::*;

    /// The change of the density of the states 1s and 2p for a linear
    /// potential v, and the potentials. The state n = l + 1 changes by
    /// (<r**2> - r**2) times itself for the potential 4 z r/n.
    pub fn linear_potential() -> (Ld1inc, [Vec<f64>; 2], [Vec<f64>; 2]) {
        let z = 2.0;
        let ld1 = bare_atom(z, &[(1, 1.0, 1), (2, 0.5, 2)]);
        let r = points(&ld1.grid).unwrap().r.to_vec();
        let v = [1.0, 2.0].map(|n| r.iter().map(|r| 3.0 + 4.0 * z * r / n).collect());
        let mut drho = [vec![0.0; r.len()], vec![0.0; r.len()]];
        for (nu, oc, average) in [(0, 1.0, 3.0), (1, 0.5, 30.0)] {
            for (i, r) in r.iter().enumerate() {
                let psi = ld1.psi[nu][0][i];
                drho[nu][i] = 2.0 * oc * psi * psi * (average / (z * z) - r * r);
            }
        }
        (ld1, v, drho)
    }

    /// The largest deviations from the expected densities.
    pub fn check(drho: &[Vec<f64>; 2], expected: &[Vec<f64>; 2]) {
        for (drho, expected) in drho.iter().zip(expected) {
            close(drho, expected, 1.0e-7);
        }
    }

    #[test]
    fn linear_potentials_change_the_density_of_both_spins() {
        let (ld1, v, expected) = linear_potential();
        let mut drho = [vec![9.0; v[0].len()], vec![9.0; v[0].len()]];
        drhoofv(&mut drho, &v, &ld1, &mut Vec::new()).unwrap();
        check(&drho, &expected);
    }
}
