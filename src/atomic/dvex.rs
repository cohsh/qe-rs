//! QE 7.6 atomic/src/dvex.f90. The file names no authors; Quantum ESPRESSO
//! is Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The exchange operator of the states. The point i and the states mu and nu
//! of the original have the indices i-1, mu-1 and nu-1. The potentials of a
//! pair of states, which add_exchange repeats in the original, are written
//! once, in exchange_potentials.

use super::ld1inc::{Ld1inc, fatal, points};
use crate::constants::e2 as electron_charge_squared;
use crate::fortran::stream::Result;
use crate::upf::radial_grids::hartree;

/// The exchange potential dvy of the state nu, multiplied by its
/// wavefunction.
pub fn dvex(nu: usize, dvy: &mut [f64], ld1: &Ld1inc) -> Result<()> {
    let mesh = points(&ld1.grid)?.mesh;
    let mut wrk = vec![0.0; mesh];
    dvy[..mesh].fill(0.0);

    // iterate over all the KS wavefunctions
    for mu in 0..ld1.nwf {
        //
        // only wfc with the same spin contribute to exchange term
        //
        if ld1.isw[mu] != ld1.isw[nu] {
            continue; // skip to next
        }
        let psi = &ld1.psi[mu][0];
        for i in 0..mesh {
            wrk[i] = psi[i] * ld1.psi[nu][0][i];
        }
        for (fac, wrk1) in exchange_potentials(nu, mu, &wrk, ld1)? {
            for i in 0..mesh {
                dvy[i] += fac * wrk1[i] * psi[i];
            }
        }
    }
    Ok(())
}

/// The factors and the potentials of the product wrk of the wavefunctions nu
/// and mu for all multipoles, and for mu = nu the spurious hartree part.
pub(super) fn exchange_potentials(
    nu: usize,
    mu: usize,
    wrk: &[f64],
    ld1: &Ld1inc,
) -> Result<Vec<(f64, Vec<f64>)>> {
    let mesh = points(&ld1.grid)?.mesh;
    let potential = |k: i32, nst: i32| -> Result<Vec<f64>> {
        let mut vh = vec![0.0; mesh];
        hartree(k, nst, mesh as i32, &ld1.grid, wrk, &mut vh).map_err(fatal)?;
        Ok(vh)
    };
    let l1 = ld1.ll[nu];
    let half = 2.0 * f64::from(l1) + 1.0;
    let mut ocs = ld1.oc[mu] * (0.5 * ld1.nspin as f64);
    let mut doc = 0.0;
    if mu == nu {
        if l1 != 0 && ocs > 0.0 {
            let i = ocs.trunc();
            doc = (i * (2.0 * ocs - i - 1.0) / (half - 1.0) - ocs * ocs / half) * half / ocs;
        }
        ocs += doc;
    }
    //
    let l2 = ld1.ll[mu];
    let l0 = (l1 - l2).abs();
    let mut potentials = Vec::new();
    for l3 in l0..=l1 + l2 {
        let sss = ld1.sl3[l1 as usize][l2 as usize][l3 as usize];
        if sss.abs() > 1.0e-10 {
            // call the hartree utility function
            // from radial_grids
            let fac = -electron_charge_squared * ocs * sss / 2.0;
            potentials.push((fac, potential(l3, l1 + l2 + 2)?));
        }
    }
    //- spurious hartree part
    if mu == nu {
        let fac = doc * electron_charge_squared;
        potentials.push((fac, potential(0, 2)?));
    }
    Ok(potentials)
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::{bare_atom, close, repulsion};
    use super::*;
    use crate::precision::square;

    fn exchange(ld1: &Ld1inc, nu: usize) -> Vec<f64> {
        let mesh = points(&ld1.grid).unwrap().mesh;
        let mut dvy = vec![9.0; mesh];
        dvex(nu, &mut dvy, ld1).unwrap();
        dvy
    }

    #[test]
    fn the_exchange_of_one_electron_cancels_its_hartree_potential() {
        let z = 3.0;
        // The potentials (in Ry) of the densities u**2 of 1s and 2p with
        // x = z r, times the wavefunctions.
        let ld1 = bare_atom(z, &[(1, 1.0, 1), (2, 1.0, 2)]);
        let r = points(&ld1.grid).unwrap().r.to_vec();
        let potential = |nu: usize, r: f64| {
            if nu == 0 {
                return repulsion(z, r);
            }
            let x = z * r;
            2.0 / r * (1.0 - (-x).exp() * (1.0 + x * (0.75 + x * (0.25 + x / 24.0))))
        };
        for nu in [0, 1] {
            let expected: Vec<_> = r
                .iter()
                .zip(&ld1.psi[nu][0])
                .map(|(&r, psi)| -potential(nu, r) * psi)
                .collect();
            close(&exchange(&ld1, nu), &expected, 1.0e-9);
        }
        // A closed s shell without spin polarization is the same.
        let closed = bare_atom(z, &[(1, 2.0, 1)]);
        close(&exchange(&closed, 0), &exchange(&ld1, 0), 1.0e-9);
    }

    #[test]
    fn a_closed_p_shell_has_two_multipoles() {
        // 3 electrons per spin times sl3(1,1,l), 2/3 and 4/15.
        let ld1 = bare_atom(3.0, &[(2, 6.0, 1)]);
        let psi = &ld1.psi[0][0];
        let mesh = points(&ld1.grid).unwrap().mesh;
        let density: Vec<_> = psi[..mesh].iter().map(|&psi| square(psi)).collect();
        let vh = [0, 2].map(|k| {
            let mut vh = vec![0.0; mesh];
            hartree(k, 4, mesh as i32, &ld1.grid, &density, &mut vh).unwrap();
            vh
        });
        let expected: Vec<_> = (0..mesh)
            .map(|i| -(2.0 * vh[0][i] + 0.8 * vh[1][i]) * psi[i])
            .collect();
        close(&exchange(&ld1, 0), &expected, 1.0e-9);
    }

    #[test]
    fn states_with_other_spins_do_not_contribute() {
        let alone = bare_atom(3.0, &[(1, 1.0, 1)]);
        let pair = bare_atom(3.0, &[(1, 1.0, 1), (1, 1.0, 2)]);
        // One electron counts as one half without spin polarization.
        let half: Vec<_> = exchange(&pair, 0).iter().map(|y| 0.5 * y).collect();
        close(&exchange(&alone, 0), &half, 1.0e-9);
    }
}
