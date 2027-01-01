//! QE 7.6 atomic/src/add_exchange.f90. The file names no authors; Quantum
//! ESPRESSO is Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The exact exchange energy. The point i and the states mu and nu of the
//! original have the indices i-1, mu-1 and nu-1. The table of eigenvalues
//! that only a debugging build of the original prints is not included.

use super::dvex::exchange_potentials;
use super::int_0_inf_dr::int_0_inf_dr;
use super::ld1inc::{Ld1inc, points};
use crate::fortran::stream::Result;

/// Add the exchange energy of the states to energy. The shift enzero of the
/// eigenvalues for each spin is that of its last occupied state: the
/// difference between the averages of vx and of the exchange operator.
pub fn add_exchange(energy: &mut f64, ld1: &mut Ld1inc) -> Result<()> {
    let mesh = points(&ld1.grid)?.mesh;
    let (mut wrk, mut wrk1) = (vec![0.0; mesh], vec![0.0; mesh]);
    //
    let mut ex_hf = 0.0;
    for nu in 0..ld1.nwf {
        let is = ld1.isw[nu];
        let l1 = ld1.ll[nu];
        let mut sxc = 0.0;
        for mu in 0..ld1.nwf {
            //
            // only wfc with the same spin contribute to exchange term
            //
            if ld1.isw[mu] != is {
                continue;
            }
            for i in 0..mesh {
                wrk[i] = ld1.psi[mu][0][i] * ld1.psi[nu][0][i];
                wrk1[i] = 0.0;
            }
            for (fac, wrk2) in exchange_potentials(nu, mu, &wrk, ld1)? {
                for i in 0..mesh {
                    wrk1[i] += fac * wrk2[i] * wrk[i];
                }
            }
            //
            let nst = 2 * l1.min(ld1.ll[mu]) + 2;
            sxc += int_0_inf_dr(&wrk1, &ld1.grid, mesh, nst)?;
        }
        //
        for i in 0..mesh {
            wrk1[i] = ld1.vx[is - 1][i] * ld1.psi[nu][0][i] * ld1.psi[nu][0][i];
        }
        let sxc1 = int_0_inf_dr(&wrk1, &ld1.grid, mesh, 2 * l1 + 2)?;
        ex_hf += 0.5 * ld1.oc[nu] * sxc;
        let enzhf = sxc1 - sxc;
        if ld1.oc[nu] > 0.0 {
            ld1.enzero[is - 1] = enzhf;
        }
    }

    *energy += ex_hf;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::bare_atom;
    use super::*;

    #[test]
    fn the_exchange_energy_is_that_of_the_slater_integrals() {
        // The integrals F0(1s,1s) = 5 z/8 and F0(2p,2p) = 93 z/512 (in Ha).
        // A closed s shell and one p electron cancel the interaction of the
        // electrons with themselves.
        let z = 3.0;
        for (state, integral) in [((1, 2.0, 1), 5.0 / 8.0), ((2, 1.0, 1), 93.0 / 512.0)] {
            // The second spin has a state without electrons.
            let polarized = state.0 == 2;
            let empty = (1, 0.0, 2);
            let states = [state, empty];
            let mut ld1 = bare_atom(z, &states[..if polarized { 2 } else { 1 }]);
            ld1.vx[0].fill(-0.25);
            let mut energy = 0.5;
            add_exchange(&mut energy, &mut ld1).unwrap();
            let average = -2.0 * integral * z;
            let electrons = state.1;
            assert!((energy - 0.5 - 0.5 * electrons * average).abs() < 1.0e-9);
            // The average of the constant potential is -0.25.
            assert!((ld1.enzero[0] - (-0.25 - average)).abs() < 1.0e-9);
            assert_eq!(ld1.enzero[1], 0.0);
        }
    }
}
