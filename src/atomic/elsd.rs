//! QE 7.6 atomic/src/elsd.f90, Copyright (C) 2004-2010 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The total energy. The point i, the spin and the state n of the original
//! have the indices i-1, is-1 and n-1. The arguments of the original are
//! variables of the module ld1inc in its only call. They come with ld1.

use super::add_exchange::add_exchange;
use super::int_0_inf_dr::int_0_inf_dr;
use super::ld1inc::{Ld1inc, points};
use crate::constants::fpi;
use crate::fortran::stream::Result;
use crate::xc::funct::Funct;

/// atomic total energy in the local-spin-density scheme
/// atomic pseudopotentials with nonlinear core correction are allowed
/// Gradient correction by A. Dal Corso (1993).
pub fn elsd(ld1: &mut Ld1inc, funct: &mut Funct) -> Result<()> {
    if ld1.noscf {
        return Ok(());
    }
    let iexch = funct.native_exchange()?;
    let oep = iexch == Some(4);
    let kli = iexch == Some(10);

    let meta = funct.xc_lib.xclib_dft_is(b"meta")?;

    let grid = points(&ld1.grid)?;
    let (mesh, nspin) = (grid.mesh, ld1.nspin);
    let radial = || vec![0.0; mesh];
    let (mut f1, mut f2, mut f3) = (radial(), radial(), radial());
    let (mut f4, mut f5) = (radial(), radial());

    for i in 0..mesh {
        let rho = [ld1.rho[0][i], ld1.rho[1][i]];
        let mut rhotot = rho[0];
        if nspin == 2 {
            rhotot += rho[1];
        }
        //
        //   The integral for the energy due to the interaction with nuclei
        //
        f1[i] = -2.0 * ld1.zed / grid.r[i] * rhotot;
        //
        //   The integral for the Hartree energy
        //
        f2[i] = ld1.vh[i] * rhotot;
        //
        //   The integral for the exchange and correlation energy
        //
        f3[i] = ld1.exc[i] * rhotot + ld1.excgga[i];
        //
        //   The integral for the interaction with an external potential
        //
        f4[i] = ld1.vxt[i] * rhotot;
        //
        //   The integral to be subtracted to the sum of the eigenvalues to
        //   get the kinetic energy
        //
        f5[i] = -ld1.vxc[0][i] * rho[0] - f1[i] - f2[i] - f4[i];
        if nspin == 2 {
            f5[i] -= ld1.vxc[1][i] * rho[1];
        }

        if oep || kli {
            for is in 0..nspin {
                f5[i] -= ld1.vx[is][i] * rho[is];
            }
        }

        if meta {
            for is in 0..nspin {
                f5[i] -= ld1.vtau[i] * ld1.tau[is][i] * fpi * grid.r2[i];
            }
        }
    }
    drop(grid);
    //
    //  Now compute the integrals
    //
    ld1.encl = int_0_inf_dr(&f1, &ld1.grid, mesh, 1)?;
    ld1.ehrt = 0.5 * int_0_inf_dr(&f2, &ld1.grid, mesh, 2)?;
    ld1.ecxc = int_0_inf_dr(&f3, &ld1.grid, mesh, 2)?;
    ld1.evxt = int_0_inf_dr(&f4, &ld1.grid, mesh, 2)?;
    //
    //  The kinetic energy is the sum of the eigenvalues plus the f5 integral
    //
    ld1.ekin = int_0_inf_dr(&f5, &ld1.grid, mesh, 1)?;
    for n in 0..ld1.nwf {
        if ld1.oc[n] > 0.0 {
            ld1.ekin += ld1.oc[n] * ld1.enl[n];
        }
    }

    if oep || kli {
        let mut ecxc = ld1.ecxc;
        add_exchange(&mut ecxc, ld1)?;
        ld1.ecxc = ecxc;
    }

    ld1.etot = ld1.ekin + ld1.encl + ld1.ehrt + ld1.ecxc + ld1.evxt;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::{bare_atom, functional};
    use super::super::new_potential::tests::{Z, potential};
    use super::*;

    #[test]
    fn hydrogenic_states_have_the_energies_of_the_first_order() {
        // Two electrons in the state 1s of the charge z have the kinetic
        // energy 2 z**2, -4 z**2 with the nucleus and 2 * 5 z/4 of the
        // hartree potential of all electrons. Exact exchange cancels one
        // half of the last term.
        let z = Z;
        for dft in ["SLA-NOC", "KLI"] {
            let (mut ld1, vnew) = potential(dft, &[(1, 2.0, 1)], 0);
            // The eigenvalue is the average of the hamiltonian.
            let r = points(&ld1.grid).unwrap().r.to_vec();
            let added: Vec<_> = (0..r.len())
                .map(|i| (vnew[0][i] + 2.0 * z / r[i]) * ld1.rho[0][i] / 2.0)
                .collect();
            ld1.enl[0] = -z * z + int_0_inf_dr(&added, &ld1.grid, r.len(), 2).unwrap();
            elsd(&mut ld1, &mut functional(dft)).unwrap();
            assert!((ld1.ekin - 2.0 * z * z).abs() < 1.0e-7, "{}", ld1.ekin);
            assert!((ld1.encl + 4.0 * z * z).abs() < 1.0e-7);
            assert!((ld1.ehrt - 2.5 * z).abs() < 1.0e-7);
            assert_eq!(ld1.evxt, 0.0);
            if dft == "KLI" {
                assert!((ld1.ecxc + 1.25 * z).abs() < 1.0e-7);
            }
            assert_eq!(ld1.etot, ld1.ekin + ld1.encl + ld1.ehrt + ld1.ecxc);
        }
    }

    #[test]
    fn a_hydrogenic_atom_without_a_density_has_no_energies() {
        let mut ld1 = bare_atom(1.0, &[(1, 1.0, 1)]);
        (ld1.noscf, ld1.etot) = (true, 7.0);
        elsd(&mut ld1, &mut Funct::default()).unwrap();
        assert_eq!((ld1.etot, ld1.ekin), (7.0, 0.0));
    }
}
