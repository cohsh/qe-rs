//! QE 7.6 atomic/src/sic_correction.f90, Copyright (C) 2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The self-interaction of one state. The point i and the state n of the
//! original have the indices i-1 and n-1.

use super::ld1inc::{Ld1inc, fatal, orbital_density, points};
use super::vxcgc::{vxc_t, vxcgc};
use crate::constants::{e2, fpi};
use crate::fortran::stream::Result;
use crate::upf::radial_grids::hartree;
use crate::xc::funct::Funct;

/// set up the orbital-dependent selfconsistent potential generated
/// by the n-th wavefunction - for self-interaction correction. vhn1 is the
/// hartree potential, vhn2 the potential with exchange and correlation and
/// egc the exchange and correlation energy density.
pub fn sic_correction(
    n: usize,
    vhn1: &mut [f64],
    vhn2: &mut [f64],
    egc: &mut [f64],
    ld1: &Ld1inc,
    funct: &mut Funct,
) -> Result<()> {
    let grid = points(&ld1.grid)?;
    let (mesh, length) = (grid.mesh, vhn1.len());
    let xc_lib = &mut funct.xc_lib;
    vhn1.fill(0.0);
    vhn2.fill(0.0);
    let gga = xc_lib.xclib_dft_is(b"gradient")?;
    let nspin = ld1.spin_channels();
    //
    //   compute hartree potential with the charge of orbital n
    //
    let mut rhotot = [vec![0.0; length], vec![0.0; length]];
    for i in 0..mesh {
        rhotot[0][i] = orbital_density(&ld1.psi[n], i, ld1.rel == 2);
    }
    hartree(0, 2, mesh as i32, &ld1.grid, &rhotot[0], vhn1).map_err(fatal)?;
    //
    //    add exchange and correlation potential: LDA or LSDA terms
    //
    let (mut rh, mut rhc) = ([0.0; 2], 0.0);
    for i in 0..mesh {
        vhn1[i] *= e2;
        rh[0] = rhotot[0][i] / grid.r2[i] / fpi;
        if ld1.nlcc {
            rhc = ld1.rhoc[i] / grid.r2[i] / fpi;
        }
        let (mut excp, mut vxcp) = (0.0, [0.0; 2]);
        vxc_t(&mut xc_lib.params, ld1.lsd, &rh, rhc, &mut excp, &mut vxcp)?;
        vhn2[i] = vhn1[i] + vxcp[0];
        egc[i] = excp * rhotot[0][i];
    }

    if !gga {
        return Ok(());
    }
    //
    //   add gradient-correction terms to exchange-correlation potential
    //
    let egc0 = egc.to_vec();
    let mut vgc = [vec![0.0; length], vec![0.0; length]];
    vxcgc(
        mesh, nspin, &grid.r, &grid.r2, &rhotot, &ld1.rhoc, &mut vgc, egc, 1, xc_lib,
    )?;
    for i in 0..mesh {
        vhn2[i] += vgc[0][i];
        egc[i] = egc[i] * grid.r2[i] * fpi + egc0[i];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::{bare_atom, functional, repulsion};
    use super::*;
    use crate::constants::pi;

    /// The hartree potential of the first state, its correction and the
    /// energy.
    fn correct(ld1: &Ld1inc, dft: &str) -> [Vec<f64>; 3] {
        let zero = vec![0.0; ld1.rho[0].len()];
        let [mut vhn1, mut vhn2, mut egc] = [zero.clone(), zero.clone(), zero];
        let funct = &mut functional(dft);
        sic_correction(0, &mut vhn1, &mut vhn2, &mut egc, ld1, funct).unwrap();
        [vhn1, vhn2, egc]
    }

    #[test]
    fn one_state_has_its_own_hartree_and_exchange_potential() {
        // One electron with the density z**3 exp(-2 z r)/pi, alone or as
        // the electron with the spin up of a polarized atom.
        let z = 2.0;
        for (states, spins) in [
            (&[(1, 2.0, 1)][..], 1.0),
            (&[(1, 1.0, 1), (1, 1.0, 2)], 2.0),
        ] {
            let ld1 = bare_atom(z, states);
            let [vhn1, vhn2, egc] = correct(&ld1, "SLA-NOC");
            for (i, &r) in points(&ld1.grid).unwrap().r.iter().enumerate() {
                let hartree = repulsion(z, r);
                let rho = z.powi(3) / pi * (-2.0 * z * r).exp();
                let vx = if rho > 1.0e-10 {
                    -2.0 * (3.0 * spins * rho / pi).powf(1.0 / 3.0)
                } else {
                    0.0
                };
                assert!((vhn1[i] - hartree).abs() < 1.0e-8);
                assert!((vhn2[i] - hartree - vx).abs() < 1.0e-8);
                assert!((egc[i] - 0.75 * vx * 4.0 * pi * r * r * rho).abs() < 1.0e-8);
            }
        }
    }

    #[test]
    fn a_gradient_correction_changes_the_energy_and_the_potential() {
        // The two functionals have the same local terms.
        let ld1 = bare_atom(2.0, &[(1, 2.0, 1)]);
        let [_, local, local_energy] = correct(&ld1, "SLA-PW-NOGX-NOGC");
        let [_, vhn2, energy] = correct(&ld1, "PBE");
        let grid = points(&ld1.grid).unwrap();
        let zero = vec![0.0; local.len()];
        let rho = [ld1.psi[0][0].iter().map(|u| u * u).collect(), zero.clone()];
        let (mut vgc, mut egc) = ([zero.clone(), zero.clone()], zero.clone());
        vxcgc(
            grid.mesh,
            1,
            &grid.r,
            &grid.r2,
            &rho,
            &zero,
            &mut vgc,
            &mut egc,
            1,
            &mut functional("PBE").xc_lib,
        )
        .unwrap();
        for i in 0..grid.mesh {
            let (v, e) = (vhn2[i] - local[i], energy[i] - local_energy[i]);
            assert!((v - vgc[0][i]).abs() < 1.0e-12 * vhn2[i].abs().max(1.0));
            assert!((e - egc[i] * grid.r2[i] * fpi).abs() < 1.0e-12);
        }
    }
}
