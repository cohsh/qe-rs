//! QE 7.6 atomic/src/new_potential.f90, Copyright (C) 2004-2010 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The potential of a density. The point i of the original has the index
//! i-1, and the spin is an index, too. The arguments mesh, grid, vxt, lsd,
//! latt, enne and vh of the original are variables of the module ld1inc in
//! every call. They come with ld1.

use super::dfx_new::dfx_new;
use super::dvex::dvex;
use super::kli::compute_kli_potential;
use super::ld1inc::{Ld1inc, fatal, points};
use super::vxcgc::{vxc_t, vxcgc};
use crate::constants::{e2, fpi};
use crate::fortran::extent;
use crate::fortran::stream::Result;
use crate::upf::radial_grids::{hartree, ndmx};
use crate::xc::funct::Funct;
use std::io::Write;

/// SCF and the C6 response use the all-electron density without a core correction.
/// Restore the input array even if the potential calculation fails.
pub(super) fn all_electron_potential(
    rhoc1: &[f64],
    vnew: &mut [Vec<f64>; 2],
    iflag: i32,
    ld1: &mut Ld1inc,
    funct: &mut Funct,
    output: &mut impl Write,
) -> Result<()> {
    let rho = std::mem::take(&mut ld1.rho);
    let result = new_potential(ld1.zed, false, rhoc1, &rho, vnew, iflag, ld1, funct, output);
    ld1.rho = rho;
    result
}

/// set up the selfconsistent atomic potential vnew from the density rho and
/// the KS wavefunctions
pub fn new_potential(
    zed: f64,
    nlcc: bool,
    rhoc: &[f64],
    rho: &[Vec<f64>; 2],
    vnew: &mut [Vec<f64>; 2],
    iflag: i32,
    ld1: &mut Ld1inc,
    funct: &mut Funct,
    output: &mut impl Write,
) -> Result<()> {
    let grid = points(&ld1.grid)?;
    let mesh = grid.mesh;
    let iexch = funct.native_exchange()?;
    let oep = iexch == Some(4);
    let kli_ = iexch == Some(10);

    let xc_lib = &mut funct.xc_lib;
    let gga = xc_lib.xclib_dft_is(b"gradient")?;
    let meta = xc_lib.xclib_dft_is(b"meta")?;

    let nspin = ld1.spin_channels();
    //
    //   compute hartree potential with the total charge
    //
    // get total density
    let mut rhotot = rho[0].clone();
    if ld1.lsd == 1 {
        for (rhotot, rho) in rhotot.iter_mut().zip(&rho[1]) {
            *rhotot += rho;
        }
    }

    hartree(0, 2, mesh as i32, &ld1.grid, &rhotot, &mut ld1.vh).map_err(fatal)?;
    //
    // add exchange and correlation potential: LDA or LSDA only
    //
    let (mut rh, mut rhc) = ([0.0; 2], 0.0);
    for i in 0..mesh {
        ld1.vh[i] *= e2;
        for is in 0..nspin {
            rh[is] = rho[is][i] / grid.r2[i] / fpi;
        }
        if nlcc {
            rhc = rhoc[i] / grid.r2[i] / fpi;
        }
        let (mut excp, mut vxcp) = (0.0, [0.0; 2]);
        if meta {
            //
            // Workaround: the meta-GGA XC functional already contains the LDA part
            //
            writeln!(output, " meta gga")?;
        } else {
            vxc_t(&mut xc_lib.params, ld1.lsd, &rh, rhc, &mut excp, &mut vxcp)?;
        }
        ld1.exc[i] = excp;

        for is in 0..nspin {
            ld1.vxc[is][i] = vxcp[is];
            vnew[is][i] = -zed * e2 / grid.r[i] + ld1.vxt[i] + ld1.vh[i] + vxcp[is];
        }
    }
    //
    // add exchange and correlation potential: GGA only
    //
    if gga {
        let radial = || vec![0.0; extent(ndmx)];
        let (mut vgc, mut egc) = ([radial(), radial()], radial());
        vxcgc(
            mesh, nspin, &grid.r, &grid.r2, rho, rhoc, &mut vgc, &mut egc, iflag, xc_lib,
        )?;
        for is in 0..nspin {
            for i in 0..mesh {
                ld1.vxc[is][i] += vgc[is][i];
                vnew[is][i] += vgc[is][i];
                ld1.excgga[i] = egc[i] * fpi * grid.r2[i];
            }
        }
    } else {
        ld1.excgga.fill(0.0);
    }
    //
    // add OEP exchange
    //
    if oep || kli_ {
        let mut vx = std::mem::take(&mut ld1.vx);
        if oep {
            let mut dchi0 = vec![vec![0.0; mesh]; ld1.nwf];
            for (nu, dchi0) in dchi0.iter_mut().enumerate() {
                dvex(nu, dchi0, ld1)?;
            }

            dfx_new(&dchi0, &mut vx, rho, ld1, output)?;
        } else {
            let mut average_kli_potential = ld1.average_kli_potential;
            compute_kli_potential(&mut vx, rho, ld1, &mut average_kli_potential, output)?;
            ld1.average_kli_potential = average_kli_potential;
        }
        // vx contains the oep term
        // ADD OEP VX
        for is in 0..nspin {
            for (vnew, vx) in vnew[is].iter_mut().zip(&vx[is]) {
                *vnew += vx;
            }
        }
        ld1.vx = vx;
    }
    //
    // latter correction
    //
    if ld1.latt != 0 {
        for is in 0..nspin {
            for i in 0..mesh {
                vnew[is][i] = vnew[is][i].min(-e2 * (zed - ld1.enne + 1.0) / grid.r[i]);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::ld1inc::tests::{bare_atom, functional, repulsion};
    use super::*;
    use crate::constants::pi;

    pub const Z: f64 = 2.0;

    /// A bare atom with the charge Z and the potential of its density.
    pub fn potential(
        dft: &str,
        states: &[(i32, f64, usize)],
        latt: i32,
    ) -> (Ld1inc, [Vec<f64>; 2]) {
        let mut ld1 = bare_atom(Z, states);
        ld1.latt = latt;
        let mut funct = functional(dft);
        if dft == "OEP" {
            funct.xc_lib.start_exx().unwrap();
        }
        let zero = vec![0.0; ld1.rho[0].len()];
        let mut vnew = [zero.clone(), zero.clone()];
        let output = &mut Vec::new();
        all_electron_potential(&zero, &mut vnew, 1, &mut ld1, &mut funct, output).unwrap();
        (ld1, vnew)
    }

    /// The hartree potential of one electron in the state 1s.
    fn hartree_1s(r: f64) -> f64 {
        repulsion(Z, r)
    }

    /// The exchange potential of two electrons in this state, which is zero
    /// for densities below 1.e-10.
    fn slater(r: f64) -> f64 {
        let rho = 2.0 * Z.powi(3) / pi * (-2.0 * Z * r).exp();
        if rho > 1.0e-10 {
            -2.0 * (3.0 * rho / pi).powf(1.0 / 3.0)
        } else {
            0.0
        }
    }

    fn check(ld1: &Ld1inc, found: &[f64], expected: impl Fn(f64) -> f64) {
        for (&r, found) in points(&ld1.grid).unwrap().r.iter().zip(found) {
            assert!((found - expected(r)).abs() < 1.0e-8, "{r}");
        }
    }

    #[test]
    fn local_exchange_is_added_to_the_electrostatic_potential() {
        for states in [&[(1, 2.0, 1)][..], &[(1, 1.0, 1), (1, 1.0, 2)]] {
            let (ld1, vnew) = potential("SLA-NOC", states, 0);
            let total = |r: f64| -2.0 * Z / r + 2.0 * hartree_1s(r) + slater(r);
            check(&ld1, &ld1.vh, |r| 2.0 * hartree_1s(r));
            check(&ld1, &ld1.exc, |r| 0.75 * slater(r));
            for is in 0..ld1.nspin {
                check(&ld1, &ld1.vxc[is], slater);
                check(&ld1, &vnew[is], total);
            }
            // The potential of a neutral atom is below that of an ion.
            let (ld1, vnew) = potential("SLA-NOC", states, 1);
            check(&ld1, &vnew[0], |r| total(r).min(-2.0 / r));
        }
    }

    #[test]
    fn a_gradient_correction_is_part_of_vxc() {
        let (ld1, vnew) = potential("PBE", &[(1, 2.0, 1)], 0);
        let rest: Vec<_> = vnew[0]
            .iter()
            .zip(&ld1.vxc[0])
            .map(|(v, x)| v - x)
            .collect();
        check(&ld1, &rest, |r| -2.0 * Z / r + 2.0 * hartree_1s(r));
        assert!(ld1.excgga[800] != 0.0);
    }

    #[test]
    fn exact_exchange_cancels_the_interaction_of_an_electron_with_itself() {
        for dft in ["OEP", "KLI"] {
            let (ld1, vnew) = potential(dft, &[(1, 2.0, 1)], 0);
            check(&ld1, &vnew[0], |r| -2.0 * Z / r + hartree_1s(r));
            check(&ld1, &ld1.vx[0], |r| -hartree_1s(r));
        }
    }
}
