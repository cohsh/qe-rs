//! QE 7.6 atomic/src/scf.f90, Copyright (C) 2004i-2010 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The self-consistent solution for all states. The point i and the state n
//! of the original have the indices i-1 and n-1.

use super::ascheq::ascheq;
use super::dirsol::dirsol;
use super::dmixp::{Saved, dmixp};
use super::kin_e_density::kin_e_density;
use super::ld1inc::{Ld1inc, orbital_density, points};
use super::lschps::{lschps, lschps_meta};
use super::new_potential::all_electron_potential;
use super::sic_correction::sic_correction;
use super::vpack::vpack;
use crate::cell::write_info;
use crate::constants::e2;
use crate::diagnostics::{InfoMessage, QeError};
use crate::fortran::extent;
use crate::fortran::stream::Result;
use crate::upf::radial_grids::ndmx;
use crate::xc::funct::Funct;
use std::io::Write;

/// this routine performs the atomic self-consistent procedure
/// self-interaction-correction allowed
pub fn scf(ic: i32, ld1: &mut Ld1inc, funct: &mut Funct, output: &mut impl Write) -> Result<()> {
    const maxter: i32 = 200;
    const thresh: f64 = 1.0e-10;
    let warning = |message| InfoMessage {
        routine: "scf",
        message,
    };
    //
    let mesh = points(&ld1.grid)?.mesh;
    let meta = funct.xc_lib.xclib_dft_is(b"meta")?;
    let ze2 = -ld1.zed * e2;
    let rhoc1 = vec![0.0; extent(ndmx)];
    let (mut conv, mut nin) = (false, 0);
    // The potentials for the mixing, and its older iterations.
    let (mut vout, mut vin, mut saved) = (Vec::new(), Vec::new(), Saved::default());
    if !ld1.frozen_core || ic == 1 {
        for psi in ld1.psi.iter_mut().flatten() {
            psi.fill(0.0);
        }
    }
    ld1.iter = 0;
    loop {
        ld1.iter += 1;
        if ld1.iter > maxter {
            break;
        }
        let mut nerr = 0;
        let mut vnew = ld1.vpot.clone();
        let vtaunew = ld1.vtau.clone();
        for n in 0..ld1.nwf {
            if ld1.oc[n] >= 0.0 {
                if ic == 1 || !ld1.frozen_core || !ld1.core_state[n] {
                    let is = ld1.isw[n] - 1;
                    if ld1.isic != 0 && ld1.iter > 1 {
                        for (i, vnew) in vnew[is].iter_mut().enumerate() {
                            *vnew = ld1.vpot[is][i] - ld1.vsic[n][i];
                        }
                    }
                    let (nn, ll, enl) = (ld1.nn[n], ld1.ll[n], &mut ld1.enl[n]);
                    let (vnew, psi, grid) = (&vnew[is], &mut ld1.psi[n], &ld1.grid);
                    let (zed, cau_fact) = (ld1.zed, ld1.cau_fact);
                    let mut nstop = if meta && matches!(ld1.rel, 0 | 1) {
                        // Modes 2 and 1 are nonrelativistic and scalar relativistic.
                        let mode = if ld1.rel == 0 { 2 } else { 1 };
                        lschps_meta(
                            mode,
                            zed,
                            thresh,
                            grid,
                            &mut nin,
                            nn,
                            ll,
                            enl,
                            (vnew, &vtaunew),
                            &mut psi[0],
                            cau_fact,
                        )?
                    } else if ld1.rel == 0 {
                        let y = &mut psi[0][..mesh];
                        ascheq(nn, ll, enl, mesh, grid, vnew, ze2, thresh, y)?
                    } else if ld1.rel == 1 {
                        lschps(
                            1,
                            zed,
                            thresh,
                            grid,
                            &mut nin,
                            nn,
                            ll,
                            enl,
                            vnew,
                            &mut psi[0],
                            cau_fact,
                        )?
                    } else if ld1.rel == 2 {
                        dirsol(
                            mesh, nn, ll, ld1.jj[n], enl, thresh, grid, psi, vnew, cau_fact, zed,
                            output,
                        )?
                    } else {
                        return Err(QeError {
                            routine: "scf",
                            message: "relativistic not programmed",
                            code: 1,
                        }
                        .into());
                    };
                    if ld1.rel == 1 && nstop > 0 && ld1.oc[n] < 1.0e-10 {
                        nstop = 0;
                    }
                    nerr += nstop;
                }
            } else {
                ld1.enl[n] = 0.0;
                ld1.psi[n].iter_mut().for_each(|psi| psi.fill(0.0));
            }
        }

        if ld1.noscf {
            ld1.rho.iter_mut().for_each(|rho| rho.fill(0.0));
            conv = true;
            ld1.eps0 = 0.0;
        } else {
            charge_density(mesh, ld1);
            //
            // calculate kinetc energy density (spherical approximation)
            //
            if meta {
                let grid = points(&ld1.grid)?;
                kin_e_density(
                    mesh,
                    ld1.nwf,
                    &ld1.ll,
                    &ld1.oc,
                    &ld1.psi,
                    &grid.r,
                    &grid.r2,
                    grid.dx,
                    &mut ld1.tau,
                );
            }
            //
            // calculate new potential
            //
            all_electron_potential(&rhoc1, &mut vnew, 1, ld1, funct, output)?;
            //
            // calculate SIC correction potential (if present)
            //
            let beta = ld1.beta;
            if ld1.isic != 0 {
                let mut vhn1 = std::mem::take(&mut ld1.vhn1);
                let mut vsicnew = std::mem::take(&mut ld1.vsicnew);
                let mut egc = std::mem::take(&mut ld1.egc);
                for n in 0..ld1.nwf {
                    if ld1.oc[n] >= 0.0 {
                        sic_correction(n, &mut vhn1, &mut vsicnew, &mut egc, ld1, funct)?;
                        //
                        // use simple mixing for SIC correction
                        //
                        for (vsic, vsicnew) in ld1.vsic[n].iter_mut().zip(&vsicnew) {
                            *vsic = (1.0 - beta) * *vsic + beta * vsicnew;
                        }
                    }
                }
                (ld1.vhn1, ld1.vsicnew, ld1.egc) = (vhn1, vsicnew, egc);
            }
            //
            // mix old and new potential
            //
            let id = if ld1.isic != 0 && ld1.relpert { 1 } else { 3 };
            //
            let nspin = ld1.nspin;
            vpack(mesh, nspin, &mut vnew, &mut vout, 1)?;
            vpack(mesh, nspin, &mut ld1.vpot, &mut vin, 1)?;
            dmixp(
                mesh * nspin,
                &mut vout,
                &mut vin,
                beta,
                ld1.tr2,
                ld1.iter,
                id,
                &mut ld1.eps0,
                &mut conv,
                maxter,
                &mut saved,
                output,
            )?;
            vpack(mesh, nspin, &mut vnew, &mut vout, -1)?;
            vpack(mesh, nspin, &mut ld1.vpot, &mut vin, -1)?;
            //
            // mix old and new metaGGA potential - use simple mixing
            //
            if meta {
                for (vtau, vtaunew) in ld1.vtau.iter_mut().zip(&vtaunew) {
                    *vtau = (1.0 - beta) * vtaunew + beta * *vtau;
                }
            }
        }
        //
        if conv {
            if nerr != 0 {
                write_info(
                    output,
                    warning("warning: at least one error in KS equations"),
                )?;
            }
            break; // exit cycle
        }
    }
    if !conv {
        write_info(output, warning("warning: convergence not achieved"))?;
    }
    Ok(())
}

/// calculate charge density (spherical approximation)
///
/// The density rho of all states is zero beyond the first mesh points.
pub(super) fn charge_density(mesh: usize, ld1: &mut Ld1inc) {
    ld1.rho.iter_mut().for_each(|rho| rho.fill(0.0));
    for n in 0..ld1.nwf {
        let rho = &mut ld1.rho[ld1.isw[n] - 1];
        for i in 0..mesh {
            rho[i] += ld1.oc[n] * orbital_density(&ld1.psi[n], i, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::{bare_atom, functional};
    use super::*;
    use crate::constants::C_AU;
    use crate::precision::square;

    fn solve(ld1: &mut Ld1inc, dft: &str) -> String {
        let mut output = Vec::new();
        scf(1, ld1, &mut functional(dft), &mut output).unwrap();
        String::from_utf8(output).unwrap()
    }

    #[test]
    fn the_levels_of_the_bare_nucleus_need_one_step() {
        let z = 10.0;
        // The Dirac equation has the energies 2 c**2 (gamma - 1) (in Ry) for
        // the states with j = l + 1/2 and n = l + 1.
        let dirac = |n: f64| {
            let gamma = (1.0 - square(z / C_AU / n)).sqrt();
            2.0 * C_AU * C_AU * (gamma - 1.0)
        };
        for (rel, levels) in [(0, [-100.0, -25.0]), (2, [dirac(1.0), dirac(2.0)])] {
            let mut ld1 = bare_atom(z, &[(1, 1.0, 1), (2, 1.0, 1), (3, -1.0, 1)]);
            ld1.noscf = true;
            ld1.rel = rel;
            ld1.cau_fact = C_AU;
            ld1.jj[..2].copy_from_slice(&[0.5, 1.5]);
            ld1.enl[0] *= 0.9;
            assert_eq!(solve(&mut ld1, "PZ"), "");
            assert_eq!((ld1.iter, ld1.eps0), (1, 0.0));
            for (e, level) in ld1.enl.iter().zip(levels) {
                assert!((e / level - 1.0).abs() < 1.0e-7, "{e} {level}");
            }
            // The state with a negative occupation is not bound.
            assert_eq!(ld1.enl[2], 0.0);
            assert!(ld1.psi[2].iter().flatten().all(|&psi| psi == 0.0));
            assert!(ld1.rho.iter().flatten().all(|&rho| rho == 0.0));
        }
    }

    /// One electron with the spin up in a screened potential.
    fn screened_atom() -> Ld1inc {
        let mut ld1 = bare_atom(2.0, &[(1, 1.0, 1), (1, 0.0, 2)]);
        let r = points(&ld1.grid).unwrap().r.to_vec();
        for vpot in &mut ld1.vpot {
            for (vpot, r) in vpot.iter_mut().zip(&r) {
                *vpot += 2.0 / r * (1.0 - (-r).exp());
            }
        }
        (ld1.beta, ld1.tr2) = (0.5, 1.0e-14);
        ld1
    }

    #[test]
    fn one_electron_with_exact_exchange_finds_the_bare_potential() {
        let mut ld1 = screened_atom();
        assert_eq!(solve(&mut ld1, "KLI"), "");
        assert!(ld1.iter > 2 && ld1.iter < 100 && ld1.eps0 < 1.0e-14);
        // The mean square of the difference over 3078 points is below
        // 1.e-14, and that at one point below 6.e-6.
        assert!((ld1.enl[0] + 4.0).abs() < 1.0e-5, "{}", ld1.enl[0]);
        // The wavefunction, and with it the exchange potential, ends where
        // its logarithm is -80, r = 40.
        let grid = points(&ld1.grid).unwrap();
        for (vpot, &r) in ld1.vpot[0].iter().zip(grid.r.iter()) {
            assert!(r > 30.0 || (vpot + 4.0 / r).abs() < 6.0e-6);
        }
    }

    #[test]
    fn a_run_without_convergence_ends_with_a_message() {
        // The simple mixing with this factor keeps 0.999**200 = 0.8 of the
        // first difference.
        let mut ld1 = screened_atom();
        ld1.beta = 1.0e-3;
        (ld1.isic, ld1.relpert) = (1, true);
        let radial = || vec![0.0; extent(ndmx)];
        ld1.vsic = vec![radial(); 2];
        (ld1.vsicnew, ld1.vhn1, ld1.egc) = (radial(), radial(), radial());
        assert_eq!(
            solve(&mut ld1, "SLA-NOC"),
            "     Message from routine scf:\n     warning: convergence not achieved\n"
        );
        assert_eq!(ld1.iter, 201);
        assert!(ld1.eps0 > ld1.tr2);
    }
}
