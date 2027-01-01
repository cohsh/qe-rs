//! QE 7.6 atomic/src/all_electron.f90, Copyright (C) 2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The order of the all-electron calculation. The arguments that the
//! original passes to its routines are variables of the module ld1inc and
//! come with ld1.

use super::{
    c6_dft::c6_dft,
    c6_tfvw::c6_tfvw,
    compute_relpert::compute_relpert,
    elsd::elsd,
    elsd_highv::elsd_highv,
    esic::esic,
    ld1inc::{Ld1inc, points},
    lderiv::lderiv,
    scf::scf,
    starting_potential::starting_potential,
    write_results::write_results,
};
use crate::{
    fortran::{extent, stream::Result},
    upf::radial_grids::ndmx,
    xc::funct::Funct,
};
use std::io::Write;

/// this routine is a driver to an all-electron calculation
/// with the parameters given in input
///
/// `ic` is the counter on configurations. `ild` asks for the logarithmic
/// derivatives.
pub fn all_electron(
    ild: bool,
    ic: i32,
    ld1: &mut Ld1inc,
    funct: &mut Funct,
    output: &mut impl Write,
) -> Result<()> {
    //
    //    compute an initial estimate of the potential
    //
    let grid = points(&ld1.grid)?;
    starting_potential(
        grid.mesh,
        ld1.zval,
        ld1.zed,
        ld1.nwf,
        &ld1.oc,
        &ld1.nn,
        &ld1.ll,
        &grid.r,
        &mut ld1.enl,
        &mut ld1.v0,
        &mut ld1.vxt,
        &mut ld1.vpot,
        &mut ld1.enne,
        ld1.nspin,
        ld1.frozen_core,
        ld1.noscf,
    );
    drop(grid);
    //
    // allocate variables for SIC, if needed
    //
    if ld1.isic != 0 {
        let radial = vec![0.0; extent(ndmx)];
        ld1.vsic = vec![radial.clone(); ld1.nwf];
        ld1.vsicnew = radial.clone();
        ld1.vhn1 = radial.clone();
        ld1.egc = radial;
    }
    //
    //     solve the eigenvalue self-consistent equation
    //
    scf(ic, ld1, funct, output)?;
    //
    //   compute relativistic corrections to the eigenvalues
    //
    if ld1.relpert {
        compute_relpert(ld1)?;
    }
    //
    //  compute total energy
    //
    elsd(ld1, funct)?;
    //
    if ld1.verbose() {
        elsd_highv(ic, ld1)?;
    }
    //
    //   add sic correction if needed
    //
    if ld1.isic != 0 {
        esic(ld1, funct)?;
    }
    //
    //   print results
    //
    write_results(ld1, funct, output)?;
    //
    //  compute logarithmic derivative
    //
    if ld1.deld > 0.0 && ild {
        lderiv(ld1, output)?;
    }
    //
    // compute C6 coefficient if required
    //
    if ld1.vdw {
        c6_tfvw(ld1, funct, output)?;
        c6_dft(ld1, funct, output)?;
    }
    //
    ld1.vsic = Vec::new();
    ld1.vsicnew = Vec::new();
    ld1.vhn1 = Vec::new();
    ld1.egc = Vec::new();
    Ok(())
}
