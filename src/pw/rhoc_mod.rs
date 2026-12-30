//! Scalar nonlinear core correction from QE 7.6 upflib/rhoc_mod.f90.
//! Copyright (C) 2023 Quantum ESPRESSO Foundation. GPL-2.0-or-later.
//! Rust translation, 2026-12-30.

use super::electrons::Result;
use super::nonlocal::AtomicProjectors;
use super::rhoat_mod::radial_transform;
use super::vloc_mod::interpolate_shells;
use crate::constants::fpi;
use crate::upf::upf_to_internal::array;

pub(super) fn init_tab_rhc(atom: &AtomicProjectors, qmax_: f64, omega: f64) -> Result<Vec<f64>> {
    let rho_atc = array(&atom.upf.rho_atc, "rho_atc")?.as_defined_slice()?;
    let r2 = atom.rgrid.r2.borrow()?;
    let radial: Vec<_> = rho_atc
        .iter()
        .zip(r2.as_defined_slice()?)
        .map(|(rho, x)| rho * x)
        .collect();
    radial_transform(atom, qmax_, omega, &radial, fpi)
}

pub(super) fn interp_rhc(tab_rhc: &[f64], gl: &[f64], tpiba2: f64) -> Result<Vec<f64>> {
    Ok(interpolate_shells(tab_rhc, gl, tpiba2, false)?)
}

pub(super) fn interp_drhc(tab_rhc: &[f64], gl: &[f64], tpiba2: f64) -> Result<Vec<f64>> {
    Ok(super::vloc_mod::interp_dtab(tab_rhc, gl, tpiba2)?)
}
