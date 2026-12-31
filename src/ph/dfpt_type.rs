//! Linear-response densities and potentials, QE 7.6.
//! LR_Modules/dfpt_type.f90, Copyright (C) 2001-2018 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spin channel on a single FFT grid. dbecsum, the Pulay terms of
//! ultrasoft and PAW data sets, and the Fermi-energy shift with its
//! dfpt_ldos_type of metals at q=0 are not included.

#![allow(non_camel_case_types, reason = "Keep the original type name")]

use crate::fortran::Complex64 as Z;
use crate::pw::electrons::{Result, StationaryIons};
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::nonlocal::product;

const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// Linear-response densities and potentials of npert perturbations,
/// each stored as (nnr, nspin_mag = 1, npert).
pub struct dfpt_data_type {
    pub npert: usize,
    pub drhos: Vec<Z>,
    pub drhop: Vec<Z>,
    pub dvscfs: Vec<Z>,
    pub dvscfp: Vec<Z>,
    /// Response of the core charge on (nnr, npert) when allocated.
    pub drhoc: Option<Vec<Z>>,
}

pub fn allocate_dfpt_data(ions: &StationaryIons, npert: usize) -> Result<dfpt_data_type> {
    let size = product(ions.basis.nnr(), npert)?;
    Ok(dfpt_data_type {
        npert,
        drhos: vec![ZERO; size],
        drhop: vec![ZERO; size],
        dvscfs: vec![ZERO; size],
        dvscfp: vec![ZERO; size],
        drhoc: None,
    })
}

/// Copy the potential response to the wave grid, which is the same grid.
pub fn dfpt_dvscfp_to_dvscfs(dfpt_data: &mut dfpt_data_type) -> Result<()> {
    storage(dfpt_data.dvscfs.len(), dfpt_data.dvscfp.len())?;
    dfpt_data.dvscfs.copy_from_slice(&dfpt_data.dvscfp);
    Ok(())
}
