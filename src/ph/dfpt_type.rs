//! Linear-response densities and potentials, QE 7.6.
//! LR_Modules/dfpt_type.f90, Copyright (C) 2001-2018 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spin channel on a single FFT grid. dbecsum, becsum_dos and the Pulay
//! terms of ultrasoft and PAW data sets are not included. The arrays are
//! released with their owner instead of an explicit deallocation.

#![allow(non_camel_case_types, reason = "Keep the original type names")]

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
    /// Change of the Fermi energy for each perturbation, in Ry. Allocated
    /// for metals at q=0.
    pub def: Option<Vec<Z>>,
    /// Bare charge perturbation Delta n_ext(q=0) of Eq. (79) in Baroni et
    /// al, Rev. Mod. Phys. 73, 515 (2001), zero for displacements.
    /// Allocated for metals at q=0.
    pub dn0: Option<Vec<Z>>,
    /// Response of the core charge on (nnr, npert) when allocated.
    pub drhoc: Option<Vec<Z>>,
}

/// Local density of states at the Fermi energy, in states per Ry, on
/// (nnr, nspin_mag = 1).
pub struct dfpt_ldos_type {
    /// Integrated density of states at the Fermi energy per cell.
    pub dos_ef: f64,
    /// Contribution of the orbitals on the wave grid.
    pub ldoss: Vec<Z>,
    /// The same on the density grid, including any augmentation.
    pub ldos: Vec<Z>,
}

/// True at xq=(0,0,0) in a metal: smeared occupations at the zone center.
/// Tetrahedra are rejected before any response is computed.
pub(super) fn metal_at_gamma(ions: &StationaryIons, lgamma: bool) -> bool {
    ions.smearing.is_some() && lgamma
}

/// The response arrays of npert perturbations, at zero. lgamma selects the
/// Fermi-energy shift of metals.
pub fn allocate_dfpt_data(
    ions: &StationaryIons,
    npert: usize,
    lgamma: bool,
) -> Result<dfpt_data_type> {
    let size = product(ions.basis.nnr(), npert)?;
    let lmetq0 = metal_at_gamma(ions, lgamma);
    Ok(dfpt_data_type {
        npert,
        drhos: vec![ZERO; size],
        drhop: vec![ZERO; size],
        dvscfs: vec![ZERO; size],
        dvscfp: vec![ZERO; size],
        def: lmetq0.then(|| vec![ZERO; npert]),
        dn0: lmetq0.then(|| vec![ZERO; npert]),
        drhoc: None,
    })
}

/// The local density of states, at zero.
pub fn allocate_dfpt_ldos(ions: &StationaryIons) -> dfpt_ldos_type {
    let size = ions.basis.nnr();
    dfpt_ldos_type {
        dos_ef: 0.0,
        ldoss: vec![ZERO; size],
        ldos: vec![ZERO; size],
    }
}

/// Copy the potential response to the wave grid, which is the same grid.
pub fn dfpt_dvscfp_to_dvscfs(dfpt_data: &mut dfpt_data_type) -> Result<()> {
    storage(dfpt_data.dvscfs.len(), dfpt_data.dvscfp.len())?;
    dfpt_data.dvscfs.copy_from_slice(&dfpt_data.dvscfp);
    Ok(())
}
