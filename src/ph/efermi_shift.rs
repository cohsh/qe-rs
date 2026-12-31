//! Shift of the Fermi energy of a metal at q=0, QE 7.6.
//! LR_Modules/efermi_shift.f90, Copyright (C) 2001-2014 Quantum ESPRESSO
//! group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The routines called by dfpt_kernel are translated for one spin channel,
//! one spinor component, norm-conserving projectors and smeared
//! occupations. The older ef_shift and ef_shift_wfc, the PAW occupation
//! response, tetrahedra and the band-group reduction are not included. The
//! module variable def is held by dfpt_data.

#![allow(
    clippy::needless_range_loop,
    reason = "Keep the original indices and loop order"
)]

use super::dfpt::ResponseControl;
use super::dfpt_type::{dfpt_data_type, dfpt_ldos_type};
use super::sternheimer::{GroundState, ResponseBuffers};
use super::symmetry::sym_def;
use crate::blas::ZAXPY;
use crate::fortran::Complex64 as Z;
use crate::precision::{complex_quotient, complex_real_product, complex_sum, real_complex_product};
use crate::pw::electrons::{Result, StationaryIons};
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::nonlocal::{dimension, product};
use crate::pw::read_namelists_module::Smearing;
use crate::smearing::w0gauss;
use std::cell::Cell;

const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// The dimension of def in the original module: irreducible
/// representations at the zone center have at most three partners.
pub(super) const NPERTX: usize = 3;

/// zy = zy + za * zx through the translated BLAS routine, which addresses
/// both vectors as shared cells.
fn zaxpy(za: Z, zx: &[Z], zy: &mut [Z]) -> Result<()> {
    storage(zy.len(), zx.len())?;
    let zx: Vec<Cell<Z>> = zx.iter().copied().map(Cell::new).collect();
    ZAXPY(
        dimension(zx.len())?,
        &Cell::new(za),
        &zx,
        1,
        Cell::from_mut(zy).as_slice_of_cells(),
        1,
    )?;
    Ok(())
}

/// Determine the shift of the Fermi energy that keeps every perturbation
/// neutral, and correct the density response accordingly:
/// drhop += def * ldos, drhos += def * ldoss. The shift is left in
/// dfpt_data.def, in Ry.
pub fn ef_shift_new(
    ions: &StationaryIons,
    control: &ResponseControl,
    ldos_data: &dfpt_ldos_type,
    dfpt_data: &mut dfpt_data_type,
) -> Result<()> {
    let nnr = ions.basis.nnr();
    let npert = dfpt_data.npert;
    if npert > NPERTX {
        return Err("ef_shift: more than three perturbations at the zone center".into());
    }
    let size = product(nnr, npert)?;
    storage(dfpt_data.drhop.len(), size)?;
    storage(dfpt_data.drhos.len(), size)?;
    storage(ldos_data.ldos.len(), nnr)?;
    storage(ldos_data.ldoss.len(), nnr)?;
    let (Some(mut def), Some(dn0)) = (dfpt_data.def.clone(), dfpt_data.dn0.clone()) else {
        return Err("ef_shift: the shift of the Fermi energy is not allocated".into());
    };
    storage(def.len(), npert)?;
    storage(dn0.len(), npert)?;
    let fft = ions.basis.fft();
    // nl(1), the position of G=0.
    let nl1 = ions.basis.nl()[0] as usize - 1;
    for ipert in 0..npert {
        let mut delta_n = ZERO;
        // nspin_lsda is one. The round trip through reciprocal space is
        // the one of the original.
        let drhop = &mut dfpt_data.drhop[ipert * nnr..(ipert + 1) * nnr];
        fft.cfft3d(drhop, -1)?;
        if ions.basis.gg()[0] < 1.0e-8 {
            delta_n = complex_sum(delta_n, real_complex_product(ions.omega, drhop[nl1]));
        }
        fft.cfft3d(drhop, 1)?;
        // The first term of Eq. (79) of Baroni et al, RMP 73, 515 (2001).
        delta_n = complex_sum(delta_n, dn0[ipert]);
        def[ipert] = if ldos_data.dos_ef.abs() > 1.0e-18 {
            let negative = Z {
                re: -delta_n.re,
                im: -delta_n.im,
            };
            complex_quotient(negative, Z::from_real(ldos_data.dos_ef))
        } else {
            ZERO
        };
    }
    // Symmetrize the shift of the Fermi energy. With the identity alone
    // its representation matrix is the identity.
    let mut identity = vec![ZERO; npert * npert];
    for ipert in 0..npert {
        identity[ipert * (npert + 1)] = Z::from_real(1.0);
    }
    let upert = match &control.symmetry {
        Some(group) => group.upert.as_slice(),
        None if control.nsymq == 1 => identity.as_slice(),
        None => return Err("ef_shift: missing operations of the small group of q".into()),
    };
    let upert_mq: &[Z] = match (&control.upert_mq, control.minus_q) {
        (_, false) => &[],
        (Some(upert_mq), true) => upert_mq.as_slice(),
        (None, true) => return Err("ef_shift: missing upert_mq".into()),
    };
    sym_def(
        dimension(npert)?,
        &mut def,
        control.lgamma_gamma,
        control.minus_q,
        dimension(control.nsymq)?,
        dimension(control.lr_npert)?,
        upert,
        upert_mq,
    )?;
    // Correct the density response accordingly.
    for ipert in 0..npert {
        let range = ipert * nnr..(ipert + 1) * nnr;
        zaxpy(
            def[ipert],
            &ldos_data.ldoss,
            &mut dfpt_data.drhos[range.clone()],
        )?;
        zaxpy(def[ipert], &ldos_data.ldos, &mut dfpt_data.drhop[range])?;
    }
    dfpt_data.def = Some(def);
    Ok(())
}

/// Add to the response orbitals of every k point and perturbation the
/// effect of the shift of the Fermi energy, in place of the records of
/// iudwf.
pub fn ef_shift_wfc_new(
    ground: &GroundState<'_>,
    dfpt_data: &dfpt_data_type,
    buffers: &mut ResponseBuffers,
) -> Result<()> {
    let Some(Smearing { ngauss, degauss }) = ground.ions.smearing else {
        return Err("ef_shift_wfc: the shift of Ef needs smeared occupations".into());
    };
    let Some(def) = &dfpt_data.def else {
        return Err("ef_shift_wfc: the shift of the Fermi energy is not allocated".into());
    };
    let (npwx, nksq) = (ground.npwx(), ground.nksq());
    storage(def.len(), dfpt_data.npert)?;
    storage(buffers.dpsi.len(), product(dfpt_data.npert, nksq)?)?;
    for ik in 0..nksq {
        let npw = ground.ngk(ik);
        let evc = ground.evc_k(ik);
        let et = ground.et_k(ik);
        for ipert in 0..dfpt_data.npert {
            let nrec = ipert * nksq + ik;
            let dpsi = &mut buffers.dpsi[nrec];
            storage(dpsi.len(), evc.len())?;
            for ibnd in 0..ground.nbnd_occ[ik] {
                let delta = w0gauss((ground.ef - et[ibnd]) / degauss, ngauss)?;
                let wfshift = complex_quotient(
                    complex_real_product(real_complex_product(0.5, def[ipert]), delta),
                    Z::from_real(degauss),
                );
                let column = ibnd * npwx..ibnd * npwx + npw;
                zaxpy(wfshift, &evc[column.clone()], &mut dpsi[column])?;
            }
        }
    }
    Ok(())
}
