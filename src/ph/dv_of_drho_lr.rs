//! Hartree and exchange-correlation potential of a density response,
//! QE 7.6. LR_Modules/dv_of_drho.f90, Copyright (C) 2001-2016 Quantum
//! ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spin channel. The Martyna-Tuckerman and two-dimensional cutoffs,
//! nonlocal correlation and the response of the kinetic-energy density are
//! not included.

#![allow(
    clippy::needless_range_loop,
    reason = "Keep the original indices and loop order"
)]

use super::dfpt::{ResponseControl, shifted_shells};
use super::dgradcorr::dgradcorr;
use crate::constants::{e2, fpi};
use crate::fortran::Complex64 as Z;
use crate::precision::{complex_quotient, complex_sum, real_complex_product};
use crate::pw::electrons::{Result, StationaryIons};
use crate::pw::fft_scalar_FFTW::storage;

const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// Replace the density response in dvscf by its Hartree and
/// exchange-correlation potential, in Ry.
pub fn dv_of_drho(
    ions: &StationaryIons,
    control: &ResponseControl,
    dvscf: &mut [Z],
    drhoc: Option<&[Z]>,
) -> Result<()> {
    let nnr = ions.basis.nnr();
    storage(dvscf.len(), nnr)?;
    let mut dvaux = vec![ZERO; nnr];
    dv_of_drho_xc(ions, control, &mut dvaux, Some(dvscf), drhoc)?;
    let fft = ions.basis.fft();
    fft.cfft3d(dvscf, -1)?;
    fft.cfft3d(&mut dvaux, -1)?;
    let qg2 = shifted_shells(ions, control.xq)?;
    for (ig, &nl) in ions.basis.nl().iter().enumerate() {
        if qg2[ig] > 1.0e-8 {
            let j = nl as usize - 1;
            dvaux[j] = complex_sum(
                dvaux[j],
                complex_quotient(
                    real_complex_product(e2 * fpi, dvscf[j]),
                    Z::from_real(ions.tpiba2 * qg2[ig]),
                ),
            );
        }
    }
    fft.cfft3d(&mut dvaux, 1)?;
    dvscf.copy_from_slice(&dvaux);
    Ok(())
}

/// Add the exchange-correlation response potential of drho, plus the core
/// response drhoc, to dv.
pub fn dv_of_drho_xc(
    ions: &StationaryIons,
    control: &ResponseControl,
    dv: &mut [Z],
    drho: Option<&[Z]>,
    drhoc: Option<&[Z]>,
) -> Result<()> {
    let tpnnr = ions.basis.nnr();
    storage(dv.len(), tpnnr)?;
    storage(control.dmuxc.len(), tpnnr)?;
    let mut drhotot = match drho {
        Some(drho) => {
            storage(drho.len(), tpnnr)?;
            drho.to_vec()
        }
        None => vec![ZERO; tpnnr],
    };
    if let Some(drhoc) = drhoc {
        storage(drhoc.len(), tpnnr)?;
        // nspin_lsda is one.
        let fac = 1.0 / 1.0;
        for ir in 0..tpnnr {
            drhotot[ir] = complex_sum(drhotot[ir], real_complex_product(fac, drhoc[ir]));
        }
    }
    for ir in 0..tpnnr {
        dv[ir] = complex_sum(dv[ir], real_complex_product(control.dmuxc[ir], drhotot[ir]));
    }
    if ions.dft.isgradient {
        // grho and the density of the threshold already contain the core
        // charge.
        let gc = control
            .gc_lr
            .as_ref()
            .ok_or("dv_of_drho_xc: setup_dgc has not been called")?;
        dgradcorr(
            ions,
            &gc.rho,
            &gc.grho,
            &gc.dvxc_rr,
            &gc.dvxc_sr,
            &gc.dvxc_ss,
            &gc.dvxc_s,
            control.xq,
            &drhotot,
            1,
            1,
            dv,
        )?;
    }
    Ok(())
}
