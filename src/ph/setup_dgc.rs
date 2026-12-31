//! Derivatives of the gradient-corrected exchange-correlation potential at
//! the ground-state density, QE 7.6. LR_Modules/setup_dgc.f90, Copyright
//! (C) 2001-2018 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spin channel. The collinear spin-polarized and noncollinear branches
//! are not included. The original adds the core charge to rho%of_g and
//! subtracts it at the end; the sum is formed in a copy here, so the
//! ground-state density is left as it was.

use crate::constants::e2;
use crate::precision::{complex_sum, real_complex_product};
use crate::pw::electrons::{Density, Result, StationaryIons};
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::nonlocal::{dimension, product};
use crate::xc::dft_setting_params::DftSettingParams;
use crate::xc::wrapper_d_gga::dgcxc;
use crate::xc::wrapper_gga::xc_gcx;

/// The gc_lr module variables, on the real-space grid and in Ry.
pub struct GradientResponse {
    /// grho(3,nnr,nspin_gga): gradient of the ground-state density plus
    /// core charge.
    pub grho: Vec<[f64; 3]>,
    /// gmag(3,nnr,nspin_mag), vsgga(nnr) and segni(nnr) are allocated only
    /// for noncollinear magnetism.
    pub gmag: Option<Vec<[f64; 3]>>,
    pub vsgga: Option<Vec<f64>>,
    pub segni: Option<Vec<f64>>,
    /// Derivatives of the potential with respect to r = rho and
    /// s = |grad rho| on (nnr,nspin_gga,nspin_gga). sr and ss carry a
    /// factor 1/s for each derivative in s.
    pub dvxc_rr: Vec<f64>,
    pub dvxc_sr: Vec<f64>,
    pub dvxc_ss: Vec<f64>,
    /// Derivative of the energy density with respect to s, over s.
    pub dvxc_s: Vec<f64>,
    /// rho%of_r + rho_core, the density that dv_of_drho passes to
    /// dgradcorr. The original forms it at every call.
    pub rho: Vec<f64>,
}

/// The second derivatives of the gradient correction at the ground-state
/// density, or None for a functional without one. params carries the
/// thresholds of the gradient-corrected drivers, which the original
/// lowers for every later evaluation.
pub fn setup_dgc(
    ions: &StationaryIons,
    params: &mut DftSettingParams,
    rho: &Density,
) -> Result<Option<GradientResponse>> {
    if !ions.dft.isgradient {
        return Ok(None);
    }
    if ions.nspin != 1 {
        return Err("setup_dgc: spin polarization is not ported".into());
    }
    let dfftp_nnr = ions.basis.nnr();
    storage(rho.of_r.len(), dfftp_nnr)?;
    storage(rho.of_g.len(), ions.basis.gg().len())?;
    let nspin_gga = 1_i32;
    let fac = 1.0 / f64::from(nspin_gga);
    let sgn = 1.0;
    let mut rhoout: Vec<f64> = rho.of_r.iter().map(|&r| (r + sgn * r) * 0.5).collect();
    let mut total = rho.of_r.clone();
    let mut rhogout = rho.of_g.clone();
    if let Some(core) = &ions.core {
        storage(core.of_r.len(), dfftp_nnr)?;
        storage(core.of_g.len(), rhogout.len())?;
        for (ir, &c) in core.of_r.iter().enumerate() {
            rhoout[ir] += fac * c;
            total[ir] += c;
        }
        for (z, &c) in rhogout.iter_mut().zip(&core.of_g) {
            *z = complex_sum(real_complex_product(fac, c), *z);
        }
    }
    let grho = ions.fft_gradient_g2r(&rhogout)?;
    // The driver reads the gradient with the point index first.
    let mut grh = vec![0.0; product(dfftp_nnr, 3)?];
    for (k, g) in grho.iter().enumerate() {
        for (ipol, &component) in g.iter().enumerate() {
            grh[k + dfftp_nnr * ipol] = component;
        }
    }
    let mut dvxc_rr = vec![0.0; dfftp_nnr];
    let mut dvxc_sr = vec![0.0; dfftp_nnr];
    let mut dvxc_ss = vec![0.0; dfftp_nnr];
    dgcxc(
        params,
        dimension(dfftp_nnr)?,
        nspin_gga,
        &rhoout,
        &grh,
        &mut dvxc_rr,
        &mut dvxc_sr,
        &mut dvxc_ss,
        Some(true),
    )?;
    for r in &mut rhoout {
        if *r < 0.0 {
            *r = 0.0;
        }
    }
    let first = xc_gcx(params, &rhoout, &grho)?;
    let dvxc_s = first.iter().map(|t| e2 * (t.v2x + t.v2c)).collect();
    Ok(Some(GradientResponse {
        grho,
        gmag: None,
        vsgga: None,
        segni: None,
        dvxc_rr,
        dvxc_sr,
        dvxc_ss,
        dvxc_s,
        rho: total,
    }))
}
