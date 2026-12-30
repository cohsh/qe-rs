//! Native scalar PBE branch of QE 7.6 XClib/qe_drivers_gga.f90.
//! Copyright (C) 2020 Quantum ESPRESSO group. GPL-2.0-or-later.
//! Rust translation, 2026-12-30. The argument grho is the squared gradient.

use super::{corr_gga::pbec, dft_setting_params::DftSettingParams, exch_gga::pbex};

#[derive(Clone, Copy, Default)]
pub struct Gradient {
    pub sx: f64,
    pub sc: f64,
    pub v1x: f64,
    pub v1c: f64,
    pub v2x: f64,
    pub v2c: f64,
}

pub fn gcxc(
    params: &DftSettingParams,
    rho_in: f64,
    grho: f64,
) -> Result<Gradient, Box<dyn std::error::Error>> {
    if (params.igcx, params.igcc) != (3, 4)
        || params.exx_started
        || params.is_libxc.iter().any(|x| *x)
    {
        return Err("expected native PBE exchange and correlation".into());
    }
    if rho_in <= params.rho_threshold_gga || grho <= params.grho_threshold_gga {
        return Ok(Gradient::default());
    }
    let rho = rho_in.abs();
    let (sx, v1x, v2x) = pbex(rho, grho, 1)?;
    let (sc, v1c, v2c) = pbec(rho, grho, 1)?;
    Ok(Gradient {
        sx,
        sc,
        v1x,
        v1c,
        v2x,
        v2c,
    })
}
