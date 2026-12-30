//! QE 7.6 XClib/xc_wrapper_gga.f90. Copyright (C) 2020 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::{
    dft_setting_params::DftSettingParams,
    qe_drivers_gga::{Gradient, gcxc},
};
use crate::cell::dot;

/// Scalar native wrapper. Preserve the sign on the two energy densities.
pub fn xc_gcx(
    params: &DftSettingParams,
    rho: &[f64],
    grho: &[[f64; 3]],
) -> Result<Vec<Gradient>, Box<dyn std::error::Error>> {
    if rho.len() != grho.len() {
        return Err("inconsistent density and gradient lengths".into());
    }
    rho.iter()
        .zip(grho)
        .map(|(&r, &g)| xc_gcx_(params, r, g))
        .collect()
}

fn xc_gcx_(
    params: &DftSettingParams,
    rho: f64,
    grho: [f64; 3],
) -> Result<Gradient, Box<dyn std::error::Error>> {
    let rh = rho.abs();
    let grho2 = dot(grho, grho);
    let mut result = gcxc(params, rh, grho2)?;
    let sgn1 = 1.0f64.copysign(rho);
    result.sx *= sgn1;
    result.sc *= sgn1;
    Ok(result)
}
