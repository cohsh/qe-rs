//! QE 7.6 EPW/src/supercond.f90.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2010-2016 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! Copyright (C) 2007-2009 Roxana Margine
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::interpolation::{Result, require};

pub fn gen_freqgrid_raxis(nsw: usize, dwsph: f64) -> Vec<f64> {
    (1..=nsw).map(|iw| iw as f64 * dwsph).collect()
}

pub fn gamma_acont(omega: f64, omegap: f64, temp: f64) -> Result<(f64, f64)> {
    require(
        temp > 0. && omegap != 0.,
        "invalid frequency or temperature",
    )?;
    let inv_temp = 1. / temp;
    let coth = 1. / (0.5 * omegap * inv_temp).tanh();
    let rgammap = 0.5 * ((0.5 * (omega + omegap) * inv_temp).tanh() - coth);
    let rgammam = 0.5 * ((0.5 * (omega - omegap) * inv_temp).tanh() + coth);
    Ok((rgammap, rgammam))
}

/// Linearized transition temperature equation, power-method branch.
/// Matrix storage is column-major. Report the original one-based iteration.
pub fn crit_temp_solver(
    adim: usize,
    a: &[f64],
    nsiter: usize,
    conv_thr_iaxis: f64,
) -> Result<(f64, usize)> {
    require(
        adim > 0 && adim.checked_mul(adim) == Some(a.len()) && nsiter > 1 && conv_thr_iaxis > 0.,
        "invalid linear solver dimensions",
    )?;
    let mut y = vec![1.; adim];
    let mut x = vec![0.; adim];
    let norm = |values: &[f64]| values.iter().fold(0., |sum, t| sum + t * t).sqrt();
    for iter in 2..=nsiter {
        let length = norm(&y);
        require(
            length.is_finite() && length > 0.,
            "undefined power iteration",
        )?;
        for (out, &value) in x.iter_mut().zip(&y) {
            *out = value / length;
        }
        y.fill(0.);
        for ix in 0..adim {
            for iy in 0..adim {
                y[ix] += a[ix + adim * iy] * x[iy];
            }
        }
        let alpha = x.iter().zip(&y).fold(0., |s, (x, y)| s + x * y);
        for ix in 0..adim {
            x[ix] = y[ix] - alpha * x[ix];
        }
        if norm(&x) < conv_thr_iaxis {
            return Ok((alpha, iter));
        }
    }
    Err(crate::diagnostics::QeError {
        routine: "crit_temp_solver",
        message: "Convergence (tc_linear) was not reached",
        code: 1,
    }
    .into())
}
