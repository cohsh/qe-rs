//! QE 7.6 XClib/qe_drivers_gga.f90. Copyright (C) 2020 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! The native gradient corrections at one point, where the original has a
//! loop over the points. The arguments grho are squared gradients. The BEEF
//! functionals are not connected yet. The hybrid functionals are included
//! only without exact exchange, that is, before exx_started.

use super::corr_gga::{ggac, ggac_spin, glyp, lsd_glyp, pbec, pbec_spin, perdew86, perdew86_spin};
use super::dft_setting_params::DftSettingParams;
use super::exch_gga::{
    PW86, W3MX, b86b, becke86b, becke88, becke88_spin, c09x, cx13, ggax, hcth, optx, pbex, rPW86,
    sogga, wcx,
};
use crate::fortran::stream::Result;

#[derive(Clone, Copy, Default)]
pub struct Gradient {
    pub sx: f64,
    pub sc: f64,
    pub v1x: f64,
    pub v1c: f64,
    pub v2x: f64,
    pub v2c: f64,
}

/// Stop for functionals that the drivers below cannot evaluate.
fn check_functional(params: &DftSettingParams) -> Result<()> {
    let (igcx, igcc) = (params.igcx, params.igcc);
    if igcx < 0 || igcc < 0 || params.is_libxc.iter().any(|x| *x) {
        return Err("expected native gradient corrections".into());
    }
    if igcx == 43 || igcc == 14 {
        return Err("the BEEF gradient corrections are not supported".into());
    }
    if igcx == 5 && igcc != 5 {
        return Err("HCTH exchange is undefined without HCTH correlation".into());
    }
    let hybrid = matches!(igcx, 8 | 9 | 12 | 20 | 28..=35 | 38 | 40..=42 | 47);
    if params.exx_started && (hybrid || matches!(igcc, 7 | 13)) {
        return Err("gradient corrections with exact exchange are not supported".into());
    }
    Ok(())
}

/// Exchange energy sx and its derivatives v1x and v2x.
fn exchange(params: &DftSettingParams, rho: f64, grho: f64) -> Result<(f64, f64, f64)> {
    Ok(match params.igcx {
        1 | 9 | 28 | 42 => becke88(rho, grho),
        2 => ggax(rho, grho),
        3 | 8 | 12 | 20 | 34 => pbex(rho, grho, 1)?,
        4 => pbex(rho, grho, 2)?,
        5 => hcth(rho, grho),
        6 => optx(rho, grho),
        10 | 35 => pbex(rho, grho, 3)?,
        11 => wcx(rho, grho),
        13 | 30 | 33 => rPW86(rho, grho),
        16 | 40 => c09x(rho, grho),
        17 => sogga(rho, grho),
        19 => pbex(rho, grho, 4)?,
        21 => PW86(rho, grho),
        22 | 41 => becke86b(rho, grho),
        23 => pbex(rho, grho, 5)?,
        24 => pbex(rho, grho, 6)?,
        25 => pbex(rho, grho, 7)?,
        26 | 38 | 47 => b86b(rho, grho, 3)?,
        27 | 29 | 31 | 32 => cx13(rho, grho),
        44 => pbex(rho, grho, 8)?,
        45 => pbex(rho, grho, 9)?,
        46 => b86b(rho, grho, 4)?,
        51 => W3MX(rho, grho),
        _ => (0.0, 0.0, 0.0),
    })
}

/// Correlation energy sc and its derivatives v1c and v2c.
fn correlation(params: &DftSettingParams, rho: f64, grho: f64) -> Result<(f64, f64, f64)> {
    Ok(match params.igcc {
        1 => perdew86(rho, grho),
        2 => ggac(rho, grho),
        3 | 7 | 13 => glyp(rho, grho),
        4 => pbec(rho, grho, 1)?,
        8 => pbec(rho, grho, 2)?,
        12 => pbec(rho, grho, 3)?,
        // igcc == 5 (HCTH) is calculated together with case igcx=5
        _ => (0.0, 0.0, 0.0),
    })
}

/// Gradient corrections for exchange and correlation - Hartree a.u.
pub fn gcxc(params: &DftSettingParams, rho_in: f64, grho: f64) -> Result<Gradient> {
    check_functional(params)?;
    if rho_in <= params.rho_threshold_gga || grho <= params.grho_threshold_gga {
        return Ok(Gradient::default());
    }
    let rho = rho_in.abs();
    let (sx, v1x, v2x) = exchange(params, rho, grho)?;
    let (sc, v1c, v2c) = correlation(params, rho, grho)?;
    Ok(Gradient {
        sx,
        sc,
        v1x,
        v1c,
        v2x,
        v2c,
    })
}

/// The exchange terms sx, v1x and v2x of both spins from an unpolarized
/// functional at twice the density of each spin.
fn doubled(
    rho: [f64; 2],
    grho2: [f64; 2],
    functional: impl Fn(f64, f64) -> Result<(f64, f64, f64)>,
) -> Result<[[f64; 2]; 3]> {
    let (sx_up, v1x_up, v2x_up) = functional(2.0 * rho[0], 4.0 * grho2[0])?;
    let (sx_dw, v1x_dw, v2x_dw) = functional(2.0 * rho[1], 4.0 * grho2[1])?;
    Ok([[sx_up, sx_dw], [v1x_up, v1x_dw], [v2x_up, v2x_dw]])
}

/// Gradient corrections for exchange - Hartree a.u. The arguments belong to
/// the up and down charge density. The results are the energy and the
/// density and gradient parts of the potentials. The original has no
/// polarized form of HCTH, OPTX, SOGGA and Q2D and returns zero for them.
pub fn gcx_spin(
    params: &DftSettingParams,
    rho_in: [f64; 2],
    grho2_in: [f64; 2],
) -> Result<(f64, [f64; 2], [f64; 2])> {
    const small: f64 = 1.0e-10;
    // temporary values assigned to rho and grho when they
    // are too small in order to avoid numerical problems.
    const rho_trash: f64 = 0.5;
    const grho2_trash: f64 = 0.2;

    check_functional(params)?;
    let (mut rho, mut grho2, mut rnull) = (rho_in, grho2_in, [1.0; 2]);
    if rho[0] + rho[1] <= small {
        return Ok((0.0, [0.0; 2], [0.0; 2]));
    }
    for is in 0..2 {
        if rho[is] <= small || grho2[is].abs().sqrt() <= small {
            rho[is] = rho_trash;
            grho2[is] = grho2_trash;
            rnull[is] = 0.0;
        }
    }
    let sum = |sx: [f64; 2]| sx[0] * rnull[0] + sx[1] * rnull[1];
    //
    // ... exchange
    //
    let (sx_tot, v1x, v2x) = match params.igcx {
        1 | 9 | 28 => {
            let (sx_up, sx_dw, v1x_up, v1x_dw, v2x_up, v2x_dw) =
                becke88_spin(rho[0], rho[1], grho2[0], grho2[1]);
            let sx_tot = sum([sx_up, sx_dw]);
            if params.igcx == 28 {
                let [sxsr, v1xsr, v2xsr] =
                    doubled(rho, grho2, |rho, grho2| Ok(pbex(rho, grho2, 1)?))?;
                (
                    0.5 * sum(sxsr) * 0.235 + sx_tot * 0.765,
                    [
                        v1xsr[0] * 0.235 + v1x_up * 0.765,
                        v1xsr[1] * 0.235 + v1x_dw * 0.765,
                    ],
                    [
                        v2xsr[0] * 0.235 * 2.0 + v2x_up * 0.765,
                        v2xsr[1] * 0.235 * 2.0 + v2x_dw * 0.765,
                    ],
                )
            } else {
                (sx_tot, [v1x_up, v1x_dw], [v2x_up, v2x_dw])
            }
        }
        5 | 6 | 17 | 19 => (0.0, [0.0; 2], [0.0; 2]),
        _ => {
            let [sx, v1x, v2x] = doubled(rho, grho2, |rho, grho2| exchange(params, rho, grho2))?;
            (0.5 * sum(sx), v1x, [2.0 * v2x[0], 2.0 * v2x[1]])
        }
    };
    Ok((
        sx_tot,
        [v1x[0] * rnull[0], v1x[1] * rnull[1]],
        [v2x[0] * rnull[0], v2x[1] * rnull[1]],
    ))
}

/// Gradient corrections for correlations - Hartree a.u.
/// Implemented: Perdew86, GGA (PW91), PBE. The arguments are the total
/// charge, the magnetization divided by it and the gradient of the charge
/// squared, the results the energy and the density and gradient parts of
/// the potentials.
pub fn gcc_spin(
    params: &DftSettingParams,
    rho: f64,
    zeta_io: f64,
    grho: f64,
) -> Result<(f64, [f64; 2], f64)> {
    check_functional(params)?;
    let mut zeta = zeta_io;
    if zeta.abs() <= 1.0 {
        zeta = zeta
            .abs()
            .min(1.0 - params.rho_threshold_gga)
            .copysign(zeta);
    }
    if zeta.abs() > 1.0
        || rho <= params.rho_threshold_gga
        || grho.abs().sqrt() <= params.rho_threshold_gga
    {
        return Ok((0.0, [0.0; 2], 0.0));
    }
    let (sc, v1c_up, v1c_dw, v2c) = match params.igcc {
        1 => perdew86_spin(rho, zeta, grho),
        2 => ggac_spin(rho, zeta, grho),
        4 => pbec_spin(rho, zeta, grho, 1)?,
        8 => pbec_spin(rho, zeta, grho, 2)?,
        _ => (0.0, 0.0, 0.0, 0.0),
    };
    Ok((sc, [v1c_up, v1c_dw], v2c))
}

/// Gradient corrections for the correlation of Lee, Yang and Parr, whose
/// potential has an off-diagonal term up-down. The arguments belong to the
/// up and down charge density, and grho_ud is the product of the gradients.
/// The results are the energy, the density part and the gradient part of
/// the potentials and the off-diagonal term.
pub fn gcc_spin_more(
    params: &DftSettingParams,
    rho_in: [f64; 2],
    grho_in: [f64; 2],
    grho_ud: f64,
) -> Result<(f64, [f64; 2], [f64; 2], f64)> {
    check_functional(params)?;
    let [rho_up, rho_dw] = rho_in;
    let [grho_up, grho_dw] = grho_in;
    if rho_up + rho_dw < params.rho_threshold_gga {
        return Ok((0.0, [0.0; 2], [0.0; 2], 0.0));
    }
    let (sc, v1c_up, v1c_dw, v2c_up, v2c_dw, v2c_ud) =
        lsd_glyp(rho_up, rho_dw, grho_up, grho_dw, grho_ud);
    Ok((sc, [v1c_up, v1c_dw], [v2c_up, v2c_dw], v2c_ud))
}
