// Derived from QE 7.6 XClib/qe_funct_exch_lda_lsda.f90, pinned commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2001-2014 Quantum ESPRESSO group.
// GNU General Public License; see License and the reference distribution.

//! The seven native scalar exchange kernels in QE's `exch_lda` module.
//!
//! Radii are in bohr, densities in electrons/bohr³, volumes in bohr³, exchange
//! energies in Hartree/electron and potentials in Hartree. The driver documents
//! `ex` as epsilon_x; the kernel's "per unit volume" comments are misleading.
//! Original powers, cancellation and unguarded IEEE arithmetic are retained.
//! LDA/LSDA dispatch, correlations, Libxc and accelerator execution are separate
//! parts of the port.

#![allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "Preserve the original literals and expression order"
)]
#![allow(
    non_snake_case,
    non_upper_case_globals,
    unused_variables,
    dead_code,
    reason = "Preserve exact QE declaration spelling, including unused source constants"
)]

use crate::xc::constants_l::C_AU;

/// Slater exchange with alpha=2/3, returning `(ex, vx)`.
#[must_use]
pub fn slater(rs: f64) -> (f64, f64) {
    const f: f64 = -0.687247939924714;
    const alpha: f64 = 2.0 / 3.0;

    let ex = f * alpha / rs;
    let vx = 4.0 / 3.0 * f * alpha / rs;
    (ex, vx)
}

/// The historical alpha=1 Slater exchange, returning `(ex, vx)`.
#[must_use]
pub fn slater1(rs: f64) -> (f64, f64) {
    const f: f64 = -0.687247939924714;
    const alpha: f64 = 1.0;

    let ex = f * alpha / rs;
    let vx = 4.0 / 3.0 * f * alpha / rs;
    (ex, vx)
}

/// Relativistic alpha=2/3 Slater exchange, returning `(ex, vx)`.
#[must_use]
pub fn slater_rxc(rs: f64) -> (f64, f64) {
    use crate::xc::constants_l::pi;
    const zero: f64 = 0.0;
    const one: f64 = 1.0;
    const pfive: f64 = 0.5;
    const opf: f64 = 1.5;

    let trd = one / 3.0;
    let ftrd = 4.0 * trd;
    let tftm = 2.0_f64.powf(ftrd) - 2.0;
    let a0 = (4.0 / (9.0 * pi)).powf(trd);
    let c014 = 1.0 / a0 / C_AU;
    let alp = 2.0 * trd;

    let z = zero;
    let fz = zero;
    let fzp = zero;

    let mut vxp = -3.0 * alp / (2.0 * pi * a0 * rs);
    let mut xp = 3.0 * vxp / 4.0;
    let beta = c014 / rs;
    let sb = (1.0 + beta * beta).sqrt();
    let alb = (beta + sb).ln();
    vxp *= -pfive + opf * alb / (beta * sb);
    xp *= one - opf * ((beta * sb - alb) / beta.powi(2)).powi(2);
    let vx = vxp;
    let ex = xp;
    (ex, vx)
}

/// Kwee–Zhang–Krakauer finite-size exchange, returning `(ex, vx)`.
///
/// The original `vol` dummy has no INTENT but is never assigned. Its mutable
/// reference exposes that calling convention while preserving every input bit.
#[must_use]
pub fn slaterKZK(rs: f64, vol: &mut f64) -> (f64, f64) {
    const a1: f64 = -2.2037;
    const a2: f64 = 0.4710;
    const a3: f64 = -0.015;
    const ry2h: f64 = 0.5;
    const f: f64 = -0.687247939924714;
    const alpha: f64 = 2.0 / 3.0;

    let pi = 4.0 * 1.0_f64.atan();
    let a0 = f * alpha * 2.0;

    let dL = vol.powf(1.0 / 3.0);
    let ga = 0.5 * dL * (3.0 / pi).powf(1.0 / 3.0);

    let (mut ex, mut vx);
    if rs < ga {
        ex = a0 / rs + a1 * rs / dL.powf(2.0) + a2 * rs.powf(2.0) / dL.powf(3.0);
        vx =
            (4.0 * a0 / rs + 2.0 * a1 * rs / dL.powf(2.0) + a2 * rs.powf(2.0) / dL.powf(3.0)) / 3.0;
    } else {
        ex = a0 / ga + a1 * ga / dL.powf(2.0) + a2 * ga.powf(2.0) / dL.powf(3.0);
        vx = ex;
    }

    ex *= ry2h;
    vx *= ry2h;
    (ex, vx)
}

/// Spin-polarized alpha=2/3 Slater exchange: `(ex, vx_up, vx_dw)`.
#[must_use]
pub fn slater_spin(rho: f64, zeta: f64) -> (f64, f64, f64) {
    const f: f64 = -1.10783814957303361;
    const alpha: f64 = 2.0 / 3.0;
    const third: f64 = 1.0 / 3.0;
    const p43: f64 = 4.0 / 3.0;

    let rho13 = ((1.0 + zeta) * rho).powf(third);
    let exup = f * alpha * rho13;
    let vx_up = p43 * f * alpha * rho13;

    let rho13 = ((1.0 - zeta) * rho).powf(third);
    let exdw = f * alpha * rho13;
    let vx_dw = p43 * f * alpha * rho13;

    let ex = 0.5 * ((1.0 + zeta) * exup + (1.0 - zeta) * exdw);
    (ex, vx_up, vx_dw)
}

/// Relativistic spin exchange: `(ex, vx_up, vx_dw)`.
///
/// Only this kernel explicitly returns positive zeros for `rho <= 0`.
/// Its original fixed C014 differs from the value computed in `slater_rxc`.
#[must_use]
pub fn slater_rxc_spin(rho: f64, z: f64) -> (f64, f64, f64) {
    const zero: f64 = 0.0;
    const one: f64 = 1.0;
    const pfive: f64 = 0.5;
    const opf: f64 = 1.5;
    const C014: f64 = 0.014;
    const pi: f64 = 3.14159265358979323846;

    let trd = one / 3.0;
    let ftrd = 4.0 * trd;
    let tftm = 2.0_f64.powf(ftrd) - 2.0;
    let a0 = (4.0 / (9.0 * pi)).powf(trd);
    let alp = 2.0 * trd;

    let (fz, fzp);
    if rho <= zero {
        let ex = zero;
        let vx_up = zero;
        let vx_dw = zero;
        return (ex, vx_up, vx_dw);
    } else {
        fz = ((1.0 + z).powf(ftrd) + (1.0 - z).powf(ftrd) - 2.0) / tftm;
        fzp = ftrd * ((1.0 + z).powf(trd) - (1.0 - z).powf(trd)) / tftm;
    }

    let rs = (3.0 / (4.0 * pi * rho)).powf(trd);
    let mut vxp = -3.0 * alp / (2.0 * pi * a0 * rs);
    let mut xp = 3.0 * vxp / 4.0;

    let beta = C014 / rs;
    let sb = (1.0 + beta * beta).sqrt();
    let alb = (beta + sb).ln();
    vxp *= -pfive + opf * alb / (beta * sb);
    xp *= one - opf * ((beta * sb - alb) / beta.powi(2)).powi(2);

    let vxf = 2.0_f64.powf(trd) * vxp;
    let exf = 2.0_f64.powf(trd) * xp;
    let vx_up = vxp + fz * (vxf - vxp) + (1.0 - z) * fzp * (exf - xp);
    let vx_dw = vxp + fz * (vxf - vxp) - (1.0 + z) * fzp * (exf - xp);
    let ex = xp + fz * (exf - xp);
    (ex, vx_up, vx_dw)
}

/// Spin-polarized historical alpha=1 exchange: `(ex, vx_up, vx_dw)`.
#[must_use]
pub fn slater1_spin(rho: f64, zeta: f64) -> (f64, f64, f64) {
    const f: f64 = -1.10783814957303361;
    const alpha: f64 = 1.0;
    const third: f64 = 1.0 / 3.0;
    const p43: f64 = 4.0 / 3.0;

    let rho13 = ((1.0 + zeta) * rho).powf(third);
    let exup = f * alpha * rho13;
    let vx_up = p43 * f * alpha * rho13;

    let rho13 = ((1.0 - zeta) * rho).powf(third);
    let exdw = f * alpha * rho13;
    let vx_dw = p43 * f * alpha * rho13;

    let ex = 0.5 * ((1.0 + zeta) * exup + (1.0 - zeta) * exdw);
    (ex, vx_up, vx_dw)
}
