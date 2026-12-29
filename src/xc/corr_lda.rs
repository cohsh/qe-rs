// Derived from QE 7.6 XClib/qe_funct_corr_lda_lsda.f90, pinned commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2001-2014 Quantum ESPRESSO group.
// GNU General Public License; see License and the reference distribution.

//! All seventeen scalar native LDA/LSDA correlation kernels in `corr_lda`.
//!
//! Radii are in bohr, densities in electrons/bohr³, volumes in bohr³, energies
//! in Hartree/electron, and potentials in Hartree. Padé `x` is sqrt(bohr), and
//! `dfit` is the potential combination `fit - x/6 * d(fit)/dx` in Hartree.
//! Original logarithms, powers, constants, cancellation and partial spin-density
//! floors are retained. The LDA/LSDA drivers and accelerator execution are not
//! implemented by this module. Invalid real arithmetic retains IEEE results;
//! undefined original table indexing instead returns an explicit safety error.

#![allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "Retain the reference literals, folded parameters and expression order"
)]
#![allow(
    non_snake_case,
    non_upper_case_globals,
    unused_variables,
    dead_code,
    reason = "Preserve exact QE declaration spelling, including unused source constants"
)]

use std::error::Error;
use std::fmt;

/// A Rust safety boundary for an out-of-bounds original table access.
///
/// This is neither a reference diagnostic nor a Fortran STOP. An error contains
/// no numerical outputs, and unchecked original behavior is not reproduced.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CorrLdaIndexError {
    pub routine: &'static str,
    pub argument: &'static str,
    pub value: i32,
    pub lower: i32,
    pub upper: i32,
}

impl fmt::Display for CorrLdaIndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Rust bounds error in {}: {}={} is outside {}..={}",
            self.routine, self.argument, self.value, self.lower, self.upper
        )
    }
}

impl Error for CorrLdaIndexError {}

fn checked_index(
    routine: &'static str,
    argument: &'static str,
    value: i32,
    upper: i32,
) -> Result<usize, CorrLdaIndexError> {
    if !(1..=upper).contains(&value) {
        return Err(CorrLdaIndexError {
            routine,
            argument,
            value,
            lower: 1,
            upper,
        });
    }
    Ok((value - 1) as usize)
}

/// Perdew–Zunger (`iflag=1`) or Ortiz–Ballone (`iflag=2`): `(ec, vc)`.
pub fn pz(rs: f64, iflag: i32) -> Result<(f64, f64), CorrLdaIndexError> {
    const a: [f64; 2] = [0.0311, 0.031091];
    const b: [f64; 2] = [-0.048, -0.046644];
    const c: [f64; 2] = [0.0020, 0.00419];
    const d: [f64; 2] = [-0.0116, -0.00983];
    const gc: [f64; 2] = [-0.1423, -0.103756];
    const b1: [f64; 2] = [1.0529, 0.56371];
    const b2: [f64; 2] = [0.3334, 0.27358];
    // Rust-only zero-based table subscript; retain the original dummy value.
    let iflag_index = checked_index("pz", "iflag", iflag, 2)?;

    let (ec, vc);
    if rs < 1.0 {
        let lnrs = rs.ln();
        ec = a[iflag_index] * lnrs
            + b[iflag_index]
            + c[iflag_index] * rs * lnrs
            + d[iflag_index] * rs;
        vc = a[iflag_index] * lnrs
            + (b[iflag_index] - a[iflag_index] / 3.0)
            + 2.0 / 3.0 * c[iflag_index] * rs * lnrs
            + (2.0 * d[iflag_index] - c[iflag_index]) / 3.0 * rs;
    } else {
        let rs12 = rs.sqrt();
        let ox = 1.0 + b1[iflag_index] * rs12 + b2[iflag_index] * rs;
        let dox = 1.0 + 7.0 / 6.0 * b1[iflag_index] * rs12 + 4.0 / 3.0 * b2[iflag_index] * rs;
        ec = gc[iflag_index] / ox;
        vc = ec * dox / ox;
    }
    Ok((ec, vc))
}

/// Finite-size PZ correction, returning `(ec, vc)` with unchanged `vol` bits.
#[must_use]
pub fn pzKZK(rs: f64, vol: &mut f64) -> (f64, f64) {
    const a: [f64; 2] = [0.0311, 0.031091];
    const b: [f64; 2] = [-0.048, -0.046644];
    const c: [f64; 2] = [0.0020, 0.00419];
    const d: [f64; 2] = [-0.0116, -0.00983];
    const gc: [f64; 2] = [-0.1423, -0.103756];
    const b1: [f64; 2] = [1.0529, 0.56371];
    const b2: [f64; 2] = [0.3334, 0.27358];
    const a1: f64 = -2.2037;
    const g1: f64 = 0.1182;
    const g2: f64 = 1.1656;
    const g3: f64 = -5.2884;
    const g4: f64 = -1.1233;
    const ry2h: f64 = 0.5;

    let iflag = 0; // Fortran iflag=1, converted to a zero-based subscript.
    let pi = 4.0 * 1.0_f64.atan();
    let dL = vol.powf(1.0 / 3.0);
    let gh = 0.5 * dL / (2.0 * pi).powf(1.0 / 3.0);
    let gl = dL * (3.0 / 2.0 / pi).powf(1.0 / 3.0);
    let mut rsk = gh;
    let mut ec0 = [0.0; 2];
    let mut vc0 = [0.0; 2];

    for kr in 0..2 {
        let lnrsk = rsk.ln();
        if rsk < 1.0 {
            ec0[kr] = a[iflag] * lnrsk + b[iflag] + c[iflag] * rsk * lnrsk + d[iflag] * rsk;
            vc0[kr] = a[iflag] * lnrsk
                + (b[iflag] - a[iflag] / 3.0)
                + 2.0 / 3.0 * c[iflag] * rsk * lnrsk
                + (2.0 * d[iflag] - c[iflag]) / 3.0 * rsk;
        } else {
            let rs12 = rsk.sqrt();
            let ox = 1.0 + b1[iflag] * rs12 + b2[iflag] * rsk;
            let dox = 1.0 + 7.0 / 6.0 * b1[iflag] * rs12 + 4.0 / 3.0 * b2[iflag] * rsk;
            ec0[kr] = gc[iflag] / ox;
            vc0[kr] = ec0[kr] * dox / ox;
        }

        let grs = g1 * rsk * lnrsk + g2 * rsk + g3 * rsk.powf(1.5) + g4 * rsk.powf(2.0);
        let grsp = g1 * lnrsk + g1 + g2 + 1.5 * g3 * rsk.powf(0.5) + 2.0 * g4 * rsk;
        ec0[kr] += (-a1 * rsk / dL.powf(2.0) + grs / dL.powf(3.0)) * ry2h;
        vc0[kr] += (-2.0 * a1 * rsk / dL.powf(2.0) / 3.0 + grs / dL.powf(3.0)
            - grsp * rsk / 3.0 / dL.powf(3.0))
            * ry2h;
        rsk = rs;
    }

    let lnrs = rs.ln();
    let (ec, vc);
    if rs <= gh {
        ec = ec0[1];
        vc = vc0[1];
    } else if rs <= gl {
        let ec0p = 3.0 * (ec0[0] - vc0[0]) / gh;
        let P1 = 3.0 * ec0[0] - gh * ec0p;
        let P2 = ec0p;
        let D1 = gl - gh;
        let D2 = gl.powf(2.0) - gh.powf(2.0);
        let D3 = gl.powf(3.0) - gh.powf(3.0);
        let mut f2 = 2.0 * gl.powf(2.0) * P2 * D1 + D2 * P1;
        f2 /= -(2.0 * gl * D1).powf(2.0) + 4.0 * gl * D1 * D2 - D2.powf(2.0);
        let f3 = -(P2 + 2.0 * D1 * f2) / (3.0 * D2);
        let f1 = -(P1 + D2 * f2) / (2.0 * D1);
        let f0 = -gl * (gl * f2 + 2.0 * f1) / 3.0;
        ec = f3 * rs.powf(3.0) + f2 * rs.powf(2.0) + f1 * rs + f0;
        vc = f2 * rs.powf(2.0) / 3.0 + f1 * 2.0 * rs / 3.0 + f0;
    } else {
        ec = 0.0;
        vc = 0.0;
    }
    (ec, vc)
}

/// Vosko–Wilk–Nusair scalar correlation, returning `(ec, vc)`.
#[must_use]
pub fn vwn(rs: f64) -> (f64, f64) {
    const a: f64 = 0.0310907;
    const b: f64 = 3.72744;
    const c: f64 = 12.9352;
    const x0: f64 = -0.10498;

    let q = (4.0 * c - b * b).sqrt();
    let f1 = 2.0 * b / q;
    let f2 = b * x0 / (x0 * x0 + b * x0 + c);
    let f3 = 2.0 * (2.0 * x0 + b) / q;
    let rs12 = rs.sqrt();
    let fx = rs + b * rs12 + c;
    let qx = (q / (2.0 * rs12 + b)).atan();
    let ec = a * ((rs / fx).ln() + f1 * qx - f2 * (((rs12 - x0).powi(2) / fx).ln() + f3 * qx));
    let tx = 2.0 * rs12 + b;
    let tt = tx * tx + q * q;
    let vc = ec
        - rs12 * a / 6.0
            * (2.0 / rs12
                - tx / fx
                - 4.0 * b / tt
                - f2 * (2.0 / (rs12 - x0) - tx / fx - 4.0 * (2.0 * x0 + b) / tt));
    (ec, vc)
}

/// The distinct scalar VWN1 RPA parameter set: `(ec, vc)`.
#[must_use]
pub fn vwn1_rpa(rs: f64) -> (f64, f64) {
    const a: f64 = 0.0310907;
    const b: f64 = 13.0720;
    const c: f64 = 42.7198;
    const x0: f64 = -0.409286;

    let q = (4.0 * c - b * b).sqrt();
    let f1 = 2.0 * b / q;
    let f2 = b * x0 / (x0 * x0 + b * x0 + c);
    let f3 = 2.0 * (2.0 * x0 + b) / q;
    let rs12 = rs.sqrt();
    let fx = rs + b * rs12 + c;
    let qx = (q / (2.0 * rs12 + b)).atan();
    let ec = a * ((rs / fx).ln() + f1 * qx - f2 * (((rs12 - x0).powi(2) / fx).ln() + f3 * qx));
    let tx = 2.0 * rs12 + b;
    let tt = tx * tx + q * q;
    let vc = ec
        - rs12 * a / 6.0
            * (2.0 / rs12
                - tx / fx
                - 4.0 * b / tt
                - f2 * (2.0 / (rs12 - x0) - tx / fx - 4.0 * (2.0 * x0 + b) / tt));
    (ec, vc)
}

/// The local-density part of Lee–Yang–Parr: `(ec, vc)`.
#[must_use]
pub fn lyp(rs: f64) -> (f64, f64) {
    const a: f64 = 0.04918;
    const b: f64 = 0.132 * 2.87123400018819108;
    const pi43: f64 = 1.61199195401647;
    const c: f64 = 0.2533 * pi43;
    const d: f64 = 0.349 * pi43;

    let ecrs = b * (-c * rs).exp();
    let ox = 1.0 / (1.0 + d * rs);
    let ec = -a * ox * (1.0 + ecrs);
    let vc = ec - rs / 3.0 * a * ox * (d * ox + ecrs * (d * ox + c));
    (ec, vc)
}

/// Perdew–Wang (`iflag=1`) or Ortiz–Ballone (`iflag=2`): `(ec, vc)`.
pub fn pw(rs: f64, iflag: i32) -> Result<(f64, f64), CorrLdaIndexError> {
    const a: f64 = 0.031091;
    const b1: f64 = 7.5957;
    const b2: f64 = 3.5876;
    const c0: f64 = a;
    const c1: f64 = 0.046644;
    const c2: f64 = 0.00664;
    const c3: f64 = 0.01043;
    const d0: f64 = 0.4335;
    const d1: f64 = 1.4408;
    const a1: [f64; 2] = [0.21370, 0.026481];
    const b3: [f64; 2] = [1.6382, -0.46647];
    const b4: [f64; 2] = [0.49294, 0.13354];
    // Keep source branch comparisons on the one-based dummy `iflag`.
    let iflag_index = checked_index("pw", "iflag", iflag, 2)?;

    let (ec, vc);
    if rs < 1.0 && iflag == 2 {
        let lnrs = rs.ln();
        ec = c0 * lnrs - c1 + c2 * rs * lnrs - c3 * rs;
        vc = c0 * lnrs - (c1 + c0 / 3.0) + 2.0 / 3.0 * c2 * rs * lnrs - (2.0 * c3 + c2) / 3.0 * rs;
    } else if rs > 100.0 && iflag == 2 {
        ec = -d0 / rs + d1 / rs.powf(1.5);
        vc = -4.0 / 3.0 * d0 / rs + 1.5 * d1 / rs.powf(1.5);
    } else {
        let rs12 = rs.sqrt();
        let rs32 = rs * rs12;
        let rs2 = rs.powi(2);
        let om = 2.0 * a * (b1 * rs12 + b2 * rs + b3[iflag_index] * rs32 + b4[iflag_index] * rs2);
        let dom = 2.0
            * a
            * (0.5 * b1 * rs12
                + b2 * rs
                + 1.5 * b3[iflag_index] * rs32
                + 2.0 * b4[iflag_index] * rs2);
        let olog = (1.0 + 1.0 / om).ln();
        ec = -2.0 * a * (1.0 + a1[iflag_index] * rs) * olog;
        vc = -2.0 * a * (1.0 + 2.0 / 3.0 * a1[iflag_index] * rs) * olog
            - 2.0 / 3.0 * a * (1.0 + a1[iflag_index] * rs) * dom / (om * (om + 1.0));
    }
    Ok((ec, vc))
}

/// Wigner correlation, returning `(ec, vc)`.
#[must_use]
pub fn wignerc(rs: f64) -> (f64, f64) {
    const pi34: f64 = 0.6203504908994;
    let rho13 = pi34 / rs;
    let vc = -rho13 * ((0.943656 + 8.8963 * rho13) / (1.0 + 12.57 * rho13).powi(2));
    let ec = -0.738 * rho13 * (0.959 / (1.0 + 12.57 * rho13));
    (ec, vc)
}

/// Hedin–Lundqvist correlation with its original cancellation: `(ec, vc)`.
#[must_use]
pub fn hl(rs: f64) -> (f64, f64) {
    let a = (1.0 + 21.0 / rs).ln();
    let x = rs / 21.0;
    let mut ec = a + (x.powi(3) * a - x * x) + x / 2.0 - 1.0 / 3.0;
    ec *= -0.0225;
    let vc = -0.0225 * a;
    (ec, vc)
}

/// Gunnarsson–Lundqvist correlation, returning `(ec, vc)`.
#[must_use]
pub fn gl(rs: f64) -> (f64, f64) {
    const c: f64 = 0.0333;
    const r: f64 = 11.4;
    let x = rs / r;
    let vc = -c * (1.0 + 1.0 / x).ln();
    let ec = -c * ((1.0 + x.powi(3)) * (1.0 + 1.0 / x).ln() - 1.0 / 3.0 + x * (0.5 - x));
    (ec, vc)
}

/// Fully polarized Perdew–Zunger correlation: `(ec, vc)`.
#[must_use]
pub fn pz_polarized(rs: f64) -> (f64, f64) {
    const a: f64 = 0.01555;
    const b: f64 = -0.0269;
    const c: f64 = 0.0007;
    const d: f64 = -0.0048;
    const gc: f64 = -0.0843;
    const b1: f64 = 1.3981;
    const b2: f64 = 0.2611;
    const xcprefact: f64 = 0.022575584;
    const pi34: f64 = 0.6203504908994;

    let (ec, vc);
    if rs < 1.0 {
        let lnrs = rs.ln();
        ec = a * lnrs + b + c * rs * lnrs + d * rs;
        vc = a * lnrs + (b - a / 3.0) + 2.0 / 3.0 * c * rs * lnrs + (2.0 * d - c) / 3.0 * rs;
    } else {
        let rs12 = rs.sqrt();
        let ox = 1.0 + b1 * rs12 + b2 * rs;
        let dox = 1.0 + 7.0 / 6.0 * b1 * rs12 + 4.0 / 3.0 * b2 * rs;
        ec = gc / ox;
        vc = ec * dox / ox;
    }
    (ec, vc)
}

/// PZ spin interpolation, returning `(ec, vc_up, vc_dw)`.
pub fn pz_spin(rs: f64, zeta: f64) -> Result<(f64, f64, f64), CorrLdaIndexError> {
    const p43: f64 = 4.0 / 3.0;
    const third: f64 = 1.0 / 3.0;
    let (ecu, vcu) = pz(rs, 1)?;
    let (ecp, vcp) = pz_polarized(rs);
    let fz = ((1.0 + zeta).powf(p43) + (1.0 - zeta).powf(p43) - 2.0) / (2.0_f64.powf(p43) - 2.0);
    let dfz =
        p43 * ((1.0 + zeta).powf(third) - (1.0 - zeta).powf(third)) / (2.0_f64.powf(p43) - 2.0);
    let ec = ecu + fz * (ecp - ecu);
    let vc_up = vcu + fz * (vcp - vcu) + (ecp - ecu) * dfz * (1.0 - zeta);
    let vc_dw = vcu + fz * (vcp - vcu) + (ecp - ecu) * dfz * (-1.0 - zeta);
    Ok((ec, vc_up, vc_dw))
}

/// VWN spin correlation, returning `(ec, vc_up, vc_dw)`.
pub fn vwn_spin(rs: f64, zeta: f64) -> Result<(f64, f64, f64), CorrLdaIndexError> {
    // The reference also declares these unused local parameter tables.
    const A: [f64; 3] = [0.0310907, 0.01554535, -0.01688686394039];
    const x0: [f64; 3] = [-0.10498, -0.32500, -0.0047584];
    const b: [f64; 3] = [3.72744, 7.06042, 1.13107];
    const c: [f64; 3] = [12.9352, 18.0578, 13.0045];
    const Q: [f64; 3] = [6.15199081975908, 4.73092690956011, 7.12310891781812];
    const tbQ: [f64; 3] = [1.21178334272806, 2.98479352354082, 0.31757762321188];
    const fx0: [f64; 3] = [12.5549141492, 15.8687885, 12.99914055888256];
    const bx0fx0: [f64; 3] = [-0.03116760867894, -0.14460061018521, -0.00041403379428];

    let cfz = 2.0_f64.powf(4.0 / 3.0) - 2.0;
    let cfz1 = 1.0 / cfz;
    let cfz2 = 4.0 / 3.0 * cfz1;
    let iddfz0 = 9.0 / 8.0 * cfz;
    let mut SQRTrs = rs.sqrt();
    let zeta3 = zeta.powi(3);
    let zeta4 = zeta3 * zeta;
    let trup = 1.0 + zeta;
    let trdw = 1.0 - zeta;
    let trup13 = trup.powf(1.0 / 3.0);
    let trdw13 = trdw.powf(1.0 / 3.0);
    let fz = cfz1 * (trup13 * trup + trdw13 * trdw - 2.0);
    let dfz = cfz2 * (trup13 - trdw13);
    let (ecP, vcP) = padefit_ParSet1(&mut SQRTrs, &mut 1)?;
    let (ecF, vcF) = padefit_ParSet1(&mut SQRTrs, &mut 2)?;
    let (mut ac, mut dac) = padefit_ParSet1(&mut SQRTrs, &mut 3)?;
    ac *= iddfz0;
    dac *= iddfz0;
    let De = ecF - ecP - ac;
    let fzz4 = fz * zeta4;
    let ec = ecP + ac * fz + De * fzz4;
    let dec1 = vcP + dac * fz + (vcF - vcP - dac) * fzz4;
    let dec2 = ac * dfz + De * (4.0 * zeta3 * fz + zeta4 * dfz);
    let vc_up = dec1 + (1.0 - zeta) * dec2;
    let vc_dw = dec1 - (1.0 + zeta) * dec2;
    Ok((ec, vc_up, vc_dw))
}

/// Public VWN Padé fit and potential combination; `x` and `i` are unchanged.
pub fn padefit_ParSet1(x: &mut f64, i: &mut i32) -> Result<(f64, f64), CorrLdaIndexError> {
    const A: [f64; 3] = [0.0310907, 0.01554535, -0.01688686394039];
    const x0: [f64; 3] = [-0.10498, -0.32500, -0.0047584];
    const b: [f64; 3] = [3.72744, 7.06042, 1.13107];
    const c: [f64; 3] = [12.9352, 18.0578, 13.0045];
    const Q: [f64; 3] = [6.15199081975908, 4.73092690956011, 7.12310891781812];
    const tbQ: [f64; 3] = [1.21178334272806, 2.98479352354082, 0.31757762321188];
    const fx0: [f64; 3] = [12.5549141492, 15.8687885, 12.99914055888256];
    const bx0fx0: [f64; 3] = [-0.03116760867894, -0.14460061018521, -0.00041403379428];
    let j = checked_index("padefit_ParSet1", "i", *i, 3)?;
    let x = *x;

    let sqx = x * x;
    let xx0 = x - x0[j];
    let Qtxb = Q[j] / (2.0 * x + b[j]);
    let atg = Qtxb.atan();
    let fx = sqx + b[j] * x + c[j];
    let fit = A[j]
        * ((sqx / fx).ln() + tbQ[j] * atg
            - bx0fx0[j] * ((xx0 * xx0 / fx).ln() + (tbQ[j] + 4.0 * x0[j] / Q[j]) * atg));
    let txb = 2.0 * x + b[j];
    let txbfx = txb / fx;
    let itxbQ = 1.0 / (txb * txb + Q[j] * Q[j]);
    let dfit = fit - A[j] / 3.0
        + A[j] * x / 6.0
            * (txbfx
                + 4.0 * b[j] * itxbQ
                + bx0fx0[j] * (2.0 / xx0 - txbfx - 4.0 * (b[j] + 2.0 * x0[j]) * itxbQ));
    Ok((fit, dfit))
}

/// Public RPA Padé fit with its distinct literal tables and unchanged inputs.
pub fn padefit_ParSet2(x: &mut f64, i: &mut i32) -> Result<(f64, f64), CorrLdaIndexError> {
    const A: [f64; 3] = [0.0310907, 0.01554535, -0.01688686394039];
    const x0: [f64; 3] = [-0.409286, -0.743294, -0.228344];
    const b: [f64; 3] = [13.0720, 20.1231, 1.06835];
    const c: [f64; 3] = [42.7198, 101.578, 11.4813];
    const Q: [f64; 3] = [0.044899888641577, 1.171685277708971, 6.692072046645942];
    const tbQ: [f64; 3] = [582.273159042780890, 34.348984975465861, 0.319288254087299];
    const fx0: [f64; 3] = [37.537128437796000, 87.173106479036008, 11.289489669936000];
    const bx0fx0: [f64; 3] = [-0.142530524167984, -0.171582499414508, -0.021608710360898];
    let j = checked_index("padefit_ParSet2", "i", *i, 3)?;
    let x = *x;

    let sqx = x * x;
    let xx0 = x - x0[j];
    let Qtxb = Q[j] / (2.0 * x + b[j]);
    let atg = Qtxb.atan();
    let fx = sqx + b[j] * x + c[j];
    let fit = A[j]
        * ((sqx / fx).ln() + tbQ[j] * atg
            - bx0fx0[j] * ((xx0 * xx0 / fx).ln() + (tbQ[j] + 4.0 * x0[j] / Q[j]) * atg));
    let txb = 2.0 * x + b[j];
    let txbfx = txb / fx;
    let itxbQ = 1.0 / (txb * txb + Q[j] * Q[j]);
    let dfit = fit - A[j] / 3.0
        + A[j] * x / 6.0
            * (txbfx
                + 4.0 * b[j] * itxbQ
                + bx0fx0[j] * (2.0 / xx0 - txbfx - 4.0 * (b[j] + 2.0 * x0[j]) * itxbQ));
    Ok((fit, dfit))
}

/// VWN1 RPA spin correlation, returning `(ec, vc_up, vc_dw)`.
pub fn vwn1_rpa_spin(rs: f64, zeta: f64) -> Result<(f64, f64, f64), CorrLdaIndexError> {
    const A: [f64; 3] = [0.0310907, 0.01554535, -0.01688686394039];
    const x0: [f64; 3] = [-0.409286, -0.743294, -0.228344];
    const b: [f64; 3] = [13.0720, 20.1231, 1.06835];
    const c: [f64; 3] = [42.7198, 101.578, 11.4813];
    const Q: [f64; 3] = [0.044899888641577, 1.171685277708971, 6.692072046645942];
    const tbQ: [f64; 3] = [582.273159042780890, 34.348984975465861, 0.319288254087299];
    const fx0: [f64; 3] = [37.537128437796000, 87.173106479036008, 11.289489669936000];
    const bx0fx0: [f64; 3] = [-0.142530524167984, -0.171582499414508, -0.021608710360898];

    let cfz = 2.0_f64.powf(4.0 / 3.0) - 2.0;
    let cfz1 = 1.0 / cfz;
    let cfz2 = 4.0 / 3.0 * cfz1;
    let iddfz0 = 9.0 / 8.0 * cfz;
    let mut SQRTrs = rs.sqrt();
    let zeta3 = zeta.powi(3);
    let zeta4 = zeta3 * zeta;
    let trup = 1.0 + zeta;
    let trdw = 1.0 - zeta;
    let trup13 = trup.powf(1.0 / 3.0);
    let trdw13 = trdw.powf(1.0 / 3.0);
    let fz = cfz1 * (trup13 * trup + trdw13 * trdw - 2.0);
    let dfz = cfz2 * (trup13 - trdw13);
    let (ecP, vcP) = padefit_ParSet2(&mut SQRTrs, &mut 1)?;
    let (ecF, vcF) = padefit_ParSet2(&mut SQRTrs, &mut 2)?;
    let (mut ac, mut dac) = padefit_ParSet2(&mut SQRTrs, &mut 3)?;
    ac *= iddfz0;
    dac *= iddfz0;
    let De = ecF - ecP - ac;
    let fzz4 = fz * zeta4;
    let ec = ecP + ac * fz + De * fzz4;
    let dec1 = vcP + dac * fz + (vcF - vcP - dac) * fzz4;
    let dec2 = ac * dfz + De * (4.0 * zeta3 * fz + zeta4 * dfz);
    let vc_up = dec1 + (1.0 - zeta) * dec2;
    let vc_dw = dec1 - (1.0 + zeta) * dec2;
    Ok((ec, vc_up, vc_dw))
}

/// Perdew–Wang spin correlation with the three original inline channels.
#[must_use]
pub fn pw_spin(rs: f64, zeta: f64) -> (f64, f64, f64) {
    const a: f64 = 0.031091;
    const a1: f64 = 0.21370;
    const b1: f64 = 7.5957;
    const b2: f64 = 3.5876;
    const b3: f64 = 1.6382;
    const b4: f64 = 0.49294;
    const c0: f64 = a;
    const c1: f64 = 0.046644;
    const c2: f64 = 0.00664;
    const c3: f64 = 0.01043;
    const d0: f64 = 0.4335;
    const d1: f64 = 1.4408;
    const ap: f64 = 0.015545;
    const a1p: f64 = 0.20548;
    const b1p: f64 = 14.1189;
    const b2p: f64 = 6.1977;
    const b3p: f64 = 3.3662;
    const b4p: f64 = 0.62517;
    const c0p: f64 = ap;
    const c1p: f64 = 0.025599;
    const c2p: f64 = 0.00319;
    const c3p: f64 = 0.00384;
    const d0p: f64 = 0.3287;
    const d1p: f64 = 1.7697;
    const aa: f64 = 0.016887;
    const a1a: f64 = 0.11125;
    const b1a: f64 = 10.357;
    const b2a: f64 = 3.6231;
    const b3a: f64 = 0.88026;
    const b4a: f64 = 0.49671;
    const c0a: f64 = aa;
    const c1a: f64 = 0.035475;
    const c2a: f64 = 0.00188;
    const c3a: f64 = 0.00521;
    const d0a: f64 = 0.2240;
    const d1a: f64 = 0.3969;
    const fz0: f64 = 1.709921;

    let zeta2 = zeta * zeta;
    let zeta3 = zeta2 * zeta;
    let zeta4 = zeta3 * zeta;
    let rs12 = rs.sqrt();
    let rs32 = rs * rs12;
    let rs2 = rs.powi(2);
    let om = 2.0 * a * (b1 * rs12 + b2 * rs + b3 * rs32 + b4 * rs2);
    let dom = 2.0 * a * (0.5 * b1 * rs12 + b2 * rs + 1.5 * b3 * rs32 + 2.0 * b4 * rs2);
    let olog = (1.0 + 1.0 / om).ln();
    let epwc = -2.0 * a * (1.0 + a1 * rs) * olog;
    let vpwc = -2.0 * a * (1.0 + 2.0 / 3.0 * a1 * rs) * olog
        - 2.0 / 3.0 * a * (1.0 + a1 * rs) * dom / (om * (om + 1.0));
    let omp = 2.0 * ap * (b1p * rs12 + b2p * rs + b3p * rs32 + b4p * rs2);
    let domp = 2.0 * ap * (0.5 * b1p * rs12 + b2p * rs + 1.5 * b3p * rs32 + 2.0 * b4p * rs2);
    let ologp = (1.0 + 1.0 / omp).ln();
    let epwcp = -2.0 * ap * (1.0 + a1p * rs) * ologp;
    let vpwcp = -2.0 * ap * (1.0 + 2.0 / 3.0 * a1p * rs) * ologp
        - 2.0 / 3.0 * ap * (1.0 + a1p * rs) * domp / (omp * (omp + 1.0));
    let oma = 2.0 * aa * (b1a * rs12 + b2a * rs + b3a * rs32 + b4a * rs2);
    let doma = 2.0 * aa * (0.5 * b1a * rs12 + b2a * rs + 1.5 * b3a * rs32 + 2.0 * b4a * rs2);
    let ologa = (1.0 + 1.0 / oma).ln();
    let alpha = 2.0 * aa * (1.0 + a1a * rs) * ologa;
    let vpwca = 2.0 * aa * (1.0 + 2.0 / 3.0 * a1a * rs) * ologa
        + 2.0 / 3.0 * aa * (1.0 + a1a * rs) * doma / (oma * (oma + 1.0));
    let fz = ((1.0 + zeta).powf(4.0 / 3.0) + (1.0 - zeta).powf(4.0 / 3.0) - 2.0)
        / (2.0_f64.powf(4.0 / 3.0) - 2.0);
    let dfz = ((1.0 + zeta).powf(1.0 / 3.0) - (1.0 - zeta).powf(1.0 / 3.0)) * 4.0
        / (3.0 * (2.0_f64.powf(4.0 / 3.0) - 2.0));
    let ec = epwc + alpha * fz * (1.0 - zeta4) / fz0 + (epwcp - epwc) * fz * zeta4;
    let vc_up = vpwc
        + vpwca * fz * (1.0 - zeta4) / fz0
        + (vpwcp - vpwc) * fz * zeta4
        + (alpha / fz0 * (dfz * (1.0 - zeta4) - 4.0 * fz * zeta3)
            + (epwcp - epwc) * (dfz * zeta4 + 4.0 * fz * zeta3))
            * (1.0 - zeta);
    let vc_dw = vpwc + vpwca * fz * (1.0 - zeta4) / fz0 + (vpwcp - vpwc) * fz * zeta4
        - (alpha / fz0 * (dfz * (1.0 - zeta4) - 4.0 * fz * zeta3)
            + (epwcp - epwc) * (dfz * zeta4 + 4.0 * fz * zeta3))
            * (1.0 + zeta);
    (ec, vc_up, vc_dw)
}

/// The LSDA part of LYP, with only the original partial-density floors.
#[must_use]
pub fn lsd_lyp(rho: f64, zeta: f64) -> (f64, f64, f64) {
    const small: f64 = 1.0e-24;
    const a: f64 = 0.04918;
    const b: f64 = 0.132;
    const c: f64 = 0.2533;
    const d: f64 = 0.349;
    const cf: f64 = 2.87123400018819108;

    let mut ra = rho * 0.5 * (1.0 + zeta);
    ra = ra.max(small);
    let mut rb = rho * 0.5 * (1.0 - zeta);
    rb = rb.max(small);
    let rm3 = rho.powf(-1.0 / 3.0);
    let dr = 1.0 + d * rm3;
    let e1 = 4.0 * a * ra * rb / rho / dr;
    let or = (-c * rm3).exp() / dr * rm3.powf(11.0);
    let dor = -1.0 / 3.0 * rm3.powi(4) * or * (11.0 / rm3 - c - d / dr);
    let e2 = 2.0_f64.powf(11.0 / 3.0)
        * cf
        * a
        * b
        * or
        * ra
        * rb
        * (ra.powf(8.0 / 3.0) + rb.powf(8.0 / 3.0));
    let elyp = (-e1 - e2) / rho;
    let de1a = -e1 * (1.0 / 3.0 * d * rm3.powi(4) / dr + 1.0 / ra - 1.0 / rho);
    let de1b = -e1 * (1.0 / 3.0 * d * rm3.powi(4) / dr + 1.0 / rb - 1.0 / rho);
    let de2a = -2.0_f64.powf(11.0 / 3.0)
        * cf
        * a
        * b
        * (dor * ra * rb * (ra.powf(8.0 / 3.0) + rb.powf(8.0 / 3.0))
            + or * rb * (11.0 / 3.0 * ra.powf(8.0 / 3.0) + rb.powf(8.0 / 3.0)));
    let de2b = -2.0_f64.powf(11.0 / 3.0)
        * cf
        * a
        * b
        * (dor * ra * rb * (ra.powf(8.0 / 3.0) + rb.powf(8.0 / 3.0))
            + or * ra * (11.0 / 3.0 * rb.powf(8.0 / 3.0) + ra.powf(8.0 / 3.0)));
    let vlyp_up = de1a + de2a;
    let vlyp_dw = de1b + de2b;
    (elyp, vlyp_up, vlyp_dw)
}
