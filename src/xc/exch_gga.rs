// Derived from QE 7.6 XClib/qe_funct_exch_gga.f90, pinned commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2020 Quantum ESPRESSO group.
// GNU General Public License; see License and the reference distribution.

//! Native procedures from the original `exch_gga` module. The first four
//! kernels are `becke88`, `ggax`, nine-mode `pbex` and `becke88_spin`.
//! Additional ordinary and screened procedures are source ports whose
//! numerical validation is pending.
//!
//! Inputs are density in electrons/bohr³ and its squared gradient in
//! electrons²/bohr⁸. With electron number treated as dimensionless, `sx` is
//! the first four kernels' gradient-only energy-density correction in
//! Hartree/bohr³, `v1x` is in Hartree, and `v2x` is in Hartree·bohr⁵.
//! `v2x` is twice the derivative of `sx` with respect to the squared gradient.
//! Other procedures retain their individual original argument conventions:
//! `hcth` includes correlation, `optx` includes total exchange, and `sogga`
//! retains its literal `grho` expression. Screened helper argument and output
//! conventions are separate from the first four kernels' units.
//! Original powers, cancellation, zero divisions and other IEEE arithmetic
//! are retained. There is no density/gradient cutoff in these four bodies.
//! GGA dispatch, other kernels, Libxc and accelerator execution are separate
//! parts of the port. Screened procedures use the safe Rust math primitives.

#![allow(
    clippy::approx_constant,
    clippy::double_parens,
    clippy::excessive_precision,
    reason = "Retain original literals and expression order"
)]
#![allow(
    non_snake_case,
    non_upper_case_globals,
    reason = "Preserve exact QE declaration spelling"
)]

use std::error::Error;
use std::fmt;

/// An additional Rust safety boundary for an undefined original table access.
///
/// This type is not a QE error status or Fortran STOP. Invalid selectors yield
/// no numerical outputs; source-defined IEEE results are returned normally.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExchGgaIndexError {
    pub routine: &'static str,
    pub argument: &'static str,
    pub value: i32,
    pub lower: i32,
    pub upper: i32,
}

impl fmt::Display for ExchGgaIndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Rust bounds error in {}: {}={} is outside {}..={}",
            self.routine, self.argument, self.value, self.lower, self.upper
        )
    }
}

impl Error for ExchGgaIndexError {}

/// Becke88 gradient correction without Slater exchange: `(sx, v1x, v2x)`.
#[must_use]
pub fn becke88(rho: f64, grho: f64) -> (f64, f64, f64) {
    const beta: f64 = 0.0042;
    const third: f64 = 1.0 / 3.0;
    const two13: f64 = 1.259921049894873;

    let rho13 = rho.powf(third);
    let rho43 = rho13.powi(4);

    let xs = two13 * grho.sqrt() / rho43;
    let xs2 = xs * xs;

    let sa2b8 = (1.0 + xs2).sqrt();
    let shm1 = (xs + sa2b8).ln();

    let dd = 1.0 + 6.0 * beta * xs * shm1;
    let dd2 = dd * dd;

    let ee = 6.0 * beta * xs2 / sa2b8 - 1.0;
    let sx = two13 * grho / rho43 * (-beta / dd);

    let v1x = -(4.0 / 3.0) / two13 * xs2 * beta * rho13 * ee / dd2;
    let v2x = two13 * beta * (ee - dd) / (rho43 * dd2);
    (sx, v1x, v2x)
}

/// PW91 exchange gradient correction: `(sx, v1x, v2x)`.
#[must_use]
pub fn ggax(rho: f64, grho: f64) -> (f64, f64, f64) {
    const f1: f64 = 0.19645;
    const f2: f64 = 7.7956;
    const f3: f64 = 0.2743;
    const f4: f64 = 0.1508;
    const f5: f64 = 0.004;
    const fp1: f64 = -0.019292021296426;
    const fp2: f64 = 0.161620459673995;

    let rhom43 = rho.powf(-4.0 / 3.0);
    let s = fp2 * grho.sqrt() * rhom43;
    let s2 = s * s;
    let s3 = s2 * s;
    let s4 = s2 * s2;

    let exps = f4 * (-100.0 * s2).exp();
    // `as` is the original local name; Rust requires a raw identifier.
    let r#as = f3 - exps - f5 * s2;
    let sa2b8 = (1.0 + f2 * f2 * s2).sqrt();
    let shm1 = (f2 * s + sa2b8).ln();
    let bs = 1.0 + f1 * s * shm1 + f5 * s4;

    let das = (200.0 * exps - 2.0 * f5) * s;
    let dbs = f1 * (shm1 + f2 * s / sa2b8) + 4.0 * f5 * s3;
    let dls = das / r#as - dbs / bs;

    let sx = fp1 * grho * rhom43 * r#as / bs;
    let v1x = -4.0 / 3.0 * sx / rho * (1.0 + s * dls);
    let v2x = fp1 * rhom43 * r#as / bs * (2.0 + s * dls);
    (sx, v1x, v2x)
}

/// PBE-family gradient correction for all original `iflag=1..=9` modes.
///
/// Returns `(sx, v1x, v2x)`. The original modes are PBE, revised PBE,
/// PBEsol, PBEQ2D, optB88, optB86b, Engel–Vosko, RPBE and W31X.
/// Out-of-range table access has a Rust safety error; no extra floating-point
/// domain guard or removable-singularity shortcut is introduced.
pub fn pbex(rho: f64, grho: f64, iflag: i32) -> Result<(f64, f64, f64), ExchGgaIndexError> {
    const pi: f64 = 3.14159265358979323846;
    const third: f64 = 1.0 / 3.0;
    const c1: f64 = 0.75 / pi;
    const c2: f64 = 3.093667726280136;
    const c5: f64 = 4.0 * third;
    const c6: f64 = c2 * 2.51984210;
    const c7: f64 = 0.8;
    // The original DATA arrays have implicit SAVE and are never modified.
    const k: [f64; 9] = [0.804, 1.2450, 0.804, 0.804, 1.2, 0.0, 0.000, 0.8040, 1.10];
    const mu: [f64; 9] = [
        0.2195149727645171,
        0.2195149727645171,
        0.12345679012345679,
        0.12345679012345679,
        0.22,
        0.1234,
        0.000,
        0.2195149727645171,
        0.12345679012345679,
    ];
    const ev: [f64; 6] = [1.647127, 0.980118, 0.017399, 1.523671, 0.367229, 0.011282];

    // Additional Rust-only bounds check and zero-based subscript. Keep the
    // original one-based dummy `iflag` for every branch decision.
    if !(1..=9).contains(&iflag) {
        return Err(ExchGgaIndexError {
            routine: "pbex",
            argument: "iflag",
            value: iflag,
            lower: 1,
            upper: 9,
        });
    }
    let iflag_index = (iflag - 1) as usize;
    let (sx, v1x, v2x);

    match iflag {
        4 => {
            let agrho = grho.sqrt();
            let kf = c2 * rho.powf(third);
            let dsg = 0.5 / kf;
            let s1 = agrho * dsg / rho;
            let p = s1 * s1;
            let s = s1;
            let ak = 0.804;
            let amu = 10.0 / 81.0;
            let ab = 0.5217;
            let c = 2.0;
            let fx = ak - ak / (1.0 + amu * p / ak)
                + p.powi(2) * (1.0 + p) / (10.0_f64.powf(c) + p.powi(3))
                    * (-1.0 - ak + ak / (1.0 + amu * p / ak) + ab * p.powf(-0.1e1 / 0.4e1));

            let exunif = -c1 * kf;
            let sx_s = exunif * fx;

            let dxunif = exunif * third;

            // Every DBLE operand in the original is already REAL(DP).
            // Keep its expression grouping; `10**c` has a REAL exponent.
            let dfxdp = (1.0 / (1.0 + amu * p / ak).powi(2) * amu)
                + (2.0 * p * (1.0 + p) / (10.0_f64.powf(c) + p.powi(3))
                    * (-1.0 - ak + ak / (1.0 + amu * p / ak) + ab * p.powf(-0.1e1 / 0.4e1)))
                + (p.powi(2) / (10.0_f64.powf(c) + p.powi(3))
                    * (-1.0 - ak + ak / (1.0 + amu * p / ak) + ab * p.powf(-0.1e1 / 0.4e1)))
                - (3.0 * p.powi(4) * (1.0 + p) / (10.0_f64.powf(c) + p.powi(3)).powi(2)
                    * (-1.0 - ak + ak / (1.0 + amu * p / ak) + ab * p.powf(-0.1e1 / 0.4e1)))
                + (p.powi(2)) * (1.0 + p) / (10.0_f64.powf(c) + p.powi(3))
                    * (-(1.0 / (1.0 + amu * p / ak).powi(2) * amu)
                        - (ab * p.powf(-0.5e1 / 0.4e1)) / 0.4e1);

            let dfxds = dfxdp * 2.0 * s;
            let dfx = dfxds;
            let ds = -c5 * s1;

            v1x = sx_s + dxunif * fx + exunif * dfx * ds;
            v2x = exunif * dfx * dsg / agrho;
            sx = sx_s * rho;
        }
        5 | 9 => {
            let agrho = grho.sqrt();
            let kf = c2 * rho.powf(third);
            let dsg = 0.5 / kf;
            let s1 = agrho * dsg / rho;
            let ab = mu[iflag_index] / k[iflag_index];
            let p = s1 * c6;
            let c = (p + (p * p + 1.0).sqrt()).ln();
            let dfx1 = 1.0 + ab * s1 * c;
            let fx = mu[iflag_index] * s1 * s1 / dfx1;

            let exunif = -c1 * kf;
            let sx_s = exunif * fx;

            let dxunif = exunif * third;

            let dfx = 2.0 * fx / s1 - fx / dfx1 * (ab * c + ab * s1 / (p * p + 1.0).sqrt() * c6);
            let ds = -c5 * s1;

            v1x = sx_s + dxunif * fx + exunif * dfx * ds;
            v2x = exunif * dfx * dsg / agrho;
            sx = sx_s * rho;
        }
        6 => {
            let agrho = grho.sqrt();
            let kf = c2 * rho.powf(third);
            let dsg = 0.5 / kf;
            let s1 = agrho * dsg / rho;
            let p = mu[iflag_index] * s1 * s1;
            let fx = p / (1.0 + p).powf(c7);

            let exunif = -c1 * kf;
            let sx_s = exunif * fx;

            let dxunif = exunif * third;

            let dfx = 2.0 * mu[iflag_index] * s1 * fx * (1.0 + (1.0 - c7) * p) / (p * (1.0 + p));
            let ds = -c5 * s1;

            v1x = sx_s + dxunif * fx + exunif * dfx * ds;
            v2x = exunif * dfx * dsg / agrho;
            sx = sx_s * rho;
        }
        7 => {
            let agrho = grho.sqrt();
            let kf = c2 * rho.powf(third);
            let dsg = 0.5 / kf;
            let s1 = agrho * dsg / rho;
            let s2 = s1 * s1;
            let s = s2 * s2;
            let f1 = 1.0 + ev[0] * s2 + ev[1] * s + ev[2] * s * s2;
            let f2 = 1.0 + ev[3] * s2 + ev[4] * s + ev[5] * s * s2;
            let fx = f1 / f2 - 1.0;

            let exunif = -c1 * kf;
            let sx_s = exunif * fx;

            let dxunif = exunif * third;
            let ds = -c5 * s1;

            let mut dfx = ev[0] + 2.0 * ev[1] * s2 + 3.0 * ev[2] * s;
            let dfx1 = ev[3] + 2.0 * ev[4] * s2 + 3.0 * ev[5] * s;
            dfx = 2.0 * s1 * (dfx - f1 * dfx1 / f2) / f2;

            v1x = sx_s + dxunif * fx + exunif * dfx * ds;
            v2x = exunif * dfx * dsg / agrho;
            sx = sx_s * rho;
        }
        8 => {
            let agrho = grho.sqrt();
            let kf = c2 * rho.powf(third);
            let dsg = 0.5 / kf;
            let s1 = agrho * dsg / rho;
            let s2 = s1 * s1;
            let f1 = (-mu[iflag_index] * s2 / k[iflag_index]).exp();
            let f2 = 1.0 - f1;
            let fx = k[iflag_index] * f2;

            let exunif = -c1 * kf;
            let sx_s = exunif * fx;

            let dxunif = exunif * third;
            let ds = -c5 * s1;

            let dfx = 2.0 * mu[iflag_index] * s1 * (-mu[iflag_index] * s2 / k[iflag_index]).exp();

            v1x = sx_s + dxunif * fx + exunif * dfx * ds;
            v2x = exunif * dfx * dsg / agrho;
            sx = sx_s * rho;
        }
        _ => {
            // Original CASE DEFAULT, restricted to its defined modes 1,2,3.
            let agrho = grho.sqrt();
            let kf = c2 * rho.powf(third);
            let dsg = 0.5 / kf;
            let s1 = agrho * dsg / rho;
            let s2 = s1 * s1;
            let f1 = s2 * mu[iflag_index] / k[iflag_index];
            let f2 = 1.0 + f1;
            let f3 = k[iflag_index] / f2;
            let fx = k[iflag_index] - f3;

            let exunif = -c1 * kf;
            let sx_s = exunif * fx;

            let dxunif = exunif * third;
            let ds = -c5 * s1;

            let dfx1 = f2 * f2;
            let dfx = 2.0 * mu[iflag_index] * s1 / dfx1;

            v1x = sx_s + dxunif * fx + exunif * dfx * ds;
            v2x = exunif * dfx * dsg / agrho;
            sx = sx_s * rho;
        }
    }
    Ok((sx, v1x, v2x))
}

/// Spin-polarized Becke88 correction, in original OUT argument order:
/// `(sx_up, sx_dw, v1x_up, v1x_dw, v2x_up, v2x_dw)`.
#[must_use]
pub fn becke88_spin(
    rho_up: f64,
    rho_dw: f64,
    grho_up: f64,
    grho_dw: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    const beta: f64 = 0.0042;
    const third: f64 = 1.0 / 3.0;

    let mut rho13 = rho_up.powf(third);
    let mut rho43 = rho13.powi(4);
    let mut xs = grho_up.sqrt() / rho43;
    let mut xs2 = xs * xs;
    let mut sa2b8 = (1.0 + xs2).sqrt();
    let mut shm1 = (xs + sa2b8).ln();
    let mut dd = 1.0 + 6.0 * beta * xs * shm1;
    let mut dd2 = dd * dd;
    let mut ee = 6.0 * beta * xs2 / sa2b8 - 1.0;
    let sx_up = grho_up / rho43 * (-beta / dd);
    let v1x_up = -(4.0 / 3.0) * xs2 * beta * rho13 * ee / dd2;
    let v2x_up = beta * (ee - dd) / (rho43 * dd2);

    rho13 = rho_dw.powf(third);
    rho43 = rho13.powi(4);
    xs = grho_dw.sqrt() / rho43;
    xs2 = xs * xs;
    sa2b8 = (1.0 + xs2).sqrt();
    shm1 = (xs + sa2b8).ln();
    dd = 1.0 + 6.0 * beta * xs * shm1;
    dd2 = dd * dd;
    ee = 6.0 * beta * xs2 / sa2b8 - 1.0;
    let sx_dw = grho_dw / rho43 * (-beta / dd);
    let v1x_dw = -(4.0 / 3.0) * xs2 * beta * rho13 * ee / dd2;
    let v2x_dw = beta * (ee - dd) / (rho43 * dd2);

    (sx_up, sx_dw, v1x_up, v1x_dw, v2x_up, v2x_dw)
}

// Additional original module procedures. These source ports have not yet been
// numerically validated. `sogga` retains its literal argument convention
// without a square-root correction to the original formula.

/// HCTH/120 total exchange-correlation contribution: `(sx, v1x, v2x)`.
#[must_use]
#[allow(
    clippy::assign_op_pattern,
    reason = "Retain original assignment spelling"
)]
pub fn hcth(rho: f64, grho: f64) -> (f64, f64, f64) {
    const pi: f64 = 3.14159265358979323846;
    const o3: f64 = 1.0 / 3.0;
    const o34: f64 = 4.0 / 3.0;
    const fr83: f64 = 8.0 / 3.0;

    let r3q2 = 2.0_f64.powf(-o3);
    let r3pi = (3.0 / pi).powf(o3);
    let cg0 = [0.031091, 0.213700, 7.595700, 3.587600, 1.638200, 0.492940];
    let cg1 = [0.015545, 0.205480, 14.118900, 6.197700, 3.366200, 0.625170];
    let caa = [
        0.489508e0,
        -0.260699e0,
        0.432917e0,
        -0.199247e1,
        0.248531e1,
        0.200000e0,
    ];
    let cab = [
        0.514730e0,
        0.692982e1,
        -0.247073e2,
        0.231098e2,
        -0.113234e2,
        0.006000e0,
    ];
    let cx = [
        0.109163e1,
        -0.747215e0,
        0.507833e1,
        -0.410746e1,
        0.117173e1,
        0.004000e0,
    ];

    let gr = grho.sqrt();
    let rho_o3 = rho.powf(o3);
    let rho_o34 = rho.powf(o34);
    let xa = 1.25992105 * gr / rho_o34;
    let xa2 = xa * xa;
    let ra = 0.781592642 / rho_o3;
    let rab = r3q2 * ra;
    let dra_drho = -0.260530881 / rho_o34;
    let drab_drho = r3q2 * dra_drho;
    let (mut g, mut dg) = pwcorr(ra, &cg1);
    let era1 = g;
    let dera1_dra = dg;
    (g, dg) = pwcorr(rab, &cg0);
    let erab0 = g;
    let derab0_drab = dg;
    let ex = -0.75 * r3pi * rho_o34;
    let dex_drho = -r3pi * rho_o3;
    let mut uaa = caa[5] * xa2;
    uaa = uaa / (1.0 + uaa);
    let mut uab = cab[5] * xa2;
    uab = uab / (1.0 + uab);
    let mut ux = cx[5] * xa2;
    ux = ux / (1.0 + ux);
    let ffaa = rho * era1;
    let ffab = rho * erab0 - ffaa;
    let dffaa_drho = era1 + rho * dera1_dra * dra_drho;
    let dffab_drho = erab0 + rho * derab0_drab * drab_drho - dffaa_drho;
    let denaa = 1.0 / (1.0 + caa[5] * xa2);
    let denab = 1.0 / (1.0 + cab[5] * xa2);
    let denx = 1.0 / (1.0 + cx[5] * xa2);
    let f83rho = fr83 / rho;
    let bygr = 2.0 / gr;
    let gaa = caa[0] + uaa * (caa[1] + uaa * (caa[2] + uaa * (caa[3] + uaa * caa[4])));
    let gab = cab[0] + uab * (cab[1] + uab * (cab[2] + uab * (cab[3] + uab * cab[4])));
    let gx = cx[0] + ux * (cx[1] + ux * (cx[2] + ux * (cx[3] + ux * cx[4])));
    let taa =
        denaa * uaa * (caa[1] + uaa * (2.0 * caa[2] + uaa * (3.0 * caa[3] + uaa * 4.0 * caa[4])));
    let tab =
        denab * uab * (cab[1] + uab * (2.0 * cab[2] + uab * (3.0 * cab[3] + uab * 4.0 * cab[4])));
    let txx = denx * ux * (cx[1] + ux * (2.0 * cx[2] + ux * (3.0 * cx[3] + ux * 4.0 * cx[4])));
    let dgaa_drho = -f83rho * taa;
    let dgab_drho = -f83rho * tab;
    let dgx_drho = -f83rho * txx;
    let dgaa_dgr = bygr * taa;
    let dgab_dgr = bygr * tab;
    let dgx_dgr = bygr * txx;
    let sx = ex * gx + ffaa * gaa + ffab * gab;
    let v1x = dex_drho * gx
        + ex * dgx_drho
        + dffaa_drho * gaa
        + ffaa * dgaa_drho
        + dffab_drho * gab
        + ffab * dgab_drho;
    let v2x = (ex * dgx_dgr + ffaa * dgaa_dgr + ffab * dgab_dgr) / gr;
    (sx, v1x, v2x)
}

/// Original public module helper used by `hcth`: `(g, dg)`.
/// `c` retains all six original coefficients in their original order.
#[must_use]
pub fn pwcorr(r: f64, c: &[f64; 6]) -> (f64, f64) {
    let r12 = r.sqrt();
    let r32 = r * r12;
    let r2 = r * r;
    let rb = c[2] * r12 + c[3] * r + c[4] * r32 + c[5] * r2;
    let sb = 1.0 + 1.0 / (2.0 * c[0] * rb);
    let g = -2.0 * c[0] * (1.0 + c[1] * r) * sb.ln();
    let drb = c[2] / (2.0 * r12) + c[3] + 1.5 * c[4] * r12 + 2.0 * c[5] * r;
    let dg = (1.0 + c[1] * r) * drb / (rb * rb * sb) - 2.0 * c[0] * c[1] * sb.ln();
    (g, dg)
}

/// OPTX total exchange contribution: `(sx, v1x, v2x)`.
#[must_use]
#[allow(dead_code, reason = "Retain the original unused small parameter")]
#[allow(
    clippy::assign_op_pattern,
    reason = "Retain the original OPTX multiplication operand order"
)]
pub fn optx(rho: f64, grho: f64) -> (f64, f64, f64) {
    const small: f64 = 1.0e-30;
    const smal2: f64 = 1.0e-10;
    const o43: f64 = 4.0 / 3.0;
    const two13: f64 = 1.259921049894873;
    const two53: f64 = 3.174802103936399;
    const gam: f64 = 0.006;
    const a1cx: f64 = 0.9784571170284421;
    const a2: f64 = 1.43169;

    // Original MAX(grho,smal2); its compiler-specific IEEE edge behavior is a
    // separate unvalidated contract, not an added density or gradient cutoff.
    let gr = grho.max(smal2);
    let rho43 = rho.powf(o43);
    let xa = two13 * gr.sqrt() / rho43;
    let gamx2 = gam * xa * xa;
    let mut uden = 1.0e0 / (1.0e0 + gamx2);
    let uu = a2 * gamx2 * gamx2 * uden * uden;
    uden = rho43 * uu * uden;
    let sx = -rho43 * (a1cx + uu) / two13;
    let v1x = o43 * (sx + two53 * uden) / rho;
    let v2x = -two53 * uden / gr;
    (sx, v1x, v2x)
}

/// Wu-Cohen gradient-only exchange correction: `(sx, v1x, v2x)`.
#[must_use]
pub fn wcx(rho: f64, grho: f64) -> (f64, f64, f64) {
    const pi: f64 = 3.14159265358979323846;
    const third: f64 = 1.0 / 3.0;
    const c1: f64 = 0.75 / pi;
    const c2: f64 = 3.093667726280136;
    const c5: f64 = 4.0 * third;
    const teneightyone: f64 = 0.123456790123;
    const k: f64 = 0.804;
    const mu: f64 = 0.2195149727645171;
    const cwc: f64 = 0.00793746933516;

    let agrho = grho.sqrt();
    let kf = c2 * rho.powf(third);
    let dsg = 0.5 / kf;
    let s1 = agrho * dsg / rho;
    let s2 = s1 * s1;
    let es2 = (-s2).exp();
    let ds = -c5 * s1;
    let x1 = teneightyone * s2;
    let x2 = (mu - teneightyone) * s2 * es2;
    let x3 = (1.0 + cwc * s2 * s2).ln();
    let f1 = (x1 + x2 + x3) / k;
    let f2 = 1.0 + f1;
    let f3 = k / f2;
    let fx = k - f3;
    let exunif = -c1 * kf;
    let sx_s = exunif * fx;
    let dxunif = exunif * third;
    let dfx1 = f2 * f2;
    let dxds1 = teneightyone;
    let dxds2 = (mu - teneightyone) * es2 * (1.0 - s2);
    let dxds3 = 2.0 * cwc * s2 / (1.0 + cwc * s2 * s2);
    let dfx = 2.0 * s1 * (dxds1 + dxds2 + dxds3) / dfx1;
    let v1x = sx_s + dxunif * fx + exunif * dfx * ds;
    let v2x = exunif * dfx * dsg / agrho;
    let sx = sx_s * rho;
    (sx, v1x, v2x)
}

/// Revised PW86 gradient-only exchange correction: `(sx, v1x, v2x)`.
#[must_use]
pub fn rPW86(rho: f64, grho: f64) -> (f64, f64, f64) {
    const a: f64 = 1.851;
    const b: f64 = 17.33;
    const c: f64 = 0.163;
    const s_prefactor: f64 = 6.18733545256027;
    const Ax: f64 = -0.738558766382022;
    const four_thirds: f64 = 4.0 / 3.0;

    let grad_rho = grho.sqrt();
    let s = grad_rho / (s_prefactor * rho.powf(four_thirds));
    let s_2 = s.powi(2);
    let s_3 = s_2 * s;
    let s_4 = s_2.powi(2);
    let s_5 = s_3 * s_2;
    let s_6 = s_2 * s_4;
    let fs = (1.0 + a * s_2 + b * s_4 + c * s_6).powf(1.0 / 15.0);
    let sx = Ax * rho.powf(four_thirds) * (fs - 1.0);
    let df_ds = (1.0 / (15.0 * fs.powf(14.0))) * (2.0 * a * s + 4.0 * b * s_3 + 6.0 * c * s_5);
    let v1x = Ax
        * (four_thirds)
        * (rho.powf(1.0 / 3.0) * (fs - 1.0) - grad_rho / (s_prefactor * rho) * df_ds);
    let v2x = Ax * df_ds / (s_prefactor * grad_rho);
    (sx, v1x, v2x)
}

/// Cooper09 gradient-only exchange correction: `(sx, v1x, v2x)`.
#[must_use]
pub fn c09x(rho: f64, grho: f64) -> (f64, f64, f64) {
    const pi: f64 = 3.14159265358979323846;
    const third: f64 = 1.0 / 3.0;
    const c1: f64 = 0.75 / pi;
    const c2: f64 = 3.093667726280136;
    const c5: f64 = 4.0 * third;
    // Original DATA scalars have implicit SAVE and are never modified.
    const kappa: f64 = 1.245;
    const mu: f64 = 0.0617;
    const alpha: f64 = 0.0483;

    let agrho = grho.sqrt();
    let kf = c2 * rho.powf(third);
    let dsg = 0.5 / kf;
    let s1 = agrho * dsg / rho;
    let s2 = s1 * s1;
    let ds = -c5 * s1;
    let f1 = (-alpha * s2).exp();
    let f2 = (-alpha * s2 / 2.0).exp();
    let f3 = mu * s2 * f1;
    let fx = f3 + kappa * (1.0 - f2);
    let exunif = -c1 * kf;
    let sx_s = exunif * fx;
    let dxunif = exunif * third;
    let dfx1 = 2.0 * mu * s1 * (1.0 - alpha * s2) * f1;
    let dfx2 = kappa * alpha * s1 * f2;
    let dfx = dfx1 + dfx2;
    let v1x = sx_s + dxunif * fx + exunif * dfx * ds;
    let v2x = exunif * dfx * dsg / agrho;
    let sx = sx_s * rho;
    (sx, v1x, v2x)
}

/// SOGGA literal original argument contract: `(sx, v1x, v2x)`.
/// The source uses `grho / rho43` directly; no square root is inserted.
#[must_use]
#[allow(dead_code, reason = "Retain all original parameter declarations")]
pub fn sogga(rho: f64, grho: f64) -> (f64, f64, f64) {
    const one: f64 = 1.0;
    const two: f64 = 2.0;
    const three: f64 = 3.0;
    const four: f64 = 4.0;
    const eight: f64 = 8.0;
    const f13: f64 = one / three;
    const f23: f64 = two / three;
    const f43: f64 = four / three;
    const f34: f64 = three / four;
    const f83: f64 = eight / three;
    const f12: f64 = one / two;
    const mu: f64 = 0.12346;
    const kapa: f64 = 0.552;
    const pi: f64 = 3.14159265358979323846;

    let CX = f34 * (three / pi).powf(f13);
    let denom = four * (three * pi.powf(two)).powf(f23);
    let C1 = mu / denom;
    let C2 = mu / (kapa * denom);
    let rho43 = rho.powf(f43);
    let xs = grho / rho43;
    let xs2 = xs * xs;
    let dxs2_drho = -f83 * xs2 / rho;
    let dxs2_dgrho2 = one / rho.powf(f83);
    let ex = -CX * rho43;
    let dex_drho = -f43 * CX * rho.powf(f13);
    let Fso = kapa * (one - (-C2 * xs2).exp());
    let Fpbe = C1 * xs2 / (one + C2 * xs2);
    let Fx = f12 * (Fpbe + Fso);
    let dFx_dxs2 = f12 * (C1 / ((one + C2 * xs2).powi(2)) + C1 * (-C2 * xs2).exp());
    let sx = Fx * ex;
    let v1x = dex_drho * Fx + ex * dFx_dxs2 * dxs2_drho;
    let v2x = two * ex * dFx_dxs2 * dxs2_dgrho2;
    (sx, v1x, v2x)
}

/// Original PW86 gradient-only exchange correction: `(sx, v1x, v2x)`.
#[must_use]
pub fn PW86(rho: f64, grho: f64) -> (f64, f64, f64) {
    const a: f64 = 1.296;
    const b: f64 = 14.0;
    const c: f64 = 0.2;
    const s_prefactor: f64 = 6.18733545256027;
    const Ax: f64 = -0.738558766382022;
    const four_thirds: f64 = 4.0 / 3.0;

    let grad_rho = grho.sqrt();
    let s = grad_rho / (s_prefactor * rho.powf(four_thirds));
    let s_2 = s.powi(2);
    let s_3 = s_2 * s;
    let s_4 = s_2.powi(2);
    let s_5 = s_3 * s_2;
    let s_6 = s_2 * s_4;
    let fs = (1.0 + a * s_2 + b * s_4 + c * s_6).powf(1.0 / 15.0);
    let sx = Ax * rho.powf(four_thirds) * (fs - 1.0);
    let df_ds = (1.0 / (15.0 * fs.powf(14.0))) * (2.0 * a * s + 4.0 * b * s_3 + 6.0 * c * s_5);
    let v1x = Ax
        * (four_thirds)
        * (rho.powf(1.0 / 3.0) * (fs - 1.0) - grad_rho / (s_prefactor * rho) * df_ds);
    let v2x = Ax * df_ds / (s_prefactor * grad_rho);
    (sx, v1x, v2x)
}

/// Becke86b gradient-only exchange correction: `(sx, v1x, v2x)`.
#[must_use]
pub fn becke86b(rho: f64, grho: f64) -> (f64, f64, f64) {
    const beta: f64 = 0.00375;
    const gamma: f64 = 0.007;

    let arho = 0.5 * rho;
    let agrho = 0.25 * grho;
    let rdg2_43 = agrho / arho.powf(4.0 / 3.0);
    let rdg2_73 = rdg2_43 / arho;
    let rdg2_83 = rdg2_43 * rdg2_43 / agrho;
    let rdg2_4 = rdg2_43 * rdg2_83 / agrho;
    let rdg4_5 = rdg2_73 * rdg2_83;
    let sgp1 = 1.0 + gamma * rdg2_83;
    let sgp1_45 = sgp1.powf(-4.0 / 5.0);
    let sgp1_95 = sgp1_45 / sgp1;
    let sx = -2.0 * beta * agrho / arho.powf(4.0 / 3.0) * sgp1_45;
    let v1x = -beta * (-4.0 / 3.0 * rdg2_73 * sgp1_45 + 32.0 / 15.0 * gamma * rdg4_5 * sgp1_95);
    let v2x = -beta * (sgp1_45 * rdg2_43 / agrho - 4.0 / 5.0 * gamma * rdg2_4 * sgp1_95);
    (sx, v1x, v2x)
}

/// Four original B86b-family modes: `(sx, v1x, v2x)`.
/// Only the undefined out-of-range source table access becomes a Rust error.
pub fn b86b(rho: f64, grho: f64, iflag: i32) -> Result<(f64, f64, f64), ExchGgaIndexError> {
    const pi: f64 = 3.14159265358979323846;
    const third: f64 = 1.0 / 3.0;
    const c1: f64 = 0.75 / pi;
    const c2: f64 = 3.093667726280136;
    const c5: f64 = 4.0 * third;
    const k: [f64; 4] = [0.5757, 1.0000, 0.711357, 0.58];
    const mu: [f64; 4] = [0.2449, 0.1234, 0.1234, 0.12345679012345679];

    // Additional Rust safety boundary/index; the source dummy is unchanged.
    if !(1..=4).contains(&iflag) {
        return Err(ExchGgaIndexError {
            routine: "b86b",
            argument: "iflag",
            value: iflag,
            lower: 1,
            upper: 4,
        });
    }
    let iflag_index = (iflag - 1) as usize;
    let agrho = grho.sqrt();
    let kf = c2 * rho.powf(third);
    let dsg = 0.5 / kf;
    let s1 = agrho * dsg / rho;
    let s2 = s1 * s1;
    let ds = -c5 * s1;
    let f1 = mu[iflag_index] * s2;
    let f2 = 1.0 + mu[iflag_index] * s2 / k[iflag_index];
    let f3 = f2.powf(4.0 / 5.0);
    let fx = f1 / f3;
    let exunif = -c1 * kf;
    let sx_s = exunif * fx;
    let dxunif = exunif * third;
    let dfx1 = 1.0 + (1.0 / 5.0) * mu[iflag_index] * s2 / k[iflag_index];
    let dfx = 2.0 * mu[iflag_index] * s1 * dfx1 / (f2 * f3);
    let v1x = sx_s + dxunif * fx + exunif * dfx * ds;
    let v2x = exunif * dfx * dsg / agrho;
    let sx = sx_s * rho;
    Ok((sx, v1x, v2x))
}

/// vdW-DF3-mc gradient-only exchange correction: `(sx, v1x, v2x)`.
#[must_use]
pub fn W3MX(rho: f64, grho: f64) -> (f64, f64, f64) {
    const pi: f64 = 3.14159265358979323846;
    const c1: f64 = 3.0 * pi * pi;
    const c2: f64 = -3.0 / (4.0 * pi);
    const third: f64 = 1.0 / 3.0;
    const ft: f64 = 4.0 / 3.0;
    const mu: f64 = 0.12345679012345679;
    const s0: f64 = 1.5;
    const s02: f64 = s0 * s0;
    const A0: f64 = 0.275;
    const kappa: f64 = 0.88;

    let absgrho = grho.sqrt();
    let kf = (c1 * rho).powf(third);
    let s = absgrho / (2.0 * kf * rho);
    let s2 = s * s;
    let exunif = c2 * kf;
    let aa = (5.0 * A0 - 8.0 * mu * s0) / (8.0 * s0 * s02);
    let bb = (-3.0 * A0 + 4.0 * mu * s0) / (12.0 * s0 * s02 * s02);
    let cc = -0.075 * kappa * s02 - 1.4375 * (A0 * s0.powf(2.6) - 0.4 * kappa * s02);
    let dd = 0.03333 * kappa * s02 * s02 + 0.3611 * (A0 * s0.powf(4.6) - 0.4 * kappa * s02 * s02);
    let (fx, dfxds);
    if s < s0 {
        let fx_small = mu * s2 + aa * s2 * s2 + bb * s2 * s2 * s2;
        fx = fx_small;
        dfxds = 2.0 * mu * s + 4.0 * aa * s * s2 + 6.0 * bb * s2 * s2 * s;
    } else {
        let fx_small_s0 = mu * s02 + aa * s02 * s02 + bb * s02 * s02 * s02;
        let fx_large = kappa * s.powf(0.4) + cc * s.powf(-1.6) + dd * s.powf(-3.6);
        let fx_large_s0 = kappa * s0.powf(0.4) + cc * s0.powf(-1.6) + dd * s0.powf(-3.6);
        fx = fx_large - fx_large_s0 + fx_small_s0;
        dfxds = 0.4 * kappa * s.powf(-0.6) - 1.6 * cc * s.powf(-2.6) - 3.6 * dd * s.powf(-4.6);
    }
    let sx = rho * exunif * fx;
    let v1x = ft * exunif * (fx - s * dfxds);
    let v2x = c2 * dfxds / (2.0 * absgrho);
    (sx, v1x, v2x)
}

/// vdW-DF1-cx gradient-only exchange correction: `(sx, v1x, v2x)`.
#[must_use]
pub fn cx13(rho: f64, grho: f64) -> (f64, f64, f64) {
    const alp: f64 = 0.021789;
    const beta: f64 = 1.15;
    const a: f64 = 1.851;
    const b: f64 = 17.33;
    const c: f64 = 0.163;
    const mu_LM: f64 = 0.09434;
    const s_prefactor: f64 = 6.18733545256027;
    const Ax: f64 = -0.738558766382022;
    const four_thirds: f64 = 4.0 / 3.0;

    let grad_rho = grho.sqrt();
    let s = grad_rho / (s_prefactor * rho.powf(four_thirds));
    let s_2 = s * s;
    let s_3 = s_2 * s;
    let s_4 = s_2 * s_2;
    let s_5 = s_3 * s_2;
    let s_6 = s_2 * s_2 * s_2;
    let fs_rPW86 = (1.0 + a * s_2 + b * s_4 + c * s_6).powf(1.0 / 15.0);
    let fs =
        1.0 / (1.0 + alp * s_6) * (1.0 + mu_LM * s_2) + alp * s_6 / (beta + alp * s_6) * fs_rPW86;
    let sx = Ax * rho.powf(four_thirds) * (fs - 1.0);
    let df_rPW86_ds =
        (1.0 / (15.0 * fs_rPW86.powf(14.0))) * (2.0 * a * s + 4.0 * b * s_3 + 6.0 * c * s_5);
    let df_ds = 1.0 / (1.0 + alp * s_6).powi(2)
        * (2.0 * mu_LM * s * (1.0 + alp * s_6) - 6.0 * alp * s_5 * (1.0 + mu_LM * s_2))
        + alp * s_6 / (beta + alp * s_6) * df_rPW86_ds
        + 6.0 * alp * s_5 * fs_rPW86 / (beta + alp * s_6) * (1.0 - alp * s_6 / (beta + alp * s_6));
    let v1x = Ax
        * (four_thirds)
        * (rho.powf(1.0 / 3.0) * (fs - 1.0) - grad_rho / (s_prefactor * rho) * df_ds);
    let v2x = Ax * df_ds / (s_prefactor * grad_rho);
    (sx, v1x, v2x)
}

// Original screened procedures remain in this same `exch_gga` module.
include!("exch_gga_screened.rs");
