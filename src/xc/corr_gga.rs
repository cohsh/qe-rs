// Derived from QE 7.6 XClib/qe_funct_corr_gga.f90, fixed commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2020 Quantum ESPRESSO group.
// GNU General Public License; see License and the reference distribution.

//! Native procedures of the original `corr_gga` module.
//!
//! Ordinary outputs `(sc, v1c, v2c)` are the original correlation-gradient
//! correction in native Hartree atomic units: energy density in Hartree/bohr^3,
//! density potential in Hartree, and gradient potential in Hartree*bohr^5.
//! `rho` is density and `grho` is its squared gradient. Direct calls retain
//! original powers, cancellation, zero divisions and assigned IEEE values;
//! driver thresholds, absolute-density conversion and scaling are separate.
//! These source translations have not yet been compiled or numerically accepted.

#![allow(
    non_snake_case,
    non_upper_case_globals,
    reason = "Preserve original declaration spelling"
)]
#![allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "Retain original literals and expression order"
)]

use super::corr_lda::{pw, pw_spin};

/// Additional Rust safety information for an undefined original table access.
/// This is not an original QE diagnostic or STOP.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CorrGgaIndexError {
    pub routine: &'static str,
    pub argument: &'static str,
    pub value: i32,
    pub lower: i32,
    pub upper: i32,
}

impl std::fmt::Display for CorrGgaIndexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Rust bounds error in {}: {}={} is outside {}..={}",
            self.routine, self.argument, self.value, self.lower, self.upper
        )
    }
}
impl std::error::Error for CorrGgaIndexError {}

// Additional Rust safety helper. The one-based source selector is never
// overwritten by the distinct zero-based index returned here.
fn corr_gga_checked_index(
    routine: &'static str,
    argument: &'static str,
    value: i32,
    upper: i32,
) -> Result<usize, CorrGgaIndexError> {
    if !(1..=upper).contains(&value) {
        return Err(CorrGgaIndexError {
            routine,
            argument,
            value,
            lower: 1,
            upper,
        });
    }
    Ok((value - 1) as usize)
}

/// Original perdew86 correlation correction; source lines 19..68.
#[must_use]
#[allow(
    unused_mut,
    unused_variables,
    unused_assignments,
    unused_parens,
    dead_code
)]
#[allow(
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    clippy::double_parens
)]
pub fn perdew86(rho: f64, grho: f64) -> (f64, f64, f64) {
    let mut sc: f64;
    let mut v1c: f64;
    let mut v2c: f64;
    const p1: f64 = 0.023266_f64;
    const p2: f64 = 7.389e-6_f64;
    const p3: f64 = 8.723_f64;
    const p4: f64 = 0.472_f64;
    const pc1: f64 = 0.001667_f64;
    const pc2: f64 = 0.002568_f64;
    const pci: f64 = (pc1 + pc2);
    const third: f64 = (1.0_f64 / 3.0_f64);
    const pi34: f64 = 0.6203504908994_f64;
    let mut rho13: f64;
    let mut rho43: f64;
    let mut rs: f64;
    let mut rs2: f64;
    let mut rs3: f64;
    let mut cna: f64;
    let mut cnb: f64;
    let mut cn: f64;
    let mut drs: f64;
    let mut dcna: f64;
    let mut dcnb: f64;
    let mut dcn: f64;
    let mut phi: f64;
    let mut ephi: f64;
    rho13 = (rho).powf(third);
    rho43 = (rho13).powi(4_i32);
    rs = (pi34 / rho13);
    rs2 = (rs * rs);
    rs3 = (rs * rs2);
    cna = ((pc2 + (p1 * rs)) + (p2 * rs2));
    cnb = (((1.0_f64 + (p3 * rs)) + (p4 * rs2)) + ((1.0e4_f64 * p2) * rs3));
    cn = (pc1 + (cna / cnb));
    drs = (-((third * pi34) / rho43));
    dcna = ((p1 + ((2.0_f64 * p2) * rs)) * drs);
    dcnb = (((p3 + ((2.0_f64 * p4) * rs)) + ((3.0e4_f64 * p2) * rs2)) * drs);
    dcn = ((dcna / cnb) - ((cna / (cnb * cnb)) * dcnb));
    phi = ((((0.192_f64 * pci) / cn) * (grho).sqrt()) * (rho).powf((-(7.0_f64 / 6.0_f64))));
    ephi = (-phi).exp();
    sc = (((grho / rho43) * cn) * ephi);
    v1c = (sc
        * ((((1.0_f64 + phi) * dcn) / cn)
            - (((4.0_f64 / 3.0_f64) - ((7.0_f64 / 6.0_f64) * phi)) / rho)));
    v2c = (((cn * ephi) / rho43) * (2.0_f64 - phi));
    (sc, v1c, v2c)
}

/// Original ggac correlation correction; source lines 72..148.
#[must_use]
#[allow(
    unused_mut,
    unused_variables,
    unused_assignments,
    unused_parens,
    dead_code
)]
#[allow(
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    clippy::double_parens
)]
pub fn ggac(rho: f64, grho: f64) -> (f64, f64, f64) {
    let mut sc: f64;
    let mut v1c: f64;
    let mut v2c: f64;
    let mut rs: f64;
    let mut ec: f64;
    let mut vc: f64;
    const al: f64 = 0.09_f64;
    const pa: f64 = 0.023266_f64;
    const pb: f64 = 7.389e-6_f64;
    const pc: f64 = 8.723_f64;
    const pd: f64 = 0.472_f64;
    const cx: f64 = (-0.001667_f64);
    const cxc0: f64 = 0.002568_f64;
    const cc0: f64 = ((-cx) + cxc0);
    const third: f64 = (1.0_f64 / 3.0_f64);
    const pi34: f64 = 0.6203504908994_f64;
    const nu: f64 = 15.755920349483144_f64;
    const be: f64 = (nu * cc0);
    const xkf: f64 = 1.919158292677513_f64;
    const xks: f64 = 1.128379167095513_f64;
    let mut kf: f64;
    let mut ks: f64;
    let mut rs1: f64;
    let mut rs2: f64;
    let mut rs3: f64;
    let mut t: f64;
    let mut expe: f64;
    let mut af: f64;
    let mut bf: f64;
    let mut y: f64;
    let mut xy: f64;
    let mut qy: f64;
    let mut s1: f64;
    let mut h0: f64;
    let mut dh0: f64;
    let mut ddh0: f64;
    let mut ee: f64;
    let mut cn: f64;
    let mut dcn: f64;
    let mut cna: f64;
    let mut dcna: f64;
    let mut cnb: f64;
    let mut dcnb: f64;
    let mut h1: f64;
    let mut dh1: f64;
    let mut ddh1: f64;
    rs = (pi34 / (rho).powf(third));
    (ec, vc) = pw(rs, 1_i32).expect("original pw iflag=1 is valid");
    rs1 = rs;
    rs2 = (rs1 * rs1);
    rs3 = (rs1 * rs2);
    kf = (xkf / rs1);
    ks = (xks * (kf).sqrt());
    t = ((grho).sqrt() / ((2.0_f64 * ks) * rho));
    expe = (-(((2.0_f64 * al) * ec) / (be * be))).exp();
    af = (((2.0_f64 * al) / be) * (1.0_f64 / (expe - 1.0_f64)));
    bf = (expe * (vc - ec));
    y = ((af * t) * t);
    xy = ((1.0_f64 + y) / ((1.0_f64 + y) + (y * y)));
    qy = (((y * y) * (2.0_f64 + y)) / ((1.0_f64 + y) + (y * y)).powi(2_i32));
    s1 = (1.0_f64 + (((((2.0_f64 * al) / be) * t) * t) * xy));
    h0 = (((be * be) / (2.0_f64 * al)) * (s1).ln());
    dh0 = ((((be * t) * t) / s1)
        * ((-((7.0_f64 / 3.0_f64) * xy)) - (qy * (((af * bf) / be) - (7.0_f64 / 3.0_f64)))));
    ddh0 = (((be / (((2.0_f64 * ks) * ks) * rho)) * (xy - qy)) / s1);
    ee = (-(100.0_f64 * ((ks / kf) * t).powi(2_i32)));
    cna = ((cxc0 + (pa * rs1)) + (pb * rs2));
    dcna = ((pa * rs1) + ((2.0_f64 * pb) * rs2));
    cnb = (((1.0_f64 + (pc * rs1)) + (pd * rs2)) + ((1.0e4_f64 * pb) * rs3));
    dcnb = (((pc * rs1) + ((2.0_f64 * pd) * rs2)) + ((3.0e4_f64 * pb) * rs3));
    cn = ((cna / cnb) - cx);
    dcn = ((dcna / cnb) - ((cna * dcnb) / (cnb * cnb)));
    h1 = ((((nu * ((cn - cc0) - ((3.0_f64 / 7.0_f64) * cx))) * t) * t) * (ee).exp());
    dh1 = (-(third * ((h1 * (7.0_f64 + (8.0_f64 * ee))) + ((((nu * t) * t) * (ee).exp()) * dcn))));
    ddh1 = ((((2.0_f64 * h1) * (1.0_f64 + ee)) * rho) / grho);
    sc = (rho * (h0 + h1));
    v1c = (((h0 + h1) + dh0) + dh1);
    v2c = (ddh0 + ddh1);
    (sc, v1c, v2c)
}

/// Original glyp correlation correction; source lines 152..191.
#[must_use]
#[allow(
    unused_mut,
    unused_variables,
    unused_assignments,
    unused_parens,
    dead_code
)]
#[allow(
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    clippy::double_parens
)]
pub fn glyp(rho: f64, grho: f64) -> (f64, f64, f64) {
    let mut sc: f64;
    let mut v1c: f64;
    let mut v2c: f64;
    const a: f64 = 0.04918_f64;
    const b: f64 = 0.132_f64;
    const c: f64 = 0.2533_f64;
    const d: f64 = 0.349_f64;
    let mut rhom13: f64;
    let mut rhom43: f64;
    let mut rhom53: f64;
    let mut om: f64;
    let mut xl: f64;
    let mut ff: f64;
    let mut dom: f64;
    let mut dxl: f64;
    rhom13 = (rho).powf((-(1.0_f64 / 3.0_f64)));
    om = ((-(c * rhom13)).exp() / (1.0_f64 + (d * rhom13)));
    xl = (1.0_f64
        + ((7.0_f64 / 3.0_f64) * ((c * rhom13) + ((d * rhom13) / (1.0_f64 + (d * rhom13))))));
    ff = (((a * b) * grho) / 24.0_f64);
    rhom53 = (rhom13).powi(5_i32);
    sc = (((ff * rhom53) * om) * xl);
    dom = (-((om * ((c + d) + ((c * d) * rhom13))) / (1.0e0_f64 + (d * rhom13))));
    dxl = (((7.0e0_f64 / 3.0e0_f64)
        * (((c + d) + (((2.0e0_f64 * c) * d) * rhom13)) + (((c * d) * d) * (rhom13).powi(2_i32))))
        / (1.0e0_f64 + (d * rhom13)).powi(2_i32));
    rhom43 = (rhom13).powi(4_i32);
    v1c = (-(((ff * rhom43) / 3.0e0_f64)
        * (((((5.0e0_f64 * rhom43) * om) * xl) + ((rhom53 * dom) * xl)) + ((rhom53 * om) * dxl))));
    v2c = ((2.0e0_f64 * sc) / grho);
    (sc, v1c, v2c)
}

/// Original pbec correlation correction; source lines 195..259.
#[allow(
    unused_mut,
    unused_variables,
    unused_assignments,
    unused_parens,
    dead_code
)]
#[allow(
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    clippy::double_parens
)]
pub fn pbec(rho: f64, grho: f64, iflag: i32) -> Result<(f64, f64, f64), CorrGgaIndexError> {
    let iflag_index = corr_gga_checked_index("pbec", "iflag", iflag, 3)?;
    let mut sc: f64;
    let mut v1c: f64;
    let mut v2c: f64;
    const ga: f64 = 0.0310906908696548950_f64;
    const be: [f64; 3] = [0.06672455060314922_f64, 0.046_f64, 0.06672455060314922_f64];
    const third: f64 = (1.0e0_f64 / 3.0e0_f64);
    const pi34: f64 = 0.6203504908994e0_f64;
    const xkf: f64 = 1.919158292677513e0_f64;
    const xks: f64 = 1.128379167095513e0_f64;
    let mut rs: f64;
    let mut ec: f64;
    let mut vc: f64;
    let mut kf: f64;
    let mut ks: f64;
    let mut t: f64;
    let mut expe: f64;
    let mut af: f64;
    let mut bf: f64;
    let mut y: f64;
    let mut xy: f64;
    let mut qy: f64;
    let mut s1: f64;
    let mut h0: f64;
    let mut dh0: f64;
    let mut ddh0: f64;
    let mut sc2D: f64;
    let mut v1c2D: f64;
    let mut v2c2D: f64;
    rs = (pi34 / (rho).powf(third));
    (ec, vc) = pw(rs, 1_i32).expect("original pw iflag=1 is valid");
    kf = (xkf / rs);
    ks = (xks * (kf).sqrt());
    t = ((grho).sqrt() / ((2.0_f64 * ks) * rho));
    expe = (-(ec / ga)).exp();
    af = ((be[iflag_index] / ga) * (1.0_f64 / (expe - 1.0_f64)));
    bf = (expe * (vc - ec));
    y = ((af * t) * t);
    xy = ((1.0_f64 + y) / ((1.0_f64 + y) + (y * y)));
    qy = (((y * y) * (2.0_f64 + y)) / ((1.0_f64 + y) + (y * y)).powi(2_i32));
    s1 = (1.0_f64 + ((((be[iflag_index] / ga) * t) * t) * xy));
    h0 = (ga * (s1).ln());
    dh0 = ((((be[iflag_index] * t) * t) / s1)
        * ((-((7.0_f64 / 3.0_f64) * xy))
            - (qy * (((af * bf) / be[iflag_index]) - (7.0_f64 / 3.0_f64)))));
    ddh0 = (((be[iflag_index] / (((2.0_f64 * ks) * ks) * rho)) * (xy - qy)) / s1);
    sc = (rho * h0);
    v1c = (h0 + dh0);
    v2c = ddh0;
    if (iflag == 3_i32) {
        (sc2D, v1c2D, v2c2D) = cpbe2d(rho, grho);
        sc = (sc + sc2D);
        v1c = (v1c + v1c2D);
        v2c = (v2c + v2c2D);
    }
    Ok((sc, v1c, v2c))
}

/// Original cpbe2d correlation correction; source lines 625..855.
#[must_use]
#[allow(
    unused_mut,
    unused_variables,
    unused_assignments,
    unused_parens,
    dead_code
)]
#[allow(
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    clippy::double_parens
)]
pub fn cpbe2d(rho: f64, grho: f64) -> (f64, f64, f64) {
    let mut sc: f64;
    let mut v1c: f64;
    let mut v2c: f64;
    const pi: f64 = 3.14159265358979323846e0_f64;
    const ex1: f64 = 0.333333333333333333_f64;
    const ex2: f64 = 1.166666666666667_f64;
    const ex3: f64 = (ex2 + 1.0_f64);
    let mut fac1: f64;
    let mut fac2: f64;
    let mut zeta: f64;
    let mut phi: f64;
    let mut gr: f64;
    let mut rs: f64;
    let mut drsdn: f64;
    let mut akf: f64;
    let mut aks: f64;
    let mut t: f64;
    let mut dtdn: f64;
    let mut dtdgr: f64;
    let mut p: f64;
    let mut a: f64;
    let mut g: f64;
    let mut alpha1: f64;
    let mut beta1: f64;
    let mut beta2: f64;
    let mut beta3: f64;
    let mut beta4: f64;
    let mut dgdrs: f64;
    let mut epsc: f64;
    let mut depscdrs: f64;
    let mut c: f64;
    let mut gamma1: f64;
    let mut beta: f64;
    let mut aa: f64;
    let mut cg: f64;
    let mut h: f64;
    let mut dhdaa: f64;
    let mut dhdt: f64;
    let mut dhdrs: f64;
    let mut epscpbe: f64;
    let mut depscpbedrs: f64;
    let mut depscpbedt: f64;
    let mut a0: f64;
    let mut a1: f64;
    let mut a2: f64;
    let mut b0: f64;
    let mut b1: f64;
    let mut b2: f64;
    let mut c0: f64;
    let mut c1: f64;
    let mut c2: f64;
    let mut e0: f64;
    let mut e1: f64;
    let mut e2: f64;
    let mut f0: f64;
    let mut f1: f64;
    let mut f2: f64;
    let mut g0: f64;
    let mut g1: f64;
    let mut g2: f64;
    let mut h0: f64;
    let mut h1: f64;
    let mut h2: f64;
    let mut d0: f64;
    let mut d1: f64;
    let mut d2: f64;
    let mut ff: f64;
    let mut dffdt: f64;
    let mut rs3d: f64;
    let mut rs2d: f64;
    let mut drs2ddrs3d: f64;
    let mut eps2d: f64;
    let mut deps2ddrs2: f64;
    let mut depsGGAdrs: f64;
    let mut depsGGAdt: f64;
    let mut drs2ddt: f64;
    let mut rs2: f64;
    let mut ec: f64;
    let mut decdn: f64;
    let mut decdgr: f64;
    let mut daadepsc: f64;
    fac1 = ((3.0e0_f64 * pi) * pi).powf(ex1);
    fac2 = ((4.0e0_f64 * fac1) / pi).sqrt();
    zeta = 0.0e0_f64;
    phi = 1.0e0_f64;
    gr = (grho).sqrt();
    rs = (((3.0e0_f64 / 4.0e0_f64) / pi) / rho).powf(ex1);
    drsdn = (-(((((((3.0_f64).powf((0.1e1_f64 / 0.3e1_f64)))
        * ((2.0_f64).powf((0.1e1_f64 / 0.3e1_f64))))
        * (0.3141592654e1_f64).powf((-(0.1e1_f64 / 0.3e1_f64))))
        * (0.1e1_f64 / rho).powf((-(0.2e1_f64 / 0.3e1_f64))))
        / (rho).powi(2_i32))
        / 0.6e1_f64));
    akf = (((3.0e0_f64 * pi) * pi) * rho).powf((1.0e0_f64 / 3.0e0_f64));
    aks = ((4.0e0_f64 * akf) / pi).sqrt();
    t = ((((gr / 2.0e0_f64) / phi) / aks) / rho);
    dtdn = (-(((((((7.0e0_f64 / 6.0e0_f64) * gr) / 2.0e0_f64) / phi) / (4.0e0_f64 / pi).sqrt())
        / ((3.0e0_f64 * pi) * pi).powf((1.0e0_f64 / 6.0e0_f64)))
        / (rho).powf((13.0e0_f64 / 6.0e0_f64))));
    dtdgr = ((((1.0e0_f64 / 2.0e0_f64) / phi) / aks) / rho);
    p = 1.0e0_f64;
    a = 0.0310906908696548950_f64;
    alpha1 = 0.21370e0_f64;
    beta1 = 7.5957e0_f64;
    beta2 = 3.5876e0_f64;
    beta3 = 1.6382e0_f64;
    beta4 = 0.49294e0_f64;
    g = (-(((0.2e1_f64 * a) * (1.0_f64 + (alpha1 * rs)))
        * (0.1e1_f64
            + (((0.1e1_f64 / a)
                / ((((beta1 * (rs).sqrt()) + (beta2 * rs))
                    + (beta3 * (rs).powf((0.3e1_f64 / 0.2e1_f64))))
                    + (beta4 * (rs).powf((p + 1.0_f64)))))
                / 0.2e1_f64))
            .ln()));
    dgdrs = ((-(((0.2e1_f64 * a) * alpha1)
        * (0.1e1_f64
            + (((0.1e1_f64 / a)
                / ((((beta1 * (rs).sqrt()) + (beta2 * rs))
                    + (beta3 * (rs).powf((0.3e1_f64 / 0.2e1_f64))))
                    + (beta4 * (rs).powf((p + 1.0_f64)))))
                / 0.2e1_f64))
            .ln()))
        + ((((0.1e1_f64 + (alpha1 * rs))
            / ((((beta1 * (rs).sqrt()) + (beta2 * rs))
                + (beta3 * (rs).powf((0.3e1_f64 / 0.2e1_f64))))
                + (beta4 * (rs).powf((p + 1.0_f64))))
            .powi(2_i32))
            * (((((beta1 * (rs).powf((-(0.1e1_f64 / 0.2e1_f64)))) / 0.2e1_f64) + beta2)
                + (((0.3e1_f64 / 0.2e1_f64) * beta3) * (rs).sqrt()))
                + (((beta4 * (rs).powf((p + 1.0_f64))) * (p + 1.0_f64)) / rs)))
            / (0.1e1_f64
                + (((0.1e1_f64 / a)
                    / ((((beta1 * (rs).sqrt()) + (beta2 * rs))
                        + (beta3 * (rs).powf((0.3e1_f64 / 0.2e1_f64))))
                        + (beta4 * (rs).powf((p + 1.0_f64)))))
                    / 0.2e1_f64))));
    epsc = g;
    depscdrs = dgdrs;
    c = 1.0e0_f64;
    gamma1 = 0.0310906908696548950_f64;
    beta = 0.06672455060314922_f64;
    aa = ((beta / gamma1) / ((-((epsc / gamma1) / (phi).powi(3_i32))).exp() - 0.1e1_f64));
    cg = ((((beta / (gamma1).powi(2_i32))
        / ((-((epsc / gamma1) / (phi).powi(3_i32))).exp() - 0.1e1_f64).powi(2_i32))
        / (phi).powi(3_i32))
        * (-((epsc / gamma1) / (phi).powi(3_i32))).exp());
    daadepsc = cg;
    if (t <= 10.0e0_f64) {
        h = (((gamma1) * (phi).powi(3_i32))
            * (1.0_f64
                + ((((beta / gamma1) * (t).powi(2_i32)) * (1.0_f64 + (aa * (t).powi(2_i32))))
                    / ((1.0_f64 + ((c * aa) * (t).powi(2_i32)))
                        + ((aa).powi(2_i32) * (t).powi(4_i32)))))
            .ln());
        dhdaa = (((gamma1 * (phi).powi(3_i32))
            * ((((beta / gamma1) * (t).powi(4_i32))
                / ((1.0_f64 + ((c * aa) * (t).powi(2_i32)))
                    + ((aa).powi(2_i32) * (t).powi(4_i32))))
                - (((((beta / gamma1) * (t).powi(2_i32)) * (1.0_f64 + (aa * (t).powi(2_i32))))
                    / ((1.0_f64 + ((c * aa) * (t).powi(2_i32)))
                        + ((aa).powi(2_i32) * (t).powi(4_i32)))
                    .powi(2_i32))
                    * ((c * (t).powi(2_i32)) + ((2.0_f64 * aa) * (t).powi(4_i32))))))
            / (1.0_f64
                + ((((beta / gamma1) * (t).powi(2_i32)) * (1.0_f64 + (aa * (t).powi(2_i32))))
                    / ((1.0_f64 + ((c * aa) * (t).powi(2_i32)))
                        + ((aa).powi(2_i32) * (t).powi(4_i32))))));
        dhdt = (((gamma1 * (phi).powi(3_i32))
            * (((((((2.0_f64 * beta) / gamma1) * t) * (1.0_f64 + (aa * (t).powi(2_i32))))
                / ((1.0_f64 + ((c * aa) * (t).powi(2_i32)))
                    + ((aa).powi(2_i32) * (t).powi(4_i32))))
                + (((((2.0_f64 * beta) / gamma1) * (t).powi(3_i32)) * aa)
                    / ((1.0_f64 + ((c * aa) * (t).powi(2_i32)))
                        + ((aa).powi(2_i32) * (t).powi(4_i32)))))
                - (((((beta / gamma1) * (t).powi(2_i32)) * (1.0_f64 + (aa * (t).powi(2_i32))))
                    / ((1.0_f64 + ((c * aa) * (t).powi(2_i32)))
                        + ((aa).powi(2_i32) * (t).powi(4_i32)))
                    .powi(2_i32))
                    * ((((2.0_f64 * c) * aa) * t)
                        + ((4.0_f64 * (aa).powi(2_i32)) * (t).powi(3_i32))))))
            / (1.0_f64
                + ((((beta / gamma1) * (t).powi(2_i32)) * (1.0_f64 + (aa * (t).powi(2_i32))))
                    / ((1.0_f64 + ((c * aa) * (t).powi(2_i32)))
                        + ((aa).powi(2_i32) * (t).powi(4_i32))))));
    } else {
        h = ((gamma1 * (phi).powi(3_i32))
            * (1.0e0_f64 + ((beta / gamma1) * (1.0e0_f64 / aa))).ln());
        dhdaa = (((((gamma1 * (phi).powi(3_i32)) * 1.0e0_f64)
            / (1.0e0_f64 + ((beta / gamma1) * (1.0e0_f64 / aa))))
            * (beta / gamma1))
            * (-((1.0e0_f64 / aa) / aa)));
        dhdt = 0.0e0_f64;
    }
    dhdrs = ((dhdaa * daadepsc) * depscdrs);
    epscpbe = (epsc + h);
    depscpbedrs = (depscdrs + dhdrs);
    depscpbedt = dhdt;
    beta = 1.3386e0_f64;
    a0 = (-0.1925e0_f64);
    a1 = 0.117331e0_f64;
    a2 = 0.0234188e0_f64;
    b0 = 0.0863136e0_f64;
    b1 = (-0.03394e0_f64);
    b2 = (-0.037093e0_f64);
    c0 = 0.057234e0_f64;
    c1 = (-0.00766765e0_f64);
    c2 = 0.0163618e0_f64;
    e0 = 1.0022e0_f64;
    e1 = 0.4133e0_f64;
    e2 = 1.424301e0_f64;
    f0 = (-0.02069e0_f64);
    f1 = 0.0e0_f64;
    f2 = 0.0e0_f64;
    g0 = 0.340e0_f64;
    g1 = 0.0668467e0_f64;
    g2 = 0.0e0_f64;
    h0 = 0.01747e0_f64;
    h1 = 0.0007799e0_f64;
    h2 = 1.163099e0_f64;
    d0 = (-(a0 * h0));
    d1 = (-(a1 * h1));
    d2 = (-(a2 * h2));
    ff = (((t).powi(4_i32) * (1.0_f64 + (t).powi(2_i32))) / (1000000.0_f64 + (t).powi(6_i32)));
    dffdt = (((((4.0_f64 * (t).powi(3_i32)) * (1.0_f64 + (t).powi(2_i32)))
        / (1000000.0_f64 + (t).powi(6_i32)))
        + ((2.0_f64 * (t).powi(5_i32)) / (1000000.0_f64 + (t).powi(6_i32))))
        - (((6.0_f64 * (t).powi(9_i32)) * (1.0_f64 + (t).powi(2_i32)))
            / (1000000.0_f64 + (t).powi(6_i32)).powi(2_i32)));
    rs3d = rs;
    rs2d = (((((0.4552100000e0_f64 * ((3.0_f64).powf((0.7e1_f64 / 0.12e2_f64))))
        * ((4.0_f64).powf((0.5e1_f64 / 0.12e2_f64))))
        * (0.1e1_f64 / pi).powf((-(0.5e1_f64 / 0.12e2_f64))))
        * (rs3d).powf((0.5e1_f64 / 0.4e1_f64)))
        * (t).sqrt());
    cg = (((((0.5690125000e0_f64 * ((3.0_f64).powf((0.7e1_f64 / 0.12e2_f64))))
        * ((4.0_f64).powf((0.5e1_f64 / 0.12e2_f64))))
        * (0.1e1_f64 / pi).powf((-(0.5e1_f64 / 0.12e2_f64))))
        * (rs3d).powf((0.1e1_f64 / 0.4e1_f64)))
        * (t).sqrt());
    drs2ddrs3d = cg;
    cg = (((((0.2276050000e0_f64 * ((3.0_f64).powf((0.7e1_f64 / 0.12e2_f64))))
        * ((4.0_f64).powf((0.5e1_f64 / 0.12e2_f64))))
        * ((1.0_f64 / pi).powf((-(0.5e1_f64 / 0.12e2_f64)))))
        * ((rs3d).powf((0.5e1_f64 / 0.4e1_f64))))
        * ((t).powf((-(0.1e1_f64 / 0.2e1_f64)))));
    drs2ddt = cg;
    rs2 = rs2d;
    eps2d = (((((((-(beta * rs2)).exp() - 0.1e1_f64)
        * ((-(((((0.2e1_f64 / 0.3e1_f64) * (0.2e1_f64).sqrt())
            * ((1.0_f64 + zeta).powf((0.3e1_f64 / 0.2e1_f64))
                + (1.0_f64 - zeta).powf((0.3e1_f64 / 0.2e1_f64))))
            / pi)
            / rs2))
            + (((((0.4e1_f64 / 0.3e1_f64)
                * ((0.1e1_f64 + ((0.3e1_f64 / 0.8e1_f64) * ((zeta).powi(2_i32))))
                    + ((0.3e1_f64 / 0.128e3_f64) * ((zeta).powi(4_i32)))))
                * (0.2e1_f64).sqrt())
                / pi)
                / rs2)))
        + a0)
        + ((((b0 * rs2) + (c0 * (rs2).powi(2_i32))) + (d0 * (rs2).powi(3_i32)))
            * (0.1e1_f64
                + (0.1e1_f64
                    / ((((e0 * rs2) + (f0 * (rs2).powf((0.3e1_f64 / 0.2e1_f64))))
                        + (g0 * (rs2).powi(2_i32)))
                        + (h0 * (rs2).powi(3_i32)))))
            .ln()))
        + ((a1
            + ((((b1 * rs2) + (c1 * (rs2).powi(2_i32))) + (d1 * (rs2).powi(3_i32)))
                * (0.1e1_f64
                    + (0.1e1_f64
                        / ((((e1 * rs2) + (f1 * (rs2).powf((0.3e1_f64 / 0.2e1_f64))))
                            + (g1 * (rs2).powi(2_i32)))
                            + (h1 * (rs2).powi(3_i32)))))
                .ln()))
            * ((zeta).powi(2_i32))))
        + ((a2
            + ((((b2 * rs2) + (c2 * (rs2).powi(2_i32))) + (d2 * (rs2).powi(3_i32)))
                * (0.1e1_f64
                    + (0.1e1_f64
                        / ((((e2 * rs2) + (f2 * (rs2).powf((0.3e1_f64 / 0.2e1_f64))))
                            + (g2 * (rs2).powi(2_i32)))
                            + (h2 * (rs2).powi(3_i32)))))
                .ln()))
            * ((zeta).powi(4_i32))));
    cg = ((((((-((beta * (-(beta * rs2)).exp())
        * ((-(((((0.2e1_f64 / 0.3e1_f64) * (0.2e1_f64).sqrt())
            * ((1.0_f64 + zeta).powf((0.3e1_f64 / 0.2e1_f64))
                + (1.0_f64 - zeta).powf((0.3e1_f64 / 0.2e1_f64))))
            / pi)
            / rs2))
            + (((((0.4e1_f64 / 0.3e1_f64)
                * ((0.1e1_f64 + ((0.3e1_f64 / 0.8e1_f64) * ((zeta).powi(2_i32))))
                    + ((0.3e1_f64 / 0.128e3_f64) * ((zeta).powi(4_i32)))))
                * (0.2e1_f64).sqrt())
                / pi)
                / rs2))))
        + (((-(beta * rs2)).exp() - 0.1e1_f64)
            * ((((((0.2e1_f64 / 0.3e1_f64) * (0.2e1_f64).sqrt())
                * ((1.0_f64 + zeta).powf((0.3e1_f64 / 0.2e1_f64))
                    + (1.0_f64 - zeta).powf((0.3e1_f64 / 0.2e1_f64))))
                / pi)
                / (rs2).powi(2_i32))
                - (((((0.4e1_f64 / 0.3e1_f64)
                    * ((0.1e1_f64 + ((0.3e1_f64 / 0.8e1_f64) * ((zeta).powi(2_i32))))
                        + ((0.3e1_f64 / 0.128e3_f64) * ((zeta).powi(4_i32)))))
                    * (0.2e1_f64).sqrt())
                    / pi)
                    / (rs2).powi(2_i32)))))
        + (((b0 + ((0.2e1_f64 * c0) * rs2)) + ((0.3e1_f64 * d0) * (rs2).powi(2_i32)))
            * (0.1e1_f64
                + (0.1e1_f64
                    / ((((e0 * rs2) + (f0 * (rs2).powf((0.3e1_f64 / 0.2e1_f64))))
                        + (g0 * (rs2).powi(2_i32)))
                        + (h0 * (rs2).powi(3_i32)))))
            .ln()))
        - ((((((b0 * rs2) + (c0 * (rs2).powi(2_i32))) + (d0 * (rs2).powi(3_i32)))
            / ((((e0 * rs2) + (f0 * (rs2).powf((0.3e1_f64 / 0.2e1_f64))))
                + (g0 * (rs2).powi(2_i32)))
                + (h0 * (rs2).powi(3_i32)))
            .powi(2_i32))
            * (((e0 + (((0.3e1_f64 / 0.2e1_f64) * f0) * (rs2).sqrt()))
                + ((0.2e1_f64 * g0) * rs2))
                + ((0.3e1_f64 * h0) * (rs2).powi(2_i32))))
            / (0.1e1_f64
                + (0.1e1_f64
                    / ((((e0 * rs2) + (f0 * (rs2).powf((0.3e1_f64 / 0.2e1_f64))))
                        + (g0 * (rs2).powi(2_i32)))
                        + (h0 * (rs2).powi(3_i32)))))))
        + (((((b1 + ((0.2e1_f64 * c1) * rs2)) + ((0.3e1_f64 * d1) * (rs2).powi(2_i32)))
            * (0.1e1_f64
                + (0.1e1_f64
                    / ((((e1 * rs2) + (f1 * (rs2).powf((0.3e1_f64 / 0.2e1_f64))))
                        + (g1 * (rs2).powi(2_i32)))
                        + (h1 * (rs2).powi(3_i32)))))
            .ln())
            - ((((((b1 * rs2) + (c1 * (rs2).powi(2_i32))) + (d1 * (rs2).powi(3_i32)))
                / ((((e1 * rs2) + (f1 * (rs2).powf((0.3e1_f64 / 0.2e1_f64))))
                    + (g1 * (rs2).powi(2_i32)))
                    + (h1 * (rs2).powi(3_i32)))
                .powi(2_i32))
                * (((e1 + (((0.3e1_f64 / 0.2e1_f64) * f1) * (rs2).sqrt()))
                    + ((0.2e1_f64 * g1) * rs2))
                    + ((0.3e1_f64 * h1) * (rs2).powi(2_i32))))
                / (0.1e1_f64
                    + (0.1e1_f64
                        / ((((e1 * rs2) + (f1 * (rs2).powf((0.3e1_f64 / 0.2e1_f64))))
                            + (g1 * (rs2).powi(2_i32)))
                            + (h1 * (rs2).powi(3_i32)))))))
            * ((zeta).powi(2_i32))))
        + (((((b2 + ((0.2e1_f64 * c2) * rs2)) + ((0.3e1_f64 * d2) * (rs2).powi(2_i32)))
            * (0.1e1_f64
                + (0.1e1_f64
                    / ((((e2 * rs2) + (f2 * (rs2).powf((0.3e1_f64 / 0.2e1_f64))))
                        + (g2 * (rs2).powi(2_i32)))
                        + (h2 * (rs2).powi(3_i32)))))
            .ln())
            - ((((((b2 * rs2) + (c2 * (rs2).powi(2_i32))) + (d2 * (rs2).powi(3_i32)))
                / ((((e2 * rs2) + (f2 * (rs2).powf((0.3e1_f64 / 0.2e1_f64))))
                    + (g2 * (rs2).powi(2_i32)))
                    + (h2 * (rs2).powi(3_i32)))
                .powi(2_i32))
                * (((e2 + (((0.3e1_f64 / 0.2e1_f64) * f2) * (rs2).sqrt()))
                    + ((0.2e1_f64 * g2) * rs2))
                    + ((0.3e1_f64 * h2) * (rs2).powi(2_i32))))
                / (0.1e1_f64
                    + (0.1e1_f64
                        / ((((e2 * rs2) + (f2 * (rs2).powf((0.3e1_f64 / 0.2e1_f64))))
                            + (g2 * (rs2).powi(2_i32)))
                            + (h2 * (rs2).powi(3_i32)))))))
            * ((zeta).powi(4_i32))));
    deps2ddrs2 = cg;
    depsGGAdrs = (ff * ((-depscpbedrs) + (deps2ddrs2 * drs2ddrs3d)));
    depsGGAdt = ((dffdt * ((-epscpbe) + eps2d)) + (ff * ((-depscpbedt) + (deps2ddrs2 * drs2ddt))));
    ec = (rho * (ff * ((-epscpbe) + eps2d)));
    decdn =
        (((ff * ((-epscpbe) + eps2d)) + ((rho * depsGGAdrs) * drsdn)) + ((rho * depsGGAdt) * dtdn));
    decdgr = ((rho * depsGGAdt) * dtdgr);
    sc = ec;
    v1c = decdn;
    v2c = (decdgr / gr);
    (sc, v1c, v2c)
}

// The four original spin procedures remain items of this same corr_gga module.
include!("corr_gga_spin.rs");
