// Derived from QE7.6 XClib/qe_funct_corr_gga.f90:265..624 at commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) Quantum ESPRESSO group; GNU GPL, see License.
// Included as items in corr_gga; original declaration spelling is retained.
// Raw Hartree atomic-unit OUT order follows each original SUBROUTINE.

/// Perdew86 spin correlation: (sc,v1c_up,v1c_dw,v2c).
#[must_use]
pub fn perdew86_spin(rho: f64, zeta: f64, grho: f64) -> (f64, f64, f64, f64) {
    const p1: f64 = 0.023266;
    const p2: f64 = 7.389e-6;
    const p3: f64 = 8.723;
    const p4: f64 = 0.472;
    const pc1: f64 = 0.001667;
    const pc2: f64 = 0.002568;
    const pci: f64 = pc1 + pc2;
    const third: f64 = 1.0 / 3.0;
    const pi34: f64 = 0.6203504908994;

    let rho13 = rho.powf(third);
    let rho43 = rho13.powi(4);
    let rs = pi34 / rho13;
    let rs2 = rs * rs;
    let rs3 = rs * rs2;

    let cna = pc2 + p1 * rs + p2 * rs2;
    let cnb = 1.0 + p3 * rs + p4 * rs2 + 1.0e4 * p2 * rs3;
    let cn = pc1 + cna / cnb;

    let drs = -(third * pi34 / rho43);
    let dcna = (p1 + 2.0 * p2 * rs) * drs;
    let dcnb = (p3 + 2.0 * p4 * rs + 3.0e4 * p2 * rs2) * drs;
    let dcn = dcna / cnb - cna / (cnb * cnb) * dcnb;
    let phi = 0.192 * pci / cn * grho.sqrt() * rho.powf(-(7.0 / 6.0));

    let dd = 2.0_f64.powf(third)
        * (((1.0 + zeta) * 0.5).powf(5.0 / 3.0) + ((1.0 - zeta) * 0.5).powf(5.0 / 3.0)).sqrt();
    let ddd = 2.0_f64.powf(-(4.0 / 3.0))
        * 5.0
        * (((1.0 + zeta) * 0.5).powf(2.0 / 3.0) - ((1.0 - zeta) * 0.5).powf(2.0 / 3.0))
        / (3.0 * dd);

    let ephi = (-phi).exp();
    let sc = grho / rho43 * cn * ephi / dd;
    let v1c_up = sc * ((1.0 + phi) * dcn / cn - (4.0 / 3.0 - 7.0 / 6.0 * phi) / rho)
        - sc * ddd / dd * (1.0 - zeta) / rho;
    let v1c_dw = sc * ((1.0 + phi) * dcn / cn - (4.0 / 3.0 - 7.0 / 6.0 * phi) / rho)
        + sc * ddd / dd * (1.0 + zeta) / rho;
    let v2c = cn * ephi / rho43 * (2.0 - phi) / dd;
    (sc, v1c_up, v1c_dw, v2c)
}

/// Literal spin PW91 correlation, retaining dh0up in both final potentials.
#[must_use]
#[allow(
    unused_variables,
    reason = "Retain the original unused dh0dw assignment"
)]
pub fn ggac_spin(rho: f64, zeta: f64, grho: f64) -> (f64, f64, f64, f64) {
    const al: f64 = 0.09;
    const pa: f64 = 0.023266;
    const pb: f64 = 7.389e-6;
    const pc: f64 = 8.723;
    const pd: f64 = 0.472;
    const cx: f64 = -0.001667;
    const cxc0: f64 = 0.002568;
    const cc0: f64 = -cx + cxc0;
    const third: f64 = 1.0 / 3.0;
    const pi34: f64 = 0.6203504908994;
    const nu: f64 = 15.755920349483144;
    const be: f64 = nu * cc0;
    const xkf: f64 = 1.919158292677513;
    const xks: f64 = 1.128379167095513;

    let rs = pi34 / rho.powf(third);
    let (ec, vc_up, vc_dn) = pw_spin(rs, zeta);

    let rs2 = rs * rs;
    let rs3 = rs * rs2;
    let kf = xkf / rs;
    let ks = xks * kf.sqrt();

    let fz = 0.5 * ((1.0 + zeta).powf(2.0 / 3.0) + (1.0 - zeta).powf(2.0 / 3.0));
    let fz2 = fz * fz;
    let fz3 = fz2 * fz;
    let fz4 = fz3 * fz;
    let dfz = ((1.0 + zeta).powf(-(1.0 / 3.0)) - (1.0 - zeta).powf(-(1.0 / 3.0))) / 3.0;

    let t = grho.sqrt() / (2.0 * fz * ks * rho);
    let expe = (-(2.0 * al * ec / (fz3 * be * be))).exp();
    let af = 2.0 * al / be * (1.0 / (expe - 1.0));
    let bfup = expe * (vc_up - ec) / fz3;
    let bfdw = expe * (vc_dn - ec) / fz3;

    let y = af * t * t;
    let xy = (1.0 + y) / (1.0 + y + y * y);
    let qy = y * y * (2.0 + y) / (1.0 + y + y * y).powi(2);
    let s1 = 1.0 + 2.0 * al / be * t * t * xy;

    let h0 = fz3 * be * be / (2.0 * al) * s1.ln();
    let dh0up = be * t * t * fz3 / s1 * (-(7.0 / 3.0 * xy) - qy * (af * bfup / be - 7.0 / 3.0));
    let dh0dw = be * t * t * fz3 / s1 * (-(7.0 / 3.0 * xy) - qy * (af * bfdw / be - 7.0 / 3.0));
    let dh0zup = (3.0 * h0 / fz
        - be * t * t * fz2 / s1 * (2.0 * xy - qy * (3.0 * af * expe * ec / fz3 / be + 2.0)))
        * dfz
        * (1.0 - zeta);
    let dh0zdw = -((3.0 * h0 / fz
        - be * t * t * fz3 / s1 * (2.0 * xy - qy * (3.0 * af * expe * ec / fz3 / be + 2.0)))
        * dfz
        * (1.0 + zeta));
    let ddh0 = be * fz / (2.0 * ks * ks * rho) * (xy - qy) / s1;

    let ee = -(100.0 * fz4 * (ks / kf * t).powi(2));
    let cna = cxc0 + pa * rs + pb * rs2;
    let dcna = pa * rs + 2.0 * pb * rs2;
    let cnb = 1.0 + pc * rs + pd * rs2 + 1.0e4 * pb * rs3;
    let dcnb = pc * rs + 2.0 * pd * rs2 + 3.0e4 * pb * rs3;
    let cn = cna / cnb - cx;
    let dcn = dcna / cnb - cna * dcnb / (cnb * cnb);
    let h1 = nu * (cn - cc0 - 3.0 / 7.0 * cx) * fz3 * t * t * ee.exp();
    let dh1 = -(third * (h1 * (7.0 + 8.0 * ee) + fz3 * nu * t * t * ee.exp() * dcn));
    let ddh1 = 2.0 * h1 * (1.0 + ee) * rho / grho;
    let dh1zup = (1.0 - zeta) * dfz * h1 * (1.0 + 2.0 * ee / fz);
    let dh1zdw = -((1.0 + zeta) * dfz * h1 * (1.0 + 2.0 * ee / fz));

    let sc = rho * (h0 + h1);
    let v1c_up = h0 + h1 + dh0up + dh1 + dh0zup + dh1zup;
    let v1c_dw = h0 + h1 + dh0up + dh1 + dh0zdw + dh1zdw;
    let v2c = ddh0 + ddh1;
    (sc, v1c_up, v1c_dw, v2c)
}

/// Spin PBE/PBESOL correlation. Invalid original table selectors return no OUT.
#[allow(unused_variables, reason = "Retain the original unused fz4 assignment")]
pub fn pbec_spin(
    rho: f64,
    zeta: f64,
    grho: f64,
    iflag: i32,
) -> Result<(f64, f64, f64, f64), CorrGgaIndexError> {
    const ga: f64 = 0.031091;
    const be: [f64; 2] = [0.06672455060314922, 0.046];
    const third: f64 = 1.0 / 3.0;
    const pi34: f64 = 0.6203504908994;
    const xkf: f64 = 1.919158292677513;
    const xks: f64 = 1.128379167095513;

    let rs = pi34 / rho.powf(third);
    let (ec, vc_up, vc_dn) = pw_spin(rs, zeta);

    let kf = xkf / rs;
    let ks = xks * kf.sqrt();
    let fz = 0.5 * ((1.0 + zeta).powf(2.0 / 3.0) + (1.0 - zeta).powf(2.0 / 3.0));
    let fz2 = fz * fz;
    let fz3 = fz2 * fz;
    let fz4 = fz3 * fz;
    let dfz = ((1.0 + zeta).powf(-(1.0 / 3.0)) - (1.0 - zeta).powf(-(1.0 / 3.0))) / 3.0;

    let t = grho.sqrt() / (2.0 * fz * ks * rho);
    let expe = (-(ec / (fz3 * ga))).exp();
    // Rust-only table offset; retain the source dummy and first-access position.
    let iflag_index = corr_gga_checked_index("pbec_spin", "iflag", iflag, 2)?;
    let af = be[iflag_index] / ga * (1.0 / (expe - 1.0));
    let bfup = expe * (vc_up - ec) / fz3;
    let bfdw = expe * (vc_dn - ec) / fz3;

    let y = af * t * t;
    let xy = (1.0 + y) / (1.0 + y + y * y);
    let qy = y * y * (2.0 + y) / (1.0 + y + y * y).powi(2);
    let s1 = 1.0 + be[iflag_index] / ga * t * t * xy;
    let h0 = fz3 * ga * s1.ln();
    let dh0up = be[iflag_index] * t * t * fz3 / s1
        * (-(7.0 / 3.0 * xy) - qy * (af * bfup / be[iflag_index] - 7.0 / 3.0));
    let dh0dw = be[iflag_index] * t * t * fz3 / s1
        * (-(7.0 / 3.0 * xy) - qy * (af * bfdw / be[iflag_index] - 7.0 / 3.0));
    let dh0zup = (3.0 * h0 / fz
        - be[iflag_index] * t * t * fz2 / s1
            * (2.0 * xy - qy * (3.0 * af * expe * ec / fz3 / be[iflag_index] + 2.0)))
        * dfz
        * (1.0 - zeta);
    let dh0zdw = -((3.0 * h0 / fz
        - be[iflag_index] * t * t * fz2 / s1
            * (2.0 * xy - qy * (3.0 * af * expe * ec / fz3 / be[iflag_index] + 2.0)))
        * dfz
        * (1.0 + zeta));
    let ddh0 = be[iflag_index] * fz / (2.0 * ks * ks * rho) * (xy - qy) / s1;

    let sc = rho * h0;
    let v1c_up = h0 + dh0up + dh0zup;
    let v1c_dw = h0 + dh0dw + dh0zdw;
    let v2c = ddh0;
    Ok((sc, v1c_up, v1c_dw, v2c))
}

/// Literal LYP spin gradient part with real power rm3**11._DP retained.
#[must_use]
pub fn lsd_glyp(
    rho_in_up: f64,
    rho_in_dw: f64,
    grho_up: f64,
    grho_dw: f64,
    grho_ud: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    const a: f64 = 0.04918;
    const b: f64 = 0.132;
    const c: f64 = 0.2533;
    const d: f64 = 0.349;

    let ra = rho_in_up;
    let rb = rho_in_dw;
    let rho = ra + rb;
    let rm3 = rho.powf(-(1.0 / 3.0));

    let dr = 1.0 + d * rm3;
    let or = (-(c * rm3)).exp() / dr * rm3.powf(11.0);
    let dor = -(1.0 / 3.0 * rm3.powi(4) * or * (11.0 / rm3 - c - d / dr));
    let der = c * rm3 + d * rm3 / dr;
    let dder = 1.0 / 3.0 * (d * d * rm3.powi(5) / dr / dr - der / rho);

    let dlaa =
        -(a * b * or * (ra * rb / 9.0 * (1.0 - 3.0 * der - (der - 11.0) * ra / rho) - rb * rb));
    let dlab = -(a * b * or * (ra * rb / 9.0 * (47.0 - 7.0 * der) - 4.0 / 3.0 * rho * rho));
    let dlbb =
        -(a * b * or * (ra * rb / 9.0 * (1.0 - 3.0 * der - (der - 11.0) * rb / rho) - ra * ra));

    let dlaaa = dor / or * dlaa
        - a * b
            * or
            * (rb / 9.0 * (1.0 - 3.0 * der - (der - 11.0) * ra / rho)
                - ra * rb / 9.0 * ((3.0 + ra / rho) * dder + (der - 11.0) * rb / rho / rho));
    let dlaab = dor / or * dlaa
        - a * b
            * or
            * (ra / 9.0 * (1.0 - 3.0 * der - (der - 11.0) * ra / rho)
                - ra * rb / 9.0 * ((3.0 + ra / rho) * dder - (der - 11.0) * ra / rho / rho)
                - 2.0 * rb);
    let dlaba = dor / or * dlab
        - a * b
            * or
            * (rb / 9.0 * (47.0 - 7.0 * der) - 7.0 / 9.0 * ra * rb * dder - 8.0 / 3.0 * rho);
    let dlabb = dor / or * dlab
        - a * b
            * or
            * (ra / 9.0 * (47.0 - 7.0 * der) - 7.0 / 9.0 * ra * rb * dder - 8.0 / 3.0 * rho);
    let dlbba = dor / or * dlbb
        - a * b
            * or
            * (rb / 9.0 * (1.0 - 3.0 * der - (der - 11.0) * rb / rho)
                - ra * rb / 9.0 * ((3.0 + rb / rho) * dder - (der - 11.0) * rb / rho / rho)
                - 2.0 * ra);
    let dlbbb = dor / or * dlbb
        - a * b
            * or
            * (ra / 9.0 * (1.0 - 3.0 * der - (der - 11.0) * rb / rho)
                - ra * rb / 9.0 * ((3.0 + rb / rho) * dder + (der - 11.0) * ra / rho / rho));

    let grhoaa = grho_up;
    let grhobb = grho_dw;
    let grhoab = grho_ud;

    let sc = dlaa * grhoaa + dlab * grhoab + dlbb * grhobb;
    let v1c_up = dlaaa * grhoaa + dlaba * grhoab + dlbba * grhobb;
    let v1c_dw = dlaab * grhoaa + dlabb * grhoab + dlbbb * grhobb;
    let v2c_up = 2.0 * dlaa;
    let v2c_dw = 2.0 * dlbb;
    let v2c_ud = dlab;
    (sc, v1c_up, v1c_dw, v2c_up, v2c_dw, v2c_ud)
}
