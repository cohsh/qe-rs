// Derived from QE 7.6 XClib/qe_funct_exch_gga.f90, fixed commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd. GPL-2.0-or-later.
// Copyright Quantum ESPRESSO group; wggax: Per Hyldgaard (2016-).
// This file is included as items inside exch_gga, not a separate module.
// Screened helpers return native raw quantities; Gaussian alpha_gau has its
// original dimensional convention. No driver scaling, clamp or limit is added.

/// Rust-only safety outcomes for source undefined reads/integer operations.
/// These variants are not original QE diagnostics or numerical outputs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExchGgaScreenedError {
    Index(ExchGgaIndexError),
    SourceIntegerOverflow {
        routine: &'static str,
        expression: &'static str,
        iteration: i32,
    },
    SourceUnassignedRead {
        routine: &'static str,
        variable: &'static str,
    },
    SourceUnassignedOutput {
        routine: &'static str,
    },
}
impl std::fmt::Display for ExchGgaScreenedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Index(error) => std::fmt::Display::fmt(error, f),
            Self::SourceIntegerOverflow {
                routine,
                expression,
                iteration,
            } => write!(
                f,
                "undefined source INTEGER overflow in {routine}: {expression}, iteration {iteration}"
            ),
            Self::SourceUnassignedRead { routine, variable } => {
                write!(f, "undefined source read in {routine}: {variable}")
            }
            Self::SourceUnassignedOutput { routine } => {
                write!(f, "source output is unassigned in {routine}")
            }
        }
    }
}
impl std::error::Error for ExchGgaScreenedError {}

// Original source lines 2258..2341. exin is INTENT(OUT): None explicitly
// represents its undefined value after bad arguments or a failed continued
// fraction. A failed series has already assigned a partial value. Successful
// paths do not assign in_err; its original caller seed is therefore retained.
#[allow(unused_mut, unused_variables, unused_assignments)]
#[allow(clippy::needless_late_init, clippy::assign_op_pattern)]
pub fn EXPINT(n: i32, x: f64, in_err: &mut i32) -> Result<Option<f64>, ExchGgaScreenedError> {
    const maxit: i32 = 200;
    // The original token is default-REAL 1E-12, subsequently converted to DP.
    // This rounding is different from the DP literal 1D-12.
    const eps: f64 = 1.0e-12_f32 as f64;
    const big: f64 = f64::MAX * eps;
    const euler: f64 = 0.577215664901532860606512;
    let mut i: i32;
    let nm1: i32;
    let mut k: i32;
    let mut a: f64;
    let mut b: f64;
    let mut c: f64;
    let mut d: f64;
    let mut del: f64;
    let mut fact: f64;
    let mut h: f64;
    let mut iarsum: f64;
    let mut exin: f64;

    if !((n >= 0) && (x >= 0.0) && ((x > 0.0) || (n > 1))) {
        *in_err = 1;
        return Ok(None);
    }
    if n == 0 {
        exin = (-x).exp() / x;
        return Ok(Some(exin));
    }
    // n>=1 is established above; this source INTEGER subtraction is in range.
    nm1 = n - 1;
    if x == 0.0 {
        exin = 1.0 / f64::from(nm1);
    } else if x > 1.0 {
        b = x + f64::from(n);
        c = big;
        d = 1.0 / b;
        h = d;
        i = 1;
        while i <= maxit {
            // Source a=-i*(nm1+i) evaluates default-INTEGER addition and
            // multiplication, then leading sign, before conversion to DP.
            // Check only operations
            // in iterations actually reached, never a pessimistic 200 bound.
            a = f64::from(
                i.checked_mul(nm1.checked_add(i).ok_or(
                    ExchGgaScreenedError::SourceIntegerOverflow {
                        routine: "EXPINT",
                        expression: "nm1+i",
                        iteration: i,
                    },
                )?)
                .ok_or(ExchGgaScreenedError::SourceIntegerOverflow {
                    routine: "EXPINT",
                    expression: "-i*(nm1+i)",
                    iteration: i,
                })?
                .checked_neg()
                .ok_or(ExchGgaScreenedError::SourceIntegerOverflow {
                    routine: "EXPINT",
                    expression: "-(i*(nm1+i))",
                    iteration: i,
                })?,
            );
            b = b + 2.0;
            d = 1.0 / (a * d + b);
            c = b + a / c;
            del = c * d;
            h = h * del;
            if (del - 1.0).abs() <= eps {
                break;
            }
            i += 1;
        }
        if i > maxit {
            *in_err = 2;
            return Ok(None);
        }
        exin = h * (-x).exp();
    } else {
        if nm1 != 0 {
            exin = 1.0 / f64::from(nm1);
        } else {
            exin = -x.ln() - euler;
        }
        fact = 1.0;
        i = 1;
        while i <= maxit {
            fact = -(fact * x / f64::from(i));
            if i != nm1 {
                // 1<=i<=200 and 0<=nm1<=i32::MAX-1 prove i-nm1 safe.
                del = -(fact / f64::from(i - nm1));
            } else {
                iarsum = 0.0;
                k = 1;
                while k <= nm1 {
                    iarsum = iarsum + 1.0 / f64::from(k);
                    k += 1;
                }
                del = fact * (-x.ln() - euler + iarsum);
            }
            exin = exin + del;
            if del.abs() < exin.abs() * eps {
                break;
            }
            i += 1;
        }
        if i > maxit {
            *in_err = 2;
            return Ok(Some(exin));
        }
    }
    Ok(Some(exin))
}

// Original source lines 616..669; declaration spellings retained.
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
    clippy::self_assignment,
    clippy::overly_complex_bool_expr,
    clippy::let_and_return
)]
pub fn pbexsr(
    rho: f64,
    grho: f64,
    omega: f64,
    in_err: &mut i32,
) -> Result<(f64, f64, f64), ExchGgaScreenedError> {
    let mut sxsr: f64;
    let mut v1xsr: f64;
    let mut v2xsr: f64;
    let mut rs: f64;
    let mut vx: f64;
    let mut aa: f64;
    let mut rr: f64;
    let mut ex: f64;
    let mut s2: f64;
    let mut s: f64;
    let mut d1x: f64;
    let mut d2x: f64;
    let mut fx: f64;
    let mut dsdn: f64;
    let mut dsdg: f64;
    let small: f64 = 1.0e-20_f64;
    let smal2: f64 = 1.0e-08_f64;
    let us: f64 = 0.161620459673995492e0_f64;
    let ax: f64 = (-0.738558766382022406e0_f64);
    let um: f64 = 0.2195149727645171e0_f64;
    let uk: f64 = 0.8040e0_f64;
    let ul: f64 = (um / uk);
    let f1: f64 = (-1.10783814957303361_f64);
    let alpha: f64 = (2.0_f64 / 3.0_f64);
    rs = (rho).powf((1.0_f64 / 3.0_f64));
    vx = ((((4.0_f64 / 3.0_f64) * f1) * alpha) * rs);
    aa = grho;
    rr = (1.0_f64 / (rho * rs));
    ex = (ax / rr);
    s2 = ((((aa * rr) * rr) * us) * us);
    s = (s2).sqrt();
    if (s > 8.3e0_f64) {
        s = (8.572844e0_f64 - (18.796223e0_f64 / s2));
    }
    (fx, d1x, d2x) = wpbe_analy_erfc_approx_grad(rho, s, omega, in_err)?;
    sxsr = (ex * fx);
    dsdn = (-(((4.0e0_f64 / 3.0e0_f64) * s) / rho));
    v1xsr = ((vx * fx) + (((dsdn * d2x) + d1x) * ex));
    dsdg = (us * rr);
    v2xsr = ((((ex * 1.0e0_f64) / (aa).sqrt()) * dsdg) * d2x);
    Ok((sxsr, v1xsr, v2xsr))
}

// Original source lines 674..721; declaration spellings retained.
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
    clippy::self_assignment,
    clippy::overly_complex_bool_expr,
    clippy::let_and_return
)]
pub fn axsr(
    IXC: i32,
    RHO: f64,
    GRHO: f64,
    OMEGA: f64,
    IN_ERR: &mut i32,
) -> Result<(f64, f64, f64), ExchGgaScreenedError> {
    let mut V1X: f64;
    let mut V2X: f64;
    let mut RS: f64;
    let mut VX: f64;
    let mut FX: f64;
    let mut AA: f64;
    let mut RR: f64;
    let mut EX: f64;
    let mut S2: f64;
    let mut S: f64;
    let mut D1X: f64;
    let mut D2X: f64;
    let mut SX: f64;
    let mut DSDN: f64;
    let mut DSDG: f64;
    let SMALL: f64 = 1.0e-20_f64;
    let SMAL2: f64 = 1.0e-08_f64;
    let US: f64 = 0.161620459673995492e0_f64;
    let AX: f64 = (-0.738558766382022406e0_f64);
    let UM: f64 = 0.2195149727645171e0_f64;
    let UK: f64 = 0.8040e0_f64;
    let UL: f64 = (UM / UK);
    let f1: f64 = (-1.10783814957303361_f64);
    let alpha: f64 = (2.0_f64 / 3.0_f64);
    RS = (RHO).powf((1.0_f64 / 3.0_f64));
    VX = ((((4.0_f64 / 3.0_f64) * f1) * alpha) * RS);
    AA = GRHO;
    RR = (1.0_f64 / (RHO * RS));
    EX = (AX / RR);
    S2 = ((((AA * RR) * RR) * US) * US);
    S = (S2).sqrt();
    if (S > 8.3e0_f64) {
        S = (8.572844e0_f64 - (18.796223e0_f64 / S2));
    }
    (FX, D1X, D2X) = wggax_analy_erfc(RHO, S, IXC, OMEGA, IN_ERR)?;
    SX = (EX * FX);
    DSDN = (-(((4.0e0_f64 / 3.0e0_f64) * S) / RHO));
    V1X = ((VX * FX) + (((DSDN * D2X) + D1X) * EX));
    DSDG = (US * RR);
    V2X = ((((EX * 1.0e0_f64) / (AA).sqrt()) * DSDG) * D2X);
    Ok((SX, V1X, V2X))
}

// Original source lines 725..963; declaration spellings retained.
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
    clippy::self_assignment,
    clippy::overly_complex_bool_expr,
    clippy::let_and_return
)]
pub fn wggax_analy_erfc(
    rho: f64,
    s: f64,
    nggatyp: i32,
    omega: f64,
    in_err: &mut i32,
) -> Result<(f64, f64, f64), ExchGgaScreenedError> {
    let mut Fx_wgga: f64;
    let mut dfxdn: f64;
    let mut dfxds: f64;
    let mut i: i32;
    let mut s2: f64;
    let mut s3: f64;
    let mut s4: f64;
    let mut s5: f64;
    let mut s6: f64;
    let mut s7: f64;
    let mut s8: f64;
    let mut s9: f64;
    let mut hnom: f64;
    let mut hdenom: f64;
    let mut dhnomds: f64;
    let mut dhdenomds: f64;
    let mut hs: f64;
    let mut dhds: f64;
    let mut lam: f64;
    let mut eta: f64;
    let mut zeta: f64;
    let mut dzetads: f64;
    let mut xi: f64;
    let mut phi: f64;
    let mut psi: f64;
    let mut alpha: f64;
    let mut dalphadn: f64;
    let mut dalphads: f64;
    let mut beta: f64;
    let mut dbetadn: f64;
    let mut dbetads: f64;
    let mut chi: f64;
    let mut dchidn: f64;
    let mut dchids: f64;
    let mut chiP1: f64;
    let mut chiP1p: f64;
    let mut dchiP1dn: f64;
    let mut dchiP1ds: f64;
    let mut chiP2: f64;
    let mut chiP2p: f64;
    let mut dchiP2dn: f64;
    let mut dchiP2ds: f64;
    let mut chiP3: f64;
    let mut chiP3p: f64;
    let mut dchiP3dn: f64;
    let mut dchiP3ds: f64;
    let mut dampfac: f64;
    let mut cfbars: f64;
    let mut dcfbards: f64;
    let mut egbars: f64;
    let mut degbards: f64;
    let mut kf: f64;
    let mut ny: f64;
    let mut ny2: f64;
    let mut dnydn: f64;
    let pi: f64 = 3.14159265358979323846e0_f64;
    let Abar: f64 = 0.757211e0_f64;
    let B: f64 = (-0.106364e0_f64);
    let C: f64 = (-0.118649e0_f64);
    let D: f64 = 0.609650e0_f64;
    let E: f64 = (-0.0477963e0_f64);
    let One: f64 = 1.0e0_f64;
    let Two: f64 = 2.0e0_f64;
    let Three: f64 = 3.0e0_f64;
    let Four: f64 = 4.0e0_f64;
    let Five: f64 = 5.0e0_f64;
    let Six: f64 = 6.0e0_f64;
    let Seven: f64 = 7.0e0_f64;
    let Eight: f64 = 8.0e0_f64;
    let Nine: f64 = 9.0e0_f64;
    let f12: f64 = 0.5e0_f64;
    let f32: f64 = (Three * f12);
    let f52: f64 = (Five * f12);
    let f72: f64 = (Seven * f12);
    let f13: f64 = (One / Three);
    let f23: f64 = (Two * f13);
    let f25: f64 = (Two / Five);
    let f45: f64 = (Two * f25);
    let f65: f64 = (Three * f25);
    let f54: f64 = (Five / Four);
    let f18: f64 = (One / Eight);
    let f38: f64 = (Three * f18);
    let f58: f64 = (Five * f18);
    let pi2: f64 = (pi).powf(Two);
    let pisqrt: f64 = (pi).powf(f12);
    let s0val: f64 = 2.0e0_f64;
    let s0sq: f64 = (s0val * s0val);
    let coef1: f64 = ((Four / Nine) * B);
    let coef2: f64 = (Four / Nine);
    let coef3: f64 = (Eight / Nine);
    let a2: [f64; 8] = [
        0.0154999e0_f64,
        4.58809e-3_f64,
        2.43873e-3_f64,
        6.00962e-7_f64,
        0.0139602e0_f64,
        4.56198e-3_f64,
        0.0159941e0_f64,
        0.0047333e0_f64,
    ];
    let a3: [f64; 8] = [
        (-0.0361006e0_f64),
        (-8.57842e-3_f64),
        (-4.15263e-3_f64),
        0.0402647e0_f64,
        (-0.0363194e0_f64),
        (-8.70003e-3_f64),
        0.0852995e0_f64,
        0.0403304e0_f64,
    ];
    let a4: [f64; 8] = [
        0.0379567e0_f64,
        7.29562e-3_f64,
        2.58261e-3_f64,
        (-0.0353219e0_f64),
        0.0469970e0_f64,
        7.36958e-3_f64,
        (-0.1603680e0_f64),
        (-0.0574615e0_f64),
    ];
    let a5: [f64; 8] = [
        (-0.0186715e0_f64),
        (-3.20195e-3_f64),
        1.23940e-6_f64,
        0.0116112e0_f64,
        (-0.0317508e0_f64),
        (-3.02436e-3_f64),
        0.1526450e0_f64,
        0.0435395e0_f64,
    ];
    let a6: [f64; 8] = [
        1.74264e-3_f64,
        6.04936e-4_f64,
        (-7.58225e-4_f64),
        (-1.55532e-4_f64),
        8.26494e-3_f64,
        3.86773e-4_f64,
        (-0.0971263e0_f64),
        (-0.0216251e0_f64),
    ];
    let a7: [f64; 8] = [
        1.90765e-3_f64,
        2.16112e-5_f64,
        2.76378e-4_f64,
        5.03561e-5_f64,
        1.45383e-3_f64,
        9.43741e-5_f64,
        0.0422061e0_f64,
        0.0063721e0_f64,
    ];
    let b1: [f64; 8] = [
        (-2.7062566e0_f64),
        (-2.1449453e0_f64),
        (-2.2030319e0_f64),
        (-1.8779594e0_f64),
        (-3.0623921e0_f64),
        (-2.2089330e0_f64),
        5.3331900e0_f64,
        8.5205600e0_f64,
    ];
    let b2: [f64; 8] = [
        3.3316842e0_f64,
        2.0901104e0_f64,
        2.1759315e0_f64,
        1.5198811e0_f64,
        4.3601225e0_f64,
        2.1968353e0_f64,
        (-12.4780000e0_f64),
        (-13.9885000e0_f64),
    ];
    let b3: [f64; 8] = [
        (-2.3871819e0_f64),
        (-1.1935421e0_f64),
        (-1.2997841e0_f64),
        (-0.5383109e0_f64),
        (-3.7025379e0_f64),
        (-1.2662249e0_f64),
        11.0988000e0_f64,
        9.2858300e0_f64,
    ];
    let b4: [f64; 8] = [
        1.1197810e0_f64,
        0.4476392e0_f64,
        0.5347267e0_f64,
        0.1352399e0_f64,
        2.0707006e0_f64,
        0.4689964e0_f64,
        (-5.1101300e0_f64),
        (-3.2728700e0_f64),
    ];
    let b5: [f64; 8] = [
        (-0.3606638e0_f64),
        (-0.1172367e0_f64),
        (-0.1588798e0_f64),
        (-0.0428465e0_f64),
        (-0.7578009e0_f64),
        (-0.1165714e0_f64),
        1.7146800e0_f64,
        0.8434990e0_f64,
    ];
    let b6: [f64; 8] = [
        0.0841990e0_f64,
        0.0231625e0_f64,
        0.0367329e0_f64,
        0.0117903e0_f64,
        0.1666493e0_f64,
        0.0207188e0_f64,
        (-0.6103800e0_f64),
        (-0.2355430e0_f64),
    ];
    let b7: [f64; 8] = [
        (-0.0114719e0_f64),
        (-3.52782e-3_f64),
        (-7.73178e-3_f64),
        3.37908e-3_f64,
        (-0.0178278e0_f64),
        (-2.97718e-3_f64),
        0.3075550e0_f64,
        0.0847074e0_f64,
    ];
    let b8: [f64; 8] = [
        1.69283e-3_f64,
        5.39942e-4_f64,
        1.26670e-3_f64,
        (-4.93453e-5_f64),
        7.58236e-3_f64,
        5.98226e-4_f64,
        (-0.0770547e0_f64),
        (-0.0171561e0_f64),
    ];
    let b9: [f64; 8] = [
        1.50540e-3_f64,
        1.58065e-5_f64,
        8.04175e-7_f64,
        7.09955e-6_f64,
        7.01937e-5_f64,
        4.67972e-6_f64,
        0.0334840e0_f64,
        0.0050552e0_f64,
    ];
    kf = ((Three * pi2) * rho).powf(f13);
    ny = (omega / kf);
    ny2 = (ny * ny);
    dnydn = (-((f13 * ny) / rho));
    if ((nggatyp >= 1_i32) || (nggatyp <= 8_i32)) {
        i = nggatyp;
    } else {
        *in_err = 3_i32;
        return Err(ExchGgaScreenedError::SourceUnassignedOutput {
            routine: "wggax_analy_erfc",
        });
    }
    s2 = (s * s);
    s3 = (s2 * s);
    s4 = (s2 * s2);
    s5 = (s2 * s3);
    s6 = (s3 * s3);
    s7 = (s4 * s3);
    s8 = (s4 * s4);
    s9 = (s4 * s5);
    let i_index = i
        .checked_sub(1)
        .and_then(|index| usize::try_from(index).ok())
        .filter(|&index| index < 8)
        .ok_or(ExchGgaScreenedError::Index(ExchGgaIndexError {
            routine: "wggax_analy_erfc",
            argument: "nggatyp",
            value: nggatyp,
            lower: 1,
            upper: 8,
        }))?;
    hnom = (((a2[i_index] * s2) + (a3[i_index] * s3)) + (a4[i_index] * s4));
    hnom = (((hnom + (a5[i_index] * s5)) + (a6[i_index] * s6)) + (a7[i_index] * s7));
    dhnomds =
        ((((Two * a2[i_index]) * s) + ((Three * a3[i_index]) * s2)) + ((Four * a4[i_index]) * s3));
    dhnomds = (((dhnomds + ((Five * a5[i_index]) * s4)) + ((Six * a6[i_index]) * s5))
        + ((Seven * a7[i_index]) * s6));
    hdenom = (((((One + (b1[i_index] * s)) + (b2[i_index] * s2)) + (b3[i_index] * s3))
        + (b4[i_index] * s4))
        + (b5[i_index] * s5));
    hdenom = ((((hdenom + (b6[i_index] * s6)) + (b7[i_index] * s7)) + (b8[i_index] * s8))
        + (b9[i_index] * s9));
    dhdenomds = (((b1[i_index] + ((Two * b2[i_index]) * s)) + ((Three * b3[i_index]) * s2))
        + ((Four * b4[i_index]) * s3));
    dhdenomds = ((dhdenomds + ((Five * b5[i_index]) * s4)) + ((Six * b6[i_index]) * s5));
    dhdenomds = ((dhdenomds + ((Seven * b7[i_index]) * s6)) + ((Eight * b8[i_index]) * s7));
    dhdenomds = (dhdenomds + ((Nine * b9[i_index]) * s8));
    hs = (hnom / hdenom);
    dhds = ((dhnomds / hdenom) - (((hnom * dhdenomds) / hdenom) / hdenom));
    zeta = (s2 * hs);
    dzetads = (((Two * s) * hs) + (s2 * dhds));
    lam = (zeta + D);
    eta = (zeta + Abar);
    dampfac = (One + (s2 / s0sq));
    cfbars = ((C - ((s2 / dampfac) / 27.0e0_f64)) - (zeta / Two));
    dcfbards = ((-((((Two * s) / dampfac) / dampfac) / 27.0e0_f64)) - (dzetads / Two));
    egbars = ((-((f25 * cfbars) * lam)) - (((f45 / Three) * B) * (lam).powf(Two)));
    egbars = (egbars - ((f65 * Abar) * (lam).powf(Three)));
    egbars = (egbars - ((f45 * pisqrt) * (lam).powf(f72)));
    egbars = (egbars - (((Three * f45) * ((zeta).powf(f12) - (eta).powf(f12))) * (lam).powf(f72)));
    degbards = (-(f25 * ((dcfbards * lam) + (cfbars * dzetads))));
    degbards = (degbards - ((((f23 * f45) * B) * dzetads) * lam));
    degbards = (degbards - ((((Nine * f25) * Abar) * dzetads) * (lam).powf(Two)));
    degbards = (degbards - ((((Seven * f25) * pisqrt) * dzetads) * (lam).powf(f52)));
    degbards = (degbards
        - ((((Seven * f65) * dzetads) * ((zeta).powf(f12) - (eta).powf(f12))) * (lam).powf(f52)));
    degbards = (degbards
        - (((f65 * dzetads) * ((zeta).powf((-f12)) - (eta).powf((-f12)))) * (lam).powf(f72)));
    phi = (lam + ny2).powf(f12);
    psi = (eta + ny2).powf(f12);
    xi = (zeta + ny2).powf(f12);
    alpha = ((Two * ny) * (xi - psi));
    dalphadn = ((dnydn * Two) * (((xi - psi) + (ny2 / xi)) - (ny2 / psi)));
    dalphads = (dzetads * ((ny / xi) - (ny / psi)));
    beta = (((Two * zeta) * ((ny + xi) / (ny + phi)).ln())
        - ((Two * eta) * ((ny + psi) / (ny + phi)).ln()));
    dbetadn = (Abar / phi);
    dbetadn = ((dbetadn + (zeta / xi)) - (eta / psi));
    dbetadn = ((Two * dbetadn) * dnydn);
    dbetads = (((Abar / (ny + phi)) / phi) + (Two * ((ny + xi) / (ny + psi)).ln()));
    dbetads = ((dbetads + ((zeta / (ny + xi)) / xi)) - ((eta / (ny + psi)) / psi));
    dbetads = (dbetads * dzetads);
    chi = (ny / phi);
    dchidn = ((dnydn * lam) / (phi).powf(Three));
    dchids = (-((((f12 * chi) * dzetads) / phi) / phi));
    chiP1 = (One - chi);
    chiP1p = (-One);
    dchiP1dn = (chiP1p * dchidn);
    dchiP1ds = (chiP1p * dchids);
    chiP2 = ((One - (f32 * chi)) + (f12 * (chi).powf(Three)));
    chiP2p = (-(f32 * (One - (chi).powf(Two))));
    dchiP2dn = (chiP2p * dchidn);
    dchiP2ds = (chiP2p * dchids);
    chiP3 = (((One - ((Five * f38) * chi)) + (f54 * (chi).powf(Three))) - (f38 * (chi).powf(Five)));
    chiP3p =
        (((-(Five * f38)) + ((Three * f54) * (chi).powf(Two))) - ((Five * f38) * (chi).powf(Four)));
    dchiP3dn = (chiP3p * dchidn);
    dchiP3ds = (chiP3p * dchids);
    Fx_wgga = Abar;
    Fx_wgga = (Fx_wgga - ((coef1 * chiP1) / lam));
    Fx_wgga = (Fx_wgga - (((coef2 * cfbars) * chiP2) / (lam).powf(Two)));
    Fx_wgga = (Fx_wgga - (((coef3 * egbars) * chiP3) / (lam).powf(Three)));
    Fx_wgga = ((Fx_wgga + alpha) + beta);
    dfxdn = (-((coef1 * dchiP1dn) / lam));
    dfxdn = (dfxdn - (((coef2 * cfbars) * dchiP2dn) / (lam).powf(Two)));
    dfxdn = (dfxdn - (((coef3 * egbars) * dchiP3dn) / (lam).powf(Three)));
    dfxdn = ((dfxdn + dalphadn) + dbetadn);
    dfxds = (-(coef1 * ((dchiP1ds / lam) - ((chiP1 * dzetads) / (lam).powf(Two)))));
    dfxds = (dfxds - ((coef2 * ((dcfbards * chiP2) + (cfbars * dchiP2ds))) / (lam).powf(Two)));
    dfxds = (dfxds + (((coef2 * cfbars) * chiP2) * ((Two * dzetads) / (lam).powf(Three))));
    dfxds = (dfxds - ((coef3 * ((degbards * chiP3) + (egbars * dchiP3ds))) / (lam).powf(Three)));
    dfxds = (dfxds + (((coef3 * egbars) * chiP3) * ((Three * dzetads) / (lam).powf(Four))));
    dfxds = ((dfxds + dalphads) + dbetads);
    Ok((Fx_wgga, dfxdn, dfxds))
}

// Original source lines 1149..1196; declaration spellings retained.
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
    clippy::self_assignment,
    clippy::overly_complex_bool_expr,
    clippy::let_and_return
)]
pub fn pbexgau(rho: f64, grho: f64, alpha_gau: f64) -> (f64, f64, f64) {
    let mut sxsr: f64;
    let mut v1xsr: f64;
    let mut v2xsr: f64;
    let mut rs: f64;
    let mut vx: f64;
    let mut aa: f64;
    let mut rr: f64;
    let mut ex: f64;
    let mut s2: f64;
    let mut s: f64;
    let mut d1x: f64;
    let mut d2x: f64;
    let mut fx: f64;
    let mut dsdn: f64;
    let mut dsdg: f64;
    let small: f64 = 1.0e-20_f64;
    let smal2: f64 = 1.0e-08_f64;
    let us: f64 = 0.161620459673995492e0_f64;
    let ax: f64 = (-0.738558766382022406e0_f64);
    let um: f64 = 0.2195149727645171e0_f64;
    let uk: f64 = 0.8040e0_f64;
    let ul: f64 = (um / uk);
    let f1: f64 = (-1.10783814957303361_f64);
    let alpha: f64 = (2.0_f64 / 3.0_f64);
    rs = (rho).powf((1.0_f64 / 3.0_f64));
    vx = ((((4.0_f64 / 3.0_f64) * f1) * alpha) * rs);
    aa = grho;
    rr = (1.0_f64 / (rho * rs));
    ex = (ax / rr);
    s2 = ((((aa * rr) * rr) * us) * us);
    s = (s2).sqrt();
    if (s > 10.0e0_f64) {
        s = 10.0e0_f64;
    }
    (fx, d1x, d2x) = pbe_gauscheme(rho, s, alpha_gau);
    sxsr = (ex * fx);
    dsdn = (-(((4.0e0_f64 / 3.0e0_f64) * s) / rho));
    v1xsr = ((vx * fx) + (((dsdn * d2x) + d1x) * ex));
    dsdg = (us * rr);
    v2xsr = ((((ex * 1.0e0_f64) / (aa).sqrt()) * dsdg) * d2x);
    (sxsr, v1xsr, v2xsr)
}

// Original source lines 1199..1288; declaration spellings retained.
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
    clippy::self_assignment,
    clippy::overly_complex_bool_expr,
    clippy::let_and_return
)]
pub fn pbe_gauscheme(rho: f64, s: f64, alpha_gau: f64) -> (f64, f64, f64) {
    let mut Fx: f64;
    let mut dFxdr: f64;
    let mut dFxds: f64;
    let mut Kx: f64;
    let mut Nx: f64;
    let mut bx: f64;
    let mut cx: f64;
    let mut PI: f64;
    let mut sqrtpial: f64;
    let mut Prefac: f64;
    let mut term_PBE: f64;
    let mut Third: f64;
    let mut KsF: f64;
    let mut d1sdr: f64;
    let mut d1Kxds: f64;
    let mut d1Kxdr: f64;
    let mut d1bxdr: f64;
    let mut d1bxds: f64;
    let mut d1bxdKx: f64;
    let mut d1Nxdbx: f64;
    let mut d1Nxdr: f64;
    let mut d1Nxds: f64;
    let Zero: f64 = 0.0e0_f64;
    let One: f64 = 1.0e0_f64;
    let Two: f64 = 2.0e0_f64;
    let Three: f64 = 3.0e0_f64;
    let Four: f64 = 4.0e0_f64;
    let Five: f64 = 5.0e0_f64;
    let Six: f64 = 6.0e0_f64;
    let Seven: f64 = 7.0e0_f64;
    let Eight: f64 = 8.0e0_f64;
    let Nine: f64 = 9.0e0_f64;
    let Ten: f64 = 10.0e0_f64;
    let k: f64 = 0.804e0_f64;
    let mu: f64 = 0.21951e0_f64;
    Third = (One / Three);
    PI = (-One).acos();
    KsF = (((Three * PI) * PI) * rho).powf(Third);
    sqrtpial = (PI / alpha_gau).sqrt();
    Prefac = ((Two * (PI / alpha_gau).sqrt()) / Three);
    term_PBE = (One / (One + (((s * s) * mu) / k)));
    Kx = ((One + k) - (k * term_PBE));
    bx = ((Kx * alpha_gau).sqrt() / KsF);
    if (((One / bx) / bx).abs() < 1.0e-4_f64) {
        cx = TayExp((-((One / bx) / bx)));
    } else {
        cx = ((-((One / bx) / bx)).exp() - One);
    }
    Nx = ((bx * Prefac)
        * ((((PI).sqrt() * crate::math::erf((One / bx)))
            + ((bx - (((Two * bx) * bx) * bx)) * cx))
            - (Two * bx)));
    if ((Nx).abs() < 1.0e-15_f64) {
        Nx = Zero;
    } else if ((One - (Nx).abs()) < 1.0e-15_f64) {
        Nx = One;
    } else {
        Nx = Nx;
    }
    Fx = (Kx * Nx);
    d1sdr = (-(((Four / Three) * s) / rho));
    d1Kxds = ((((Two * s) * mu) * term_PBE) * term_PBE);
    d1Kxdr = (d1Kxds * d1sdr);
    d1bxdKx = (bx / (Two * Kx));
    d1bxdr = ((-(bx / (Three * rho))) + (d1Kxdr * d1bxdKx));
    d1bxds = (d1bxdKx * d1Kxds);
    d1Nxdbx = ((Nx / bx) - (((Prefac * bx) * Three) * ((cx * (One + ((Two * bx) * bx))) + Two)));
    d1Nxdr = (d1Nxdbx * d1bxdr);
    d1Nxds = (d1Nxdbx * d1bxds);
    dFxdr = ((d1Kxdr * Nx) + (Kx * d1Nxdr));
    dFxds = ((d1Kxds * Nx) + (Kx * d1Nxds));
    (Fx, dFxdr, dFxds)
}

// Original source lines 1292..1315; declaration spellings retained.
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
    clippy::self_assignment,
    clippy::overly_complex_bool_expr,
    clippy::let_and_return
)]
pub fn TayExp(X: f64) -> f64 {
    let mut TAYEXP: f64;
    let mut I: i32;
    let mut SUMVAL: f64;
    let mut IVAL: f64;
    let mut COEF: f64;
    let NTERM: i32 = 16_i32;
    SUMVAL = X;
    IVAL = X;
    COEF = 1.0e0_f64;
    I = 2;
    while I <= NTERM {
        COEF = (COEF * (I as f64));
        IVAL = (IVAL * (X / COEF));
        SUMVAL = (SUMVAL + IVAL);
        I += 1;
    }
    TAYEXP = SUMVAL;
    TAYEXP
}

// Original source lines 1661..2255; declaration spellings retained.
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
    clippy::self_assignment,
    clippy::overly_complex_bool_expr,
    clippy::let_and_return
)]
pub fn wpbe_analy_erfc_approx_grad(
    rho: f64,
    s: f64,
    omega: f64,
    in_err: &mut i32,
) -> Result<(f64, f64, f64), ExchGgaScreenedError> {
    let mut Fx_wpbe: f64;
    let mut d1sfx: f64;
    let mut d1rfx: f64;
    let mut f12: f64;
    let mut f13: f64;
    let mut f14: f64;
    let mut f18: f64;
    let mut f23: f64;
    let mut f43: f64;
    let mut f32: f64;
    let mut f72: f64;
    let mut f34: f64;
    let mut f94: f64;
    let mut f1516: f64;
    let mut f98: f64;
    let mut pi: f64;
    let mut pi2: f64;
    let mut pi_23: f64;
    let mut srpi: f64;
    let mut Three_13: f64;
    let mut ea1: f64;
    let mut ea2: f64;
    let mut ea3: f64;
    let mut ea4: f64;
    let mut ea5: f64;
    let mut ea6: f64;
    let mut ea7: f64;
    let mut ea8: f64;
    let mut eb1: f64;
    let mut A: f64;
    let mut B: f64;
    let mut C: f64;
    let mut D: f64;
    let mut E: f64;
    let mut Ha1: f64;
    let mut Ha2: f64;
    let mut Ha3: f64;
    let mut Ha4: f64;
    let mut Ha5: f64;
    let mut Fc1: f64;
    let mut Fc2: f64;
    let mut EGa1: f64;
    let mut EGa2: f64;
    let mut EGa3: f64;
    let mut EGscut: f64;
    let mut wcutoff: f64;
    let mut expfcutoff: f64;
    let mut xkf: f64;
    let mut xkfrho: f64;
    let mut w: f64;
    let mut w2: f64;
    let mut w3: f64;
    let mut w4: f64;
    let mut w5: f64;
    let mut w6: f64;
    let mut w7: f64;
    let mut w8: f64;
    let mut d1rw: f64;
    let mut A2: f64;
    let mut A3: f64;
    let mut A4: f64;
    let mut A12: f64;
    let mut A32: f64;
    let mut A52: f64;
    let mut A72: f64;
    let mut X: f64;
    let mut s2: f64;
    let mut s3: f64;
    let mut s4: f64;
    let mut s5: f64;
    let mut s6: f64;
    let mut H: f64;
    let mut F: f64;
    let mut Hnum: f64;
    let mut Hden: f64;
    let mut d1sHnum: f64;
    let mut d1sHden: f64;
    let mut d1sH: f64;
    let mut d1sF: f64;
    let mut G_a: f64;
    let mut G_b: f64;
    let mut EG: f64;
    let mut d1sG_a: f64;
    let mut d1sG_b: f64;
    let mut d1sEG: f64;
    let mut Hsbw: f64;
    let mut Hsbw2: f64;
    let mut Hsbw3: f64;
    let mut Hsbw4: f64;
    let mut Hsbw12: f64;
    let mut Hsbw32: f64;
    let mut Hsbw52: f64;
    let mut Hsbw72: f64;
    let mut DHsbw: f64;
    let mut DHsbw2: f64;
    let mut DHsbw3: f64;
    let mut DHsbw4: f64;
    let mut DHsbw5: f64;
    let mut DHsbw12: f64;
    let mut DHsbw32: f64;
    let mut DHsbw52: f64;
    let mut DHsbw72: f64;
    let mut DHsbw92: f64;
    let mut d1sHsbw: f64;
    let mut d1rHsbw: f64;
    let mut HsbwA94: f64;
    let mut HsbwA9412: f64;
    let mut HsbwA942: f64;
    let mut HsbwA943: f64;
    let mut HsbwA945: f64;
    let mut piexperf: f64;
    let mut expei: f64;
    let mut piexperfd1: f64;
    let mut expeid1: f64;
    let mut d1spiexperf: f64;
    let mut d1sexpei: f64;
    let mut d1rpiexperf: f64;
    let mut d1rexpei: f64;
    let mut expei1: f64;
    let mut expei2: f64;
    let mut expei3: f64;
    let mut expei4: f64;
    let mut exint: Option<f64> = None;
    let mut DHs: f64;
    let mut DHs2: f64;
    let mut DHs3: f64;
    let mut DHs4: f64;
    let mut DHs72: f64;
    let mut DHs92: f64;
    let mut DHsw: f64;
    let mut DHsw2: f64;
    let mut DHsw52: f64;
    let mut DHsw72: f64;
    let mut d1sDHs: f64;
    let mut d1rDHsw: f64;
    let mut np1: f64;
    let mut np2: f64;
    let mut d1rnp1: f64;
    let mut d1rnp2: f64;
    let mut t1: f64;
    let mut t2t9: f64;
    let mut t10: Option<f64> = None;
    let mut t10d1: f64;
    let mut f2: f64;
    let mut f3: f64;
    let mut f4: f64;
    let mut f5: f64;
    let mut f6: f64;
    let mut f7: f64;
    let mut f8: f64;
    let mut f9: f64;
    let mut f2d1: f64;
    let mut f3d1: f64;
    let mut f4d1: f64;
    let mut f5d1: f64;
    let mut f6d1: f64;
    let mut f8d1: f64;
    let mut f9d1: f64;
    let mut d1sf2: f64;
    let mut d1sf3: f64;
    let mut d1sf4: f64;
    let mut d1sf5: f64;
    let mut d1sf6: f64;
    let mut d1sf7: f64;
    let mut d1sf8: f64;
    let mut d1sf9: f64;
    let mut d1rf2: f64;
    let mut d1rf3: f64;
    let mut d1rf4: f64;
    let mut d1rf5: f64;
    let mut d1rf6: f64;
    let mut d1rf7: f64;
    let mut d1rf8: f64;
    let mut d1rf9: f64;
    let mut d1st1: f64;
    let mut d1rt1: f64;
    let mut d1st2t9: f64;
    let mut d1rt2t9: f64;
    let mut d1st10: Option<f64> = None;
    let mut d1rt10: Option<f64> = None;
    let mut d1sterm1: f64;
    let mut d1rterm1: f64;
    let mut term1d1: f64;
    let mut d1sterm2: f64;
    let mut d1sterm3: f64;
    let mut d1rterm3: f64;
    let mut d1sterm4: f64;
    let mut d1rterm4: f64;
    let mut d1sterm5: f64;
    let mut d1rterm5: f64;
    let mut term1: f64;
    let mut term2: f64;
    let mut term3: f64;
    let mut term4: f64;
    let mut term5: f64;
    let Zero: f64 = 0.0e0_f64;
    let One: f64 = 1.0e0_f64;
    let Two: f64 = 2.0e0_f64;
    let Three: f64 = 3.0e0_f64;
    let Four: f64 = 4.0e0_f64;
    let Five: f64 = 5.0e0_f64;
    let Six: f64 = 6.0e0_f64;
    let Seven: f64 = 7.0e0_f64;
    let Eight: f64 = 8.0e0_f64;
    let Nine: f64 = 9.0e0_f64;
    let Ten: f64 = 10.0e0_f64;
    let Fifteen: f64 = 1.5e1_f64;
    let Sixteen: f64 = 1.6e1_f64;
    let r36: f64 = 3.6e1_f64;
    let r64: f64 = 6.4e1_f64;
    let r81: f64 = 8.1e1_f64;
    let r256: f64 = 2.56e2_f64;
    let r384: f64 = 3.84e2_f64;
    let r864: f64 = 8.64e2_f64;
    let r1944: f64 = 1.944e3_f64;
    let r4374: f64 = 4.374e3_f64;
    let r27: f64 = 2.7e1_f64;
    let r48: f64 = 4.8e1_f64;
    let r120: f64 = 1.2e2_f64;
    let r128: f64 = 1.28e2_f64;
    let r144: f64 = 1.44e2_f64;
    let r288: f64 = 2.88e2_f64;
    let r324: f64 = 3.24e2_f64;
    let r512: f64 = 5.12e2_f64;
    let r729: f64 = 7.29e2_f64;
    let r20: f64 = 2.0e1_f64;
    let r32: f64 = 3.2e1_f64;
    let r243: f64 = 2.43e2_f64;
    let r2187: f64 = 2.187e3_f64;
    let r6561: f64 = 6.561e3_f64;
    let r40: f64 = 4.0e1_f64;
    let r12: f64 = 1.2e1_f64;
    let r25: f64 = 2.5e1_f64;
    let r30: f64 = 3.0e1_f64;
    let r54: f64 = 5.4e1_f64;
    let r75: f64 = 7.5e1_f64;
    let r105: f64 = 1.05e2_f64;
    let r135: f64 = 1.35e2_f64;
    let r1215: f64 = 1.215e3_f64;
    let r15309: f64 = 1.5309e4_f64;
    f12 = 0.5e0_f64;
    f13 = (One / Three);
    f14 = 0.25e0_f64;
    f18 = 0.125e0_f64;
    f23 = (Two * f13);
    f43 = (Two * f23);
    f32 = 1.5e0_f64;
    f72 = 3.5e0_f64;
    f34 = 0.75e0_f64;
    f94 = 2.25e0_f64;
    f98 = 1.125e0_f64;
    f1516 = (Fifteen / Sixteen);
    pi = (-One).acos();
    pi2 = (pi * pi);
    pi_23 = (pi2).powf(f13);
    srpi = (pi).sqrt();
    Three_13 = (Three).powf(f13);
    ea1 = (-1.128223946706117e0_f64);
    ea2 = 1.452736265762971e0_f64;
    ea3 = (-1.243162299390327e0_f64);
    ea4 = 0.971824836115601e0_f64;
    ea5 = (-0.568861079687373e0_f64);
    ea6 = 0.246880514820192e0_f64;
    ea7 = (-0.065032363850763e0_f64);
    ea8 = 0.008401793031216e0_f64;
    eb1 = 1.455915450052607e0_f64;
    A = 1.0161144e0_f64;
    B = (-3.7170836e-1_f64);
    C = (-7.7215461e-2_f64);
    D = 5.7786348e-1_f64;
    E = (-5.1955731e-2_f64);
    X = (-(Eight / Nine));
    Ha1 = 9.79681e-3_f64;
    Ha2 = 4.10834e-2_f64;
    Ha3 = 1.87440e-1_f64;
    Ha4 = 1.20824e-3_f64;
    Ha5 = 3.47188e-2_f64;
    Fc1 = 6.4753871e0_f64;
    Fc2 = 4.7965830e-1_f64;
    EGa1 = (-2.628417880e-2_f64);
    EGa2 = (-7.117647788e-2_f64);
    EGa3 = 8.534541323e-2_f64;
    expei1 = 4.03640e0_f64;
    expei2 = 1.15198e0_f64;
    expei3 = 5.03627e0_f64;
    expei4 = 4.19160e0_f64;
    EGscut = 8.0e-2_f64;
    wcutoff = 1.4e1_f64;
    expfcutoff = 7.0e2_f64;
    xkf = ((Three * pi2) * rho).powf(f13);
    xkfrho = (xkf * rho);
    A2 = (A * A);
    A3 = (A2 * A);
    A4 = (A3 * A);
    A12 = (A).sqrt();
    A32 = (A12 * A);
    A52 = (A32 * A);
    A72 = (A52 * A);
    w = (omega / xkf);
    w2 = (w * w);
    w3 = (w2 * w);
    w4 = (w2 * w2);
    w5 = (w3 * w2);
    w6 = (w5 * w);
    w7 = (w6 * w);
    w8 = (w7 * w);
    d1rw = (-((One / (Three * rho)) * w));
    X = (-(Eight / Nine));
    s2 = (s * s);
    s3 = (s2 * s);
    s4 = (s2 * s2);
    s5 = (s4 * s);
    s6 = (s5 * s);
    Hnum = ((Ha1 * s2) + (Ha2 * s4));
    Hden = (((One + (Ha3 * s4)) + (Ha4 * s5)) + (Ha5 * s6));
    H = (Hnum / Hden);
    d1sHnum = (((Two * Ha1) * s) + ((Four * Ha2) * s3));
    d1sHden = ((((Four * Ha3) * s3) + ((Five * Ha4) * s4)) + ((Six * Ha5) * s5));
    d1sH = (((Hden * d1sHnum) - (Hnum * d1sHden)) / (Hden * Hden));
    F = ((Fc1 * H) + Fc2);
    d1sF = (Fc1 * d1sH);
    if (w > wcutoff) {
        eb1 = 2.0e0_f64;
    }
    Hsbw = ((s2 * H) + (eb1 * w2));
    Hsbw2 = (Hsbw * Hsbw);
    Hsbw3 = (Hsbw2 * Hsbw);
    Hsbw4 = (Hsbw3 * Hsbw);
    Hsbw12 = (Hsbw).sqrt();
    Hsbw32 = (Hsbw12 * Hsbw);
    Hsbw52 = (Hsbw32 * Hsbw);
    Hsbw72 = (Hsbw52 * Hsbw);
    d1sHsbw = ((d1sH * s2) + ((Two * s) * H));
    d1rHsbw = (((Two * eb1) * d1rw) * w);
    DHsbw = ((D + (s2 * H)) + (eb1 * w2));
    DHsbw2 = (DHsbw * DHsbw);
    DHsbw3 = (DHsbw2 * DHsbw);
    DHsbw4 = (DHsbw3 * DHsbw);
    DHsbw5 = (DHsbw4 * DHsbw);
    DHsbw12 = (DHsbw).sqrt();
    DHsbw32 = (DHsbw12 * DHsbw);
    DHsbw52 = (DHsbw32 * DHsbw);
    DHsbw72 = (DHsbw52 * DHsbw);
    DHsbw92 = (DHsbw72 * DHsbw);
    HsbwA94 = ((f94 * Hsbw) / A);
    HsbwA942 = (HsbwA94 * HsbwA94);
    HsbwA943 = (HsbwA942 * HsbwA94);
    HsbwA945 = (HsbwA943 * HsbwA942);
    HsbwA9412 = (HsbwA94).sqrt();
    DHs = (D + (s2 * H));
    DHs2 = (DHs * DHs);
    DHs3 = (DHs2 * DHs);
    DHs4 = (DHs3 * DHs);
    DHs72 = (DHs3 * (DHs).sqrt());
    DHs92 = (DHs72 * DHs);
    d1sDHs = (((Two * s) * H) + (s2 * d1sH));
    DHsw = (DHs + w2);
    DHsw2 = (DHsw * DHsw);
    DHsw52 = ((DHsw).sqrt() * DHsw2);
    DHsw72 = (DHsw52 * DHsw);
    d1rDHsw = ((Two * d1rw) * w);
    if (s > EGscut) {
        G_a = (((srpi
            * ((((Fifteen * E) + (((Six * C) * (One + (F * s2))) * DHs)) + ((Four * B) * DHs2))
                + ((Eight * A) * DHs3)))
            * (One / (Sixteen * DHs72)))
            - ((((f34 * pi) * (A).sqrt()) * (((f94 * H) * s2) / A).exp())
                * (One - crate::math::erf(((f32 * s) * (H / A).sqrt())))));
        d1sG_a = (((One / r32) * srpi)
            * ((((r36 * ((Two * H) + (d1sH * s))) / (A12 * (H / A).sqrt()))
                + ((One / DHs92)
                    * ((((-(((Eight * A) * d1sDHs) * DHs3)) - ((r105 * d1sDHs) * E))
                        - ((((r30 * C) * d1sDHs) * DHs) * (One + (s2 * F))))
                        + ((r12 * DHs2)
                            * ((-(B * d1sDHs)) + ((C * s) * ((d1sF * s) + (Two * F))))))))
                - ((((((r54 * (((f94 * H) * s2) / A).exp()) * srpi) * s)
                    * ((Two * H) + (d1sH * s)))
                    * crate::math::erfc(((f32 * (H / A).sqrt()) * s)))
                    / A12)));
        G_b = (((f1516 * srpi) * s2) / DHs72);
        d1sG_b =
            ((((Fifteen * srpi) * s) * ((Four * DHs) - ((Seven * d1sDHs) * s))) / (r32 * DHs92));
        EG = (-(((f34 * pi) + G_a) / G_b));
        d1sEG = (((-((Four * d1sG_a) * G_b)) + (d1sG_b * ((Four * G_a) + (Three * pi))))
            / ((Four * G_b) * G_b));
    } else {
        EG = ((EGa1 + (EGa2 * s2)) + (EGa3 * s4));
        d1sEG = (((Two * EGa2) * s) + ((Four * EGa3) * s3));
    }
    term2 = ((((((DHs2 * B) + (DHs * C)) + (Two * E)) + (((DHs * s2) * C) * F))
        + ((Two * s2) * EG))
        / (Two * DHs3));
    d1sterm2 = ((((-((Six * d1sDHs) * ((EG * s2) + E)))
        + (DHs2 * ((-(d1sDHs * B)) + ((s * C) * ((d1sF * s) + (Two * F))))))
        + ((Two * DHs)
            * ((((Two * EG) * s) - (d1sDHs * C)) + (s2 * (d1sEG - ((d1sDHs * C) * F))))))
        / (Two * DHs4));
    term3 = (-((w
        * ((((((Four * DHsw2) * B) + ((Six * DHsw) * C)) + (Fifteen * E))
            + ((((Six * DHsw) * s2) * C) * F))
            + ((Fifteen * s2) * EG)))
        / ((Eight * DHs) * DHsw52)));
    d1sterm3 = ((w
        * ((((Two * d1sDHs) * DHsw)
            * (((((Four * DHsw2) * B) + ((Six * DHsw) * C)) + (Fifteen * E))
                + ((Three * s2) * ((Five * EG) + (((Two * DHsw) * C) * F)))))
            + (DHs
                * ((((r75 * d1sDHs) * ((EG * s2) + E))
                    + ((Four * DHsw2)
                        * ((d1sDHs * B) - (((Three * s) * C) * ((d1sF * s) + (Two * F))))))
                    - ((Six * DHsw)
                        * ((-((Three * d1sDHs) * C))
                            + (s * (((Ten * EG) + ((Five * d1sEG) * s))
                                - ((((Three * d1sDHs) * s) * C) * F)))))))))
        / ((Sixteen * DHs2) * DHsw72));
    d1rterm3 = (((-(((Two * d1rw) * DHsw)
        * (((((Four * DHsw2) * B) + ((Six * DHsw) * C)) + (Fifteen * E))
            + ((Three * s2) * ((Five * EG) + (((Two * DHsw) * C) * F))))))
        + ((w * d1rDHsw)
            * ((r75 * ((EG * s2) + E))
                + ((Two * DHsw)
                    * ((((Two * DHsw) * B) + (Nine * C)) + (((Nine * s2) * C) * F))))))
        / ((Sixteen * DHs) * DHsw72));
    term4 = (-((w3
        * ((((DHsw * C) + (Five * E)) + (((DHsw * s2) * C) * F)) + ((Five * s2) * EG)))
        / ((Two * DHs2) * DHsw52)));
    d1sterm4 = ((w3
        * ((((Four * d1sDHs) * DHsw)
            * (((DHsw * C) + (Five * E)) + (s2 * ((Five * EG) + ((DHsw * C) * F)))))
            + (DHs
                * ((((r25 * d1sDHs) * ((EG * s2) + E))
                    - ((((Two * DHsw2) * s) * C) * ((d1sF * s) + (Two * F))))
                    + (DHsw
                        * (((Three * d1sDHs) * C)
                            + (s * (((-(r20 * EG)) - ((Ten * d1sEG) * s))
                                + ((((Three * d1sDHs) * s) * C) * F)))))))))
        / ((Four * DHs3) * DHsw72));
    d1rterm4 = ((w2
        * ((-(((Six * d1rw) * DHsw)
            * (((DHsw * C) + (Five * E)) + (s2 * ((Five * EG) + ((DHsw * C) * F))))))
            + ((w * d1rDHsw)
                * ((r25 * ((EG * s2) + E)) + (((Three * DHsw) * C) * (One + (s2 * F)))))))
        / ((Four * DHs2) * DHsw72));
    term5 = (-((w5 * (E + (s2 * EG))) / (DHs3 * DHsw52)));
    d1sterm5 = ((w5
        * ((((Six * d1sDHs) * DHsw) * ((EG * s2) + E))
            + (DHs
                * ((-(((Two * DHsw) * s) * ((Two * EG) + (d1sEG * s))))
                    + ((Five * d1sDHs) * ((EG * s2) + E))))))
        / ((Two * DHs4) * DHsw72));
    d1rterm5 = ((((w4 * Five) * ((EG * s2) + E)) * ((-((Two * d1rw) * DHsw)) + (d1rDHsw * w)))
        / ((Two * DHs3) * DHsw72));
    if ((s > 0.0e0_f64) || (w > 0.0e0_f64)) {
        t10 = Some(((f12 * A) * (Hsbw / DHsbw).ln()));
        t10d1 = ((f12 * A) * ((One / Hsbw) - (One / DHsbw)));
        d1st10 = Some((d1sHsbw * t10d1));
        d1rt10 = Some((d1rHsbw * t10d1));
    }
    if (HsbwA94 < expfcutoff) {
        piexperf = ((pi * (HsbwA94).exp()) * crate::math::erfc(HsbwA9412));
        exint = EXPINT(1_i32, HsbwA94, in_err)?;
        expei = ((HsbwA94).exp()
            * (-(exint.ok_or(ExchGgaScreenedError::SourceUnassignedRead {
                routine: "wpbe_analy_erfc_approx_grad",
                variable: "exint",
            })?)));
    } else {
        piexperf = (pi
            * (((One / (srpi * HsbwA9412)) - (One / (Two * (pi * HsbwA943).sqrt())))
                + (Three / (Four * (pi * HsbwA945).sqrt()))));
        expei = (-(((One / HsbwA94) * ((HsbwA942 + (expei1 * HsbwA94)) + expei2))
            / ((HsbwA942 + (expei3 * HsbwA94)) + expei4)));
    }
    piexperfd1 = ((-(((Three * srpi) * (Hsbw / A).sqrt()) / (Two * Hsbw)))
        + ((Nine * piexperf) / (Four * A)));
    d1spiexperf = (d1sHsbw * piexperfd1);
    d1rpiexperf = (d1rHsbw * piexperfd1);
    expeid1 = (f14 * ((Four / Hsbw) + ((Nine * expei) / A)));
    d1sexpei = (d1sHsbw * expeid1);
    d1rexpei = (d1rHsbw * expeid1);
    if (w == Zero) {
        t1 = (-((f12 * A) * expei));
        d1st1 = (-((f12 * A) * d1sexpei));
        d1rt1 = (-((f12 * A) * d1rexpei));
        if (s > 0.0e0_f64) {
            term1 = (t1
                + (t10.ok_or(ExchGgaScreenedError::SourceUnassignedRead {
                    routine: "wpbe_analy_erfc_approx_grad",
                    variable: "t10",
                })?));
            d1sterm1 = (d1st1
                + (d1st10.ok_or(ExchGgaScreenedError::SourceUnassignedRead {
                    routine: "wpbe_analy_erfc_approx_grad",
                    variable: "d1st10",
                })?));
            d1rterm1 = (d1rt1
                + (d1rt10.ok_or(ExchGgaScreenedError::SourceUnassignedRead {
                    routine: "wpbe_analy_erfc_approx_grad",
                    variable: "d1rt10",
                })?));
            Fx_wpbe = (X * (term1 + term2));
            d1sfx = (X * (d1sterm1 + d1sterm2));
            d1rfx = (X * d1rterm1);
        } else {
            Fx_wpbe = 1.0e0_f64;
            d1sfx = 0.0e0_f64;
            d1rfx = 0.0e0_f64;
        }
    } else if (w > wcutoff) {
        term1 = (-((f12 * A) * ((expei + (DHsbw).ln()) - (Hsbw).ln())));
        term1d1 = ((-(A / (Two * DHsbw))) - (f98 * expei));
        d1sterm1 = (d1sHsbw * term1d1);
        d1rterm1 = (d1rHsbw * term1d1);
        Fx_wpbe = (X * ((((term1 + term2) + term3) + term4) + term5));
        d1sfx = (X * ((((d1sterm1 + d1sterm2) + d1sterm3) + d1sterm4) + d1sterm5));
        d1rfx = (X * (((d1rterm1 + d1rterm3) + d1rterm4) + d1rterm5));
    } else {
        np1 = ((((-(((f32 * ea1) * A12) * w)) + (((r27 * ea3) * w3) / (Eight * A12)))
            - (((r243 * ea5) * w5) / (r32 * A32)))
            + (((r2187 * ea7) * w7) / (r128 * A52)));
        d1rnp1 = ((((-(((f32 * ea1) * d1rw) * A12))
            + ((((r81 * ea3) * d1rw) * w2) / (Eight * A12)))
            - ((((r1215 * ea5) * d1rw) * w4) / (r32 * A32)))
            + ((((r15309 * ea7) * d1rw) * w6) / (r128 * A52)));
        np2 = (((((-A) + ((f94 * ea2) * w2)) - (((r81 * ea4) * w4) / (Sixteen * A)))
            + (((r729 * ea6) * w6) / (r64 * A2)))
            - (((r6561 * ea8) * w8) / (r256 * A3)));
        d1rnp2 = ((((f12 * (((Nine * ea2) * d1rw) * w))
            - ((((r81 * ea4) * d1rw) * w3) / (Four * A)))
            + ((((r2187 * ea6) * d1rw) * w5) / (r32 * A2)))
            - ((((r6561 * ea8) * d1rw) * w7) / (r32 * A3)));
        t1 = (f12 * ((np1 * piexperf) + (np2 * expei)));
        d1st1 = (f12 * ((d1spiexperf * np1) + (d1sexpei * np2)));
        d1rt1 = (f12
            * ((((d1rnp2 * expei) + (d1rpiexperf * np1)) + (d1rexpei * np2))
                + (d1rnp1 * piexperf)));
        f2 = ((((f12 * ea1) * srpi) * A) / DHsbw12);
        f2d1 = (-(((ea1 * srpi) * A) / (Four * DHsbw32)));
        d1sf2 = (d1sHsbw * f2d1);
        d1rf2 = (d1rHsbw * f2d1);
        f3 = (((f12 * ea2) * A) / DHsbw);
        f3d1 = (-((ea2 * A) / (Two * DHsbw2)));
        d1sf3 = (d1sHsbw * f3d1);
        d1rf3 = (d1rHsbw * f3d1);
        f4 = ((ea3 * srpi) * ((-(f98 / Hsbw12)) + ((f14 * A) / DHsbw32)));
        f4d1 = ((ea3 * srpi) * ((Nine / (Sixteen * Hsbw32)) - ((Three * A) / (Eight * DHsbw52))));
        d1sf4 = (d1sHsbw * f4d1);
        d1rf4 = (d1rHsbw * f4d1);
        f5 = ((ea4 * (One / r128)) * ((-(r144 * (One / Hsbw))) + ((r64 * (One / DHsbw2)) * A)));
        f5d1 = (ea4 * ((f98 / Hsbw2) - (A / DHsbw3)));
        d1sf5 = (d1sHsbw * f5d1);
        d1rf5 = (d1rHsbw * f5d1);
        f6 = ((ea5
            * ((Three * srpi)
                * (((Three * DHsbw52) * ((Nine * Hsbw) - (Two * A))) + ((Four * Hsbw32) * A2))))
            / (((r32 * DHsbw52) * Hsbw32) * A));
        f6d1 = ((ea5 * srpi)
            * (((r27 / (r32 * Hsbw52)) - (r81 / ((r64 * Hsbw32) * A)))
                - ((Fifteen * A) / (Sixteen * DHsbw72))));
        d1sf6 = (d1sHsbw * f6d1);
        d1rf6 = (d1rHsbw * f6d1);
        f7 = ((ea6 * (((r32 * A) / DHsbw3) + (((-r36) + (((r81 * s2) * H) / A)) / Hsbw2))) / r32);
        d1sf7 = ((ea6
            * (Three
                * ((((((r27 * d1sH) * DHsbw4) * Hsbw) * s2)
                    + (((Eight * d1sHsbw) * A) * ((Three * DHsbw4) - ((Four * Hsbw3) * A))))
                    + ((((r54 * DHsbw4) * s) * (Hsbw - (d1sHsbw * s))) * H))))
            / (((r32 * DHsbw4) * Hsbw3) * A));
        d1rf7 = ((ea6 * d1rHsbw)
            * (((f94 / Hsbw3) - ((Three * A) / DHsbw4))
                - (((r81 * s2) * H) / ((Sixteen * Hsbw3) * A))));
        f8 = ((ea7
            * (-((Three * srpi)
                * ((-((r40 * Hsbw52) * A3))
                    + ((Nine * DHsbw72)
                        * (((r27 * Hsbw2) - ((Six * Hsbw) * A)) + (Four * A2)))))))
            / (((r128 * DHsbw72) * Hsbw52) * A2));
        f8d1 = ((ea7 * srpi)
            * ((((r135 / (r64 * Hsbw72)) + (r729 / ((r256 * Hsbw32) * A2)))
                - (r243 / ((r128 * Hsbw52) * A)))
                - ((r105 * A) / (r32 * DHsbw92))));
        d1sf8 = (d1sHsbw * f8d1);
        d1rf8 = (d1rHsbw * f8d1);
        f9 = (((((((r324 * ea6) * eb1) * DHsbw4) * Hsbw) * A)
            + (ea8
                * (((r384 * Hsbw3) * A3)
                    + (DHsbw4 * (((-(r729 * Hsbw2)) + ((r324 * Hsbw) * A)) - (r288 * A2))))))
            / (((r128 * DHsbw4) * Hsbw3) * A2));
        f9d1 = ((-(((r81 * ea6) * eb1) / ((Sixteen * Hsbw3) * A)))
            + (ea8
                * ((((r27 / (Four * Hsbw4)) + (r729 / ((r128 * Hsbw2) * A2)))
                    - (r81 / ((Sixteen * Hsbw3) * A)))
                    - ((r12 * A) / DHsbw5))));
        d1sf9 = (d1sHsbw * f9d1);
        d1rf9 = (d1rHsbw * f9d1);
        t2t9 = ((((((((f2 * w) + (f3 * w2)) + (f4 * w3)) + (f5 * w4)) + (f6 * w5)) + (f7 * w6))
            + (f8 * w7))
            + (f9 * w8));
        d1st2t9 = ((((((((d1sf2 * w) + (d1sf3 * w2)) + (d1sf4 * w3)) + (d1sf5 * w4))
            + (d1sf6 * w5))
            + (d1sf7 * w6))
            + (d1sf8 * w7))
            + (d1sf9 * w8));
        d1rt2t9 = ((((((((((((((((d1rw * f2) + (d1rf2 * w))
            + (((Two * d1rw) * f3) * w))
            + (d1rf3 * w2))
            + (((Three * d1rw) * f4) * w2))
            + (d1rf4 * w3))
            + (((Four * d1rw) * f5) * w3))
            + (d1rf5 * w4))
            + (((Five * d1rw) * f6) * w4))
            + (d1rf6 * w5))
            + (((Six * d1rw) * f7) * w5))
            + (d1rf7 * w6))
            + (((Seven * d1rw) * f8) * w6))
            + (d1rf8 * w7))
            + (((Eight * d1rw) * f9) * w7))
            + (d1rf9 * w8));
        term1 = ((t1 + t2t9)
            + (t10.ok_or(ExchGgaScreenedError::SourceUnassignedRead {
                routine: "wpbe_analy_erfc_approx_grad",
                variable: "t10",
            })?));
        d1sterm1 = ((d1st1 + d1st2t9)
            + (d1st10.ok_or(ExchGgaScreenedError::SourceUnassignedRead {
                routine: "wpbe_analy_erfc_approx_grad",
                variable: "d1st10",
            })?));
        d1rterm1 = ((d1rt1 + d1rt2t9)
            + (d1rt10.ok_or(ExchGgaScreenedError::SourceUnassignedRead {
                routine: "wpbe_analy_erfc_approx_grad",
                variable: "d1rt10",
            })?));
        Fx_wpbe = (X * ((((term1 + term2) + term3) + term4) + term5));
        d1sfx = (X * ((((d1sterm1 + d1sterm2) + d1sterm3) + d1sterm4) + d1sterm5));
        d1rfx = (X * (((d1rterm1 + d1rterm3) + d1rterm4) + d1rterm5));
    }
    Ok((Fx_wpbe, d1rfx, d1sfx))
}
