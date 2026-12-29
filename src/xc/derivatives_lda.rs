// Derived from QE 7.6 XClib/qe_drivers_d_lda_lsda.f90, pinned commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2004-2016 Quantum ESPRESSO group.
// GNU General Public License; see License and the reference distribution.

//! Native serial potential derivatives, including both private PZ functions.
//! Canonical upstream module: `qe_drivers_d_lda_lsda`.
//!
//! Inputs are electrons/bohr³ and public outputs are Rydberg bohr³/electron:
//! the source multiplies the Hartree derivatives by its local `e2=2`.
//! Spin tensors use point-first Fortran `(n,s,s)` storage, at
//! `point + n*row + s*n*column`. Numerical LSDA retains the source's literal
//! off-diagonal placement; no Hessian symmetrization or stencil repair occurs.
//!
//! Signed source expansions are checked before usize extents and slice lengths.
//! Computation uses local settings and output storage, so all caller state and
//! output bytes survive every returned error. Success commits only the complete
//! active output prefix. Libxc, MPI, OpenMP and accelerators remain separate.
//!
//! Source procedure/dummy/local/parameter names retain their original spelling.
//! `DftSettingParams`, `XcDerivativeError`, `Plan`, `preflight`, `workspace` and
//! `local_settings` are Rust additions without original Fortran declarations.
//! The `params`/`local` settings contexts, `plan`/`n`/`size`/`m` extent helpers
//! (apart from NC's original magnetization `m`), `ROUTINE` labels and `result`
//! transactional scratch are also Rust additions; they do not rename a source
//! dummy or a retained source numerical variable. The source output dummy
//! remains `dmuxc`; only successful calls copy Rust scratch into that buffer.
//! Original block endpoint temporaries are represented by flat slice offsets,
//! and Fortran function results are returned as Rust expressions.

#![allow(
    non_upper_case_globals,
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::assign_op_pattern,
    reason = "Retain original constants, powers, grouped expressions and operation order"
)]

use super::corr_lda;
use super::dft_setting_params::DftSettingParams;
use super::exch_lda;
use super::qe_drivers_lda_lsda::{XcDriverError, xc_lda, xc_lsda};
#[allow(
    unused_imports,
    reason = "Retain upstream constants_l USE names, including unused pi"
)]
use crate::xc::constants_l::{fpi, pi};
use std::error::Error;
use std::fmt;

/// Explicit Rust safety boundaries, not original STOPs or numerical outputs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum XcDerivativeError {
    SourceIntegerOverflow {
        routine: &'static str,
        length: i32,
        factor: i32,
    },
    ExtentOverflow {
        routine: &'static str,
        argument: &'static str,
        rows: usize,
        columns: usize,
    },
    TooShort {
        routine: &'static str,
        argument: &'static str,
        required: usize,
        actual: usize,
    },
    Allocation {
        routine: &'static str,
        buffer: &'static str,
        elements: usize,
    },
    Driver(XcDriverError),
}

impl fmt::Display for XcDerivativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SourceIntegerOverflow {
                routine,
                length,
                factor,
            } => write!(
                f,
                "Rust source-integer safety error in {routine}: {factor} times length {length} overflows i32"
            ),
            Self::ExtentOverflow {
                routine,
                argument,
                rows,
                columns,
            } => write!(
                f,
                "Rust extent overflow in {routine}: {argument} has {rows} rows times {columns} columns"
            ),
            Self::TooShort {
                routine,
                argument,
                required,
                actual,
            } => write!(
                f,
                "Rust shape error in {routine}: {argument} requires {required} elements, got {actual}"
            ),
            Self::Allocation {
                routine,
                buffer,
                elements,
            } => write!(
                f,
                "Rust allocation failed in {routine}: {buffer} needs {elements} elements"
            ),
            Self::Driver(error) => error.fmt(f),
        }
    }
}

impl Error for XcDerivativeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Driver(error) => Some(error),
            _ => None,
        }
    }
}

impl From<XcDriverError> for XcDerivativeError {
    fn from(error: XcDriverError) -> Self {
        Self::Driver(error)
    }
}

struct Plan {
    n: usize,
    outputs: usize,
    expanded: i32,
    analytic: bool,
}

fn preflight(
    routine: &'static str,
    channels: usize,
    factor: i32,
    params: &DftSettingParams,
    length: i32,
    rho_in: &[f64],
    dmuxc: &[f64],
) -> Result<Plan, XcDerivativeError> {
    let ex = if channels != 4 && params.is_libxc[0] {
        0
    } else {
        params.iexch
    };
    let co = if channels != 4 && params.is_libxc[1] {
        0
    } else {
        params.icorr
    };
    let analytic = channels != 4 && ex == 1 && co == 1;
    let factor = if analytic { 1 } else { factor };
    let expanded = length
        .checked_mul(factor)
        .ok_or(XcDerivativeError::SourceIntegerOverflow {
            routine,
            length,
            factor,
        })?;
    // The source's block+1 expressions fit whenever its primary2L/4L/5L
    // fits. Do not clamp away negative length before checking that product.
    let n = length.max(0) as usize;
    let extent = |argument, columns| {
        n.checked_mul(columns)
            .ok_or(XcDerivativeError::ExtentOverflow {
                routine,
                argument,
                rows: n,
                columns,
            })
    };
    let inputs = extent("rho_in", channels)?;
    let outputs = extent("dmuxc", channels * channels)?;
    for (argument, required, actual) in [
        ("rho_in", inputs, rho_in.len()),
        ("dmuxc", outputs, dmuxc.len()),
    ] {
        if actual < required {
            return Err(XcDerivativeError::TooShort {
                routine,
                argument,
                required,
                actual,
            });
        }
    }
    Ok(Plan {
        n,
        outputs,
        expanded,
        analytic,
    })
}

fn workspace<T: Clone>(
    routine: &'static str,
    buffer: &'static str,
    elements: usize,
    initial: T,
) -> Result<Vec<T>, XcDerivativeError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| XcDerivativeError::Allocation {
            routine,
            buffer,
            elements,
        })?;
    values.resize(elements, initial);
    Ok(values)
}

fn local_settings(params: &DftSettingParams, mask: bool) -> DftSettingParams {
    let mut local = params.clone();
    if mask {
        if local.is_libxc[0] {
            local.iexch = 0;
        }
        if local.is_libxc[1] {
            local.icorr = 0;
        }
    }
    local
}

/// Original native unpolarized derivative, in original dummy order.
pub fn dmxc_lda(
    params: &mut DftSettingParams,
    length: i32,
    rho_in: &[f64],
    dmuxc: &mut [f64],
) -> Result<(), XcDerivativeError> {
    const ROUTINE: &str = "dmxc_lda";
    const small: f64 = 1e-30;
    const e2: f64 = 2.0;
    const pi34: f64 = 0.75 / 3.141592653589793;
    const third: f64 = 1.0 / 3.0;
    let plan = preflight(ROUTINE, 1, 2, params, length, rho_in, dmuxc)?;
    let n = plan.n;
    if n == 0 {
        return Ok(());
    }
    let mut local = local_settings(params, true);
    let mut result = workspace(ROUTINE, "dmuxc", plan.outputs, 0.0)?;
    if plan.analytic {
        for ir in 0..n {
            let mut rho = rho_in[ir];
            if rho < -small {
                rho = -rho_in[ir];
            }
            let rs = if rho > small {
                (pi34 / rho).powf(third)
            } else {
                result[ir] = 0.0;
                continue;
            };
            #[allow(unused_variables, reason = "Retain upstream unused Slater energy name")]
            let (ex_s, vx_s) = exch_lda::slater(rs);
            let iflg = if rs < 1.0 { 1 } else { 2 };
            result[ir] = (vx_s / (3.0 * rho) + dpz(rs, iflg)) * 1.0_f64.copysign(rho_in[ir]) * e2;
        }
    } else {
        let m = plan.expanded as usize;
        let mut ex = workspace(ROUTINE, "ex", m, 0.0)?;
        let mut vx = workspace(ROUTINE, "vx", m, 0.0)?;
        let mut ec = workspace(ROUTINE, "ec", m, 0.0)?;
        let mut vc = workspace(ROUTINE, "vc", m, 0.0)?;
        let mut arho = workspace(ROUTINE, "arho", n, 0.0)?;
        let mut dr = workspace(ROUTINE, "dr", n, 0.0)?;
        let mut rhoaux = workspace(ROUTINE, "rhoaux", m, 0.0)?;
        for ir in 0..n {
            arho[ir] = rho_in[ir].abs();
            dr[ir] = if arho[ir] > small {
                1e-6_f64.min(1e-4 * rho_in[ir])
            } else {
                0.0
            };
        }
        for ir in 0..n {
            rhoaux[ir] = arho[ir] + dr[ir];
            rhoaux[n + ir] = arho[ir] - dr[ir];
        }
        xc_lda(
            &mut local,
            plan.expanded,
            &rhoaux,
            &mut ex,
            &mut ec,
            &mut vx,
            &mut vc,
        )?;
        for ir in 0..n {
            result[ir] = if arho[ir] >= small {
                ((vx[ir] + vc[ir] - vx[n + ir] - vc[n + ir]) / (2.0 * dr[ir]))
                    * 1.0_f64.copysign(rho_in[ir])
                    * e2
            } else {
                0.0
            };
        }
    }
    dmuxc[..plan.outputs].copy_from_slice(&result);
    Ok(())
}

/// Original native up/down derivative; tensor shape is flat `(n,2,2)`.
pub fn dmxc_lsda(
    params: &mut DftSettingParams,
    length: i32,
    rho_in: &[f64],
    dmuxc: &mut [f64],
) -> Result<(), XcDerivativeError> {
    const ROUTINE: &str = "dmxc_lsda";
    const small: f64 = 1e-30;
    const e2: f64 = 2.0;
    const pi34: f64 = 0.75 / 3.141592653589793;
    const third: f64 = 1.0 / 3.0;
    const p43: f64 = 4.0 / 3.0;
    const p49: f64 = 4.0 / 9.0;
    const m23: f64 = -2.0 / 3.0;
    let plan = preflight(ROUTINE, 2, 4, params, length, rho_in, dmuxc)?;
    let n = plan.n;
    if n == 0 {
        return Ok(());
    }
    let mut local = local_settings(params, true);
    let mut result = workspace(ROUTINE, "dmuxc", plan.outputs, 0.0)?;
    let mut rhotot = workspace(ROUTINE, "rhotot", n, 0.0)?;
    for ir in 0..n {
        rhotot[ir] = rho_in[ir] + rho_in[n + ir];
    }
    if plan.analytic {
        for ir in 0..n {
            if rhotot[ir] < small {
                continue;
            }
            let zeta_s = (rho_in[ir] - rho_in[n + ir]) / rhotot[ir];
            if zeta_s.abs() >= 1.0 {
                continue;
            }
            if rho_in[ir] > small {
                let rs = (pi34 / (2.0 * rho_in[ir])).powf(third);
                #[allow(unused_variables, reason = "Retain upstream unused Slater energy name")]
                let (ex_s, vx_s) = exch_lda::slater(rs);
                result[ir] = vx_s / (3.0 * rho_in[ir]);
            }
            if rho_in[n + ir] > small {
                let rs = (pi34 / (2.0 * rho_in[n + ir])).powf(third);
                #[allow(unused_variables, reason = "Retain upstream unused Slater energy name")]
                let (ex_s, vx_s) = exch_lda::slater(rs);
                result[3 * n + ir] = vx_s / (3.0 * rho_in[n + ir]);
            }
            let rs = (pi34 / rhotot[ir]).powf(third);
            let (ecu, vcu) = corr_lda::pz(rs, 1).map_err(XcDriverError::from)?;
            let (ecp, vcp) = corr_lda::pz_polarized(rs);
            let fz = ((1.0 + zeta_s).powf(p43) + (1.0 - zeta_s).powf(p43) - 2.0)
                / (2.0_f64.powf(p43) - 2.0);
            let fz1 = p43 * ((1.0 + zeta_s).powf(third) - (1.0 - zeta_s).powf(third))
                / (2.0_f64.powf(p43) - 2.0);
            let fz2 = p49 * ((1.0 + zeta_s).powf(m23) + (1.0 - zeta_s).powf(m23))
                / (2.0_f64.powf(p43) - 2.0);
            let iflg = if rs < 1.0 { 1 } else { 2 };
            let dmcu = dpz(rs, iflg);
            let dmcp = dpz_polarized(rs, iflg);
            let aa = dmcu + fz * (dmcp - dmcu);
            let bb = 2.0 * fz1 * (vcp - vcu - (ecp - ecu)) / rhotot[ir];
            let cc = fz2 * (ecp - ecu) / rhotot[ir];
            result[ir] = (result[ir] + aa + (1.0 - zeta_s) * bb + (1.0 - zeta_s).powi(2) * cc) * e2;
            result[n + ir] =
                (result[n + ir] + aa + (-zeta_s) * bb + (zeta_s.powi(2) - 1.0) * cc) * e2;
            result[2 * n + ir] = result[n + ir];
            result[3 * n + ir] =
                (result[3 * n + ir] + aa - (1.0 + zeta_s) * bb + (1.0 + zeta_s).powi(2) * cc) * e2;
        }
    } else {
        let m = plan.expanded as usize;
        let mut vx = workspace(ROUTINE, "vx", 2 * m, 0.0)?;
        let mut vc = workspace(ROUTINE, "vc", 2 * m, 0.0)?;
        let mut rhoaux = workspace(ROUTINE, "rhoaux", m, 0.0)?;
        let mut zetaux = workspace(ROUTINE, "zetaux", m, 0.0)?;
        let mut aux1 = workspace(ROUTINE, "aux1", m, 0.0)?;
        let mut aux2 = workspace(ROUTINE, "aux2", m, 0.0)?;
        let mut dr = workspace(ROUTINE, "dr", n, 0.0)?;
        let dz = workspace(ROUTINE, "dz", n, 1e-6)?;
        let mut zeta = workspace(ROUTINE, "zeta", n, 0.0)?;
        let mut zeta_eff = workspace(ROUTINE, "zeta_eff", n, 0.0)?;
        for ir in 0..n {
            if rhotot[ir] > small {
                let zeta_s = (rho_in[ir] - rho_in[n + ir]) / rhotot[ir];
                zeta[ir] = zeta_s;
                zeta_eff[ir] = zeta_s.abs().min(1.0 - 2.0 * dz[ir]).copysign(zeta_s);
                dr[ir] = 1e-6_f64.min(1e-4 * rhotot[ir]);
                if zeta_s.abs() >= 1.0 {
                    rhotot[ir] = 0.0;
                    dr[ir] = 0.0;
                }
            }
        }
        for ir in 0..n {
            rhoaux[ir] = rhotot[ir] + dr[ir];
            zetaux[ir] = zeta[ir];
            rhoaux[n + ir] = rhotot[ir] - dr[ir];
            zetaux[n + ir] = zeta[ir];
            rhoaux[2 * n + ir] = rhotot[ir];
            zetaux[2 * n + ir] = zeta_eff[ir] + dz[ir];
            rhoaux[3 * n + ir] = rhotot[ir];
            zetaux[3 * n + ir] = zeta_eff[ir] - dz[ir];
        }
        xc_lsda(
            &mut local,
            plan.expanded,
            &rhoaux,
            &zetaux,
            &mut aux1,
            &mut aux2,
            &mut vx,
            &mut vc,
        )?;
        for ir in 0..n {
            if rhotot[ir] <= small {
                dr[ir] = 1.0;
                rhotot[ir] = 0.5;
            }
            let dmuxc_11 = (vx[ir] + vc[ir] - vx[n + ir] - vc[n + ir]) / (2.0 * dr[ir]);
            let dmuxc_22 =
                (vx[m + ir] + vc[m + ir] - vx[m + n + ir] - vc[m + n + ir]) / (2.0 * dr[ir]);
            let rhodz = 1.0 / rhotot[ir] / (2.0 * dz[ir]);
            let vxc1_up = (vx[2 * n + ir] + vc[2 * n + ir]) * rhodz;
            let vxc1_dw = (vx[m + 2 * n + ir] + vc[m + 2 * n + ir]) * rhodz;
            let vxc2_up = (vx[3 * n + ir] + vc[3 * n + ir]) * rhodz;
            let vxc2_dw = (vx[m + 3 * n + ir] + vc[m + 3 * n + ir]) * rhodz;
            result[n + ir] = (dmuxc_11 - (vxc1_up - vxc2_up) * (1.0 + zeta[ir])) * e2;
            result[2 * n + ir] = (dmuxc_22 + (vxc1_dw - vxc2_dw) * (1.0 - zeta[ir])) * e2;
            result[ir] = (dmuxc_11 + (vxc1_up - vxc2_up) * (1.0 - zeta[ir])) * e2;
            result[3 * n + ir] = (dmuxc_22 - (vxc1_dw - vxc2_dw) * (1.0 + zeta[ir])) * e2;
        }
    }
    dmuxc[..plan.outputs].copy_from_slice(&result);
    Ok(())
}

/// Original noncollinear derivative, flat `(n,4,4)` density/magnetization tensor.
///
/// NC uses the current selectors without LDA/LSDA's temporary Libxc masking.
/// Null/cutoff handling follows the inner stencil call and initial arithmetic.
pub fn dmxc_nc(
    params: &mut DftSettingParams,
    length: i32,
    rho_in: &[f64],
    dmuxc: &mut [f64],
) -> Result<(), XcDerivativeError> {
    const ROUTINE: &str = "dmxc_nc";
    const small: f64 = 1e-30;
    const e2: f64 = 2.0;
    let plan = preflight(ROUTINE, 4, 5, params, length, rho_in, dmuxc)?;
    let n = plan.n;
    if n == 0 {
        return Ok(());
    }
    let mut local = local_settings(params, false);
    let mut result = workspace(ROUTINE, "dmuxc", plan.outputs, 0.0)?;
    let size = plan.expanded as usize;
    let mut rhotot = workspace(ROUTINE, "rhotot", n, 0.0)?;
    let mut rhoaux = workspace(ROUTINE, "rhoaux", size, 0.0)?;
    let mut zetaux = workspace(ROUTINE, "zetaux", size, 0.0)?;
    let mut amag = workspace(ROUTINE, "amag", n, 0.0)?;
    let mut zeta = workspace(ROUTINE, "zeta", n, 0.0)?;
    let mut dr = workspace(ROUTINE, "dr", n, 0.0)?;
    let mut dz = workspace(ROUTINE, "dz", n, 0.0)?;
    let mut m = workspace(ROUTINE, "m", 3 * n, 0.0)?;
    let mut is_null = workspace(ROUTINE, "is_null", n, false)?;
    let mut aux1 = workspace(ROUTINE, "aux1", size, 0.0)?;
    let mut aux2 = workspace(ROUTINE, "aux2", size, 0.0)?;
    let mut vx = workspace(ROUTINE, "vx", 2 * size, 0.0)?;
    let mut vc = workspace(ROUTINE, "vc", 2 * size, 0.0)?;
    for i in 0..n {
        m[i] = rho_in[n + i];
        m[n + i] = rho_in[2 * n + i];
        m[2 * n + i] = rho_in[3 * n + i];
        let mut zeta_s = 0.5;
        if rho_in[i] <= small {
            rhotot[i] = 0.5;
            is_null[i] = true;
        } else {
            rhotot[i] = rho_in[i];
            is_null[i] = false;
        }
        dr[i] = 1e-6_f64.min(1e-4 * rhotot[i]);
        amag[i] = (m[i].powi(2) + m[n + i].powi(2) + m[2 * n + i].powi(2)).sqrt();
        if rhotot[i] > small {
            zeta_s = amag[i] / rhotot[i];
        }
        zeta[i] = zeta_s;
        dz[i] = 1e-6;
        let zeta_eff = zeta_s.abs().min(1.0 - 2.0 * dz[i]).copysign(zeta_s);
        if zeta_s.abs() > 1.0 {
            is_null[i] = true;
        }
        rhoaux[i] = rhotot[i];
        zetaux[i] = zeta[i];
        rhoaux[n + i] = rhotot[i] + dr[i];
        zetaux[n + i] = zeta[i];
        rhoaux[2 * n + i] = rhotot[i] - dr[i];
        zetaux[2 * n + i] = zeta[i];
        rhoaux[3 * n + i] = rhotot[i];
        zetaux[3 * n + i] = zeta_eff + dz[i];
        rhoaux[4 * n + i] = rhotot[i];
        zetaux[4 * n + i] = zeta_eff - dz[i];
    }
    xc_lsda(
        &mut local,
        plan.expanded,
        &rhoaux,
        &zetaux,
        &mut aux1,
        &mut aux2,
        &mut vx,
        &mut vc,
    )?;
    for i in 0..n {
        let mut dvxc_rho = ((vx[n + i] + vc[n + i] - vx[2 * n + i] - vc[2 * n + i])
            + (vx[size + n + i] + vc[size + n + i] - vx[size + 2 * n + i] - vc[size + 2 * n + i]))
            / (4.0 * dr[i]);
        if is_null[i] {
            for component in 0..16 {
                result[component * n + i] = 0.0;
            }
            continue;
        }
        if amag[i] <= 1e-10 {
            result[i] = dvxc_rho * e2;
            continue;
        }
        let aux0_i = vx[n + i] + vc[n + i]
            - vx[2 * n + i]
            - vc[2 * n + i]
            - (vx[size + n + i] + vc[size + n + i] - vx[size + 2 * n + i] - vc[size + 2 * n + i]);
        let mut dbx_rho = aux0_i * m[i] / (4.0 * dr[i] * amag[i]);
        let mut dby_rho = aux0_i * m[n + i] / (4.0 * dr[i] * amag[i]);
        let mut dbz_rho = aux0_i * m[2 * n + i] / (4.0 * dr[i] * amag[i]);
        let vs = 0.5 * (vx[i] + vc[i] - vx[size + i] - vc[size + i]);
        let aux1_i = vx[3 * n + i] + vc[3 * n + i] - vx[4 * n + i] - vc[4 * n + i]
            + vx[size + 3 * n + i]
            + vc[size + 3 * n + i]
            - vx[size + 4 * n + i]
            - vc[size + 4 * n + i];
        let aux2_i = vx[3 * n + i] + vc[3 * n + i]
            - vx[4 * n + i]
            - vc[4 * n + i]
            - (vx[size + 3 * n + i] + vc[size + 3 * n + i]
                - vx[size + 4 * n + i]
                - vc[size + 4 * n + i]);
        dvxc_rho = dvxc_rho - aux1_i * zeta[i] / rhotot[i] / (4.0 * dz[i]);
        dbx_rho = dbx_rho - aux2_i * m[i] * zeta[i] / rhotot[i] / (4.0 * dz[i] * amag[i]);
        dby_rho = dby_rho - aux2_i * m[n + i] * zeta[i] / rhotot[i] / (4.0 * dz[i] * amag[i]);
        dbz_rho = dbz_rho - aux2_i * m[2 * n + i] * zeta[i] / rhotot[i] / (4.0 * dz[i] * amag[i]);
        result[i] = dvxc_rho * e2;
        result[n + i] = dbx_rho * e2;
        result[2 * n + i] = dby_rho * e2;
        result[3 * n + i] = dbz_rho * e2;
        let dvxc_mx = aux1_i * m[i] / rhotot[i] / (4.0 * dz[i] * amag[i]);
        let dvxc_my = aux1_i * m[n + i] / rhotot[i] / (4.0 * dz[i] * amag[i]);
        let dvxc_mz = aux1_i * m[2 * n + i] / rhotot[i] / (4.0 * dz[i] * amag[i]);
        let dbx_mx = (aux2_i * m[i] * m[i] * amag[i] / rhotot[i] / (4.0 * dz[i])
            + vs * (m[n + i].powi(2) + m[2 * n + i].powi(2)))
            / amag[i].powi(3);
        let dbx_my = (aux2_i * m[i] * m[n + i] * amag[i] / rhotot[i] / (4.0 * dz[i])
            - vs * m[i] * m[n + i])
            / amag[i].powi(3);
        let dbx_mz = (aux2_i * m[i] * m[2 * n + i] * amag[i] / rhotot[i] / (4.0 * dz[i])
            - vs * m[i] * m[2 * n + i])
            / amag[i].powi(3);
        let dby_mx = dbx_my;
        let dby_my = (aux2_i * m[n + i] * m[n + i] * amag[i] / rhotot[i] / (4.0 * dz[i])
            + vs * (m[i].powi(2) + m[2 * n + i].powi(2)))
            / amag[i].powi(3);
        let dby_mz = (aux2_i * m[n + i] * m[2 * n + i] * amag[i] / rhotot[i] / (4.0 * dz[i])
            - vs * m[n + i] * m[2 * n + i])
            / amag[i].powi(3);
        let dbz_mx = dbx_mz;
        let dbz_my = dby_mz;
        let dbz_mz = (aux2_i * m[2 * n + i] * m[2 * n + i] * amag[i] / rhotot[i] / (4.0 * dz[i])
            + vs * (m[i].powi(2) + m[n + i].powi(2)))
            / amag[i].powi(3);
        result[4 * n + i] = dvxc_mx * e2;
        result[8 * n + i] = dvxc_my * e2;
        result[12 * n + i] = dvxc_mz * e2;
        result[5 * n + i] = dbx_mx * e2;
        result[9 * n + i] = dbx_my * e2;
        result[13 * n + i] = dbx_mz * e2;
        result[6 * n + i] = dby_mx * e2;
        result[10 * n + i] = dby_my * e2;
        result[14 * n + i] = dby_mz * e2;
        result[7 * n + i] = dbz_mx * e2;
        result[11 * n + i] = dbz_my * e2;
        result[15 * n + i] = dbz_mz * e2;
    }
    dmuxc[..plan.outputs].copy_from_slice(&result);
    Ok(())
}

// The private functions return Hartree derivatives. Their real fourth powers
// must remain distinct from integer squares/cubes elsewhere in this module.
fn dpz(rs: f64, iflg: i32) -> f64 {
    const a: f64 = 0.0311;
    #[allow(dead_code, reason = "Retain upstream unused functional parameter name")]
    const b: f64 = -0.048;
    const c: f64 = 0.0020;
    const d: f64 = -0.0116;
    const gc: f64 = -0.1423;
    const b1: f64 = 1.0529;
    const b2: f64 = 0.3334;
    const a1: f64 = 7.0 * b1 / 6.0;
    const a2: f64 = 4.0 * b2 / 3.0;
    let dmrs = if iflg == 1 {
        a / rs + 2.0 / 3.0 * c * (rs.ln() + 1.0) + (2.0 * d - c) / 3.0
    } else {
        let x = rs.sqrt();
        let den = 1.0 + x * (b1 + x * b2);
        let dmx = gc
            * ((a1 + 2.0 * a2 * x) * den - 2.0 * (b1 + 2.0 * b2 * x) * (1.0 + x * (a1 + x * a2)))
            / den.powi(3);
        0.5 * dmx / x
    };
    -fpi * rs.powf(4.0) / 9.0 * dmrs
}

fn dpz_polarized(rs: f64, iflg: i32) -> f64 {
    const a: f64 = 0.01555;
    #[allow(dead_code, reason = "Retain upstream unused functional parameter name")]
    const b: f64 = -0.0269;
    const c: f64 = 0.0007;
    const d: f64 = -0.0048;
    const gc: f64 = -0.0843;
    const b1: f64 = 1.3981;
    const b2: f64 = 0.2611;
    const a1: f64 = 7.0 * b1 / 6.0;
    const a2: f64 = 4.0 * b2 / 3.0;
    let dmrs = if iflg == 1 {
        a / rs + 2.0 / 3.0 * c * (rs.ln() + 1.0) + (2.0 * d - c) / 3.0
    } else {
        let x = rs.sqrt();
        let den = 1.0 + x * (b1 + x * b2);
        let dmx = gc
            * ((a1 + 2.0 * a2 * x) * den - 2.0 * (b1 + 2.0 * b2 * x) * (1.0 + x * (a1 + x * a2)))
            / den.powi(3);
        0.5 * dmx / x
    };
    -fpi * rs.powf(4.0) / 9.0 * dmrs
}

#[cfg(test)]
mod tests {
    use super::{XcDerivativeError, dpz, dpz_polarized, workspace};

    #[test]
    fn private_derivatives_use_the_same_else_formula_for_every_nonone_flag() {
        for run in [dpz as fn(f64, i32) -> f64, dpz_polarized] {
            for rs in [0.5, 1.0, 2.0] {
                let low_density = run(rs, 2);
                assert!(low_density.is_finite());
                assert!(run(rs, 1).is_finite());
                for flag in [i32::MIN, -1, 0, 3, i32::MAX] {
                    assert_eq!(run(rs, flag).to_bits(), low_density.to_bits());
                }
            }
        }
    }

    #[test]
    fn private_derivatives_retain_unguarded_invalid_real_arithmetic() {
        for run in [dpz as fn(f64, i32) -> f64, dpz_polarized] {
            assert!(run(-1.0, 1).is_nan());
            assert!(run(-1.0, 2).is_nan());
        }
    }

    #[test]
    fn impossible_capacity_is_a_fallible_error_without_forcing_real_oom() {
        let error = workspace("dmxc_lda", "capacity-test", usize::MAX, 0.0_f64).unwrap_err();
        assert_eq!(
            error,
            XcDerivativeError::Allocation {
                routine: "dmxc_lda",
                buffer: "capacity-test",
                elements: usize::MAX,
            }
        );
    }
}
