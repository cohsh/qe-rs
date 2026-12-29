// Derived from QE 7.6 XClib/qe_drivers_lda_lsda.f90, pinned commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2020 Quantum ESPRESSO group.
// GNU General Public License; see License and the reference distribution.

//! Both native serial LDA/LSDA energy and potential drivers.
//!
//! Densities are electrons/bohr³, energies are Hartree/electron, potentials
//! are Hartree, and the finite-size cell volume is bohr³. Spin potentials use
//! Fortran column-major `(n, 2)` storage: up at `ir`, down at `n + ir`.
//! Only the active prefix is written; caller tails and all setting state are
//! retained. Negative lengths have zero active extent, as in the original.
//!
//! Short actual arrays are an explicit Rust safety error, not a reference STOP
//! or a numerical result. The original argument association would be undefined.
//! Higher XC wrappers, Libxc, MPI, OpenMP and accelerator execution are separate
//! parts of the port. These two native drivers do not dispatch on Libxc flags.

#![allow(
    clippy::too_many_arguments,
    clippy::assign_op_pattern,
    reason = "Retain source dummy order, independent outputs and multiplication operand order"
)]
#![allow(
    non_upper_case_globals,
    reason = "Preserve exact QE declaration spelling, including unused source constants"
)]

use super::corr_lda::{self, CorrLdaIndexError};
use super::dft_setting_params::DftSettingParams;
use super::exch_lda;
use std::error::Error;
use std::fmt;

/// Explicit safety boundaries; neither variant is an original diagnostic.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum XcDriverError {
    TooShort {
        routine: &'static str,
        argument: &'static str,
        required: usize,
        actual: usize,
    },
    Correlation(CorrLdaIndexError),
}

impl fmt::Display for XcDriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort {
                routine,
                argument,
                required,
                actual,
            } => write!(
                f,
                "Rust shape error in {routine}: {argument} requires {required} elements, got {actual}"
            ),
            Self::Correlation(error) => error.fmt(f),
        }
    }
}

impl Error for XcDriverError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::TooShort { .. } => None,
            Self::Correlation(error) => Some(error),
        }
    }
}

impl From<CorrLdaIndexError> for XcDriverError {
    fn from(error: CorrLdaIndexError) -> Self {
        Self::Correlation(error)
    }
}

fn check_length(
    routine: &'static str,
    argument: &'static str,
    required: usize,
    actual: usize,
) -> Result<(), XcDriverError> {
    if actual < required {
        return Err(XcDriverError::TooShort {
            routine,
            argument,
            required,
            actual,
        });
    }
    Ok(())
}

/// Native unpolarized energy/potential driver, in original dummy order.
///
/// All shapes are checked before state or outputs are accessed. No state is
/// reset or assigned; KZK receives the original cell-volume field by reference.
pub fn xc_lda(
    params: &mut DftSettingParams,
    length: i32,
    rho_in: &[f64],
    ex_out: &mut [f64],
    ec_out: &mut [f64],
    vx_out: &mut [f64],
    vc_out: &mut [f64],
) -> Result<(), XcDriverError> {
    let n = length.max(0) as usize;
    check_length("xc_lda", "rho_in", n, rho_in.len())?;
    check_length("xc_lda", "ex_out", n, ex_out.len())?;
    check_length("xc_lda", "ec_out", n, ec_out.len())?;
    check_length("xc_lda", "vx_out", n, vx_out.len())?;
    check_length("xc_lda", "vc_out", n, vc_out.len())?;

    const third: f64 = 1.0 / 3.0;
    const pi34: f64 = 0.6203504908994;

    for ir in 0..n {
        let rho = rho_in[ir].abs();
        let rs = if rho > params.rho_threshold_lda {
            pi34 / rho.powf(third)
        } else {
            ex_out[ir] = 0.0;
            ec_out[ir] = 0.0;
            vx_out[ir] = 0.0;
            vc_out[ir] = 0.0;
            continue;
        };

        let (ex, vx) = match params.iexch {
            1 => exch_lda::slater(rs),
            2 => exch_lda::slater1(rs),
            3 => exch_lda::slater_rxc(rs),
            4 | 5 => {
                if params.exx_started {
                    (0.0, 0.0)
                } else {
                    exch_lda::slater(rs)
                }
            }
            6 | 7 | 9 => {
                let (mut ex, mut vx) = exch_lda::slater(rs);
                if params.exx_started {
                    ex = (1.0 - params.exx_fraction) * ex;
                    vx = (1.0 - params.exx_fraction) * vx;
                }
                (ex, vx)
            }
            8 => exch_lda::slaterKZK(rs, &mut params.finite_size_cell_volume),
            _ => (0.0, 0.0),
        };

        let (ec, vc) = match params.icorr {
            1 => corr_lda::pz(rs, 1)?,
            2 => corr_lda::vwn(rs),
            3 => corr_lda::lyp(rs),
            4 => corr_lda::pw(rs, 1)?,
            5 => corr_lda::wignerc(rs),
            6 => corr_lda::hl(rs),
            7 => corr_lda::pz(rs, 2)?,
            8 => corr_lda::pw(rs, 2)?,
            9 => corr_lda::gl(rs),
            10 => corr_lda::pzKZK(rs, &mut params.finite_size_cell_volume),
            11 => corr_lda::vwn1_rpa(rs),
            12 => {
                let (mut ec, mut vc) = corr_lda::vwn(rs);
                ec = 0.19 * ec;
                vc = 0.19 * vc;
                let (ec_, vc_) = corr_lda::lyp(rs);
                ec += 0.81 * ec_;
                vc += 0.81 * vc_;
                (ec, vc)
            }
            13 => {
                let (mut ec, mut vc) = corr_lda::vwn1_rpa(rs);
                ec = 0.19 * ec;
                vc = 0.19 * vc;
                let (ec_, vc_) = corr_lda::lyp(rs);
                ec += 0.81 * ec_;
                vc += 0.81 * vc_;
                (ec, vc)
            }
            14 => {
                let (mut ec, mut vc) = corr_lda::vwn1_rpa(rs);
                ec = 0.129 * ec;
                vc = 0.129 * vc;
                let (ec_, vc_) = corr_lda::lyp(rs);
                ec += 0.871 * ec_;
                vc += 0.871 * vc_;
                (ec, vc)
            }
            _ => (0.0, 0.0),
        };

        ex_out[ir] = ex;
        ec_out[ir] = ec;
        vx_out[ir] = vx;
        vc_out[ir] = vc;
    }
    Ok(())
}

/// Native spin driver; potentials are flat Fortran `(max(length, 0), 2)` arrays.
///
/// The local polarization is clamped only when `abs(zeta) > 1`, including
/// infinities. NaNs retain the original comparison behavior. Input storage is
/// never changed, and unsupported source selectors retain their default zero.
pub fn xc_lsda(
    params: &mut DftSettingParams,
    length: i32,
    rho_in: &[f64],
    zeta_in: &[f64],
    ex_out: &mut [f64],
    ec_out: &mut [f64],
    vx_out: &mut [f64],
    vc_out: &mut [f64],
) -> Result<(), XcDriverError> {
    let n = length.max(0) as usize;
    check_length("xc_lsda", "rho_in", n, rho_in.len())?;
    check_length("xc_lsda", "zeta_in", n, zeta_in.len())?;
    check_length("xc_lsda", "ex_out", n, ex_out.len())?;
    check_length("xc_lsda", "ec_out", n, ec_out.len())?;
    // The preceding valid f64 slices bound n by isize::MAX / size_of::<f64>(),
    // so doubling n cannot overflow usize, including at i32::MAX on 32-bit.
    let nspin = n * 2;
    check_length("xc_lsda", "vx_out", nspin, vx_out.len())?;
    check_length("xc_lsda", "vc_out", nspin, vc_out.len())?;

    const third: f64 = 1.0 / 3.0;
    const pi34: f64 = 0.6203504908994;

    for ir in 0..n {
        let mut zeta = zeta_in[ir];
        if zeta.abs() > 1.0 {
            zeta = 1.0_f64.copysign(zeta);
        }
        let rho = rho_in[ir].abs();
        let rs = if rho > params.rho_threshold_lda {
            pi34 / rho.powf(third)
        } else {
            ex_out[ir] = 0.0;
            vx_out[ir] = 0.0;
            vx_out[n + ir] = 0.0;
            ec_out[ir] = 0.0;
            vc_out[ir] = 0.0;
            vc_out[n + ir] = 0.0;
            continue;
        };

        let (ex, vx_up, vx_dw) = match params.iexch {
            1 => exch_lda::slater_spin(rho, zeta),
            2 => exch_lda::slater1_spin(rho, zeta),
            3 => exch_lda::slater_rxc_spin(rho, zeta),
            4 | 5 => {
                if params.exx_started {
                    (0.0, 0.0, 0.0)
                } else {
                    exch_lda::slater_spin(rho, zeta)
                }
            }
            6 | 7 | 9 => {
                let (mut ex, mut vx_up, mut vx_dw) = exch_lda::slater_spin(rho, zeta);
                if params.exx_started {
                    ex = (1.0 - params.exx_fraction) * ex;
                    vx_up = (1.0 - params.exx_fraction) * vx_up;
                    vx_dw = (1.0 - params.exx_fraction) * vx_dw;
                }
                (ex, vx_up, vx_dw)
            }
            _ => (0.0, 0.0, 0.0),
        };

        let (ec, vc_up, vc_dw) = match params.icorr {
            1 => corr_lda::pz_spin(rs, zeta)?,
            2 => corr_lda::vwn_spin(rs, zeta)?,
            3 => corr_lda::lsd_lyp(rho, zeta),
            4 => corr_lda::pw_spin(rs, zeta),
            12 => {
                let (mut ec, mut vc_up, mut vc_dw) = corr_lda::vwn_spin(rs, zeta)?;
                ec = 0.19 * ec;
                vc_up = 0.19 * vc_up;
                vc_dw = 0.19 * vc_dw;
                let (ec_, vc_up_, vc_dw_) = corr_lda::lsd_lyp(rho, zeta);
                ec += 0.81 * ec_;
                vc_up += 0.81 * vc_up_;
                vc_dw += 0.81 * vc_dw_;
                (ec, vc_up, vc_dw)
            }
            13 => {
                let (mut ec, mut vc_up, mut vc_dw) = corr_lda::vwn1_rpa_spin(rs, zeta)?;
                ec = 0.19 * ec;
                vc_up = 0.19 * vc_up;
                vc_dw = 0.19 * vc_dw;
                let (ec_, vc_up_, vc_dw_) = corr_lda::lsd_lyp(rho, zeta);
                ec += 0.81 * ec_;
                vc_up += 0.81 * vc_up_;
                vc_dw += 0.81 * vc_dw_;
                (ec, vc_up, vc_dw)
            }
            14 => {
                let (mut ec, mut vc_up, mut vc_dw) = corr_lda::vwn1_rpa_spin(rs, zeta)?;
                ec = 0.129 * ec;
                vc_up = 0.129 * vc_up;
                vc_dw = 0.129 * vc_dw;
                let (ec_, vc_up_, vc_dw_) = corr_lda::lsd_lyp(rho, zeta);
                ec += 0.871 * ec_;
                vc_up += 0.871 * vc_up_;
                vc_dw += 0.871 * vc_dw_;
                (ec, vc_up, vc_dw)
            }
            _ => (0.0, 0.0, 0.0),
        };

        ex_out[ir] = ex;
        vx_out[ir] = vx_up;
        vx_out[n + ir] = vx_dw;
        ec_out[ir] = ec;
        vc_out[ir] = vc_up;
        vc_out[n + ir] = vc_dw;
    }
    Ok(())
}
