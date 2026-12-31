// Derived from QE 7.6 XClib/xc_wrapper_d_gga.f90, pinned commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2020 Quantum ESPRESSO group.
// GNU General Public License; see License and the reference distribution.

//! Native CPU/no-Libxc wrapper for the derivatives of the
//! gradient-corrected potential. Rust translation, 2026-12-31.
//!
//! `r_in` uses Fortran column-major `(length, sp)` storage, `g_in`
//! `(length, 3, sp)` and the outputs `(length, sp, sp)`. The native Hartree
//! derivatives are multiplied by `e2`, so the outputs are in Rydberg units.
//! The GPU argument selects the same CPU path. Libxc functionals and the
//! spin-polarized branch are not implemented.

#![allow(
    clippy::too_many_arguments,
    reason = "Keep the original argument lists"
)]

use super::constants_l::e2;
use super::dft_setting_params::DftSettingParams;
use super::qe_drivers_d_gga::dgcxc_unpol;
use crate::cell::dot;
use std::error::Error;

/// Original optional-argument wrapper.
pub fn dgcxc(
    params: &mut DftSettingParams,
    length: i32,
    sp: i32,
    r_in: &[f64],
    g_in: &[f64],
    dvxc_rr: &mut [f64],
    dvxc_sr: &mut [f64],
    dvxc_ss: &mut [f64],
    gpu_args_: Option<bool>,
) -> Result<(), Box<dyn Error>> {
    // Both original branches call dgcxc_ once with the same arguments.
    let _ = gpu_args_;
    dgcxc_(params, length, sp, r_in, g_in, dvxc_rr, dvxc_sr, dvxc_ss)
}

/// Direct native wrapper in original dummy-argument order. The gradient
/// thresholds it sets stay in effect for later calls, as in the original.
/// Extents and unsupported choices are rejected before anything changes.
pub fn dgcxc_(
    params: &mut DftSettingParams,
    length: i32,
    sp: i32,
    r_in: &[f64],
    g_in: &[f64],
    dvxc_rr: &mut [f64],
    dvxc_sr: &mut [f64],
    dvxc_ss: &mut [f64],
) -> Result<(), Box<dyn Error>> {
    const small: f64 = 1.0e-10;
    if params.is_libxc[2] || params.is_libxc[3] {
        return Err("dgcxc: functionals from Libxc are not ported".into());
    }
    if sp != 1 {
        return Err("dgcxc: only one spin component is ported".into());
    }
    let n = usize::try_from(length)?;
    let gradients = n.checked_mul(3).ok_or("dgcxc: array extent overflow")?;
    if r_in.len() < n
        || g_in.len() < gradients
        || dvxc_rr.len() < n
        || dvxc_sr.len() < n
        || dvxc_ss.len() < n
    {
        return Err("dgcxc: an array is shorter than its declared extent".into());
    }
    params.rho_threshold_gga = small;
    params.grho_threshold_gga = small;
    dvxc_rr[..n].fill(0.0);
    dvxc_sr[..n].fill(0.0);
    dvxc_ss[..n].fill(0.0);
    // Without Libxc fkind_is_XC stays false.
    if params.igcx != 0 || params.igcc != 0 {
        let mut sigma = vec![0.0; n];
        for (k, value) in sigma.iter_mut().enumerate() {
            let g = [g_in[k], g_in[k + n], g_in[k + 2 * n]];
            *value = dot(g, g);
        }
        let derivatives = dgcxc_unpol(params, &r_in[..n], &sigma)?;
        for (k, [x, c]) in derivatives.iter().enumerate() {
            dvxc_rr[k] += e2 * (x.vrr + c.vrr);
            dvxc_sr[k] += e2 * (x.vsr + c.vsr);
            dvxc_ss[k] += e2 * (x.vss + c.vss);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pbe() -> DftSettingParams {
        DftSettingParams {
            igcx: 3,
            igcc: 4,
            ..Default::default()
        }
    }

    #[test]
    fn unpolarized_wrapper_sets_the_thresholds_and_converts_to_rydberg() {
        let mut params = pbe();
        assert_eq!(params.rho_threshold_gga, 1.0e-6);
        let r = [0.3, 0.0, 1.2];
        // g(k,ipol) with the point index first.
        let g = [0.1, 0.1, 0.4, 0.2, 0.0, 0.3, 0.05, 0.3, 1.0];
        let mut output = [[f64::NAN; 3]; 3];
        let [rr, sr, ss] = &mut output;
        dgcxc(&mut params, 3, 1, &r, &g, rr, sr, ss, Some(true)).unwrap();
        assert_eq!(params.rho_threshold_gga, 1.0e-10);
        assert_eq!(params.grho_threshold_gga, 1.0e-10);
        let sigma = [0, 1, 2].map(|k: usize| {
            let column = [g[k], g[k + 3], g[k + 6]];
            dot(column, column)
        });
        let direct = dgcxc_unpol(&params, &r, &sigma).unwrap();
        for (k, [x, c]) in direct.iter().enumerate() {
            let sums = [x.vrr + c.vrr, x.vsr + c.vsr, x.vss + c.vss];
            assert_eq!(output.map(|column| column[k]), sums.map(|v| 2.0 * v));
        }
        assert_eq!(output.map(|column| column[1]), [0.0; 3]);
        assert!(
            output
                .iter()
                .all(|column| column[0] != 0.0 && column[2] != 0.0)
        );
    }

    #[test]
    fn unsupported_choices_and_short_arrays_change_nothing() {
        let mut params = pbe();
        let (r, g) = ([0.3; 2], [0.1; 6]);
        let mut out = [1.0; 6];
        let call = |params: &mut DftSettingParams, length, sp, g: &[f64], out: &mut [f64]| {
            let (rr, rest) = out.split_at_mut(2);
            let (sr, ss) = rest.split_at_mut(2);
            dgcxc_(params, length, sp, &r, g, rr, sr, ss).is_err()
        };
        assert!(call(&mut params, 2, 2, &g, &mut out));
        assert!(call(&mut params, 2, 4, &g, &mut out));
        assert!(call(&mut params, 3, 1, &g, &mut out));
        assert!(call(&mut params, 2, 1, &g[..5], &mut out));
        assert!(call(&mut params, -1, 1, &g, &mut out));
        let mut external = pbe();
        external.is_libxc[3] = true;
        assert!(call(&mut external, 2, 1, &g, &mut out));
        assert_eq!(params, pbe());
        assert_eq!(out, [1.0; 6]);
        assert!(!call(&mut params, 2, 1, &g, &mut out));
        assert!(out.iter().all(|&x| x != 1.0));
    }
}
