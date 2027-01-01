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
//! The GPU argument selects the same CPU path. Libxc functionals are not
//! implemented. More than two spin components are an error, where the
//! original returns zeros for the native functionals.

#![allow(
    clippy::too_many_arguments,
    reason = "Keep the original argument lists"
)]

use super::constants_l::e2;
use super::dft_setting_params::DftSettingParams;
use super::qe_drivers_d_gga::{Second, dgcxc_spin, dgcxc_unpol};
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
    const epsr: f64 = 1.0e-6;
    if params.is_libxc[2] || params.is_libxc[3] {
        return Err("dgcxc: functionals from Libxc are not ported".into());
    }
    if !matches!(sp, 1 | 2) {
        return Err("dgcxc: only one or two spin components are ported".into());
    }
    let (n, ns) = (usize::try_from(length)?, usize::try_from(sp)?);
    let gradients = n
        .checked_mul(3 * ns)
        .ok_or("dgcxc: array extent overflow")?;
    let matrix = n * ns * ns;
    if r_in.len() < n * ns
        || g_in.len() < gradients
        || dvxc_rr.len() < matrix
        || dvxc_sr.len() < matrix
        || dvxc_ss.len() < matrix
    {
        return Err("dgcxc: an array is shorter than its declared extent".into());
    }
    params.rho_threshold_gga = small;
    params.grho_threshold_gga = small;
    dvxc_rr[..matrix].fill(0.0);
    dvxc_sr[..matrix].fill(0.0);
    dvxc_ss[..matrix].fill(0.0);
    // Without Libxc fkind_is_XC stays false.
    if params.igcx == 0 && params.igcc == 0 {
        return Ok(());
    }
    // The gradient of one spin at a point.
    let gradient = |k: usize, is: usize| [0, n, 2 * n].map(|ipol| g_in[k + ipol + 3 * n * is]);
    if ns == 1 {
        let sigma: Vec<f64> = (0..n)
            .map(|k| {
                let g = gradient(k, 0);
                dot(g, g)
            })
            .collect();
        let derivatives = dgcxc_unpol(params, &r_in[..n], &sigma)?;
        for (k, [x, c]) in derivatives.iter().enumerate() {
            dvxc_rr[k] += e2 * (x.vrr + c.vrr);
            dvxc_sr[k] += e2 * (x.vsr + c.vsr);
            dvxc_ss[k] += e2 * (x.vss + c.vss);
        }
        return Ok(());
    }
    let r: Vec<_> = (0..n).map(|k| [r_in[k], r_in[k + n]]).collect();
    let g: Vec<_> = (0..n).map(|k| [gradient(k, 0), gradient(k, 1)]).collect();
    let derivatives = dgcxc_spin(params, &r, &g)?;
    for (k, (d, r)) in derivatives.iter().zip(&r).enumerate() {
        let rht = r[0] + r[1];
        let zeta = (r[0] - r[1]) / rht;
        for (is, js) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let ij = k + n * (is + 2 * js);
            // Exchange does not mix the spins.
            let x = if is == js { d.x[is] } else { Second::default() };
            if rht > epsr {
                // From the derivative of zeta with respect to the density js.
                let along_zeta = if js == 0 {
                    d.vrzc[is] * (1.0 - zeta) / rht
                } else {
                    -(d.vrzc[is] * (1.0 + zeta) / rht)
                };
                dvxc_rr[ij] += e2 * (x.vrr + d.vrrc[is] + along_zeta);
            }
            dvxc_sr[ij] += e2 * (x.vsr + d.vrsc[is]);
            dvxc_ss[ij] += e2 * (x.vss + d.vssc);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::wrapper_gga::xc_gcx;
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
    fn equal_spins_have_the_derivatives_of_the_total_density() {
        let (r, g) = ([0.3, 1.2], [0.1, 0.4, 0.2, 0.3, 0.05, 1.0]);
        let mut total = [[0.0; 2]; 3];
        let [rr, sr, ss] = &mut total;
        dgcxc(&mut pbe(), 2, 1, &r, &g, rr, sr, ss, None).unwrap();
        let halves = |values: &[f64]| -> Vec<f64> {
            let values = values.iter().chain(values);
            values.map(|value| 0.5 * value).collect()
        };
        let mut spins = [[0.0; 8]; 3];
        let [rr, sr, ss] = &mut spins;
        dgcxc(&mut pbe(), 2, 2, &halves(&r), &halves(&g), rr, sr, ss, None).unwrap();
        for k in 0..2 {
            // Both channels change by half of the total density and of its
            // gradient. All pairs of channels contribute to sr, and all
            // triples to ss, but only equal ones have an exchange term.
            for (part, others) in [(0, 1.0), (1, 3.0), (2, 7.0)] {
                for (same, other) in [(k, k + 4), (k + 6, k + 2)] {
                    let mean = (spins[part][same] + others * spins[part][other]) / (1.0 + others);
                    let error = mean - total[part][k];
                    assert!(
                        error.abs() < 1.0e-4 * total[part][k].abs(),
                        "{part} {error}"
                    );
                }
            }
        }
    }

    #[test]
    fn polarized_derivatives_match_wider_differences_of_the_potentials() {
        let mut params = pbe();
        let r = [0.3, 0.1];
        let g = [[0.2, 0.1, 0.0], [0.05, -0.1, 0.1]];
        let mut output = [[0.0; 4]; 3];
        let [rr, sr, ss] = &mut output;
        dgcxc(&mut params, 1, 2, &r, g.as_flattened(), rr, sr, ss, None).unwrap();
        for js in 0..2 {
            let potential = |step: f64| {
                let mut r = r;
                r[js] += step;
                let x = xc_gcx(&params, &[r], &[g]).unwrap()[0];
                [0, 1].map(|is| e2 * (x.v1x[is] + x.v1c[is]))
            };
            let (up, down) = (potential(2.0e-4), potential(-2.0e-4));
            for is in 0..2 {
                let slope = (up[is] - down[is]) / 4.0e-4;
                let error = output[0][is + 2 * js] - slope;
                assert!(
                    error.abs() < 1.0e-4 * slope.abs(),
                    "{is} {js} {error} {slope}"
                );
            }
        }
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
