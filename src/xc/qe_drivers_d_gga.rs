// Derived from QE 7.6 XClib/qe_drivers_d_gga.f90, pinned commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2020 Quantum ESPRESSO group.
// GNU General Public License; see License and the reference distribution.

//! Numerical derivatives of the native gradient-corrected exchange and
//! correlation potentials without spin polarization, in Hartree atomic
//! units. Rust translation, 2026-12-31.
//!
//! Every derivative is a central difference of gcxc around one density
//! and squared gradient. The original evaluates gcxc once on four
//! consecutive blocks of an array; the same four arguments are evaluated
//! here point by point. The spin-polarized driver and functionals taken
//! from Libxc are not included.

use super::dft_setting_params::DftSettingParams;
use super::qe_drivers_gga::{Gradient, gcxc};
use crate::precision::square;
use std::error::Error;

/// Second derivatives of one energy density at one point, with r = rho and
/// s = |grad rho|. The cross term sr and the second derivative ss carry a
/// factor 1/s for each derivative in s, like v2 of gcxc.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Second {
    pub vrr: f64,
    pub vsr: f64,
    pub vss: f64,
}

/// Third derivatives in the same convention.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Third {
    pub vrrr: f64,
    pub vsrr: f64,
    pub vssr: f64,
    pub vsss: f64,
}

/// The exchange term (x) and the correlation term (c), in this order.
pub type Parts<T> = [T; 2];

/// The four points of the central differences around rho = r and
/// |grad rho|^2 = s2: rho +- dr at fixed gradient, then
/// |grad rho| +- ds at fixed density.
struct Stencil {
    s: f64,
    dr: f64,
    ds: f64,
    raux: [f64; 4],
    s2aux: [f64; 4],
}

impl Stencil {
    fn new(r: f64, s2: f64) -> Self {
        let s = s2.sqrt();
        let dr = 1.0e-4_f64.min(1.0e-2 * r);
        let ds = 1.0e-4_f64.min(1.0e-2 * s);
        Self {
            s,
            dr,
            ds,
            raux: [r + dr, r - dr, r, r],
            s2aux: [s2, s2, square(s + ds), square(s - ds)],
        }
    }

    /// The rr, sr and ss derivatives of a function whose derivatives
    /// v1 = d/dr and v2 = (d/ds)/s are given at the four points.
    fn differences(&self, v: [(f64, f64); 4]) -> Second {
        let [(v1_1, v2_1), (v1_2, v2_2), (v1_3, v2_3), (v1_4, v2_4)] = v;
        Second {
            vrr: 0.5 * (v1_1 - v1_2) / self.dr,
            vsr: 0.25 * ((v2_1 - v2_2) / self.dr + (v1_3 - v1_4) / self.ds / self.s),
            vss: 0.5 * (v2_3 - v2_4) / self.ds / self.s,
        }
    }
}

/// Derivatives of the exchange and correlation potentials at every
/// density r_in and squared gradient s2_in. The derivatives are zero
/// where either is not larger than 1e-30.
pub fn dgcxc_unpol(
    params: &DftSettingParams,
    r_in: &[f64],
    s2_in: &[f64],
) -> Result<Vec<Parts<Second>>, Box<dyn Error>> {
    const small: f64 = 1.0e-30;
    if r_in.len() != s2_in.len() {
        return Err("dgcxc_unpol: inconsistent density and gradient lengths".into());
    }
    let first: Parts<fn(Gradient) -> (f64, f64)> = [|f| (f.v1x, f.v2x), |f| (f.v1c, f.v2c)];
    let mut output = Vec::with_capacity(r_in.len());
    for (&r, &s2) in r_in.iter().zip(s2_in) {
        let stencil = Stencil::new(r, s2);
        let mut v = [Gradient::default(); 4];
        for ((value, &rho), &grho) in v.iter_mut().zip(&stencil.raux).zip(&stencil.s2aux) {
            *value = gcxc(params, rho, grho)?;
        }
        output.push(if r > small && s2 > small {
            first.map(|part| stencil.differences(v.map(part)))
        } else {
            Default::default()
        });
    }
    Ok(output)
}

/// Third derivatives at one density r and squared gradient s2, from the
/// differences of dgcxc_unpol on the same stencil.
pub fn d3gcxc(params: &DftSettingParams, r: f64, s2: f64) -> Result<Parts<Third>, Box<dyn Error>> {
    let stencil = Stencil::new(r, s2);
    let v = <[Parts<Second>; 4]>::try_from(dgcxc_unpol(params, &stencil.raux, &stencil.s2aux)?)
        .map_err(|_| "dgcxc_unpol: expected four points")?;
    Ok([0, 1].map(|part| {
        // The derivatives of (vrr, vsr) are vrrr and vsrr, those of
        // (vsr, vss) are vssr and vsss.
        let along_r = stencil.differences(v.map(|f| (f[part].vrr, f[part].vsr)));
        let along_s = stencil.differences(v.map(|f| (f[part].vsr, f[part].vss)));
        Third {
            vrrr: along_r.vrr,
            vsrr: along_r.vsr,
            vssr: along_s.vsr,
            vsss: along_s.vss,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Native PBE with the thresholds that the dgcxc wrapper sets.
    fn pbe() -> DftSettingParams {
        DftSettingParams {
            igcx: 3,
            igcc: 4,
            rho_threshold_gga: 1.0e-10,
            grho_threshold_gga: 1.0e-10,
            ..Default::default()
        }
    }

    const POINTS: [(f64, f64); 3] = [(0.3, 0.05), (1.2, 2.5), (0.05, 0.002)];

    /// The sum of terms vanishes relative to their magnitude.
    fn vanishes(terms: &[f64], tolerance: f64) {
        let sum: f64 = terms.iter().sum();
        let size: f64 = terms.iter().map(|x| x.abs()).sum();
        assert!(size > 0.0 && sum.abs() <= tolerance * size, "{terms:?}");
    }

    #[test]
    fn exchange_derivatives_obey_the_uniform_scaling_relation() {
        // Scaling the density by lambda^3 and its gradient by lambda^4
        // scales the exchange energy density by lambda^4. Differentiating
        // 3 r v1 + 4 s2 v2 = 4 sx gives the relations below.
        let params = pbe();
        for (r, s2) in POINTS {
            let first = gcxc(&params, r, s2).unwrap();
            vanishes(
                &[3.0 * r * first.v1x, 4.0 * s2 * first.v2x, -4.0 * first.sx],
                1.0e-12,
            );
            let [d, _] = dgcxc_unpol(&params, &[r], &[s2]).unwrap()[0];
            let [t, _] = d3gcxc(&params, r, s2).unwrap();
            for (terms, tolerance) in [
                ([3.0 * r * d.vrr, 4.0 * s2 * d.vsr, -first.v1x], 1.0e-4),
                ([3.0 * r * d.vsr, 4.0 * first.v2x, 4.0 * s2 * d.vss], 1.0e-4),
                ([3.0 * r * t.vrrr, 2.0 * d.vrr, 4.0 * s2 * t.vsrr], 1.0e-3),
                ([7.0 * d.vsr, 3.0 * r * t.vsrr, 4.0 * s2 * t.vssr], 1.0e-3),
                ([3.0 * r * t.vssr, 12.0 * d.vss, 4.0 * s2 * t.vsss], 1.0e-3),
            ] {
                vanishes(&terms, tolerance);
            }
        }
    }

    #[test]
    fn correlation_derivatives_match_wider_differences_of_the_driver() {
        let params = pbe();
        for (r, s2) in POINTS {
            let s = s2.sqrt();
            let (h, k) = (2.0e-3 * r, 2.0e-3 * s);
            let at = |r: f64, s: f64| gcxc(&params, r, s * s).unwrap();
            let (up, down) = (at(r + h, s), at(r - h, s));
            let (wide, narrow) = (at(r, s + k), at(r, s - k));
            let [_, d] = dgcxc_unpol(&params, &[r], &[s2]).unwrap()[0];
            let close = |x: f64, y: f64| assert!((x - y).abs() <= 1.0e-3 * y.abs(), "{x} {y}");
            close(d.vrr, (up.v1c - down.v1c) / (2.0 * h));
            // Both orders of differentiation give the cross term.
            close(d.vsr, (up.v2c - down.v2c) / (2.0 * h));
            close(d.vsr, (wide.v1c - narrow.v1c) / (2.0 * k) / s);
            close(d.vss, (wide.v2c - narrow.v2c) / (2.0 * k) / s);
        }
    }

    #[test]
    fn vanishing_densities_and_gradients_have_zero_derivatives() {
        let params = pbe();
        let d = dgcxc_unpol(&params, &[0.0, 0.3, -0.2], &[0.05, 0.0, 0.05]).unwrap();
        assert_eq!(d, [[Second::default(); 2]; 3]);
        assert!(dgcxc_unpol(&params, &[0.3], &[]).is_err());
        let local = DftSettingParams::default();
        assert!(dgcxc_unpol(&local, &[0.3], &[0.05]).is_err());
    }
}
