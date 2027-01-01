// Derived from QE 7.6 XClib/qe_drivers_d_gga.f90, pinned commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2020 Quantum ESPRESSO group.
// GNU General Public License; see License and the reference distribution.

//! Numerical derivatives of the native gradient-corrected exchange and
//! correlation potentials, in Hartree atomic units. Rust translation,
//! 2026-12-31.
//!
//! Every derivative is a central difference of gcxc, gcx_spin or gcc_spin
//! around one density and squared gradient. The original evaluates them
//! once on consecutive blocks of an array; the same arguments are evaluated
//! here point by point. Functionals taken from Libxc are not included.

use super::dft_setting_params::DftSettingParams;
use super::qe_drivers_gga::{Gradient, gcc_spin, gcx_spin, gcxc};
use crate::cell::dot;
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

/// Second derivatives for two spins at one point. The exchange of a spin
/// depends on its own density and gradient only. The potentials v1c(1:2)
/// and v2c of the correlation depend on the total density r, on the
/// modulus s of its gradient and on the polarization zeta.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpinSecond {
    /// Exchange of the up and of the down density.
    pub x: [Second; 2],
    /// Derivatives of v1c(1:2) with respect to r.
    pub vrrc: [f64; 2],
    /// Derivatives of v1c(1:2) with respect to s, divided by s.
    pub vrsc: [f64; 2],
    /// Derivatives of v1c(1:2) with respect to zeta.
    pub vrzc: [f64; 2],
    /// Derivative of v2c with respect to s, divided by s.
    pub vssc: f64,
}

/// Step of the differences along a density or a gradient x.
fn step(x: f64) -> f64 {
    1.0e-4_f64.min(1.0e-2 * x)
}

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
        let (dr, ds) = (step(r), step(s));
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

/// Derivatives of the exchange and correlation potentials at every point
/// with the densities r_in and their gradients g_in, up and down.
///
/// Where a density or gradient is not larger than 1e-6 the original takes
/// replacement values and returns zero for the exchange. The correlation
/// terms are zero where the total density is smaller than 1e-6 or than the
/// modulus of the magnetization. Where only the gradient of the total
/// density vanishes, they remain those of the replacement values, with the
/// step of the actual density.
pub fn dgcxc_spin(
    params: &DftSettingParams,
    r_in: &[[f64; 2]],
    g_in: &[[[f64; 3]; 2]],
) -> Result<Vec<SpinSecond>, Box<dyn Error>> {
    const eps: f64 = 1.0e-6;
    const rho_trash: f64 = 0.4;
    const zeta_trash: f64 = 0.2;
    const s2_trash: f64 = 0.1;
    const dz: f64 = 1.0e-6;
    if r_in.len() != g_in.len() {
        return Err("dgcxc_spin: inconsistent density and gradient lengths".into());
    }
    let mut output = Vec::with_capacity(r_in.len());
    for (r_in, g_in) in r_in.iter().zip(g_in) {
        let mut second = SpinSecond::default();
        //
        // ... EXCHANGE
        //
        let (mut r, mut s2) = (*r_in, g_in.map(|g| dot(g, g)));
        let ir_null = [0, 1].map(|is| r[is] <= eps || s2[is].sqrt() <= eps);
        for is in 0..2 {
            if ir_null[is] {
                (r[is], s2[is]) = (rho_trash, s2_trash);
            }
        }
        for is in 0..2 {
            // The other spin keeps its density and gradient.
            let stencil = Stencil::new(r[is], s2[is]);
            let mut v = [(0.0, 0.0); 4];
            for (block, value) in v.iter_mut().enumerate() {
                let (mut raux, mut s2aux) = (r, s2);
                raux[is] = stencil.raux[block];
                s2aux[is] = stencil.s2aux[block];
                let (_, v1x, v2x) = gcx_spin(params, raux, s2aux)?;
                *value = (v1x[is], v2x[is]);
            }
            if !ir_null[is] {
                second.x[is] = stencil.differences(v);
            }
        }
        //
        // ... CORRELATION
        //
        let rt = r_in[0] + r_in[1];
        let zeta = (r_in[0] - r_in[1]) / rt;
        let gt: [f64; 3] = std::array::from_fn(|ipol| g_in[0][ipol] + g_in[1][ipol]);
        let s2t = dot(gt, gt);
        let (rtaux, s2taux, zetaux) = if rt <= eps || zeta.abs() > 1.0 || s2t.sqrt() <= eps {
            (rho_trash, s2_trash, zeta_trash)
        } else {
            (rt, s2t, zeta)
        };
        // ... If zeta is too close to +-1 the derivative is evaluated at a
        // slightly smaller value.
        let zetaux = zetaux.abs().min(1.0 - 2.0 * dz).copysign(zetaux);
        let stencil = Stencil::new(rtaux, s2taux);
        let (raux, s2aux) = (stencil.raux, stencil.s2aux);
        let points = [
            (raux[0], s2aux[0], zetaux),
            (raux[1], s2aux[1], zetaux),
            (raux[2], s2aux[2], zetaux),
            (raux[3], s2aux[3], zetaux),
            (rtaux, s2taux, zetaux + dz),
            (rtaux, s2taux, zetaux - dz),
        ];
        let mut v = [([0.0; 2], 0.0); 6];
        for (value, (rho, grho, zeta)) in v.iter_mut().zip(points) {
            let (_, v1c, v2c) = gcc_spin(params, rho, zeta, grho)?;
            *value = (v1c, v2c);
        }
        if rt >= eps && zeta.abs() <= 1.0 {
            let (drt, ds, st) = (step(rt), stencil.ds, stencil.s);
            for is in 0..2 {
                let v1c = v.map(|(v1c, _)| v1c[is]);
                second.vrrc[is] = 0.5 * (v1c[0] - v1c[1]) / drt;
                second.vrsc[is] = 0.5 * (v1c[2] - v1c[3]) / ds / st;
                second.vrzc[is] = 0.5 * (v1c[4] - v1c[5]) / dz;
            }
            second.vssc = 0.5 * (v[2].1 - v[3].1) / ds / st;
        }
        output.push(second);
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

    #[test]
    fn small_spin_densities_and_gradients_have_no_exchange() {
        let params = pbe();
        let g = [0.1, 0.2, 0.0];
        let points = [
            ([0.3, 0.0], [g, g]),
            ([0.3, 0.2], [g, [0.0; 3]]),
            ([0.0, 0.0], [g, g]),
            ([0.3, -0.1], [g, g]),
            ([0.3, 0.2], [g, g.map(|g| -g)]),
        ];
        let (r, g): (Vec<_>, Vec<_>) = points.into_iter().unzip();
        let d = dgcxc_spin(&params, &r, &g).unwrap();
        let zero = Second::default();
        for d in &d[..2] {
            assert!(d.x[0].vrr != 0.0 && d.x[0].vss != 0.0 && d.x[1] == zero);
            assert!(d.vrrc[0] != 0.0 && d.vrzc[1] != 0.0 && d.vssc != 0.0);
        }
        assert_eq!(d[2], SpinSecond::default());
        // The magnetization is larger than the density.
        assert_eq!((d[3].x[1], d[3].vrrc, d[3].vssc), (zero, [0.0; 2], 0.0));
        // Opposite gradients leave the correlation of the replacement values
        // r = 0.4, s2 = 0.1 and zeta = 0.2.
        let half = [0.5 * 0.1_f64.sqrt(), 0.0, 0.0];
        let other = dgcxc_spin(&params, &[[0.24, 0.16]], &[[half; 2]]).unwrap()[0];
        for (value, expected) in [
            (d[4].vrrc[0], other.vrrc[0]),
            (d[4].vrsc[1], other.vrsc[1]),
            (d[4].vrzc[1], other.vrzc[1]),
            (d[4].vssc, other.vssc),
        ] {
            vanishes(&[value, -expected], 1.0e-6);
        }
        assert!(dgcxc_spin(&params, &r, &[]).is_err());
    }
}
