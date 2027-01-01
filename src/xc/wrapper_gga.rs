//! QE 7.6 XClib/xc_wrapper_gga.f90. Copyright (C) 2020 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! The native functionals for one density (ns = 1) and for two spins
//! (ns = 2). The original stores the points and spins in arrays. Functionals
//! from Libxc and the switch to a GPU are not included.

use super::dft_setting_params::DftSettingParams;
use super::qe_drivers_gga::{Gradient, gcc_spin, gcc_spin_more, gcx_spin, gcxc};
use crate::cell::dot;
use crate::fortran::stream::Result;

/// The charge density at one point.
pub trait Density: Copy {
    /// Its gradient.
    type Grho: Copy;
    /// The energies and potentials at this point.
    type Terms;
    /// GGA wrapper routine for the ns of this type.
    fn xc_gcx_(self, params: &DftSettingParams, grho: Self::Grho) -> Result<Self::Terms>;
}

/// The terms for two spins. The arrays hold the up and the down component.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpinGradient {
    /// exchange energy
    pub ex: f64,
    /// correlation energy
    pub ec: f64,
    /// exchange potential (density part)
    pub v1x: [f64; 2],
    /// exchange potential (gradient part)
    pub v2x: [f64; 2],
    /// correlation potential (density part)
    pub v1c: [f64; 2],
    /// correlation potential (gradient part)
    pub v2c: [f64; 2],
    /// correlation potential, cross term
    pub v2c_ud: f64,
}

/// Wrapper of the native drivers for all points.
pub fn xc_gcx<D: Density>(
    params: &DftSettingParams,
    rho: &[D],
    grho: &[D::Grho],
) -> Result<Vec<D::Terms>> {
    if rho.len() != grho.len() {
        return Err("inconsistent density and gradient lengths".into());
    }
    rho.iter()
        .zip(grho)
        .map(|(&r, &g)| r.xc_gcx_(params, g))
        .collect()
}

/// ns = 1. Preserve the sign on the two energy densities.
impl Density for f64 {
    type Grho = [f64; 3];
    type Terms = Gradient;

    fn xc_gcx_(self, params: &DftSettingParams, grho: [f64; 3]) -> Result<Gradient> {
        let rh = self.abs();
        let grho2 = dot(grho, grho);
        let mut result = gcxc(params, rh, grho2)?;
        let sgn1 = 1.0f64.copysign(self);
        result.sx *= sgn1;
        result.sc *= sgn1;
        Ok(result)
    }
}

/// ns = 2, the up and the down density.
impl Density for [f64; 2] {
    type Grho = [[f64; 3]; 2];
    type Terms = SpinGradient;

    fn xc_gcx_(self, params: &DftSettingParams, grho: [[f64; 3]; 2]) -> Result<SpinGradient> {
        let [rho_up, rho_dw] = self;
        let [grho_up, grho_dw] = grho;
        let grho2 = [dot(grho_up, grho_up), dot(grho_dw, grho_dw)];
        //
        // ---- GGA CORRELATION
        //
        let (ec, v1c, v2c, v2c_ud) = if matches!(params.igcc, 3 | 7 | 13) {
            gcc_spin_more(params, self, grho2, dot(grho_up, grho_dw))?
        } else {
            let rh = rho_up + rho_dw;
            let zeta = if rh > params.rho_threshold_gga {
                (rho_up - rho_dw) / rh
            } else {
                // trash value, gcc-routines get rid of it when present
                2.0
            };
            let grho_tot = std::array::from_fn(|i| grho_up[i] + grho_dw[i]);
            let (ec, v1c, v2c) = gcc_spin(params, rh, zeta, dot(grho_tot, grho_tot))?;
            (ec, v1c, [v2c; 2], v2c)
        };
        //
        // --- GGA EXCHANGE
        //
        let (ex, v1x, v2x) = gcx_spin(params, self, grho2)?;
        Ok(SpinGradient {
            ex,
            ec,
            v1x,
            v2x,
            v1c,
            v2c,
            v2c_ud,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn functional(igcx: i32, igcc: i32) -> DftSettingParams {
        DftSettingParams {
            igcx,
            igcc,
            ..Default::default()
        }
    }

    fn close(x: f64, y: f64, tolerance: f64) {
        assert!((x - y).abs() <= tolerance * y.abs(), "{x} {y}");
    }

    #[test]
    fn equal_spins_have_the_terms_of_the_total_density() {
        // The kernels of the correlation have different roundings of the
        // same constants with and without spin.
        for (igcx, igcc) in [
            (1, 1),
            (1, 3),
            (2, 2),
            (3, 4),
            (4, 4),
            (10, 8),
            (11, 4),
            (13, 0),
            (16, 0),
            (21, 1),
            (22, 4),
            (26, 4),
            (27, 0),
            (44, 4),
            (51, 0),
        ] {
            let params = functional(igcx, igcc);
            for (rho, g) in [(0.3, 0.2), (1.2, 1.5), (0.05, 0.05)] {
                let total = xc_gcx(&params, &[rho], &[[g, 0.0, -0.5 * g]]).unwrap()[0];
                let half = [0.5 * g, 0.0, -0.25 * g];
                let spins = xc_gcx(&params, &[[0.5 * rho; 2]], &[[half; 2]]).unwrap()[0];
                close(spins.ex, total.sx, 1.0e-12);
                close(spins.ec, total.sc, 1.0e-5);
                for is in 0..2 {
                    close(spins.v1x[is], total.v1x, 1.0e-12);
                    close(spins.v2x[is], 2.0 * total.v2x, 1.0e-12);
                    close(spins.v1c[is], total.v1c, 1.0e-5);
                    let v2c = 0.5 * (spins.v2c[is] + spins.v2c_ud);
                    close(v2c, total.v2c, 1.0e-5);
                }
            }
        }
    }

    #[test]
    fn a_missing_spin_has_no_exchange() {
        let params = functional(3, 4);
        let g = [0.1, 0.2, 0.2];
        let one = xc_gcx(&params, &[[0.4, 0.0]], &[[g, [0.0; 3]]]).unwrap()[0];
        let two = xc_gcx(&params, &[[0.4, 0.4]], &[[g, g]]).unwrap()[0];
        assert_eq!((one.v1x[1], one.v2x[1]), (0.0, 0.0));
        assert_eq!((one.v1x[0], one.v2x[0]), (two.v1x[0], two.v2x[0]));
        assert_eq!(one.ex, 0.5 * two.ex);
        let none = xc_gcx(&params, &[[0.0, 1.0e-11]], &[[g, g]]).unwrap()[0];
        assert_eq!(none, SpinGradient::default());
    }

    #[test]
    fn functionals_without_a_driver_are_errors() {
        for (igcx, igcc) in [(-1, 0), (43, 14), (5, 0)] {
            let params = functional(igcx, igcc);
            assert!(xc_gcx(&params, &[0.3], &[[0.1; 3]]).is_err());
            assert!(xc_gcx(&params, &[[0.3; 2]], &[[[0.1; 3]; 2]]).is_err());
        }
        let mut params = functional(8, 4);
        assert!(xc_gcx(&params, &[0.3], &[[0.1; 3]]).is_ok());
        params.exx_started = true;
        assert!(xc_gcx(&params, &[0.3], &[[0.1; 3]]).is_err());
        assert!(xc_gcx(&params, &[0.3], &[]).is_err());
    }
}
