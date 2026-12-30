//! One-history modified Broyden mixing on the full smooth NC grid.
//! PW/src/mix_rho.f90, Copyright (C) 2001-2025 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::electrons::{Result, StationaryIons};
use super::fft_scalar_FFTW::storage;
use crate::constants::{e2, fpi};
use crate::fortran::Complex64;
use crate::precision::{complex_product, complex_sum, real_complex_product};

#[allow(non_camel_case_types)]
#[derive(Clone)]
pub struct mix_type {
    pub of_g: Vec<Complex64>,
}

#[derive(Default)]
pub struct Mixer {
    previous: Option<(mix_type, mix_type)>,
}

#[allow(non_snake_case)]
fn mix_type_AXPY(a: f64, x: &mix_type, y: &mut mix_type) {
    for (out, &v) in y.of_g.iter_mut().zip(&x.of_g) {
        *out = complex_sum(*out, real_complex_product(a, v));
    }
}

impl StationaryIons {
    pub fn rho_ddot(&self, rho1: &mix_type, rho2: &mix_type) -> Result<f64> {
        let gg = self.basis.gg();
        storage(rho1.of_g.len(), gg.len())?;
        storage(rho2.of_g.len(), gg.len())?;
        let fac = e2 * fpi / self.tpiba2;
        let mut dot = 0.;
        for (ig, &g2) in gg.iter().enumerate().skip(self.basis.gstart() as usize - 1) {
            dot += complex_product(rho1.of_g[ig].conj(), rho2.of_g[ig]).re / g2;
        }
        Ok(fac * dot * self.omega * 0.5)
    }
}

pub struct Mixed {
    pub dr2: f64,
    /// No mixing when converged or the first solve must be repeated.
    pub next: Option<mix_type>,
}

impl Mixer {
    /// n_iter=1, imix=0, no separate high-frequency tail.
    /// Persist the unmodified input and residual before either Broyden update.
    pub fn mix_rho(
        &mut self,
        ions: &StationaryIons,
        rhoin: &[Complex64],
        input_rhout: &[Complex64],
        alphamix: f64,
        tr2: f64,
        tr2_min: f64,
    ) -> Result<Mixed> {
        storage(rhoin.len(), input_rhout.len())?;
        if !alphamix.is_finite() || !tr2.is_finite() || tr2 <= 0. {
            return Err("invalid mixing parameters".into());
        }
        let mut rhoin_m = mix_type {
            of_g: rhoin.to_vec(),
        };
        let mut rhout_m = mix_type {
            of_g: input_rhout.to_vec(),
        };
        mix_type_AXPY(-1., &rhoin_m, &mut rhout_m);
        let dr2 = ions.rho_ddot(&rhout_m, &rhout_m)?;
        if !dr2.is_finite() {
            return Err("nonfinite density residual".into());
        }
        if dr2 < tr2 || dr2 < tr2_min {
            self.previous = None;
            return Ok(Mixed { dr2, next: None });
        }
        let history = (rhout_m.clone(), rhoin_m.clone());
        if let Some((mut df, mut dv)) = self.previous.clone() {
            storage(df.of_g.len(), rhoin.len())?;
            mix_type_AXPY(-1., &rhout_m, &mut df);
            mix_type_AXPY(-1., &rhoin_m, &mut dv);
            let norm = ions.rho_ddot(&df, &df)?;
            if norm <= 0. || !norm.is_finite() {
                return Err("singular Broyden history".into());
            }
            // The one-by-one symmetric inverse reduces to a reciprocal.
            let betamix = 1. / norm;
            let work = ions.rho_ddot(&df, &rhout_m)?;
            let gamma0 = betamix * work;
            mix_type_AXPY(-gamma0, &dv, &mut rhoin_m);
            mix_type_AXPY(-gamma0, &df, &mut rhout_m);
        }
        mix_type_AXPY(alphamix, &rhout_m, &mut rhoin_m);
        self.previous = Some(history);
        Ok(Mixed {
            dr2,
            next: Some(rhoin_m),
        })
    }
}
