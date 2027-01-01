//! Modified Broyden mixing of the components on the grid of the orbitals.
//! PW/src/mix_rho.f90, Copyright (C) 2001-2025 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30 and 2026-12-31.

use super::compute_becsum::Becsum;
use super::electrons::{Density, Result, StationaryIons};
use super::fft_scalar_FFTW::storage;
use crate::constants::{e2, fpi, tpi};
use crate::fortran::Complex64;
use crate::lapack::indefinite::{DSYTRF, DSYTRI};
use crate::precision::{complex_difference, complex_product, complex_sum, real_complex_product};

#[allow(non_camel_case_types)]
#[derive(Clone)]
pub struct mix_type {
    pub of_g: Vec<Complex64>,
    /// Occupations of the PAW projectors, which are mixed with the
    /// density. Empty without PAW.
    pub bec: Becsum,
}

pub struct Mixer {
    n_iter: usize,
    ipos: usize,
    history: Vec<(mix_type, mix_type)>,
    previous: Option<(mix_type, mix_type)>,
}

#[allow(non_snake_case)]
fn mix_type_AXPY(a: f64, x: &mix_type, y: &mut mix_type) {
    for (out, &v) in y.of_g.iter_mut().zip(&x.of_g) {
        *out = complex_sum(*out, real_complex_product(a, v));
    }
    for (out, &v) in y.bec.values.iter_mut().zip(&x.bec.values) {
        *out += a * v;
    }
}

impl StationaryIons {
    /// The first ngms components of every spin channel of a density, and
    /// its occupations of the PAW projectors.
    fn assign_scf_to_mix_type(&self, rho_s: &Density) -> Result<mix_type> {
        let (ngm, ngms) = (self.basis.gg().len(), self.basis.ngms());
        storage(rho_s.of_g.len(), super::nonlocal::product(self.nspin, ngm)?)?;
        let channels = rho_s.of_g.chunks_exact(ngm);
        let of_g = channels.flat_map(|channel| &channel[..ngms]).copied();
        Ok(mix_type {
            of_g: of_g.collect(),
            bec: rho_s.bec.clone(),
        })
    }

    /// Replace the first ngms components of every spin channel. The caller
    /// takes the occupations of the PAW projectors and transforms the
    /// density to real space.
    fn assign_mix_to_scf_type(&self, rho_m: &[Complex64], rho_s: &mut [Complex64]) {
        let (ngm, ngms) = (self.basis.gg().len(), self.basis.ngms());
        let channels = rho_s.chunks_exact_mut(ngm);
        for (channel, mixed) in channels.zip(rho_m.chunks_exact(ngms)) {
            channel[..ngms].copy_from_slice(mixed);
        }
    }

    /// The occupations of the PAW projectors do not enter: the original
    /// has their term paw_ddot commented out.
    pub fn rho_ddot(&self, rho1: &mix_type, rho2: &mix_type) -> Result<f64> {
        let gg = &self.basis.gg()[..self.basis.ngms()];
        let count = super::nonlocal::product(self.nspin, gg.len())?;
        storage(rho1.of_g.len(), count)?;
        storage(rho2.of_g.len(), count)?;
        let fac = e2 * fpi / self.tpiba2;
        let mut dot = 0.;
        for (ig, &g2) in gg.iter().enumerate().skip(self.basis.gstart() as usize - 1) {
            dot += complex_product(rho1.of_g[ig].conj(), rho2.of_g[ig]).re / g2;
        }
        dot *= fac;
        // The magnetic metric includes G=0, with unit screening length.
        if self.nspin == 2 {
            let fac = e2 * fpi / tpi.powi(2);
            for ig in gg.len()..count {
                dot += fac * complex_product(rho1.of_g[ig].conj(), rho2.of_g[ig]).re;
            }
        }
        Ok(dot * self.omega * 0.5)
    }
}

pub struct Mixed {
    pub dr2: f64,
    /// The next input density. No mixing when converged or the first solve
    /// must be repeated.
    pub next: Option<Density>,
}

/// Simple mixing of all components when some of them are not in the Broyden
/// mixing. The caller replaces the others.
fn high_frequency_mixing(
    rhoin: &[Complex64],
    input_rhout: &[Complex64],
    alphamix: f64,
) -> Vec<Complex64> {
    let pairs = rhoin.iter().zip(input_rhout);
    pairs
        .map(|(&rhoin, &rhout)| {
            let step = real_complex_product(alphamix, complex_difference(rhout, rhoin));
            complex_sum(rhoin, step)
        })
        .collect()
}

impl Default for Mixer {
    fn default() -> Self {
        Self::new(1).expect("one history vector is supported")
    }
}
impl Mixer {
    pub fn new(n_iter: usize) -> Result<Self> {
        if !(1..=25).contains(&n_iter) {
            return Err("mixing_ndim must be in 1..=25".into());
        }
        Ok(Self {
            n_iter,
            ipos: 0,
            history: Vec::new(),
            previous: None,
        })
    }

    /// imix=0. Persist the unmodified input and residual before either
    /// Broyden update.
    pub fn mix_rho(
        &mut self,
        ions: &StationaryIons,
        rhoin: &Density,
        input_rhout: &Density,
        alphamix: f64,
        tr2: f64,
        tr2_min: f64,
    ) -> Result<Mixed> {
        if !alphamix.is_finite() || !tr2.is_finite() || tr2 <= 0. {
            return Err("invalid mixing parameters".into());
        }
        let mut rhoin_m = ions.assign_scf_to_mix_type(rhoin)?;
        let mut rhout_m = ions.assign_scf_to_mix_type(input_rhout)?;
        storage(rhout_m.bec.values.len(), rhoin_m.bec.values.len())?;
        mix_type_AXPY(-1., &rhoin_m, &mut rhout_m);
        let dr2 = ions.rho_ddot(&rhout_m, &rhout_m)?;
        if !dr2.is_finite() {
            return Err("nonfinite density residual".into());
        }
        if dr2 < tr2 || dr2 < tr2_min {
            self.previous = None;
            self.history.clear();
            self.ipos = 0;
            return Ok(Mixed { dr2, next: None });
        }
        let current = (rhout_m.clone(), rhoin_m.clone());
        if let Some((mut df, mut dv)) = self.previous.take() {
            storage(df.of_g.len(), rhoin_m.of_g.len())?;
            storage(df.bec.values.len(), rhoin_m.bec.values.len())?;
            mix_type_AXPY(-1., &rhout_m, &mut df);
            mix_type_AXPY(-1., &rhoin_m, &mut dv);
            if self.history.len() < self.n_iter {
                self.history.push((df, dv));
            } else {
                self.history[self.ipos] = (df, dv);
            }
            self.ipos = (self.ipos + 1) % self.n_iter;
            let iter_used = self.history.len();
            let n = iter_used as i32;
            let mut betamix = vec![0.; iter_used * iter_used];
            let mut work = vec![0.; iter_used];
            let mut iwork = vec![0; iter_used];
            for i in 0..iter_used {
                for j in i..iter_used {
                    let element = ions.rho_ddot(&self.history[j].0, &self.history[i].0)?;
                    betamix[i + j * iter_used] = element;
                    betamix[j + i * iter_used] = element;
                }
            }
            if DSYTRF(b'U', n, &mut betamix, n, &mut iwork, &mut work, n)? != 0
                || DSYTRI(b'U', n, &mut betamix, n, &iwork, &mut work)? != 0
            {
                return Err("singular Broyden history".into());
            }
            for i in 0..iter_used {
                for j in i + 1..iter_used {
                    betamix[j + i * iter_used] = betamix[i + j * iter_used];
                }
                work[i] = ions.rho_ddot(&self.history[i].0, &rhout_m)?;
            }
            for ((df, dv), column) in self.history.iter().zip(betamix.chunks_exact(iter_used)) {
                let gamma0 = column.iter().zip(&work).fold(0., |s, (a, b)| s + a * b);
                mix_type_AXPY(-gamma0, dv, &mut rhoin_m);
                mix_type_AXPY(-gamma0, df, &mut rhout_m);
            }
        }
        mix_type_AXPY(alphamix, &rhout_m, &mut rhoin_m);
        self.previous = Some(current);
        let mix_type { of_g, bec } = rhoin_m;
        let of_g = if ions.basis.doublegrid() {
            let mut next = high_frequency_mixing(&rhoin.of_g, &input_rhout.of_g, alphamix);
            ions.assign_mix_to_scf_type(&of_g, &mut next);
            next
        } else {
            of_g
        };
        let grid = ions.basis.density_grid()?;
        let of_r = grid.rho_g2r_Nspin(&of_g, ions.nspin)?;
        Ok(Mixed {
            dr2,
            next: Some(Density { of_r, of_g, bec }),
        })
    }
}
