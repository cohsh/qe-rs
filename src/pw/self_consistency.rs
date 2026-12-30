//! Restricted serial SCF with Slater exchange and Perdew-Zunger correlation.
//! PW/src/{electrons,v_of_rho}.f90, Copyright (C) 2001-2025 Quantum ESPRESSO
//! group. PW/src/set_vrs.f90, Copyright (C) 2001-2024 Quantum ESPRESSO
//! Foundation. PW/src/ewald.f90, Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::electrons::{CUBIC, Density, ElectronicState, Result, StationaryIons};
use super::fft_scalar_FFTW::storage;
use super::mix::Mixer;
use super::nonlocal::dimension;
use crate::constants::{e2, fpi, tpi};
use crate::fortran::Complex64 as Z;
use crate::lattice::rgen;
use crate::math::erfc;
use crate::precision::{real_complex_product, scale_parts};
use crate::xc::{dft_setting_params::DftSettingParams, qe_drivers_lda_lsda::xc_lda};

pub struct Potential {
    pub v: Vec<f64>,
    pub ehart: f64,
    pub etxc: f64,
    pub vtxc: f64,
    pub charge: f64,
}

#[derive(Clone, Copy)]
pub struct ScfControl {
    pub ethr: f64,
    pub tr2: f64,
    pub alphamix: f64,
    pub electron_maxstep: usize,
}

#[derive(Debug)]
pub struct Energy {
    pub eband: f64,
    pub etxc: f64,
    pub ehart: f64,
    pub ewld: f64,
    pub deband: f64,
    pub descf: f64,
    pub etot: f64,
    pub dr2: f64,
    pub ethr: f64,
}

pub struct ScfResult {
    pub state: ElectronicState,
    pub potential: Potential,
    pub iterations: Vec<Energy>,
    pub converged: bool,
}

impl StationaryIons {
    /// Three-dimensional Ewald sum of a single charged ion with a neutralizing
    /// background. Keep the complex structure factor for a translated atom.
    pub fn ewald(&self) -> Result<f64> {
        let charge = self.nelec;
        let alat = self.cell.alat;
        let tpiba2 = self.tpiba2;
        let mut alpha = 2.9;
        loop {
            alpha -= 0.1;
            if alpha <= 0. {
                return Err("ewald: optimal alpha not found".into());
            }
            let upperbound = 2.
                * charge.powi(2)
                * (2. * alpha / tpi).sqrt()
                * erfc((tpiba2 * self.cell.gcutm / 4. / alpha).sqrt());
            if upperbound <= 1.0e-7 {
                break;
            }
        }
        let mut ewaldg = -charge.powi(2) / alpha / 4.;
        for (&gg, &strf) in self.basis.gg().iter().zip(&self.strf).skip(1) {
            let rhon = real_complex_product(charge, strf.conj());
            ewaldg +=
                rhon.re.hypot(rhon.im).powi(2) * (-gg * tpiba2 / alpha / 4.).exp() / gg / tpiba2;
        }
        ewaldg = 2. * tpi / self.omega * ewaldg;
        ewaldg -= charge.powi(2) * (8. / tpi * alpha).sqrt();
        let mut r = [[0.; 3]; 50];
        let mut r2 = [0.; 50];
        let rmax = 4. / alpha.sqrt() / alat;
        let nrm = rgen([0.; 3], rmax, 50, CUBIC, CUBIC, &mut r, &mut r2)?;
        let mut ewaldr = 0.;
        for &v in &r2[..nrm] {
            let rr = v.sqrt() * alat;
            ewaldr += charge * charge * erfc(alpha.sqrt() * rr) / rr;
        }
        Ok(0.5 * e2 * (ewaldg + ewaldr))
    }

    pub fn v_h(&self, rhog: &[Z]) -> Result<(Vec<f64>, f64, f64)> {
        let gg = self.basis.gg();
        storage(rhog.len(), gg.len())?;
        let charge = self.omega * rhog[0].re;
        let mut aux = vec![Z::default(); gg.len()];
        let mut ehart = 0.;
        for ig in self.basis.gstart() as usize - 1..gg.len() {
            let fac = 1. / gg[ig];
            let z = rhog[ig];
            ehart += (z.re * z.re + z.im * z.im) * fac;
            aux[ig] = scale_parts(z, fac);
        }
        let fac = e2 * fpi / self.tpiba2;
        ehart *= fac;
        for z in &mut aux {
            *z = scale_parts(*z, fac);
        }
        ehart = ehart * 0.5 * self.omega;
        Ok((
            self.basis.density_grid()?.rho_g2r_1spin(&aux)?,
            ehart,
            charge,
        ))
    }

    /// Scalar LDA without a nonlinear core correction. This explicit choice
    /// overrides the generator functional recorded in a pseudopotential.
    pub fn v_xc(&self, rho: &[f64]) -> Result<(Vec<f64>, f64, f64)> {
        let n = self.basis.nnr();
        storage(rho.len(), n)?;
        let [mut ex, mut ec, mut vx, mut vc] = std::array::from_fn(|_| vec![0.; n]);
        let mut params = DftSettingParams {
            iexch: 1,
            icorr: 1,
            ..Default::default()
        };
        xc_lda(
            &mut params,
            dimension(n)?,
            rho,
            &mut ex,
            &mut ec,
            &mut vx,
            &mut vc,
        )?;
        let mut etxc = 0.;
        let mut vtxc = 0.;
        for ir in 0..n {
            vx[ir] = e2 * (vx[ir] + vc[ir]);
            etxc += e2 * (ex[ir] + ec[ir]) * rho[ir];
            vtxc += vx[ir] * rho[ir];
        }
        Ok((
            vx,
            self.omega * etxc / n as f64,
            self.omega * vtxc / n as f64,
        ))
    }

    pub fn v_of_rho(&self, rho: &Density) -> Result<Potential> {
        let (mut v, etxc, vtxc) = self.v_xc(&rho.of_r)?;
        let (vh, ehart, charge) = self.v_h(&rho.of_g)?;
        for (a, b) in v.iter_mut().zip(vh) {
            *a += b;
        }
        Ok(Potential {
            v,
            ehart,
            etxc,
            vtxc,
            charge,
        })
    }

    pub fn set_vrs(&self, vr: &[f64]) -> Result<Vec<f64>> {
        storage(vr.len(), self.vltot.len())?;
        Ok(self.vltot.iter().zip(vr).map(|(a, b)| a + b).collect())
    }

    fn delta_e(&self, rho: &[f64], v: &[f64]) -> f64 {
        self.negative_integral(rho.iter().copied(), v)
    }

    fn delta_escf(&self, rhoin: &[f64], rho: &[f64], v: &[f64]) -> f64 {
        self.negative_integral(rhoin.iter().zip(rho).map(|(a, b)| a - b), v)
    }

    fn negative_integral(&self, rho: impl Iterator<Item = f64>, v: &[f64]) -> f64 {
        let sum = rho.zip(v).fold(0., |s, (a, b)| s + a * b);
        self.omega * (-sum) / v.len() as f64
    }

    /// Uniform initial valence, one k point, occupied bands only. A reached
    /// iteration limit returns the last unmixed state with converged=false.
    pub fn electrons_scf(&self, mut evc: Vec<Z>, control: ScfControl) -> Result<ScfResult> {
        if control.electron_maxstep == 0 {
            return Err("empty SCF iteration range".into());
        }
        let grid = self.basis.density_grid()?;
        let of_r = vec![self.nelec / self.omega; self.basis.nnr()];
        let mut rhoin = Density {
            of_g: grid.rho_r2g_1spin(&of_r)?,
            of_r,
        };
        let mut potential = self.v_of_rho(&rhoin)?;
        let ewld = self.ewald()?;
        let mut mixer = Mixer::default();
        let mut iterations: Vec<Energy> = Vec::new();
        let mut ethr = control.ethr;
        let scale = self.nelec.max(1.);
        let tighten = |dr2: f64| 0.1 * dr2 / scale;
        loop {
            let mut first = iterations.is_empty();
            if let Some(previous) = iterations.last() {
                if iterations.len() == 1 {
                    ethr = 1.0e-2;
                }
                ethr = ethr.min(tighten(previous.dr2)).max(1.0e-13);
            }
            let vrs = self.set_vrs(&potential.v)?;
            let (state, deband, mixed) = loop {
                let tr2_min = if first { ethr * scale } else { 0. };
                let state = self.fixed(evc, &vrs, ethr)?;
                let deband = self.delta_e(&state.rho.of_r, &potential.v);
                let mixed = mixer.mix_rho(
                    self,
                    &rhoin.of_g,
                    &state.rho.of_g,
                    control.alphamix,
                    control.tr2,
                    tr2_min,
                )?;
                if first && mixed.dr2 < tr2_min {
                    ethr = tighten(mixed.dr2).max(1.0e-13);
                    evc = state.evc;
                    first = false;
                    continue;
                }
                break (state, deband, mixed);
            };
            let converged = mixed.next.is_none();
            let descf = if let Some(next) = mixed.next {
                rhoin = Density {
                    of_r: grid.rho_g2r_1spin(&next.of_g)?,
                    of_g: next.of_g,
                };
                potential = self.v_of_rho(&rhoin)?;
                self.delta_escf(&rhoin.of_r, &state.rho.of_r, &potential.v)
            } else {
                potential = self.v_of_rho(&state.rho)?;
                0.
            };
            let eband = state.eband;
            let Potential { etxc, ehart, .. } = potential;
            let etot = eband + etxc + ewld + ehart + deband + descf;
            if !etot.is_finite() {
                return Err("nonfinite total energy".into());
            }
            iterations.push(Energy {
                eband,
                etxc,
                ehart,
                ewld,
                deband,
                descf,
                etot,
                dr2: mixed.dr2,
                ethr,
            });
            if converged || iterations.len() == control.electron_maxstep {
                return Ok(ScfResult {
                    state,
                    potential,
                    iterations,
                    converged,
                });
            }
            evc = state.evc;
        }
    }
}
