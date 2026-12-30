//! Restricted serial SCF with PZ LDA or native PBE.
//! PW/src/{electrons,v_of_rho}.f90, Copyright (C) 2001-2025 Quantum ESPRESSO
//! group. PW/src/set_vrs.f90, Copyright (C) 2001-2024 Quantum ESPRESSO
//! Foundation. PW/src/ewald.f90, Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::electrons::{Density, ElectronicState, Result, StationaryIons};
use super::fft_scalar_FFTW::storage;
use super::mix::Mixer;
use super::nonlocal::dimension;
use crate::constants::{e2, fpi, tpi};
use crate::fortran::Complex64 as Z;
use crate::math::erfc;
use crate::precision::scale_parts;
use crate::xc::qe_drivers_lda_lsda::xc_lda;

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
    pub(super) vnew: Vec<f64>,
    pub iterations: Vec<Energy>,
    pub converged: bool,
}

impl StationaryIons {
    /// Three-dimensional Ewald sum with a neutralizing background.
    /// Retain every ordered ion pair and the complex structure factor.
    pub fn ewald(&self) -> Result<f64> {
        let charge = self.nelec;
        let tpiba2 = self.tpiba2;
        let alpha = self.ewald_alpha(2.9, 1.0e-7)?;
        let mut ewaldg = -charge.powi(2) / alpha / 4.;
        for (_, gg, rhon, decay) in self.ewald_terms(alpha) {
            ewaldg += rhon.re.hypot(rhon.im).powi(2) * decay / gg / tpiba2;
        }
        ewaldg = 2. * tpi / self.omega * ewaldg;
        for &nt in &self.cell.ityp {
            ewaldg -= self.species[nt].zv.powi(2) * (8. / tpi * alpha).sqrt();
        }
        let mut ewaldr = 0.;
        self.ewald_pairs(alpha, true, |na, nb, rr, _| {
            ewaldr += self.site(na).zv * self.site(nb).zv * erfc(alpha.sqrt() * rr) / rr;
        })?;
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

    /// Scalar XC on the total density, with core charge only in XC terms.
    pub fn v_xc(&self, rho: &[f64]) -> Result<(Vec<f64>, f64, f64)> {
        self.xc_field(rho, None)
    }

    pub(super) fn xc_field(&self, rho: &[f64], rhog: Option<&[Z]>) -> Result<(Vec<f64>, f64, f64)> {
        let n = self.basis.nnr();
        storage(rho.len(), n)?;
        let [mut ex, mut ec, mut vx, mut vc] = std::array::from_fn(|_| vec![0.; n]);
        let mut params = self.dft.clone();
        let mut total = rho.to_vec();
        if let Some(core) = &self.core {
            for (v, c) in total.iter_mut().zip(&core.of_r) {
                *v += c;
            }
        }
        xc_lda(
            &mut params,
            dimension(n)?,
            &total,
            &mut ex,
            &mut ec,
            &mut vx,
            &mut vc,
        )?;
        let mut etxc = 0.;
        let mut vtxc = 0.;
        for ir in 0..n {
            vx[ir] = e2 * (vx[ir] + vc[ir]);
            etxc += e2 * (ex[ir] + ec[ir]) * total[ir];
            if let Some(core) = &self.core {
                total[ir] -= core.of_r[ir];
            }
            vtxc += vx[ir] * total[ir];
        }
        etxc = self.omega * etxc / n as f64;
        vtxc = self.omega * vtxc / n as f64;
        if self.dft.isgradient {
            let computed;
            let coefficients = match rhog {
                Some(g) => g,
                None => {
                    computed = self.basis.density_grid()?.rho_r2g_1spin(rho)?;
                    &computed
                }
            };
            self.gradcorr(&mut total, coefficients, &mut etxc, &mut vtxc, &mut vx)?;
        }
        Ok((vx, etxc, vtxc))
    }

    pub fn v_of_rho(&self, rho: &Density) -> Result<Potential> {
        let (mut v, etxc, vtxc) = self.xc_field(&rho.of_r, Some(&rho.of_g))?;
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

    /// Diagnostic input with supplied columns and a uniform density.
    pub fn electrons_scf(&self, evc: Vec<Z>, control: ScfControl) -> Result<ScfResult> {
        let of_r = vec![self.nelec / self.omega; self.basis.nnr()];
        let rhoin = Density {
            of_g: self.basis.density_grid()?.rho_r2g_1spin(&of_r)?,
            of_r,
        };
        self.iterate(evc, control, rhoin, Mixer::default(), false)
    }

    /// Atomic starting density and random starting columns. With an exhausted
    /// iteration limit the returned orbitals describe the last output density.
    pub fn crystal_scf(&self, control: ScfControl, mixing_ndim: usize) -> Result<ScfResult> {
        let nbnd = self.nbnd;
        self.iterate(
            self.init_wfc(nbnd)?,
            control,
            self.potinit()?,
            Mixer::new(mixing_ndim)?,
            true,
        )
    }

    fn iterate(
        &self,
        mut evc: Vec<Z>,
        control: ScfControl,
        mut rhoin: Density,
        mut mixer: Mixer,
        rotate: bool,
    ) -> Result<ScfResult> {
        if control.electron_maxstep == 0 {
            return Err("empty SCF iteration range".into());
        }
        let grid = self.basis.density_grid()?;
        let mut potential = self.v_of_rho(&rhoin)?;
        let ewld = self.ewald()?;
        let mut iterations: Vec<Energy> = Vec::new();
        let mut btype = Vec::new();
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
                let state = self.bands(evc, &vrs, ethr, rotate && first, rotate, &btype)?;
                btype = self.band_types(&state.wg)?;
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
            let mut vnew = Vec::new();
            let descf = if let Some(next) = mixed.next {
                rhoin = Density {
                    of_r: grid.rho_g2r_1spin(&next.of_g)?,
                    of_g: next.of_g,
                };
                potential = self.v_of_rho(&rhoin)?;
                self.delta_escf(&rhoin.of_r, &state.rho.of_r, &potential.v)
            } else {
                let output = self.v_of_rho(&state.rho)?;
                vnew = output
                    .v
                    .iter()
                    .zip(&potential.v)
                    .map(|(a, b)| a - b)
                    .collect();
                potential = output;
                0.
            };
            let eband = state.eband;
            let Potential { etxc, ehart, .. } = potential;
            let etot = eband + etxc + ewld + ehart + deband + state.demet + descf;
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
            if converged && state.solver.notcnv != 0 {
                return Err("SCF stopped with unconverged occupied bands".into());
            }
            if converged || iterations.len() == control.electron_maxstep {
                return Ok(ScfResult {
                    state,
                    potential,
                    vnew,
                    iterations,
                    converged,
                });
            }
            evc = state.evc;
        }
    }
}
