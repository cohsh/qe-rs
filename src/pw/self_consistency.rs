//! Restricted serial SCF with PZ LDA or native PBE.
//! PW/src/{electrons,v_of_rho}.f90, Copyright (C) 2001-2025 Quantum ESPRESSO
//! group. PW/src/set_vrs.f90, Copyright (C) 2001-2024 Quantum ESPRESSO
//! Foundation. PW/src/ewald.f90, Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30 and 2026-12-31.

use super::compute_becsum::Becsum;
use super::electrons::{Density, ElectronicState, Result, StationaryIons, Subspace};
use super::fft_interpolate::fft_interpolate_real;
use super::fft_scalar_FFTW::storage;
use super::mix::Mixer;
use super::nonlocal::{dimension, product};
use super::paw_onecenter::PawPotential;
use super::paw_symmetry::PAW_symmetrize_ddd;
use crate::constants::{e2, fpi, tpi};
use crate::fortran::Complex64 as Z;
use crate::math::erfc;
use crate::precision::scale_parts;
use crate::xc::wrapper_lda::xc;

pub struct Potential {
    pub v: Vec<f64>,
    pub ehart: f64,
    pub etxc: f64,
    pub vtxc: f64,
    pub charge: f64,
    /// The one-center coefficients ddd_paw and the energy epaw of the PAW
    /// method for the occupations of the same density.
    pub paw: Option<PawPotential>,
}

/// What acts on the orbitals besides the kinetic energy: the local potential
/// and the nonlocal coefficients, which it screens in augmentation charges.
#[derive(Clone, Debug)]
pub struct EffectivePotential {
    /// Local potential in Ry on the grid of the orbitals, (nnrs,nspin).
    pub vrs: Vec<f64>,
    /// Coefficients in the blocks of all atoms, one group per spin channel.
    pub deeq: Vec<f64>,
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
    /// The local potential and the coefficients that belong to potential.
    pub effective: EffectivePotential,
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
        let count = product(n, self.nspin)?;
        storage(rho.len(), count)?;
        let [mut ex, mut ec] = std::array::from_fn(|_| vec![0.; n]);
        let [mut vx, mut vc] = std::array::from_fn(|_| vec![0.; count]);
        let mut params = self.dft.clone();
        let mut total = rho.to_vec();
        if let Some(core) = &self.core {
            for (v, c) in total.iter_mut().zip(&core.of_r) {
                *v += c;
            }
        }
        let spin = dimension(self.nspin)?;
        let defined = xc(
            &mut params,
            dimension(n)?,
            spin,
            spin,
            &total,
            &mut ex,
            &mut ec,
            &mut vx,
            &mut vc,
            None,
        )?;
        if !defined.native_evaluated
            || defined.assigned_potential_columns != self.nspin
            || defined.safe_zeta_zero_extension
        {
            return Err("undefined exchange-correlation density or potential".into());
        }
        let mut etxc = 0.;
        let mut vtxc = 0.;
        for ir in 0..n {
            vx[ir] = e2 * (vx[ir] + vc[ir]);
            etxc += e2 * (ex[ir] + ec[ir]) * total[ir];
            if let Some(core) = &self.core {
                total[ir] -= core.of_r[ir];
            }
            if self.nspin == 2 {
                vx[ir + n] = e2 * (vx[ir + n] + vc[ir + n]);
                vtxc += ((vx[ir] + vx[ir + n]) * total[ir] + (vx[ir] - vx[ir + n]) * total[ir + n])
                    * 0.5;
            } else {
                vtxc += vx[ir] * total[ir];
            }
        }
        etxc = self.omega * etxc / n as f64;
        vtxc = self.omega * vtxc / n as f64;
        if self.dft.isgradient {
            let computed;
            let coefficients = match rhog {
                Some(g) => g,
                None => {
                    computed = self.basis.density_grid()?.rho_r2g_Nspin(rho, self.nspin)?;
                    &computed
                }
            };
            self.gradcorr(&total, coefficients, &mut etxc, &mut vtxc, &mut vx)?;
        }
        Ok((vx, etxc, vtxc))
    }

    /// The potential of a density. With PAW the one-center potential of its
    /// occupations follows, as PAW_potential follows v_of_rho in the
    /// original. Its coefficients are not symmetrized here.
    pub fn v_of_rho(&self, rho: &Density) -> Result<Potential> {
        let (mut v, etxc, vtxc) = self.xc_field(&rho.of_r, Some(&rho.of_g))?;
        let ngm = self.basis.gg().len();
        storage(rho.of_g.len(), product(ngm, self.nspin)?)?;
        let (vh, ehart, charge) = self.v_h(&rho.of_g[..ngm])?;
        for channel in v.chunks_exact_mut(self.basis.nnr()) {
            for (a, b) in channel.iter_mut().zip(&vh) {
                *a += b;
            }
        }
        let paw = self.with_paw(|paw, atoms, _| paw.PAW_potential(atoms, &self.dft, &rho.bec))?;
        Ok(Potential {
            v,
            ehart,
            etxc,
            vtxc,
            charge,
            paw,
        })
    }

    /// Symmetrize the one-center coefficients of a potential, as
    /// electrons_scf and hinit1 do after PAW_potential.
    pub(super) fn symmetrize_ddd(&self, potential: &mut Potential) -> Result<()> {
        if let Some(one_center) = &mut potential.paw {
            self.with_paw(|_, atoms, symmetry| {
                PAW_symmetrize_ddd(atoms, symmetry, &mut one_center.d)
            })?;
        }
        Ok(())
    }

    /// The potential of the ions without the electrons.
    pub fn bare_potential(&self) -> Result<EffectivePotential> {
        self.effective(&vec![0.; product(self.vltot.len(), self.nspin)?], None)
    }

    /// Add the local potential of the ions to that of the electrons, on the
    /// grid of the orbitals, and screen the nonlocal coefficients as newd.
    pub fn set_vrs(&self, potential: &Potential) -> Result<EffectivePotential> {
        let ddd_paw = potential.paw.as_ref().map(|one_center| &one_center.d);
        self.effective(&potential.v, ddd_paw)
    }

    fn effective(&self, vr: &[f64], ddd_paw: Option<&Becsum>) -> Result<EffectivePotential> {
        storage(vr.len(), product(self.vltot.len(), self.nspin)?)?;
        let ions = self.vltot.iter().cycle();
        let mut vrs: Vec<f64> = ions.zip(vr).map(|(a, b)| a + b).collect();
        if self.basis.doublegrid() {
            let (dfftp, dffts) = (self.basis.density_grid()?, self.basis.smooth_grid()?);
            let mut smooth = Vec::new();
            for channel in vrs.chunks_exact(self.basis.nnr()) {
                smooth.extend(fft_interpolate_real(&dfftp, channel, &dffts)?);
            }
            vrs = smooth;
        }
        let deeq = self.newd(vr, ddd_paw)?;
        Ok(EffectivePotential { vrs, deeq })
    }

    /// Minus the integral of the density with the Hartree and xc potential,
    /// and minus the sum of the occupations with the one-center coefficients.
    fn delta_e(&self, rho: &Density, potential: &Potential) -> f64 {
        let delta_e = self.negative_integral(|i| rho.of_r[i], &potential.v);
        match &potential.paw {
            Some(one_center) => {
                let terms = one_center.d.values.iter().zip(&rho.bec.values);
                delta_e - terms.fold(0., |sum, (ddd_paw, bec)| sum + ddd_paw * bec)
            }
            None => delta_e,
        }
    }

    /// The same for the difference between the input and the output
    /// density of an iteration.
    fn delta_escf(&self, rhoin: &Density, rho: &Density, potential: &Potential) -> f64 {
        let delta_escf = self.negative_integral(|i| rhoin.of_r[i] - rho.of_r[i], &potential.v);
        match &potential.paw {
            Some(one_center) => {
                let bec = rhoin.bec.values.iter().zip(&rho.bec.values);
                let terms = one_center.d.values.iter().zip(bec);
                delta_escf
                    - terms.fold(0., |sum, (ddd_paw, (rhoin, rho))| {
                        sum + ddd_paw * (rhoin - rho)
                    })
            }
            None => delta_escf,
        }
    }

    fn negative_integral(&self, rho: impl Fn(usize) -> f64, v: &[f64]) -> f64 {
        let n = self.basis.nnr();
        let delta = if self.nspin == 2 {
            let mut sum = 0.;
            for ir in 0..n {
                let (r, m) = (rho(ir), rho(ir + n));
                sum = sum - (r + m) * v[ir] - (r - m) * v[ir + n];
            }
            0.5 * sum
        } else {
            -(0..n).fold(0., |s, i| s + rho(i) * v[i])
        };
        self.omega * delta / n as f64
    }

    pub fn compute_magnetization(&self, rho: &Density) -> Result<(f64, f64)> {
        if self.nspin != 2 {
            return Err("expected two collinear spin channels".into());
        }
        let n = self.basis.nnr();
        storage(rho.of_r.len(), product(n, 2)?)?;
        let (mut magtot, mut absmag) = (0., 0.);
        for &mag in &rho.of_r[n..] {
            magtot += mag;
            absmag += mag.abs();
        }
        Ok((
            magtot * self.omega / n as f64,
            absmag * self.omega / n as f64,
        ))
    }

    /// Diagnostic input with supplied columns and a uniform density.
    pub fn electrons_scf(&self, evc: Vec<Z>, control: ScfControl) -> Result<ScfResult> {
        if self.nspin != 1 {
            return Err("uniform diagnostic needs scalar density".into());
        }
        let of_r = vec![self.nelec / self.omega; self.basis.nnr()];
        let rhoin = Density {
            of_g: self.basis.density_grid()?.rho_r2g_1spin(&of_r)?,
            of_r,
            bec: Becsum::default(),
        };
        let potential = self.v_of_rho(&rhoin)?;
        self.iterate(
            evc,
            control,
            (rhoin, potential),
            Mixer::default(),
            Subspace::Diagonalize,
            Vec::new(),
        )
    }

    /// Atomic starting density and the starting columns of the input. With an
    /// exhausted iteration limit the returned orbitals describe the last
    /// output density.
    pub fn crystal_scf(&self, control: ScfControl, mixing_ndim: usize) -> Result<ScfResult> {
        // The noise of the PAW occupations precedes the starting orbitals
        // in the random sequence of the run.
        let mut random = self.random.clone();
        let rho = self.starting_density(&mut random)?;
        let potential = self.v_of_rho(&rho)?;
        let evc = self.wfcinit(self.nbnd, &self.set_vrs(&potential)?, &mut random)?;
        self.iterate(
            evc,
            control,
            (rho, potential),
            Mixer::new(mixing_ndim)?,
            Subspace::Retained,
            Vec::new(),
        )
    }

    /// The self-consistency from an input density with its potential, in
    /// which the first diagonalization runs.
    pub(super) fn iterate(
        &self,
        mut evc: Vec<Z>,
        control: ScfControl,
        (mut rhoin, mut potential): (Density, Potential),
        mut mixer: Mixer,
        start: Subspace,
        mut btype: Vec<i32>,
    ) -> Result<ScfResult> {
        if control.electron_maxstep == 0 {
            return Err("empty SCF iteration range".into());
        }
        let mut effective = self.set_vrs(&potential)?;
        let ewld = self.ewald()?;
        let mut iterations: Vec<Energy> = Vec::new();
        let lscf = start != Subspace::Diagonalize;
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
            let (state, deband, mixed) = loop {
                let tr2_min = if first { ethr * scale } else { 0. };
                let subspace = if first {
                    start
                } else if lscf && iterations.is_empty() {
                    Subspace::Retained
                } else {
                    Subspace::Diagonalize
                };
                let state = self.bands(evc, &effective, ethr, subspace, lscf, &btype)?;
                btype = self.band_types(&state.wg)?;
                let deband = self.delta_e(&state.rho, &potential);
                let mixed = mixer.mix_rho(
                    self,
                    &rhoin,
                    &state.rho,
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
                rhoin = next;
                potential = self.v_of_rho(&rhoin)?;
                self.symmetrize_ddd(&mut potential)?;
                self.delta_escf(&rhoin, &state.rho, &potential)
            } else {
                let mut output = self.v_of_rho(&state.rho)?;
                vnew = output
                    .v
                    .iter()
                    .zip(&potential.v)
                    .map(|(a, b)| a - b)
                    .collect();
                self.symmetrize_ddd(&mut output)?;
                potential = output;
                0.
            };
            effective = self.set_vrs(&potential)?;
            let eband = state.eband;
            let Potential { etxc, ehart, .. } = potential;
            let mut etot = eband + etxc + ewld + ehart + deband + state.demet + descf;
            if let Some(one_center) = &potential.paw {
                etot += one_center.energy;
            }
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
                    effective,
                    vnew,
                    iterations,
                    converged,
                });
            }
            evc = state.evc;
        }
    }
}
