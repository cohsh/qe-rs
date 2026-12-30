//! One atom, one complex k point, one scalar spin channel and NC projectors.
//! PW/src/{usnldiag,sum_band}.f90, Copyright (C) 2001-2024 Quantum ESPRESSO
//! Foundation. PW/src/c_bands.f90, Copyright (C) 2001-2024 Quantum ESPRESSO
//! group. PW/src/setlocal.f90, Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! The caller supplies the initial subspace. No prior Rayleigh-Ritz rotation
//! is assumed. The fixed calculation uses the bare local ionic potential
//! unless an additional scalar field in Ry is supplied.

use super::davidson::{DavidsonOutput, cegterg};
use super::fft_scalar_FFTW::storage;
use super::hamiltonian::{LocalHamiltonian, PlaneWaveBasis};
use super::klist::KlistState;
use super::nonlocal::{AtomicProjectors, Projectors, dimension, product, s_psi, struc_fact};
use super::vloc_mod::LocalTable;
use super::{BandGrid, FftDimensions, PwKernelError, iweights};
use crate::constants::{eps8, tpi};
use crate::fortran::{Complex64 as Z, FArray};
use crate::precision::{complex_product, scale_parts};
use std::path::Path;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(super) const CUBIC: [[f64; 3]; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

/// Independent inputs for a cubic cell. Cutoffs are in units of (2π/alat)².
/// ngm is the expected size of the complete reciprocal sphere.
#[derive(Clone, Copy)]
pub struct CubicCell {
    pub alat: f64,
    pub nr: i32,
    pub ngm: i32,
    pub gcutm: f64,
    pub gcutw: f64,
    pub tau: [f64; 3],
    pub xk: [f64; 3],
}

impl CubicCell {
    /// Small diagnostic grid. No convergence with respect to cutoff is implied.
    pub fn diagnostic() -> Self {
        Self {
            alat: 8.,
            nr: 8,
            ngm: 179,
            gcutm: 12.5,
            gcutw: 3.125,
            tau: [0.; 3],
            xk: [0.25, 0.125, 0.0625],
        }
    }

    pub fn prepare(self, upf: &Path) -> Result<StationaryIons> {
        let Self {
            alat,
            nr,
            ngm,
            gcutm,
            gcutw,
            tau,
            xk,
        } = self;
        if !alat.is_finite()
            || alat <= 0.
            || nr <= 0
            || !(nr as usize).is_power_of_two()
            || gcutm < 4. * gcutw
            || gcutm >= (0.5 * f64::from(nr)).powi(2)
            || xk.iter().chain(&tau).any(|v| !v.is_finite())
            || xk.iter().any(|v| v.abs() > 0.5)
        {
            return Err("invalid cell or insufficient density grid".into());
        }
        let omega = alat * alat * alat;
        let tpiba = tpi / alat;
        let tpiba2 = tpiba * tpiba;
        let at = FArray::from_vec([3, 3], [1, 1], CUBIC.concat())?;
        let mut klist = KlistState::new(1, FArray::from_vec([3, 1], [1, 1], xk.to_vec())?);
        klist.wk = Some(FArray::from_vec([1], [1], vec![2.])?);
        let basis = PlaneWaveBasis::new(
            &at,
            &at,
            gcutm,
            gcutw,
            FftDimensions {
                nr1: nr,
                nr2: nr,
                nr3: nr,
            },
            ngm,
            klist,
        )?;
        if basis.gstart() != 2 || basis.npwx() < 1 {
            return Err("missing G=0 or empty basis".into());
        }
        let npw = basis.npwx() as usize;
        let atom = AtomicProjectors::from_upf(upf, (gcutw * tpiba2).sqrt(), omega)?;
        let nelec = atom.upf.zp.ok_or("missing valence")?;
        if atom.upf.nlcc != Some(false)
            || nelec <= 0.
            || !nelec.is_finite()
            || nelec % 2. != 0.
            || nelec > 2. * npw as f64
        {
            return Err("expected an even neutral valence without core corrections".into());
        }
        let igk = basis
            .klist()
            .igk_k
            .as_ref()
            .ok_or("missing G indices")?
            .as_defined_slice()?;
        let phases = struc_fact(tau, &CUBIC, basis.mill())?;
        let projectors = atom.at_k(npw, igk, xk, basis.g(), &phases, tau, tpiba)?;
        let strf = phases.strf;
        let local = LocalTable::new(&atom, (gcutm * tpiba2).sqrt(), omega)?;
        let (vltot, v_of_0) = setlocal(&basis, &local, tpiba2, &strf)?;
        let h = basis.at_k(1, tpiba2)?;
        let (h_diag, s_diag) = usnldiag(&h, &projectors, v_of_0)?;
        Ok(StationaryIons {
            cell: self,
            basis,
            omega,
            tpiba2,
            nelec,
            projectors,
            strf,
            vltot,
            v_of_0,
            h_diag,
            s_diag,
        })
    }
}

pub struct StationaryIons {
    pub cell: CubicCell,
    pub basis: PlaneWaveBasis,
    pub omega: f64,
    pub tpiba2: f64,
    pub nelec: f64,
    pub projectors: Projectors,
    pub(super) strf: Vec<Z>,
    pub vltot: Vec<f64>,
    pub v_of_0: f64,
    pub h_diag: Vec<f64>,
    pub s_diag: Vec<f64>,
}

fn setlocal(
    basis: &PlaneWaveBasis,
    local: &LocalTable,
    tpiba2: f64,
    strf: &[Z],
) -> Result<(Vec<f64>, f64)> {
    let vloc = local.vloc_of_g(basis.gg(), tpiba2)?;
    let mut aux = strf.to_vec();
    for (a, v) in aux.iter_mut().zip(vloc) {
        *a = scale_parts(*a, v);
    }
    let v_of_0 = if basis.gg()[0] < eps8 { aux[0].re } else { 0. };
    Ok((basis.density_grid()?.rho_g2r_1spin(&aux)?, v_of_0))
}

fn usnldiag(h: &LocalHamiltonian<'_>, p: &Projectors, v_of_0: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    let npw = h.g2kin().len();
    storage(p.vkb.len(), product(npw, p.nkb)?)?;
    storage(p.deeq.len(), product(p.nkb, p.nkb)?)?;
    let mut h_diag: Vec<_> = h.g2kin().iter().map(|&g| g + v_of_0).collect();
    usnldiag_k(&mut h_diag, p);
    Ok((h_diag, vec![1.; npw]))
}

fn usnldiag_k(h_diag: &mut [f64], p: &Projectors) {
    let npw = h_diag.len();
    for (ig, d) in h_diag.iter_mut().enumerate() {
        for ih in 0..p.nkb {
            for jh in 0..p.nkb {
                let ar = complex_product(p.vkb[ig + ih * npw], p.vkb[ig + jh * npw].conj()).re;
                *d += p.deeq[ih + jh * p.nkb] * ar;
            }
        }
    }
}

pub struct Density {
    pub of_r: Vec<f64>,
    pub of_g: Vec<Z>,
}

pub struct ElectronicState {
    pub solver: DavidsonOutput,
    pub evc: Vec<Z>,
    pub hpsi: Vec<Z>,
    pub spsi: Vec<Z>,
    pub wg: Vec<f64>,
    pub ef: f64,
    pub eband: f64,
    pub rho: Density,
    pub charge: f64,
}

impl StationaryIons {
    /// Full kinetic, local and separable nonlocal action for contiguous bands.
    pub fn apply(&self, vrs: &[f64], psi: &[Z]) -> Result<Vec<Z>> {
        let h = self.basis.at_k(1, self.tpiba2)?;
        let n = h.g2kin().len();
        let mut out = vec![Z::default(); psi.len()];
        self.action(&h, vrs, n, psi.len() / n, psi, &mut out)?;
        Ok(out)
    }

    fn action(
        &self,
        h: &LocalHamiltonian<'_>,
        vrs: &[f64],
        lda: usize,
        m: usize,
        psi: &[Z],
        out: &mut [Z],
    ) -> std::result::Result<(), PwKernelError> {
        h.h_psi(lda, m, psi, vrs, out)?;
        self.projectors
            .add_hpsi(lda, h.g2kin().len(), m, psi, out)?;
        Ok(())
    }

    /// Solve a single fixed Hamiltonian. The supplied columns are not
    /// pre-rotated. Return a failure if any eigenvalue remains unconverged.
    pub fn fixed(&self, mut evc: Vec<Z>, vrs: &[f64], ethr: f64) -> Result<ElectronicState> {
        let h = self.basis.at_k(1, self.tpiba2)?;
        let n = h.g2kin().len();
        let nbnd = evc.len() / n;
        if !ethr.is_finite()
            || ethr <= 0.
            || nbnd < (self.nelec / 2.) as usize
            || nbnd > n / 2
            || evc.len() != n * nbnd
            || evc.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
            || vrs.iter().any(|v| !v.is_finite())
        {
            return Err("invalid initial subspace, scalar potential or threshold".into());
        }
        let solver = self.diag_bands_k(&h, vrs, nbnd, &mut evc, ethr)?;
        let et = FArray::from_vec([nbnd, 1], [1, 1], solver.e.clone())?;
        let isk = FArray::from_vec([1], [1], vec![1])?;
        let bands = BandGrid {
            et: &et,
            nbnd: dimension(nbnd)?,
            nks: 1,
            wk: self.basis.klist().wk.as_ref().ok_or("missing k weight")?,
            is: 0,
            isk: &isk,
        };
        let mut weights = FArray::uninitialized([nbnd, 1], [1, 1])?;
        let mut ef = 0.;
        iweights(&bands, self.nelec, false, &mut ef, &mut weights)?;
        let wg = weights.as_defined_slice()?.to_vec();
        let eband = e_band(&wg, &solver.e);
        let rho = self.sum_band_k(&h, &evc, &wg)?;
        let charge = self.omega * rho.of_g[0].re;
        let hpsi = self.apply(vrs, &evc)?;
        let mut spsi = vec![Z::default(); evc.len()];
        s_psi(n, n, nbnd, &evc, &mut spsi)?;
        if !eband.is_finite() || !charge.is_finite() {
            return Err("nonfinite electronic state".into());
        }
        Ok(ElectronicState {
            solver,
            evc,
            hpsi,
            spsi,
            wg,
            ef,
            eband,
            rho,
            charge,
        })
    }

    fn diag_bands_k(
        &self,
        h: &LocalHamiltonian<'_>,
        vrs: &[f64],
        nbnd: usize,
        evc: &mut [Z],
        ethr: f64,
    ) -> Result<DavidsonOutput> {
        let n = h.g2kin().len();
        let btype = vec![1; nbnd];
        for _ in 0..6 {
            let out = cegterg(
                |lda, m, psi, out| self.action(h, vrs, lda, m, psi, out),
                n,
                n,
                nbnd,
                2 * nbnd,
                evc,
                ethr,
                &btype,
                false,
                &self.h_diag,
            )?;
            if out.notcnv == 0 {
                return Ok(out);
            }
        }
        Err("Davidson did not converge".into())
    }

    fn sum_band_k(&self, h: &LocalHamiltonian<'_>, evc: &[Z], wg: &[f64]) -> Result<Density> {
        let mut rho = vec![0.; self.basis.nnr()];
        let mut psic = vec![Z::default(); rho.len()];
        for (column, &weight) in evc.chunks_exact(h.g2kin().len()).zip(wg) {
            h.wave().wave_g2r(column, &mut psic)?;
            get_rho_k(&mut rho, weight / self.omega, &psic);
        }
        let grid = self.basis.density_grid()?;
        let of_g = grid.rho_r2g_1spin(&rho)?;
        let of_r = grid.rho_g2r_1spin(&of_g)?;
        Ok(Density { of_r, of_g })
    }
}

fn get_rho_k(rho_loc: &mut [f64], w1_loc: f64, psic_loc: &[Z]) {
    for (rho, z) in rho_loc.iter_mut().zip(psic_loc) {
        *rho += w1_loc * (z.re * z.re + z.im * z.im);
    }
}

fn e_band(wg: &[f64], et: &[f64]) -> f64 {
    let mut e = 0.;
    for (&w, &energy) in wg.iter().zip(et) {
        e += w * energy;
    }
    e
}
