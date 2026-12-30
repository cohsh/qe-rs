//! Periodic scalar NC calculations with one species and complex k points.
//! PW/src/wfcinit.f90, Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
//! PW/src/setup.f90, Copyright (C) 2001-2020 Quantum ESPRESSO group.
//! PW/src/{usnldiag,sum_band}.f90, Copyright (C) 2001-2024 Quantum ESPRESSO
//! Foundation. PW/src/c_bands.f90, Copyright (C) 2001-2024 Quantum ESPRESSO
//! group. PW/src/setlocal.f90, Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! The diagnostic accepts unrotated columns. Standard-input calculations
//! use random starting orbitals, rotated with the initial Hamiltonian.

use super::davidson::{DavidsonOutput, cegterg};
use super::fft_scalar_FFTW::storage;
use super::gk_sort::{cartesian_column, k_plus_g_squared};
use super::hamiltonian::{LocalHamiltonian, PlaneWaveBasis};
use super::klist::KlistState;
use super::nonlocal::{AtomicProjectors, Projectors, dimension, product, s_psi, struc_fact};
use super::random_numbers::RandomNumbers;
use super::vloc_mod::LocalTable;
use super::{BandGrid, FftDimensions, PwKernelError, iweights};
use crate::cell::volume;
use crate::constants::{eps8, tpi};
use crate::fortran::{Complex64 as Z, FArray};
use crate::lattice::recips;
use crate::precision::complex_sum;
use crate::precision::{complex_product, scale_parts};
use std::path::Path;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const CUBIC: [[f64; 3]; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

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
        let mut klist = KlistState::new(1, FArray::from_vec([3, 1], [1, 1], xk.to_vec())?);
        klist.wk = Some(FArray::from_vec([1], [1], vec![1.])?);
        Crystal {
            input_dft: "PZ".into(),
            alat,
            at: CUBIC,
            tau: vec![tau],
            gcutm,
            gcutw,
        }
        .setup(
            upf,
            klist,
            None,
            Some((
                FftDimensions {
                    nr1: nr,
                    nr2: nr,
                    nr3: nr,
                },
                ngm,
            )),
        )
    }
}

/// Primitive vectors and Cartesian positions in units of alat.
#[derive(PartialEq)]
pub struct Crystal {
    pub input_dft: String,
    pub alat: f64,
    pub at: [[f64; 3]; 3],
    pub tau: Vec<[f64; 3]>,
    pub gcutm: f64,
    pub gcutw: f64,
}

impl Crystal {
    pub(super) fn setup(
        self,
        upf: &Path,
        mut klist: KlistState,
        mut symmetry: Option<super::symm_base::Symmetry>,
        grid: Option<(FftDimensions, i32)>,
    ) -> Result<StationaryIons> {
        if !matches!(self.input_dft.as_str(), "PZ" | "PBE") {
            return Err("supported input_dft values are PZ and PBE".into());
        }
        let mut settings = crate::xc::dft_setting_routines::XcSettings::new();
        settings.xclib_set_dft_from_name(self.input_dft.as_bytes())?;
        settings.xclib_set_auxiliary_flags(false)?;
        let omega = volume(self.alat, self.at).omega;
        if !omega.is_finite()
            || omega <= 0.
            || self.tau.is_empty()
            || self.tau.iter().flatten().any(|x| !x.is_finite())
            || self.gcutm < 4. * self.gcutw
        {
            return Err("invalid cell, positions or cutoffs".into());
        }
        let tpiba = tpi / self.alat;
        let tpiba2 = tpiba * tpiba;
        let bg = recips(self.at[0], self.at[1], self.at[2]);
        let lattice = |a: [[f64; 3]; 3]| FArray::from_vec([3, 3], [1, 1], a.concat());
        let positions = FArray::from_vec([3, self.tau.len()], [1, 1], self.tau.concat())?;
        super::geometry::check_atoms(dimension(self.tau.len())?, &positions, &bg)?;
        let wk = klist.wk.as_mut().ok_or("missing weights")?;
        let weights = wk.defined_prefix_mut(usize::try_from(klist.nks)?)?;
        let one = weights.iter().sum::<f64>();
        if !one.is_finite() || one <= 0. || weights.iter().any(|&x| x < 0.) {
            return Err("invalid k weights".into());
        }
        for w in weights {
            *w = (*w / one) * 2.;
        }
        let at = lattice(self.at)?;
        let reciprocal = lattice(bg)?;
        let basis = match grid {
            Some((dims, ngm)) => {
                PlaneWaveBasis::new(&at, &reciprocal, self.gcutm, self.gcutw, dims, ngm, klist)?
            }
            None => PlaneWaveBasis::automatic(&at, &reciprocal, self.gcutm, self.gcutw, klist)?,
        };
        if basis.gstart() != 2 || basis.npwx() < 1 {
            return Err("missing G=0 or empty basis".into());
        }
        if let Some(sym) = &mut symmetry {
            sym.sym_rho_init(&basis)?;
        }
        let lda = basis.npwx() as usize;
        let atom = AtomicProjectors::from_upf(upf, (self.gcutw * tpiba2).sqrt(), omega)?;
        let zv = atom.upf.zp.ok_or("missing valence")?;
        let nelec = self.tau.iter().fold(0., |sum, _| sum + zv);
        if atom.upf.nlcc != Some(false)
            || !nelec.is_finite()
            || nelec <= 0.
            || nelec % 2. != 0.
            || nelec > 2. * lda as f64
        {
            return Err("expected an even neutral valence without core corrections".into());
        }
        let mut strf = vec![Z::default(); basis.gg().len()];
        let mut phases = Vec::new();
        for &tau in &self.tau {
            let site = struc_fact(tau, &bg, basis.mill())?;
            for (s, &z) in strf.iter_mut().zip(&site.strf) {
                *s = complex_sum(*s, z);
            }
            phases.push(site);
        }
        let local = LocalTable::new(&atom, (self.gcutm * tpiba2).sqrt(), omega)?;
        let (vltot, v_of_0, vloc) = setlocal(&basis, &local, tpiba2, &strf)?;
        let list = basis.klist();
        let nh = atom.indv.len();
        let nkb = product(nh, self.tau.len())?;
        let igk_k = list
            .igk_k
            .as_ref()
            .ok_or("missing G indices")?
            .as_defined_slice()?;
        let mut points = Vec::new();
        for ik in 1..=list.nks {
            let h = basis.at_k(ik, tpiba2)?;
            let npw = h.g2kin().len();
            let start = (ik as usize - 1) * lda;
            let igk = &igk_k[start..start + npw];
            let xk = cartesian_column(&list.xk, ik)?;
            let mut vkb = Vec::with_capacity(product(nkb, lda)?);
            for (phase, &tau) in phases.iter().zip(&self.tau) {
                let ctx = super::uspp_init::ProjectorContext {
                    atom: &atom,
                    npwx: lda,
                    g: basis.g(),
                    phases: phase,
                    tau,
                    tpiba,
                };
                vkb.extend(super::uspp_init::init_us_2(igk, xk, ctx)?);
            }
            let projectors = Projectors {
                nkb,
                vkb,
                deeq: super::dfunct::newd_nous(&atom),
            };
            let (h_diag, s_diag) = usnldiag(&h, &projectors, v_of_0, lda, nh)?;
            points.push(KPoint {
                projectors,
                h_diag,
                s_diag,
            });
        }
        Ok(StationaryIons {
            cell: self,
            pseudo: upf.canonicalize()?,
            symmetry,
            dft: settings.params,
            bg,
            basis,
            omega,
            tpiba2,
            nelec,
            zv,
            atom,
            points,
            strf,
            vltot,
            vloc,
            v_of_0,
        })
    }
}

pub struct KPoint {
    pub projectors: Projectors,
    pub h_diag: Vec<f64>,
    pub s_diag: Vec<f64>,
}

pub struct StationaryIons {
    pub cell: Crystal,
    pseudo: std::path::PathBuf,
    pub(super) symmetry: Option<super::symm_base::Symmetry>,
    pub(super) dft: crate::xc::dft_setting_params::DftSettingParams,
    pub bg: [[f64; 3]; 3],
    pub basis: PlaneWaveBasis,
    pub omega: f64,
    pub tpiba2: f64,
    pub nelec: f64,
    pub zv: f64,
    pub(super) atom: AtomicProjectors,
    pub points: Vec<KPoint>,
    pub(super) strf: Vec<Z>,
    pub vltot: Vec<f64>,
    pub(super) vloc: Vec<f64>,
    pub v_of_0: f64,
}

fn setlocal(
    basis: &PlaneWaveBasis,
    local: &LocalTable,
    tpiba2: f64,
    strf: &[Z],
) -> Result<(Vec<f64>, f64, Vec<f64>)> {
    let vloc = local.vloc_of_g(basis.gg(), tpiba2)?;
    let mut aux = strf.to_vec();
    for (a, &v) in aux.iter_mut().zip(&vloc) {
        *a = scale_parts(*a, v);
    }
    let v_of_0 = if basis.gg()[0] < eps8 { aux[0].re } else { 0. };
    Ok((basis.density_grid()?.rho_g2r_1spin(&aux)?, v_of_0, vloc))
}

fn usnldiag(
    h: &LocalHamiltonian<'_>,
    p: &Projectors,
    v_of_0: f64,
    lda: usize,
    nh: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let npw = h.g2kin().len();
    storage(p.vkb.len(), product(lda, p.nkb)?)?;
    storage(p.deeq.len(), product(nh, nh)?)?;
    let mut h_diag: Vec<_> = h.g2kin().iter().map(|&g| g + v_of_0).collect();
    usnldiag_k(&mut h_diag, p, lda, nh);
    Ok((h_diag, vec![1.; npw]))
}

fn usnldiag_k(h_diag: &mut [f64], p: &Projectors, lda: usize, nh: usize) {
    if nh == 0 {
        return;
    }
    for offset in (0..p.nkb).step_by(nh) {
        for (ig, d) in h_diag.iter_mut().enumerate() {
            for ih in 0..nh {
                for jh in 0..nh {
                    let ar = complex_product(
                        p.vkb[ig + (offset + ih) * lda],
                        p.vkb[ig + (offset + jh) * lda].conj(),
                    )
                    .re;
                    *d += p.deeq[ih + jh * nh] * ar;
                }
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
    /// Random starting columns in Fortran (npwx,nbnd,nks) order.
    pub fn init_wfc(&self, nbnd: usize) -> Result<Vec<Z>> {
        let mut random = RandomNumbers::default();
        let list = self.basis.klist();
        let lda = self.basis.npwx() as usize;
        let mut psi = vec![Z::default(); product(product(lda, nbnd)?, self.points.len())?];
        let indices = list.igk_k.as_ref().ok_or("missing igk_k")?;
        for ik in 1..=list.nks {
            let k = cartesian_column(&list.xk, ik)?;
            let npw = self.points[ik as usize - 1].h_diag.len();
            for ibnd in 0..nbnd {
                let start = lda * (ibnd + nbnd * (ik as usize - 1));
                for ig in 0..npw {
                    let rr1 = random.randy(None);
                    let rr2 = random.randy(None);
                    let rr1 = rr1
                        / (k_plus_g_squared::<false>(&k, self.basis.g(), || {
                            indices.get([ig as i32 + 1, ik]).copied()
                        })? + 1.);
                    let arg = tpi * rr2;
                    psi[start + ig] = Z {
                        re: rr1 * arg.cos(),
                        im: rr1 * arg.sin(),
                    };
                }
            }
        }
        Ok(psi)
    }

    pub fn apply(&self, vrs: &[f64], psi: &[Z]) -> Result<Vec<Z>> {
        self.apply_at(1, vrs, psi)
    }

    pub fn apply_at(&self, ik: i32, vrs: &[f64], psi: &[Z]) -> Result<Vec<Z>> {
        let h = self.basis.at_k(ik, self.tpiba2)?;
        let mut out = vec![Z::default(); psi.len()];
        let lda = self.basis.npwx() as usize;
        self.action(
            &self.points[ik as usize - 1],
            &h,
            vrs,
            lda,
            psi.len() / lda,
            psi,
            &mut out,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn action(
        &self,
        point: &KPoint,
        h: &LocalHamiltonian<'_>,
        vrs: &[f64],
        lda: usize,
        m: usize,
        psi: &[Z],
        out: &mut [Z],
    ) -> std::result::Result<(), PwKernelError> {
        h.h_psi(lda, m, psi, vrs, out)?;
        point
            .projectors
            .add_sites(lda, h.g2kin().len(), m, psi, out, self.atom.indv.len())?;
        Ok(())
    }

    pub fn fixed(&self, evc: Vec<Z>, vrs: &[f64], ethr: f64) -> Result<ElectronicState> {
        self.bands(evc, vrs, ethr, false, false)
    }

    /// PW/src/non_scf.f90, Copyright (C) 2001-2013 Quantum ESPRESSO group.
    /// Transfer the converged density in memory for a second k-point list.
    /// No persisted restart or occupation search is performed in bands mode.
    pub fn non_scf(
        &self,
        source: &StationaryIons,
        scf: &super::self_consistency::ScfResult,
        nbnd: usize,
        ethr: f64,
    ) -> Result<DavidsonOutput> {
        if !scf.converged
            || self.cell != source.cell
            || self.pseudo != source.pseudo
            || self.basis.mill().as_defined_slice()? != source.basis.mill().as_defined_slice()?
        {
            return Err(
                "bands require a converged state on the same lattice, species and density basis"
                    .into(),
            );
        }
        let field = self.v_of_rho(&scf.state.rho)?;
        self.c_bands_nscf(nbnd, &self.set_vrs(&field.v)?, ethr)
    }

    fn c_bands_nscf(&self, nbnd: usize, vrs: &[f64], ethr: f64) -> Result<DavidsonOutput> {
        if nbnd == 0
            || self
                .points
                .iter()
                .any(|point| nbnd > point.h_diag.len() / 2)
        {
            return Err("unsupported number of bands for this basis".into());
        }
        let mut evc = self.init_wfc(nbnd)?;
        self.solve_columns(&mut evc, vrs, ethr, true, false)
    }

    fn solve_columns(
        &self,
        evc: &mut [Z],
        vrs: &[f64],
        ethr: f64,
        rotate: bool,
        lscf: bool,
    ) -> Result<DavidsonOutput> {
        let lda = self.basis.npwx() as usize;
        let nks = self.points.len();
        let nbnd = evc.len() / lda / nks;
        if !ethr.is_finite()
            || ethr <= 0.
            || nbnd < (self.nelec / 2.) as usize
            || self.points.iter().any(|p| nbnd > p.h_diag.len() / 2)
            || evc.len() != lda * nbnd * nks
            || evc.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
            || vrs.iter().any(|v| !v.is_finite())
        {
            return Err("invalid initial subspace, scalar potential or threshold".into());
        }
        let mut solver = DavidsonOutput {
            e: Vec::with_capacity(nbnd * nks),
            notcnv: 0,
            dav_iter: 0,
            nhpsi: 0,
        };
        for (i, columns) in evc.chunks_exact_mut(lda * nbnd).enumerate() {
            let ik = dimension(i + 1)?;
            let h = self.basis.at_k(ik, self.tpiba2)?;
            let n = h.g2kin().len();
            if rotate {
                self.rotate_wfc(ik, n, nbnd, columns, vrs)?;
            }
            let out =
                self.diag_bands_k(&self.points[i], &h, vrs, nbnd, columns, ethr, rotate, lscf)?;
            solver.notcnv += out.notcnv;
            solver.e.extend(out.e);
            solver.dav_iter += out.dav_iter;
            solver.nhpsi += out.nhpsi;
        }
        Ok(solver)
    }

    pub(super) fn bands(
        &self,
        mut evc: Vec<Z>,
        vrs: &[f64],
        ethr: f64,
        rotate: bool,
        lscf: bool,
    ) -> Result<ElectronicState> {
        let solver = self.solve_columns(&mut evc, vrs, ethr, rotate, lscf)?;
        let lda = self.basis.npwx() as usize;
        let nks = self.points.len();
        let nbnd = solver.e.len() / nks;
        let mut hpsi = vec![Z::default(); evc.len()];
        let mut spsi = vec![Z::default(); evc.len()];
        for (i, columns) in evc.chunks_exact(lda * nbnd).enumerate() {
            let h = self.basis.at_k(dimension(i + 1)?, self.tpiba2)?;
            let n = h.g2kin().len();
            let range = i * lda * nbnd..(i + 1) * lda * nbnd;
            self.action(
                &self.points[i],
                &h,
                vrs,
                lda,
                nbnd,
                columns,
                &mut hpsi[range.clone()],
            )?;
            s_psi(lda, n, nbnd, columns, &mut spsi[range])?;
        }
        let et = FArray::from_vec([nbnd, nks], [1, 1], solver.e.clone())?;
        let isk = FArray::from_vec([nks], [1], vec![1; nks])?;
        let bands = BandGrid {
            et: &et,
            nbnd: dimension(nbnd)?,
            nks: dimension(nks)?,
            wk: self.basis.klist().wk.as_ref().ok_or("missing k weight")?,
            is: 0,
            isk: &isk,
        };
        let mut weights = FArray::uninitialized([nbnd, nks], [1, 1])?;
        let mut ef = 0.;
        iweights(&bands, self.nelec, false, &mut ef, &mut weights)?;
        let wg = weights.as_defined_slice()?.to_vec();
        let eband = e_band(&wg, &solver.e);
        let rho = self.sum_band_k(&evc, &wg, nbnd)?;
        let charge = self.omega * rho.of_g[0].re;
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

    fn rotate_wfc(
        &self,
        ik: i32,
        npw: usize,
        nbnd: usize,
        psi: &mut [Z],
        vrs: &[f64],
    ) -> Result<()> {
        let aux = self.apply_at(ik, vrs, psi)?;
        super::davidson::rotate_wfc_k(self.basis.npwx() as usize, npw, nbnd, psi, &aux)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn diag_bands_k(
        &self,
        point: &KPoint,
        h: &LocalHamiltonian<'_>,
        vrs: &[f64],
        nbnd: usize,
        evc: &mut [Z],
        ethr: f64,
        lrot: bool,
        lscf: bool,
    ) -> Result<DavidsonOutput> {
        let n = h.g2kin().len();
        let btype = vec![1; nbnd];
        for ntry in 1..=6 {
            let out = cegterg(
                |lda, m, psi, out| self.action(point, h, vrs, lda, m, psi, out),
                n,
                self.basis.npwx() as usize,
                nbnd,
                2 * nbnd,
                evc,
                ethr,
                &btype,
                lrot,
                &point.h_diag,
            )?;
            if test_exit_cond(lscf, ntry, out.notcnv) {
                if !lscf && out.notcnv > 0 {
                    break;
                }
                return Ok(out);
            }
        }
        Err("Davidson did not converge".into())
    }

    fn sum_band_k(&self, evc: &[Z], wg: &[f64], nbnd: usize) -> Result<Density> {
        let mut rho = vec![0.; self.basis.nnr()];
        let mut psic = vec![Z::default(); rho.len()];
        let lda = self.basis.npwx() as usize;
        for (i, weights) in wg.chunks_exact(nbnd).enumerate() {
            let h = self.basis.at_k(dimension(i + 1)?, self.tpiba2)?;
            let offset = lda * nbnd * i;
            for (column, &weight) in evc[offset..].chunks_exact(lda).zip(weights) {
                h.wave().wave_g2r(&column[..h.g2kin().len()], &mut psic)?;
                get_rho_k(&mut rho, weight / self.omega, &psic);
            }
        }
        let grid = self.basis.density_grid()?;
        let mut of_g = grid.rho_r2g_1spin(&rho)?;
        if let Some(sym) = &self.symmetry {
            sym.sym_rho(&mut of_g)?;
        }
        let of_r = grid.rho_g2r_1spin(&of_g)?;
        Ok(Density { of_r, of_g })
    }
}

/// Ordinary PW band retry rule. A provisional density may be mixed during
/// SCF. The final state still requires convergence of every occupied band.
fn test_exit_cond(lscf: bool, ntry: usize, notconv: usize) -> bool {
    !(ntry <= 5 && ((!lscf && notconv > 0) || (lscf && notconv > 5)))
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
