//! Serial Sternheimer solver for scalar norm-conserving crystals, QE 7.6.
//! LR_Modules/{cgsolve_all,cg_psi}.f90, Copyright (C) 2001-2018 Quantum
//! ESPRESSO group. LR_Modules/ch_psi_all.f90, Copyright (C) 2001-2020 Quantum
//! ESPRESSO group. LR_Modules/orthogonalize.f90 and
//! LR_Modules/{setup_nbnd_occ,setup_alpha_pv}.f90, Copyright (C) 2001-2016
//! Quantum ESPRESSO group. LR_Modules/cft_wave.f90, Copyright (C) 2001-2024
//! Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Fixed and smeared occupations, one spin channel, one spinor component
//! and complex k points are translated. Tetrahedra, two chemical
//! potentials, the Gamma-only algorithm, ultrasoft and PAW terms, Hubbard
//! terms, noncollinear magnetism, task groups and MPI reductions are not
//! included. k-point arguments are zero-based, band and plane-wave counts
//! keep their Fortran meaning.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "Keep the original argument lists, indices and loop order"
)]

use super::response_operators::{ResponseBands, interleaved_dot};
use crate::blas::ZGEMM;
use crate::constants::{degspin, pi};
use crate::fortran::Complex64 as Z;
use crate::precision::{
    complex_difference, complex_product, complex_real_product, complex_sum, real_complex_product,
};
use crate::pw::cartesian_column;
use crate::pw::electrons::{Result, StationaryIons};
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::fft_wave::WaveMap;
use crate::pw::hamiltonian::LocalHamiltonian;
use crate::pw::nonlocal::{dimension, product, s_psi};
use crate::pw::read_namelists_module::Smearing;
use crate::pw::self_consistency::EffectivePotential;
use crate::smearing::{w0gauss, wgauss};

const ONE: Z = Z { re: 1.0, im: 0.0 };
const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// Rust owner for the ground-state module variables read by the response
/// routines: evc(npwx,nbnd,nks), et(nbnd,nks), the potential with vrs,
/// the Fermi energy ef in Ry, nbnd_occ and alpha_pv. Every point k is
/// followed by k+q in the list unless lgamma is set.
pub struct GroundState<'a> {
    pub ions: &'a StationaryIons,
    pub evc: &'a [Z],
    pub et: &'a [f64],
    pub potential: &'a EffectivePotential,
    pub ef: f64,
    pub lgamma: bool,
    pub nbnd: usize,
    pub nbnd_occ: Vec<usize>,
    pub alpha_pv: f64,
}

impl<'a> GroundState<'a> {
    pub fn new(
        ions: &'a StationaryIons,
        evc: &'a [Z],
        et: &'a [f64],
        potential: &'a EffectivePotential,
        ef: f64,
        lgamma: bool,
    ) -> Result<Self> {
        let nks = ions.points.len();
        if nks == 0 || et.is_empty() || et.len() % nks != 0 {
            return Err("expected the same number of bands at every k point".into());
        }
        if !lgamma && nks % 2 != 0 {
            return Err("expected pairs of k and k+q points".into());
        }
        let nbnd = et.len() / nks;
        let npwx = ions.basis.npwx() as usize;
        storage(evc.len(), product(product(npwx, nbnd)?, nks)?)?;
        let nbnd_occ = setup_nbnd_occ(ions, et, nbnd, ef)?;
        let alpha_pv = setup_alpha_pv(et, nbnd, &nbnd_occ, ions.smearing, ef);
        Ok(Self {
            ions,
            evc,
            et,
            potential,
            ef,
            lgamma,
            nbnd,
            nbnd_occ,
            alpha_pv,
        })
    }

    pub fn npwx(&self) -> usize {
        self.ions.basis.npwx() as usize
    }

    /// The number of k points of the response, without the points k+q.
    pub fn nksq(&self) -> usize {
        let nks = self.ions.points.len();
        if self.lgamma { nks } else { nks / 2 }
    }

    /// The position of the k point ik of the response in the whole list.
    pub fn ikks(&self, ik: usize) -> usize {
        if self.lgamma { ik } else { 2 * ik }
    }

    /// The position of its partner k+q.
    pub fn ikqs(&self, ik: usize) -> usize {
        if self.lgamma { ik } else { 2 * ik + 1 }
    }

    pub fn ngk(&self, ik: usize) -> usize {
        self.ions.points[ik].npw
    }

    pub fn evc_k(&self, ik: usize) -> &'a [Z] {
        let count = self.npwx() * self.nbnd;
        &self.evc[ik * count..(ik + 1) * count]
    }

    pub fn et_k(&self, ik: usize) -> &'a [f64] {
        &self.et[ik * self.nbnd..(ik + 1) * self.nbnd]
    }

    pub fn wk(&self, ik: usize) -> Result<f64> {
        let wk = self
            .ions
            .basis
            .klist()
            .wk
            .as_ref()
            .ok_or("missing k weights")?;
        Ok(*wk.get([dimension(ik + 1)?])?)
    }
}

/// Range above the Fermi energy, in units of the smearing width, of the
/// bands kept as occupied: beyond it w0gauss(x,ngauss) < small, the value
/// at three Gaussian sigma. setup_nbnd_occ and setup_alpha_pv discard the
/// same conduction bands.
fn occupied_range(ngauss: i32) -> f64 {
    let small: f64 = 6.9626525973374e-5;
    // Appropriate limit for gaussian broadening, used for all ngauss.
    let mut xmax = (-(pi.sqrt() * small).ln()).sqrt();
    if ngauss == -99 {
        // Appropriate limit for Fermi-Dirac.
        let fac = 1.0 / small.sqrt();
        xmax = 2.0 * (0.5 * (fac + (fac * fac - 4.0).sqrt())).ln();
    }
    xmax
}

/// Number of occupied bands at every k point. With smeared occupations it
/// is the last band below ef + xmax * degauss.
pub fn setup_nbnd_occ(
    ions: &StationaryIons,
    et: &[f64],
    nbnd: usize,
    ef: f64,
) -> Result<Vec<usize>> {
    if ions.nspin != 1 {
        return Err("setup_nbnd_occ: spin polarization is not ported for linear response".into());
    }
    let nks = ions.points.len();
    if let Some(Smearing { ngauss, degauss }) = ions.smearing {
        let target = ef + occupied_range(ngauss) * degauss;
        let nbnd_occ = bands_below(et, nbnd, target);
        for ik in 0..nks {
            if nbnd_occ[ik] == nbnd {
                let xk = cartesian_column(&ions.basis.klist().xk, dimension(ik + 1)?)?;
                eprintln!(
                    "     \nPossibly too few bands at point {:4}{:10.5}{:10.5}{:10.5}",
                    ik + 1,
                    xk[0],
                    xk[1],
                    xk[2]
                );
            }
        }
        return Ok(nbnd_occ);
    }
    // nint(nelec) / degspin is a real quotient truncated by the assignment.
    let occupied = (ions.nelec.round() / degspin) as usize;
    if occupied == 0 || occupied > nbnd {
        return Err("setup_nbnd_occ: inconsistent number of occupied bands".into());
    }
    Ok(vec![occupied; nks])
}

/// The last band of et(nbnd,nks) below the energy target at every k point,
/// zero when there is none.
fn bands_below(et: &[f64], nbnd: usize, target: f64) -> Vec<usize> {
    et.chunks_exact(nbnd)
        .map(|et| {
            let mut nbnd_occ = 0;
            for ibnd in 0..nbnd {
                if et[ibnd] < target {
                    nbnd_occ = ibnd + 1;
                }
            }
            nbnd_occ
        })
        .collect()
}

/// Shift of the valence projector, in Ry: the energy range of the bands
/// kept as occupied by smeared occupations, twice the valence band width
/// of an insulator.
pub fn setup_alpha_pv(
    et: &[f64],
    nbnd: usize,
    nbnd_occ: &[usize],
    smearing: Option<Smearing>,
    ef: f64,
) -> f64 {
    let mut emin = et[0];
    for ik in 0..nbnd_occ.len() {
        for ibnd in 0..nbnd {
            emin = emin.min(et[ibnd + ik * nbnd]);
        }
    }
    let alpha_pv = if let Some(Smearing { ngauss, degauss }) = smearing {
        let emax = ef + occupied_range(ngauss) * degauss;
        emax - emin
    } else {
        let mut emax = et[0];
        for ik in 0..nbnd_occ.len() {
            for ibnd in 0..nbnd_occ[ik] {
                emax = emax.max(et[ibnd + ik * nbnd]);
            }
        }
        2.0 * (emax - emin)
    };
    // Avoid zero value for alpha_pv.
    alpha_pv.max(1.0e-2)
}

/// Weights of the projection of dvpsi on the bands at k+q for a metal, Eq.
/// (75) of Baroni et al, Rev. Mod. Phys. 73, 515 (2001). For the band of
/// energy et_k at k it returns the occupation wg1 and the coefficients
/// wwg(nbnd) of the bands et_q at k+q. The first nbnd_occ(ikq) of them add
/// the shift alpha_pv of the linear system.
fn metallic_projection(
    ef: f64,
    et_k: f64,
    et_q: &[f64],
    occ_q: usize,
    alpha_pv: f64,
    degauss: f64,
    ngauss: i32,
) -> Result<(f64, Vec<f64>)> {
    let wg1 = wgauss((ef - et_k) / degauss, ngauss);
    let w0g = w0gauss((ef - et_k) / degauss, ngauss)? / degauss;
    let mut wwg = vec![0.0; et_q.len()];
    for jbnd in 0..et_q.len() {
        let wgp = wgauss((ef - et_q[jbnd]) / degauss, ngauss);
        let deltae = et_q[jbnd] - et_k;
        let theta = wgauss(deltae / degauss, 0);
        wwg[jbnd] = wg1 * (1.0 - theta) + wgp * theta;
        if jbnd < occ_q {
            if deltae.abs() > 1.0e-5 {
                wwg[jbnd] += alpha_pv * theta * (wgp - wg1) / deltae;
            } else {
                // If the two energies are too close take the limit of the
                // 0/0 ratio.
                wwg[jbnd] -= alpha_pv * theta * w0g;
            }
        }
    }
    Ok((wg1, wwg))
}

/// The unperturbed Hamiltonian at k+q, with its wave FFT map, kinetic
/// energies and projectors, and the FFT map of the orbitals at k.
pub struct KOperator<'a> {
    pub ground: &'a GroundState<'a>,
    pub ik: usize,
    h: LocalHamiltonian<'a>,
    /// The same at k when it differs from k+q.
    h_k: Option<LocalHamiltonian<'a>>,
}

impl<'a> KOperator<'a> {
    pub fn new(ground: &'a GroundState<'a>, ik: usize) -> Result<Self> {
        if ik >= ground.nksq() {
            return Err("k point outside the response list".into());
        }
        let (ikk, ikq) = (ground.ikks(ik), ground.ikqs(ik));
        let ions = ground.ions;
        let at = |ik: usize| -> Result<LocalHamiltonian<'a>> {
            Ok(ions.basis.at_k(dimension(ik + 1)?, ions.tpiba2)?)
        };
        let h = at(ikq)?;
        let mut h_k = None;
        if ikk != ikq {
            h_k = Some(at(ikk)?);
        }
        Ok(Self { ground, ik, h, h_k })
    }

    /// The FFT map of the plane waves k+G.
    pub(super) fn wave_k(&self) -> &WaveMap<'_> {
        self.h_k.as_ref().unwrap_or(&self.h).wave()
    }

    /// The FFT map of the plane waves k+q+G.
    pub(super) fn wave_kplusq(&self) -> &WaveMap<'_> {
        self.h.wave()
    }

    /// g2kin at k+q in Ry.
    pub fn g2kin(&self) -> &[f64] {
        self.h.g2kin()
    }

    pub(super) fn bound(&self, ik: usize) -> Result<()> {
        if ik != self.ik {
            return Err("the operator was prepared for another k point".into());
        }
        Ok(())
    }

    /// Apply (H - e S + alpha_pv P_v) to m columns with n active plane waves.
    pub fn ch_psi_all(
        &self,
        n: usize,
        h: &[Z],
        ah: &mut [Z],
        e: &[f64],
        ik: usize,
        m: usize,
    ) -> Result<()> {
        self.bound(ik)?;
        let ground = self.ground;
        let npwx = ground.npwx();
        let size = product(npwx, m)?;
        if n > npwx || h.len() < size || ah.len() < size || e.len() < m {
            return Err("ch_psi_all: inconsistent array extents".into());
        }
        let h = &h[..size];
        let ah = &mut ah[..size];
        let mut hpsi = vec![ZERO; size];
        let mut spsi = vec![ZERO; size];
        ah.fill(ZERO);
        let current_k = ground.ikqs(ik);
        let potential = ground
            .ions
            .spin_potential(dimension(current_k + 1)?, ground.potential)?;
        ground.ions.action(
            &ground.ions.points[current_k],
            &self.h,
            potential,
            npwx,
            m,
            h,
            &mut hpsi,
            Some(&mut spsi),
        )?;
        for ibnd in 0..m {
            for ig in 0..n {
                let j = ig + ibnd * npwx;
                ah[j] = complex_difference(hpsi[j], real_complex_product(e[ibnd], spsi[j]));
            }
        }
        if ground.alpha_pv != 0.0 {
            self.ch_psi_all_k(n, m, &mut hpsi, &mut spsi, ah)?;
        }
        Ok(())
    }

    /// Internal procedure of ch_psi_all for complex k points.
    fn ch_psi_all_k(
        &self,
        n: usize,
        m: usize,
        hpsi: &mut [Z],
        spsi: &mut [Z],
        ah: &mut [Z],
    ) -> Result<()> {
        let ground = self.ground;
        let npwx = ground.npwx();
        let nbnd = ground.nbnd;
        let ikq = ground.ikqs(self.ik);
        let evq = ground.evc_k(ikq);
        let mut ps = vec![ZERO; product(nbnd, m)?];
        let k = ground.nbnd_occ[ikq];
        let (n_, m_, k_, npwx_, nbnd_) = (
            dimension(n)?,
            dimension(m)?,
            dimension(k)?,
            dimension(npwx)?,
            dimension(nbnd)?,
        );
        ZGEMM(
            b'C', b'N', k_, m_, n_, ONE, evq, npwx_, spsi, npwx_, ZERO, &mut ps, nbnd_,
        )?;
        for z in &mut ps {
            *z = complex_real_product(*z, ground.alpha_pv);
        }
        hpsi.fill(ZERO);
        ZGEMM(
            b'N', b'N', n_, m_, k_, ONE, evq, npwx_, &ps, nbnd_, ONE, hpsi, npwx_,
        )?;
        spsi.copy_from_slice(hpsi);
        s_psi(npwx, n, m, hpsi, spsi, None)?;
        for ibnd in 0..m {
            for ig in 0..n {
                let j = ig + ibnd * npwx;
                ah[j] = complex_sum(ah[j], spsi[j]);
            }
        }
        Ok(())
    }

    /// Replace dvpsi by -P_c^+ dvpsi. With smeared occupations the bands
    /// carry the occupations and the shift of the metallic projection.
    /// dpsi is work space that receives S evq when it has not been computed
    /// by the caller.
    pub fn orthogonalize(
        &self,
        dvpsi: &mut [Z],
        evq: &[Z],
        ikk: usize,
        ikq: usize,
        dpsi: &mut [Z],
        npwq: usize,
        dpsi_computed: bool,
    ) -> Result<()> {
        let ground = self.ground;
        let npwx = ground.npwx();
        let nbnd = ground.nbnd;
        let size = product(npwx, nbnd)?;
        if npwq > npwx || dvpsi.len() < size || evq.len() < size || dpsi.len() < size {
            return Err("orthogonalize: inconsistent array extents".into());
        }
        let mut ps = vec![ZERO; product(nbnd, nbnd)?];
        let (occ_k, occ_q) = (ground.nbnd_occ[ikk], ground.nbnd_occ[ikq]);
        let (npwq_, npwx_, nbnd_) = (dimension(npwq)?, dimension(npwx)?, dimension(nbnd)?);
        // The bands at k+q in ps and in S evq.
        let (rows, nbnd_eff) = if ground.ions.smearing.is_some() {
            (nbnd, nbnd)
        } else {
            (occ_q, occ_k)
        };
        ZGEMM(
            b'C',
            b'N',
            dimension(rows)?,
            dimension(occ_k)?,
            npwq_,
            ONE,
            evq,
            npwx_,
            dvpsi,
            npwx_,
            ZERO,
            &mut ps,
            nbnd_,
        )?;
        if let Some(Smearing { ngauss, degauss }) = ground.ions.smearing {
            let (et_k, et_q) = (ground.et_k(ikk), ground.et_k(ikq));
            for ibnd in 0..occ_k {
                let (wg1, wwg) = metallic_projection(
                    ground.ef,
                    et_k[ibnd],
                    et_q,
                    occ_q,
                    ground.alpha_pv,
                    degauss,
                    ngauss,
                )?;
                for jbnd in 0..nbnd {
                    let j = jbnd + ibnd * nbnd;
                    ps[j] = real_complex_product(wwg[jbnd], ps[j]);
                }
                for ig in 0..npwq {
                    let j = ig + ibnd * npwx;
                    dvpsi[j] = real_complex_product(wg1, dvpsi[j]);
                }
            }
        }
        if !dpsi_computed {
            s_psi(npwx, npwq, nbnd_eff, evq, dpsi, None)?;
        }
        // |dvpsi> = -(|dvpsi> - S|evq><evq|dvpsi>)
        ZGEMM(
            b'N',
            b'N',
            npwq_,
            dimension(occ_k)?,
            dimension(nbnd_eff)?,
            ONE,
            dpsi,
            npwx_,
            &ps,
            nbnd_,
            Z { re: -1.0, im: 0.0 },
            dvpsi,
            npwx_,
        )?;
        Ok(())
    }

    /// h_diag(npwx,nbnd) of h_prec for the linear systems of the occupied
    /// bands at k.
    pub(super) fn h_diag(&self) -> Result<Vec<f64>> {
        let ground = self.ground;
        let (ikk, ikq) = (ground.ikks(self.ik), ground.ikqs(self.ik));
        ResponseBands {
            npwx: ground.npwx(),
            npwq: ground.ngk(ikq),
            npol: 1,
            nbnd: ground.nbnd,
            nbnd_occ: ground.nbnd_occ[ikk],
        }
        .h_prec(
            ground.evc_k(ikq),
            self.g2kin(),
            false,
            ground.ions.basis.gstart(),
        )
    }

    /// Solve (H - e S + alpha_pv P_v) dpsi = d0psi for the occupied bands at
    /// k, starting from dpsi. Returns the average number of iterations and,
    /// unless every band has converged, the last residual norm.
    pub(super) fn solve_bands(
        &self,
        d0psi: &[Z],
        dpsi: &mut [Z],
        h_diag: &[f64],
        thresh: f64,
    ) -> Result<(i32, Option<f64>)> {
        let ground = self.ground;
        let (ikk, ikq) = (ground.ikks(self.ik), ground.ikqs(self.ik));
        let mut conv_root = true;
        let mut num_iter = 0;
        let mut anorm = 0.0;
        cgsolve_all(
            |n, h, ah, e, ik, m| self.ch_psi_all(n, h, ah, e, ik, m),
            cg_psi,
            ground.et_k(ikk),
            d0psi,
            dpsi,
            h_diag,
            ground.npwx(),
            ground.ngk(ikq),
            thresh,
            self.ik,
            &mut num_iter,
            &mut conv_root,
            &mut anorm,
            ground.nbnd_occ[ikk],
            1,
        )?;
        Ok((num_iter, (!conv_root).then_some(anorm)))
    }

    /// isw=+1 transforms evc_g at k to real space. isw=-1 transforms evc_r
    /// back and adds the coefficients at k+q to evc_g.
    pub fn cft_wave(&self, ik: usize, evc_g: &mut [Z], evc_r: &mut [Z], isw: i32) -> Result<()> {
        self.bound(ik)?;
        let ground = self.ground;
        if evc_g.len() < ground.npwx() {
            return Err("cft_wave: truncated coefficient column".into());
        }
        if isw == 1 {
            let npw = ground.ngk(ground.ikks(ik));
            self.wave_k().invfft_wave(&evc_g[..npw], evc_r)?;
        } else if isw == -1 {
            let npwq = ground.ngk(ground.ikqs(ik));
            self.wave_kplusq().fwfft_wave(&mut evc_g[..npwq], evc_r)?;
        } else {
            return Err("cft_wave: Wrong value for isw".into());
        }
        Ok(())
    }
}

/// Diagonal preconditioning of m columns with n active plane waves.
pub fn cg_psi(lda: usize, n: usize, m: usize, psi: &mut [Z], h_diag: &[f64]) {
    for k in 0..m {
        for i in 0..n {
            let j = i + k * lda;
            psi[j] = complex_real_product(psi[j], h_diag[j]);
        }
    }
}

/// Preconditioned conjugate gradient for (H - e S + alpha_pv P_v) dpsi =
/// d0psi, solving all bands together. kter receives the truncated average
/// number of iterations and anorm the last evaluated residual norm.
pub fn cgsolve_all(
    mut ch_psi: impl FnMut(usize, &[Z], &mut [Z], &[f64], usize, usize) -> Result<()>,
    cg_psi: impl Fn(usize, usize, usize, &mut [Z], &[f64]),
    e: &[f64],
    d0psi: &[Z],
    dpsi: &mut [Z],
    h_diag: &[f64],
    ndmx: usize,
    ndim: usize,
    ethr: f64,
    ik: usize,
    kter: &mut i32,
    conv_root: &mut bool,
    anorm: &mut f64,
    nbnd: usize,
    npol: usize,
) -> Result<()> {
    #[allow(non_upper_case_globals, reason = "Original parameter name")]
    const maxter: usize = 400;
    let lda = product(ndmx, npol)?;
    let size = product(lda, nbnd)?;
    if nbnd == 0
        || ndim > ndmx
        || e.len() < nbnd
        || d0psi.len() < size
        || dpsi.len() < size
        || h_diag.len() < size
    {
        return Err("cgsolve_all: inconsistent array extents".into());
    }
    let mut conv = vec![0; nbnd];
    let mut g = vec![ZERO; size];
    let mut t = vec![ZERO; size];
    let mut h = vec![ZERO; size];
    let mut hold = vec![ZERO; size];
    let mut a = vec![0.0; nbnd];
    let mut c = vec![0.0; nbnd];
    let mut rho = vec![0.0; nbnd];
    let mut rhoold = vec![0.0; nbnd];
    let mut eu = vec![0.0; nbnd];
    let mut kter_eff = 0.0;
    for iter in 1..=maxter {
        if iter == 1 {
            ch_psi(ndim, &dpsi[..size], &mut g, &e[..nbnd], ik, nbnd)?;
            for j in 0..size {
                g[j] = complex_difference(g[j], d0psi[j]);
            }
        }
        let mut lbnd = 0;
        for ibnd in 0..nbnd {
            if conv[ibnd] == 0 {
                lbnd += 1;
                let column = ibnd * lda..(ibnd + 1) * lda;
                h[column.clone()].copy_from_slice(&g[column.clone()]);
                cg_psi(
                    ndmx,
                    ndim,
                    1,
                    &mut h[column.clone()],
                    &h_diag[column.clone()],
                );
                rho[lbnd - 1] = interleaved_dot(&h[column.clone()], &g[column])?;
            }
        }
        kter_eff += lbnd as f64 / nbnd as f64;
        for ibnd in (0..nbnd).rev() {
            if conv[ibnd] == 0 {
                rho[ibnd] = rho[lbnd - 1];
                lbnd -= 1;
                *anorm = rho[ibnd].sqrt();
                if *anorm < ethr {
                    conv[ibnd] = 1;
                }
            }
        }
        *conv_root = true;
        for ibnd in 0..nbnd {
            *conv_root = *conv_root && conv[ibnd] == 1;
        }
        if *conv_root {
            break;
        }
        lbnd = 0;
        for ibnd in 0..nbnd {
            if conv[ibnd] == 0 {
                let first = ibnd * lda;
                for j in first..first + lda {
                    h[j] = Z {
                        re: -h[j].re,
                        im: -h[j].im,
                    };
                }
                if iter != 1 {
                    let dcgamma = Z::from_real(rho[ibnd] / rhoold[ibnd]);
                    for j in first..first + lda {
                        h[j] = complex_sum(h[j], complex_product(dcgamma, hold[j]));
                    }
                }
                lbnd += 1;
                let target = (lbnd - 1) * lda;
                hold[target..target + lda].copy_from_slice(&h[first..first + lda]);
                eu[lbnd - 1] = e[ibnd];
            }
        }
        ch_psi(
            ndim,
            &hold[..lbnd * lda],
            &mut t[..lbnd * lda],
            &eu[..lbnd],
            ik,
            lbnd,
        )?;
        lbnd = 0;
        for ibnd in 0..nbnd {
            if conv[ibnd] == 0 {
                lbnd += 1;
                let column = ibnd * lda..(ibnd + 1) * lda;
                a[lbnd - 1] = interleaved_dot(&h[column.clone()], &g[column.clone()])?;
                c[lbnd - 1] = interleaved_dot(&h[column], &t[(lbnd - 1) * lda..lbnd * lda])?;
            }
        }
        lbnd = 0;
        for ibnd in 0..nbnd {
            if conv[ibnd] == 0 {
                lbnd += 1;
                let dclambda = Z {
                    re: -a[lbnd - 1] / c[lbnd - 1],
                    im: 0.0,
                };
                let first = ibnd * lda;
                let step = (lbnd - 1) * lda;
                for i in 0..lda {
                    let j = first + i;
                    dpsi[j] = complex_sum(dpsi[j], complex_product(dclambda, h[j]));
                    g[j] = complex_sum(g[j], complex_product(dclambda, t[step + i]));
                    hold[j] = h[j];
                }
                rhoold[ibnd] = rho[ibnd];
            }
        }
    }
    *conv_root = true;
    for ibnd in 0..nbnd {
        *conv_root = *conv_root && conv[ibnd] == 1;
    }
    // The real average is truncated by the integer assignment.
    *kter = kter_eff as i32;
    Ok(())
}

/// Rust owner for the direct-access records of dvpsi and dpsi, each
/// holding (npwx,nbnd) columns at record ipert*nksq + ik.
pub struct ResponseBuffers {
    pub dvpsi: Vec<Vec<Z>>,
    pub dpsi: Vec<Vec<Z>>,
}

impl ResponseBuffers {
    pub fn new(records: usize, size: usize) -> Self {
        Self {
            dvpsi: vec![vec![ZERO; size]; records],
            dpsi: vec![vec![ZERO; size]; records],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conjugate_gradient_solves_a_shifted_diagonal_system_per_band() {
        // (D - e) x = b with D = diag(1, 2, 4) and one padded row.
        let diagonal = [1.0, 2.0, 4.0];
        let (ndmx, ndim, nbnd) = (4, 3, 2);
        let e = [-1.0, 0.5];
        let ch_psi =
            |n: usize, h: &[Z], ah: &mut [Z], e: &[f64], _: usize, m: usize| -> Result<()> {
                for ibnd in 0..m {
                    for ig in 0..ndmx {
                        ah[ig + ibnd * ndmx] = if ig < n {
                            complex_real_product(h[ig + ibnd * ndmx], diagonal[ig] - e[ibnd])
                        } else {
                            ZERO
                        };
                    }
                }
                Ok(())
            };
        let d0psi: Vec<Z> = (0..ndmx * nbnd)
            .map(|j| {
                if j % ndmx < ndim {
                    Z {
                        re: 1.0 + j as f64,
                        im: 0.5 - j as f64,
                    }
                } else {
                    ZERO
                }
            })
            .collect();
        let mut dpsi = vec![ZERO; ndmx * nbnd];
        let h_diag = vec![1.0; ndmx * nbnd];
        let (mut kter, mut conv_root, mut anorm) = (0, false, 0.0);
        cgsolve_all(
            ch_psi,
            cg_psi,
            &e,
            &d0psi,
            &mut dpsi,
            &h_diag,
            ndmx,
            ndim,
            1.0e-12,
            0,
            &mut kter,
            &mut conv_root,
            &mut anorm,
            nbnd,
            1,
        )
        .unwrap();
        assert!(conv_root);
        assert!(anorm < 1.0e-12);
        assert!((1..=4).contains(&kter));
        for ibnd in 0..nbnd {
            for ig in 0..ndim {
                let j = ig + ibnd * ndmx;
                let scale = diagonal[ig] - e[ibnd];
                assert!((dpsi[j].re * scale - d0psi[j].re).abs() < 1.0e-11);
                assert!((dpsi[j].im * scale - d0psi[j].im).abs() < 1.0e-11);
            }
            assert_eq!(dpsi[ndim + ibnd * ndmx], ZERO);
        }
    }

    #[test]
    fn insulating_shift_spans_the_valence_band_width_with_a_floor() {
        let et = [-0.5, 0.25, 9.0, -0.25, 0.5, 8.0];
        assert_eq!(setup_alpha_pv(&et, 3, &[2, 2], None, 0.0), 2.0);
        assert_eq!(setup_alpha_pv(&[0.0, 0.001], 2, &[2], None, 0.0), 1.0e-2);
    }

    #[test]
    fn smeared_bands_are_occupied_up_to_the_cutoff_of_the_delta_function() {
        // The cutoff is where the broadened delta function falls to small:
        // three Gaussian sigma, or its Fermi-Dirac counterpart.
        let small = 6.9626525973374e-5;
        for ngauss in [0, -99] {
            let value = w0gauss(occupied_range(ngauss), ngauss).unwrap();
            assert!((value / small - 1.0).abs() < 1.0e-9, "{ngauss}");
        }
        assert!((occupied_range(1) - 3.0).abs() < 1.0e-9);
        // The last band below the target counts, even above a higher one.
        let et = [0.0, 0.3, 0.9, 1.5, 0.0, 0.9, 0.7, 1.5, 0.9, 1.0, 1.1, 1.2];
        assert_eq!(bands_below(&et, 4, 0.8), [2, 3, 0]);
        // The shift is the range from the lowest band to that cutoff.
        let smearing = Smearing {
            ngauss: 0,
            degauss: 0.1,
        };
        let alpha_pv = setup_alpha_pv(&et, 4, &[2, 3, 0], Some(smearing), 0.5);
        assert!((alpha_pv - 0.8).abs() < 1.0e-9);
        assert_eq!(setup_alpha_pv(&et, 4, &[0; 3], Some(smearing), -9.0), 0.01);
    }

    #[test]
    fn metallic_projection_reduces_to_the_insulating_one_away_from_the_fermi_energy() {
        // Occupied and empty bands far from Ef on the scale of degauss.
        let et_q = [-1.0, -0.5, 2.0];
        let (wg1, wwg) = metallic_projection(0.0, -1.0, &et_q, 2, 1.5, 0.01, 0).unwrap();
        assert_eq!(wg1, 1.0);
        for (value, expected) in wwg.iter().zip([1.0, 1.0, 0.0]) {
            assert!((value - expected).abs() < 1.0e-15);
        }
    }

    #[test]
    fn metallic_projection_weights_bands_near_the_fermi_energy() {
        // Bands at k and k+q that are degenerate at Ef take the limit of the
        // 0/0 ratio. A band not counted as occupied receives no shift.
        let (wg1, wwg) = metallic_projection(0.0, 0.0, &[0.0], 1, 0.7, 0.02, 0).unwrap();
        assert!((wg1 - 0.5).abs() < 1.0e-15);
        assert!((wwg[0] - (-9.373317712085734)).abs() < 1.0e-12);
        let (_, wwg) = metallic_projection(0.0, 0.0, &[0.0], 0, 0.7, 0.02, 0).unwrap();
        assert!((wwg[0] - 0.5).abs() < 1.0e-15);
        // Half a width above and below Ef: wg1 = erfc(1/2)/2, wgp =
        // erfc(-1/2)/2, theta = erfc(1)/2 and deltae = -degauss.
        let (_, wwg) = metallic_projection(0.0, 0.01, &[-0.01], 1, 2.0, 0.02, 0).unwrap();
        assert!((wwg[0] - (-3.8130237323697687)).abs() < 1.0e-12);
    }
}
