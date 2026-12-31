//! Serial Sternheimer solver for scalar norm-conserving insulators, QE 7.6.
//! LR_Modules/{cgsolve_all,cg_psi,response_kernels}.f90, Copyright (C)
//! 2001-2018 Quantum ESPRESSO group. LR_Modules/{ch_psi_all,apply_dpot_mod}.f90,
//! Copyright (C) 2001-2020 Quantum ESPRESSO group. LR_Modules/orthogonalize.f90
//! and LR_Modules/{setup_nbnd_occ,setup_alpha_pv}.f90, Copyright (C) 2001-2016
//! Quantum ESPRESSO group. LR_Modules/incdrhoscf_mod.f90, Copyright (C)
//! 2001-2026 Quantum ESPRESSO group. LR_Modules/cft_wave.f90, Copyright (C)
//! 2001-2024 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Only the branch with fixed occupations, one spin channel, one spinor
//! component, complex k points and q=0 is translated: ikks(ik)=ikqs(ik)=ik
//! and evq is evc. Smearing, tetrahedra, the Gamma-only algorithm,
//! ultrasoft and PAW terms, Hubbard terms, noncollinear magnetism, task
//! groups and MPI reductions are not included. k-point arguments are
//! zero-based, band and plane-wave counts keep their Fortran meaning.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "Keep the original argument lists, indices and loop order"
)]

use super::dfpt::dfpt_data_type;
use super::response_operators::{ResponseBands, apply_dpot, interleaved_dot};
use crate::blas::ZGEMM;
use crate::constants::degspin;
use crate::fortran::Complex64 as Z;
use crate::precision::{
    complex_difference, complex_product, complex_real_product, complex_sum, real_complex_product,
};
use crate::pw::electrons::{Result, StationaryIons};
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::hamiltonian::LocalHamiltonian;
use crate::pw::nonlocal::{dimension, product, s_psi};

const ONE: Z = Z { re: 1.0, im: 0.0 };
const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// Rust owner for the ground-state module variables read by the response
/// routines: evc(npwx,nbnd,nks), et(nbnd,nks), the scalar potential vrs,
/// nbnd_occ and alpha_pv.
pub struct GroundState<'a> {
    pub ions: &'a StationaryIons,
    pub evc: &'a [Z],
    pub et: &'a [f64],
    pub vrs: &'a [f64],
    pub nbnd: usize,
    pub nbnd_occ: Vec<usize>,
    pub alpha_pv: f64,
}

impl<'a> GroundState<'a> {
    pub fn new(
        ions: &'a StationaryIons,
        evc: &'a [Z],
        et: &'a [f64],
        vrs: &'a [f64],
    ) -> Result<Self> {
        let nks = ions.points.len();
        if nks == 0 || et.is_empty() || et.len() % nks != 0 {
            return Err("expected the same number of bands at every k point".into());
        }
        let nbnd = et.len() / nks;
        let npwx = ions.basis.npwx() as usize;
        storage(evc.len(), product(product(npwx, nbnd)?, nks)?)?;
        storage(vrs.len(), ions.basis.nnr())?;
        let nbnd_occ = setup_nbnd_occ(ions, nbnd)?;
        let alpha_pv = setup_alpha_pv(et, nbnd, &nbnd_occ);
        Ok(Self {
            ions,
            evc,
            et,
            vrs,
            nbnd,
            nbnd_occ,
            alpha_pv,
        })
    }

    pub fn npwx(&self) -> usize {
        self.ions.basis.npwx() as usize
    }

    /// At q=0 every k point is its own k+q partner.
    pub fn nksq(&self) -> usize {
        self.ions.points.len()
    }

    pub fn ngk(&self, ik: usize) -> usize {
        self.ions.points[ik].h_diag.len()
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

/// Number of occupied bands at every k point for fixed occupations.
pub fn setup_nbnd_occ(ions: &StationaryIons, nbnd: usize) -> Result<Vec<usize>> {
    if ions.smearing.is_some() {
        return Err("setup_nbnd_occ: smearing is not ported for linear response".into());
    }
    if ions.nspin != 1 {
        return Err("setup_nbnd_occ: spin polarization is not ported for linear response".into());
    }
    // nint(nelec) / degspin is a real quotient truncated by the assignment.
    let occupied = (ions.nelec.round() / degspin) as usize;
    if occupied == 0 || occupied > nbnd {
        return Err("setup_nbnd_occ: inconsistent number of occupied bands".into());
    }
    Ok(vec![occupied; ions.points.len()])
}

/// Projector shift for the valence manifold of an insulator, in Ry.
pub fn setup_alpha_pv(et: &[f64], nbnd: usize, nbnd_occ: &[usize]) -> f64 {
    let mut emin = et[0];
    for ik in 0..nbnd_occ.len() {
        for ibnd in 0..nbnd {
            emin = emin.min(et[ibnd + ik * nbnd]);
        }
    }
    let mut emax = et[0];
    for ik in 0..nbnd_occ.len() {
        for ibnd in 0..nbnd_occ[ik] {
            emax = emax.max(et[ibnd + ik * nbnd]);
        }
    }
    let alpha_pv = 2.0 * (emax - emin);
    alpha_pv.max(1.0e-2)
}

/// One k point of the unperturbed Hamiltonian with its wave FFT map,
/// kinetic energies and projectors.
pub struct KOperator<'a> {
    pub ground: &'a GroundState<'a>,
    pub ik: usize,
    h: LocalHamiltonian<'a>,
}

impl<'a> KOperator<'a> {
    pub fn new(ground: &'a GroundState<'a>, ik: usize) -> Result<Self> {
        if ik >= ground.nksq() {
            return Err("k point outside the response list".into());
        }
        let h = ground
            .ions
            .basis
            .at_k(dimension(ik + 1)?, ground.ions.tpiba2)?;
        Ok(Self { ground, ik, h })
    }

    /// g2kin at k+q in Ry.
    pub fn g2kin(&self) -> &[f64] {
        self.h.g2kin()
    }

    fn bound(&self, ik: usize) -> Result<()> {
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
        ground.ions.action(
            &ground.ions.points[ik],
            &self.h,
            ground.vrs,
            npwx,
            m,
            h,
            &mut hpsi,
        )?;
        s_psi(npwx, n, m, h, &mut spsi)?;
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
        let evq = ground.evc_k(self.ik);
        let mut ps = vec![ZERO; product(nbnd, m)?];
        let k = ground.nbnd_occ[self.ik];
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
        s_psi(npwx, n, m, hpsi, spsi)?;
        for ibnd in 0..m {
            for ig in 0..n {
                let j = ig + ibnd * npwx;
                ah[j] = complex_sum(ah[j], spsi[j]);
            }
        }
        Ok(())
    }

    /// Replace dvpsi by -P_c dvpsi for an insulator. dpsi is work space
    /// that receives S evq when it has not been computed by the caller.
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
        ZGEMM(
            b'C',
            b'N',
            dimension(occ_q)?,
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
        let nbnd_eff = occ_k;
        if !dpsi_computed {
            s_psi(npwx, npwq, nbnd_eff, evq, dpsi)?;
        }
        ZGEMM(
            b'N',
            b'N',
            npwq_,
            dimension(occ_k)?,
            dimension(occ_k)?,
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

    /// isw=+1 transforms evc_g at k to real space. isw=-1 transforms evc_r
    /// back and adds the coefficients at k+q to evc_g.
    pub fn cft_wave(&self, ik: usize, evc_g: &mut [Z], evc_r: &mut [Z], isw: i32) -> Result<()> {
        self.bound(ik)?;
        let ground = self.ground;
        if evc_g.len() < ground.npwx() {
            return Err("cft_wave: truncated coefficient column".into());
        }
        if isw == 1 {
            let npw = ground.ngk(ik);
            self.h.wave().invfft_wave(&evc_g[..npw], evc_r)?;
        } else if isw == -1 {
            let npwq = ground.ngk(ik);
            self.h.wave().fwfft_wave(&mut evc_g[..npwq], evc_r)?;
        } else {
            return Err("cft_wave: Wrong value for isw".into());
        }
        Ok(())
    }

    /// Add the density response of one k point to drhoscf.
    pub fn incdrhoscf(&self, drhoscf: &mut [Z], weight: f64, ik: usize, dpsi: &[Z]) -> Result<()> {
        self.bound(ik)?;
        let ground = self.ground;
        let npwx = ground.npwx();
        let nnr = ground.ions.basis.nnr();
        storage(drhoscf.len(), nnr)?;
        let wgt = 2.0 * weight / ground.ions.omega;
        let (ikk, ikq) = (ik, ik);
        let npw = ground.ngk(ikk);
        let npwq = ground.ngk(ikq);
        let evc = ground.evc_k(ikk);
        if dpsi.len() < product(npwx, ground.nbnd_occ[ikk])? {
            return Err("incdrhoscf: truncated dpsi".into());
        }
        let mut dpsic = vec![ZERO; nnr];
        let mut psi = vec![ZERO; nnr];
        for ibnd in 0..ground.nbnd_occ[ikk] {
            let column = ibnd * npwx;
            self.h
                .wave()
                .wave_g2r(&evc[column..column + npw], &mut psi)?;
            self.h
                .wave()
                .wave_g2r(&dpsi[column..column + npwq], &mut dpsic)?;
            for ir in 0..nnr {
                drhoscf[ir] = complex_sum(
                    drhoscf[ir],
                    complex_product(real_complex_product(wgt, psi[ir].conj()), dpsic[ir]),
                );
            }
        }
        Ok(())
    }

    /// dvpsi = dv psi for the first nbnd columns, through real space.
    pub fn apply_dpot_bands(
        &self,
        ik: usize,
        nbnd: usize,
        dv: &[Z],
        psi: &[Z],
        dvpsi: &mut [Z],
    ) -> Result<()> {
        let ground = self.ground;
        let npwx = ground.npwx();
        let nnr = ground.ions.basis.nnr();
        let size = product(npwx, nbnd)?;
        if psi.len() < size || dvpsi.len() < size {
            return Err("apply_dpot_bands: inconsistent array extents".into());
        }
        let mut psi_r = vec![ZERO; nnr];
        let mut column = vec![ZERO; npwx];
        dvpsi[..size].fill(ZERO);
        for ibnd in 0..nbnd {
            let range = ibnd * npwx..(ibnd + 1) * npwx;
            column.copy_from_slice(&psi[range.clone()]);
            self.cft_wave(ik, &mut column, &mut psi_r, 1)?;
            apply_dpot(nnr, &mut psi_r, dv, 1, 1, false)?;
            self.cft_wave(ik, &mut dvpsi[range], &mut psi_r, -1)?;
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

/// Solve the Sternheimer equations of npert perturbations at every k
/// point and accumulate the density response on the wave grid.
pub fn sternheimer_kernel(
    ground: &GroundState<'_>,
    first_iter: bool,
    time_reversed: bool,
    npert: usize,
    buffers: &mut ResponseBuffers,
    thresh: f64,
    dvscfins: &[Z],
    all_conv: &mut bool,
    avg_iter: &mut f64,
    drhoout: &mut [Z],
) -> Result<()> {
    if time_reversed {
        return Err("sternheimer_kernel: time-reversed equations are not ported".into());
    }
    let ions = ground.ions;
    let npwx = ground.npwx();
    let nbnd = ground.nbnd;
    let nnr = ions.basis.nnr();
    let nksq = ground.nksq();
    let size = product(npwx, nbnd)?;
    storage(dvscfins.len(), product(nnr, npert)?)?;
    storage(drhoout.len(), product(nnr, npert)?)?;
    let records = product(nksq, npert)?;
    storage(buffers.dvpsi.len(), records)?;
    storage(buffers.dpsi.len(), records)?;
    let mut aux2 = vec![ZERO; size];
    let mut dvpsi = vec![ZERO; size];
    let mut dpsi = vec![ZERO; size];
    *all_conv = true;
    let mut tot_num_iter = 0;
    let mut tot_cg_calls = 0;
    for ik in 0..nksq {
        let (ikk, ikq) = (ik, ik);
        let npwq = ground.ngk(ikq);
        let (ikmk, ikmkmq) = (ikk, ikq);
        let evc = ground.evc_k(ikmk);
        let evq = ground.evc_k(ikmkmq);
        // init_us_2 and g2_kin at k+q are held by the operator.
        let operator = KOperator::new(ground, ik)?;
        let h_diag = ResponseBands {
            npwx,
            npwq,
            npol: 1,
            nbnd,
            nbnd_occ: ground.nbnd_occ[ikk],
        }
        .h_prec(evq, operator.g2kin(), false, ions.basis.gstart())?;
        for ipert in 0..npert {
            let nrec = ipert * nksq + ik;
            storage(buffers.dvpsi[nrec].len(), size)?;
            dvpsi.copy_from_slice(&buffers.dvpsi[nrec]);
            if !first_iter {
                operator.apply_dpot_bands(
                    ik,
                    ground.nbnd_occ[ikk],
                    &dvscfins[ipert * nnr..(ipert + 1) * nnr],
                    evc,
                    &mut aux2,
                )?;
                for j in 0..size {
                    dvpsi[j] = complex_sum(dvpsi[j], aux2[j]);
                }
            }
            operator.orthogonalize(&mut dvpsi, evq, ikmk, ikmkmq, &mut dpsi, npwq, false)?;
            if first_iter {
                dpsi.fill(ZERO);
            } else {
                storage(buffers.dpsi[nrec].len(), size)?;
                dpsi.copy_from_slice(&buffers.dpsi[nrec]);
            }
            let mut conv_root = true;
            let mut num_iter = 0;
            let mut anorm = 0.0;
            cgsolve_all(
                |n, h, ah, e, ik, m| operator.ch_psi_all(n, h, ah, e, ik, m),
                cg_psi,
                ground.et_k(ikmk),
                &dvpsi,
                &mut dpsi,
                &h_diag,
                npwx,
                npwq,
                thresh,
                ik,
                &mut num_iter,
                &mut conv_root,
                &mut anorm,
                ground.nbnd_occ[ikk],
                1,
            )?;
            tot_num_iter += num_iter;
            tot_cg_calls += 1;
            if !conv_root {
                *all_conv = false;
                eprintln!(
                    "     kpoint{:4} sternheimer_kernel: root not converged, thresh < {:10.3e}",
                    ik + 1,
                    anorm
                );
            }
            buffers.dpsi[nrec].copy_from_slice(&dpsi);
            operator.incdrhoscf(
                &mut drhoout[ipert * nnr..(ipert + 1) * nnr],
                ground.wk(ikk)?,
                ik,
                &dpsi,
            )?;
        }
    }
    *avg_iter = f64::from(tot_num_iter) / f64::from(tot_cg_calls);
    Ok(())
}

/// Transfer the response density from the wave grid to the density grid.
/// The norm-conserving path uses one grid and adds no augmentation.
pub fn sternheimer_postprocess(nsolv: usize, dfpt_data: &mut dfpt_data_type) -> Result<()> {
    if nsolv != 1 {
        return Err("sternheimer_postprocess: paired linear systems are not ported".into());
    }
    storage(dfpt_data.drhop.len(), dfpt_data.drhos.len())?;
    dfpt_data.drhop.copy_from_slice(&dfpt_data.drhos);
    Ok(())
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
        assert_eq!(setup_alpha_pv(&et, 3, &[2, 2]), 2.0);
        assert_eq!(setup_alpha_pv(&[0.0, 0.001], 2, &[2]), 1.0e-2);
    }
}
