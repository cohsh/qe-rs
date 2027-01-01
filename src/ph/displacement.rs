//! Bare perturbation of an atomic displacement and its contractions with
//! the response, QE 7.6 PHonon/PH.
//! {compute_dvloc,dvqpsi_us_only,drhodvnl,drhodvloc,drhodvus}.f90, Copyright
//! (C) 2001-2008 Quantum ESPRESSO group. {addcore,drhodv}.f90, Copyright (C)
//! 2001-2007 Quantum ESPRESSO group. dvqpsi_us.f90, Copyright (C) 2001-2026
//! Quantum ESPRESSO group. dynmat_nlcc.f90, Copyright (C) 2001-2016 Quantum
//! ESPRESSO group. PW/src/compute_deff.f90, Copyright (C) 2009-2010 Quantum
//! ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spin channel, one spinor component, norm-conserving projectors and
//! a single FFT grid. deff of compute_deff is then the bare coupling deeq
//! for every band. The two-dimensional cutoff, the multipole perturbation,
//! Hubbard terms and MPI reductions are not included. Mode and k-point
//! arguments are zero-based.

#![allow(
    non_upper_case_globals,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    reason = "Keep the original names, indices and argument lists"
)]

use super::dv_of_drho_lr::dv_of_drho_xc;
use super::phonon::{Phonon, kplusg};
use super::sternheimer::{KOperator, ResponseBuffers};
use crate::blas::{ZAXPY, ZDOTC, ZGEMM};
use crate::fortran::Complex64 as Z;
use crate::precision::{
    complex_product, complex_quotient, complex_real_product, complex_sum, real_complex_product,
};
use crate::pw::electrons::Result;
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::nonlocal::{dimension, product};
use std::cell::Cell;

const ONE: Z = Z { re: 1.0, im: 0.0 };
const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// The Fortran ABS of a complex number.
pub(super) fn modulus(z: Z) -> f64 {
    z.re.hypot(z.im)
}

/// total(:) = total(:) + term(:)
fn add(total: &mut [Z], term: &[Z]) {
    for (sum, &value) in total.iter_mut().zip(term) {
        *sum = complex_sum(*sum, value);
    }
}

impl Phonon<'_> {
    /// Fourier sum shared by compute_dvloc and addcore: add the form
    /// factor of each displaced atom times (q+G).u, the factor -i tpiba
    /// eigqts and the structure phase to field on the G sphere. form
    /// returns the table of a species, or None to skip its atoms.
    fn displaced_form_factors<'s>(
        &'s self,
        uact: &[Z],
        form: impl Fn(usize) -> Option<&'s [f64]>,
        field: &mut [Z],
    ) -> Result<()> {
        let ions = self.ground.ions;
        let tpiba = self.tpiba();
        let xq = self.control.xq;
        let g = ions.g_vectors()?;
        let nl = ions.basis.nl();
        storage(field.len(), ions.basis.nnr())?;
        storage(uact.len(), 3 * self.nat)?;
        for na in 0..self.nat {
            let nt = ions.cell.ityp[na];
            let Some(table) = form(nt) else {
                continue;
            };
            storage(table.len(), nl.len())?;
            let fact = complex_product(
                real_complex_product(tpiba, Z { re: 0.0, im: -1.0 }),
                self.eigqts[na],
            );
            let mu = 3 * na;
            let u1 = uact[mu];
            let u2 = uact[mu + 1];
            let u3 = uact[mu + 2];
            if modulus(u1) + modulus(u2) + modulus(u3) > 1.0e-12 {
                let gu0 = complex_sum(
                    complex_sum(
                        real_complex_product(xq[0], u1),
                        real_complex_product(xq[1], u2),
                    ),
                    real_complex_product(xq[2], u3),
                );
                let gtau = &ions.phases[na].products;
                for ig in 0..nl.len() {
                    let gu = complex_sum(
                        complex_sum(
                            complex_sum(gu0, real_complex_product(g[ig][0], u1)),
                            real_complex_product(g[ig][1], u2),
                        ),
                        real_complex_product(g[ig][2], u3),
                    );
                    let j = nl[ig] as usize - 1;
                    field[j] = complex_sum(
                        field[j],
                        complex_product(
                            complex_product(real_complex_product(table[ig], gu), fact),
                            gtau[ig],
                        ),
                    );
                }
            }
        }
        Ok(())
    }

    /// Derivative of the local pseudopotential with respect to the
    /// displacement uact, in real space.
    pub fn compute_dvloc(&self, uact: &[Z], addnlcc: bool, dvlocin: &mut [Z]) -> Result<()> {
        dvlocin.fill(ZERO);
        self.displaced_form_factors(uact, |nt| Some(self.vlocq[nt].as_slice()), dvlocin)?;
        if self.nlcc_any && addnlcc {
            return Err("compute_dvloc: volentieri!".into());
        }
        self.ground.ions.basis.fft().cfft3d(dvlocin, 1)?;
        Ok(())
    }

    /// Add the contribution of the core correction to the derivative
    /// dvlocin of the local potential, in real space.
    pub fn compute_dvloc_cc(&self, uact: &[Z], dvlocin: &mut [Z]) -> Result<()> {
        if self.nlcc_any {
            let ions = self.ground.ions;
            let nnr = ions.basis.nnr();
            let mut drhoc = vec![ZERO; nnr];
            self.addcore(uact, &mut drhoc)?;
            let mut aux = vec![ZERO; nnr];
            dv_of_drho_xc(ions, &self.control, &mut aux, None, Some(&drhoc))?;
            let fft = ions.basis.fft();
            fft.cfft3d(&mut aux, -1)?;
            // Cut the potential at the cutoff of the density.
            let mut auxs = vec![ZERO; nnr];
            for &nl in ions.basis.nl() {
                let j = nl as usize - 1;
                auxs[j] = aux[j];
            }
            fft.cfft3d(&mut auxs, 1)?;
            for (dvlocin, auxs) in dvlocin.iter_mut().zip(auxs) {
                *dvlocin = complex_sum(*dvlocin, auxs);
            }
        }
        Ok(())
    }

    /// Change of the core charge due to the displacement uact, in real
    /// space. It is zero without a core correction.
    pub fn addcore(&self, uact: &[Z], drhoc: &mut [Z]) -> Result<()> {
        drhoc.fill(ZERO);
        if self.nlcc_any {
            let ions = self.ground.ions;
            let core = |nt: usize| {
                ions.species[nt]
                    .rhocg
                    .as_ref()
                    .map(|_| self.drc[nt].as_slice())
            };
            self.displaced_form_factors(uact, core, drhoc)?;
            ions.basis.fft().cfft3d(drhoc, 1)?;
        }
        Ok(())
    }

    /// dvpsi(npwx,nbnd) = dV_bare/du |evc> for the displacement uact, with
    /// the orbitals at the k point ik and the result at k+q. addnlcc adds
    /// the core correction. The self-consistent response has it in the
    /// induced potential instead.
    pub fn dvqpsi_us(&self, ik: usize, uact: &[Z], addnlcc: bool, dvpsi: &mut [Z]) -> Result<()> {
        let ground = &self.ground;
        let ions = ground.ions;
        let npwx = ground.npwx();
        let nbnd = ground.nbnd;
        let nnr = ions.basis.nnr();
        let (ikk, ikq) = (ground.ikks(ik), ground.ikqs(ik));
        let npw = ground.ngk(ikk);
        let npwq = ground.ngk(ikq);
        storage(dvpsi.len(), product(npwx, nbnd)?)?;
        let mut dvlocin = vec![ZERO; nnr];
        let mut aux2 = vec![ZERO; nnr];
        dvpsi.fill(ZERO);
        self.compute_dvloc(uact, false, &mut dvlocin)?;
        if addnlcc {
            self.compute_dvloc_cc(uact, &mut dvlocin)?;
        }
        let operator = KOperator::new(ground, ik)?;
        let evc = ground.evc_k(ikk);
        for ibnd in 0..nbnd {
            let column = ibnd * npwx;
            operator
                .wave_k()
                .wave_g2r(&evc[column..column + npw], &mut aux2)?;
            for ir in 0..nnr {
                aux2[ir] = complex_product(aux2[ir], dvlocin[ir]);
            }
            operator
                .wave_kplusq()
                .wave_r2g(&mut aux2, &mut dvpsi[column..column + npwq])?;
        }
        self.dvqpsi_us_only(ik, uact, dvpsi)
    }

    /// Add the nonlocal part of the bare perturbation to dvpsi.
    pub fn dvqpsi_us_only(&self, ik: usize, uact: &[Z], dvpsi: &mut [Z]) -> Result<()> {
        const eps: f64 = 1.0e-12;
        let ground = &self.ground;
        let ions = ground.ions;
        let npwx = ground.npwx();
        let nbnd = ground.nbnd;
        let ikq = ground.ikqs(ik);
        let vkb = &ions.points[ikq].projectors;
        let nkb = vkb.nkb;
        let tpiba = self.tpiba();
        let becp1 = &self.becp1[ik];
        let alphap = &self.alphap[ik];
        storage(uact.len(), 3 * self.nat)?;
        let mut ps1 = vec![ZERO; product(nkb, nbnd)?];
        let mut ps2 = vec![ZERO; product(ps1.len(), 3)?];
        for ibnd in 0..nbnd {
            // Each atom owns its rows, so the atoms can be visited in
            // projector order instead of input order.
            for site in &ions.blocks {
                let mu = 3 * site.na;
                if modulus(uact[mu]) + modulus(uact[mu + 1]) + modulus(uact[mu + 2]) <= eps {
                    continue;
                }
                for (ikb, jkb, deff) in site.pairs(site.block(&ions.dvan)?) {
                    let column = jkb + ibnd * nkb;
                    for ipol in 0..3 {
                        let first = &mut ps1[ikb + ibnd * nkb];
                        *first = complex_sum(
                            *first,
                            complex_product(
                                real_complex_product(deff, alphap[ipol][column]),
                                uact[mu + ipol],
                            ),
                        );
                        let second = &mut ps2[ikb + nkb * (ibnd + nbnd * ipol)];
                        *second = complex_sum(
                            *second,
                            complex_real_product(
                                complex_product(
                                    complex_product(
                                        real_complex_product(deff, becp1[column]),
                                        Z { re: 0.0, im: -1.0 },
                                    ),
                                    uact[mu + ipol],
                                ),
                                tpiba,
                            ),
                        );
                    }
                }
            }
        }
        let npwq = ground.ngk(ikq);
        if nkb > 0 {
            ZGEMM(
                b'N',
                b'N',
                dimension(npwq)?,
                dimension(nbnd)?,
                dimension(nkb)?,
                ONE,
                &vkb.vkb,
                dimension(npwx)?,
                &ps1,
                dimension(nkb)?,
                ONE,
                dvpsi,
                dimension(npwx)?,
            )?;
        }
        let kg = kplusg(ions, ikq)?;
        let mut aux = vec![ZERO; npwx];
        let mut temp_dvpsi = vec![ZERO; npwx];
        for ipol in 0..3 {
            for ikb in 0..nkb {
                let mut ok = false;
                for ibnd in 0..nbnd {
                    ok = ok || modulus(ps2[ikb + nkb * (ibnd + nbnd * ipol)]) > eps;
                }
                if !ok {
                    continue;
                }
                for ig in 0..npwq {
                    aux[ig] = complex_real_product(vkb.vkb[ig + ikb * npwx], kg[ig][ipol]);
                }
                for ibnd in 0..nbnd {
                    temp_dvpsi[..npwq].fill(ZERO);
                    ZAXPY(
                        dimension(npwq)?,
                        &Cell::new(ps2[ikb + nkb * (ibnd + nbnd * ipol)]),
                        Cell::from_mut(&mut aux[..npwq]).as_slice_of_cells(),
                        1,
                        Cell::from_mut(&mut temp_dvpsi[..npwq]).as_slice_of_cells(),
                        1,
                    )?;
                    add(
                        &mut dvpsi[ibnd * npwx..ibnd * npwx + npwq],
                        &temp_dvpsi[..npwq],
                    );
                }
            }
        }
        Ok(())
    }

    /// Add to the dynamical matrix the terms that contain the response of
    /// the nper perturbations starting at the mode nu_i0: the nonlocal one
    /// with the response orbitals of buffers and the local one with drhos.
    pub fn drhodv(
        &mut self,
        nu_i0: usize,
        nper: usize,
        drhos: &[Z],
        buffers: &ResponseBuffers,
    ) -> Result<()> {
        let ions = self.ground.ions;
        let npwx = self.ground.npwx();
        let nbnd = self.ground.nbnd;
        let nksq = self.ground.nksq();
        let nmodes = 3 * self.nat;
        let tpiba = self.tpiba();
        let size = product(npwx, nbnd)?;
        storage(buffers.dpsi.len(), product(nper, nksq)?)?;
        let mut dynwrk = vec![ZERO; nmodes * nmodes];
        let mut wdyn = vec![ZERO; nmodes * nmodes];
        for ik in 0..nksq {
            let (ikk, ikq) = (self.ground.ikks(ik), self.ground.ikqs(ik));
            let npwq = self.ground.ngk(ikq);
            let vkb = &ions.points[ikq].projectors;
            let kg = kplusg(ions, ikq)?;
            let mut dbecq = Vec::with_capacity(nper);
            let mut dalpq: Vec<[Vec<Z>; 3]> = Vec::with_capacity(nper);
            for mu in 0..nper {
                let nrec = mu * nksq + ik;
                let dpsi = &buffers.dpsi[nrec];
                storage(dpsi.len(), size)?;
                dbecq.push(vkb.overlap_matrix(npwx, npwq, nbnd, dpsi)?);
                let mut gradients: [Vec<Z>; 3] = Default::default();
                for ipol in 0..3 {
                    gradients[ipol] = self.weighted_overlaps(ikq, &kg, dpsi, |psi, kg| {
                        complex_real_product(psi, kg[ipol])
                    })?;
                }
                dalpq.push(gradients);
            }
            let fact = Z { re: 0.0, im: tpiba };
            for ipert in 0..nper {
                for ipol in 0..3 {
                    // becscal scales every projection with ZSCAL.
                    for value in &mut dalpq[ipert][ipol] {
                        *value = complex_product(fact, *value);
                    }
                }
            }
            self.drhodvnl(ik, ikk, nper, nu_i0, &mut dynwrk, &dbecq, &dalpq)?;
        }
        for nu_i in 0..nmodes {
            for nu_j in 0..nmodes {
                let mut ps = ZERO;
                for na_jcart in 0..nmodes {
                    ps = complex_sum(
                        ps,
                        complex_product(
                            dynwrk[nu_i + nmodes * na_jcart],
                            self.u[na_jcart + nmodes * nu_j],
                        ),
                    );
                }
                let entry = &mut wdyn[nu_i + nmodes * nu_j];
                *entry = complex_sum(*entry, ps);
            }
        }
        self.drhodvloc(nu_i0, nper, drhos, &mut wdyn)?;
        self.add_to_dyn(&wdyn);
        Ok(())
    }

    /// dyn = dyn + term and dyn_rec = dyn_rec + term
    fn add_to_dyn(&mut self, term: &[Z]) {
        add(&mut self.r#dyn, term);
        add(&mut self.dyn_rec, term);
    }

    /// Nonlocal term of drhodv at one k point, added to wdyn(nu,mu) with
    /// nu a pattern and mu a Cartesian displacement. dbecq and dalpq hold
    /// the projections of the response orbitals and of their gradients.
    pub fn drhodvnl(
        &self,
        ik: usize,
        ikk: usize,
        nper: usize,
        nu_i0: usize,
        wdyn: &mut [Z],
        dbecq: &[Vec<Z>],
        dalpq: &[[Vec<Z>; 3]],
    ) -> Result<()> {
        let ground = &self.ground;
        let ions = ground.ions;
        let nbnd = ground.nbnd;
        let vkb = &ions.points[ikk].projectors;
        let nkb = vkb.nkb;
        let nmodes = 3 * self.nat;
        let becp1 = &self.becp1[ik];
        let alphap = &self.alphap[ik];
        storage(wdyn.len(), nmodes * nmodes)?;
        if dbecq.len() < nper || dalpq.len() < nper {
            return Err("drhodvnl: inconsistent number of perturbations".into());
        }
        let mut ps1 = vec![ZERO; product(nkb, nbnd)?];
        let mut ps2 = vec![ZERO; product(ps1.len(), 3)?];
        let mut dynwrk = vec![ZERO; nmodes * nmodes];
        for ibnd in 0..nbnd {
            let band = ibnd * nkb;
            for site in &ions.blocks {
                for (ikb, jkb, deff) in site.pairs(site.block(&ions.dvan)?) {
                    ps1[ikb + band] = complex_sum(
                        ps1[ikb + band],
                        real_complex_product(deff, becp1[jkb + band]),
                    );
                    for ipol in 0..3 {
                        let second = &mut ps2[ikb + nkb * (ibnd + nbnd * ipol)];
                        *second = complex_sum(
                            *second,
                            real_complex_product(deff, alphap[ipol][jkb + band]),
                        );
                    }
                }
            }
        }
        let wk = ground.wk(ikk)?;
        for site in &ions.blocks {
            for ipol in 0..3 {
                let mu = 3 * site.na + ipol;
                for ibnd in 0..nbnd {
                    for ih in 0..site.nh {
                        let ikb = site.ofsbeta + ih;
                        for iper in 0..nper {
                            let nu = nu_i0 + iper;
                            let terms = complex_sum(
                                complex_product(
                                    ps2[ikb + nkb * (ibnd + nbnd * ipol)],
                                    dbecq[iper][ikb + ibnd * nkb].conj(),
                                ),
                                complex_product(
                                    ps1[ikb + ibnd * nkb],
                                    dalpq[iper][ipol][ikb + ibnd * nkb].conj(),
                                ),
                            );
                            let entry = &mut dynwrk[nu + nmodes * mu];
                            *entry = complex_sum(*entry, real_complex_product(2.0 * wk, terms));
                        }
                    }
                }
            }
        }
        add(wdyn, &dynwrk);
        Ok(())
    }

    /// The integral over the cell of conj(left) * right for two fields on
    /// the FFT grid: dot_product(left, right) * omega / (nr1 * nr2 * nr3).
    fn grid_overlap(&self, left: &[Z], right: &[Z]) -> Result<Z> {
        let ions = self.ground.ions;
        let grid = ions.basis.dimensions();
        let overlap = ZDOTC(dimension(ions.basis.nnr())?, left, 1, right, 1)?;
        Ok(complex_quotient(
            complex_real_product(overlap, ions.omega),
            Z::from_real(f64::from(grid.nr1 * grid.nr2 * grid.nr3)),
        ))
    }

    /// Local term of drhodv: the integral of the density response drhos of
    /// each perturbation with the bare local potential of every pattern.
    pub fn drhodvloc(&self, nu_i0: usize, npe: usize, drhos: &[Z], wdyn: &mut [Z]) -> Result<()> {
        let nnr = self.ground.ions.basis.nnr();
        let nmodes = 3 * self.nat;
        storage(drhos.len(), product(nnr, npe)?)?;
        storage(wdyn.len(), nmodes * nmodes)?;
        let mut dvloc = vec![ZERO; nnr];
        let mut dynwrk = vec![ZERO; nmodes * nmodes];
        for nu_j in 0..nmodes {
            self.compute_dvloc(self.pattern(nu_j), false, &mut dvloc)?;
            for (ipert, drho) in drhos.chunks_exact(nnr).enumerate() {
                let entry = &mut dynwrk[nu_i0 + ipert + nmodes * nu_j];
                *entry = complex_sum(*entry, self.grid_overlap(drho, &dvloc)?);
            }
        }
        add(wdyn, &dynwrk);
        Ok(())
    }

    /// Without augmentation charges this only resets the partial matrix
    /// of the representation.
    pub fn drhodvus(&mut self) {
        self.dyn_rec.fill(ZERO);
    }

    /// Add the term of the dynamical matrix that couples the density
    /// response drhop of the npe perturbations starting at imode0 to the
    /// displaced core charge of every mode.
    pub fn dynmat_nlcc(&mut self, imode0: usize, drhop: &[Z], npe: usize) -> Result<()> {
        if !self.nlcc_any {
            return Ok(());
        }
        let nnr = self.ground.ions.basis.nnr();
        let nmodes = 3 * self.nat;
        if drhop.len() < product(nnr, npe)? {
            return Err("dynmat_nlcc: truncated density response".into());
        }
        let mut drhoc = vec![ZERO; nnr];
        let mut dvaux = vec![ZERO; nnr];
        let mut dyn1 = vec![ZERO; nmodes * nmodes];
        for ipert in 0..npe {
            let mode = imode0 + ipert;
            self.addcore(self.pattern(mode), &mut drhoc)?;
            dvaux.fill(ZERO);
            dv_of_drho_xc(
                self.ground.ions,
                &self.control,
                &mut dvaux,
                Some(&drhop[ipert * nnr..(ipert + 1) * nnr]),
                Some(&drhoc),
            )?;
            // The modes of every representation in turn. fac, the inverse
            // of the number of spin channels, is one.
            for mode1 in 0..nmodes {
                self.addcore(self.pattern(mode1), &mut drhoc)?;
                let entry = &mut dyn1[mode + nmodes * mode1];
                *entry = complex_sum(*entry, self.grid_overlap(&dvaux, &drhoc)?);
            }
        }
        self.add_to_dyn(&dyn1);
        Ok(())
    }
}
