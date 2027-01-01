//! Periodic stress in Ry per cubic bohr, with complex bands and scalar
//! projectors. QE 7.6 PW/src/stress.f90, Copyright (C) 2001-2022 Quantum
//! ESPRESSO group. stres_{loc,har,ewa,knl,us}.f90, Copyright (C) 2001-2023,
//! 2001-2007, 2001-2009, 2001-2007 and 2001-2024 Quantum ESPRESSO group.
//! stres_{cc,gradcorr}.f90, Copyright (C) 2001-2023 and 2001-2025 Quantum
//! ESPRESSO Foundation. GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::becmod::calbec_k;
use super::compute_deff::Coupling;
use super::electrons::{Density, Result, StationaryIons};
use super::fft_scalar_FFTW::storage;
use super::nonlocal::{Projectors, SiteBlock, dimension, product};
use super::self_consistency::ScfResult;
use super::uspp_init::ProjectorSet;
use crate::cell::dot;
use crate::constants::{e2, eps8, fpi, tpi};
use crate::fortran::{Complex64 as Z, FArray};
use crate::math::erfc;
use crate::precision::{
    complex_product, complex_quotient, complex_real_product, complex_sum, real_complex_product,
};

type Tensor = [[f64; 3]; 3];
const ZERO: Tensor = [[0.; 3]; 3];

/// Accumulate one source expression for each independent tensor element.
fn lower(a: &mut Tensor, mut value: impl FnMut(usize, usize) -> f64) {
    for (l, row) in a.iter_mut().enumerate() {
        for (m, x) in row.iter_mut().enumerate().take(l + 1) {
            *x += value(l, m);
        }
    }
}

fn diagonal(a: &mut Tensor, value: f64) {
    for (l, row) in a.iter_mut().enumerate() {
        row[l] += value;
    }
}

fn mirror(a: &mut Tensor) {
    for l in 0..3 {
        for m in 0..l {
            a[m][l] = a[l][m];
        }
    }
}

impl StationaryIons {
    /// Scalar, three-dimensional periodic stress without fields, Hubbard
    /// corrections or dispersion. Indices here are Cartesian row, column.
    pub fn stress(&self, scf: &ScfResult) -> Result<Tensor> {
        if !scf.converged {
            return Err("stress requires converged orbitals".into());
        }
        let rho = &scf.state.rho;
        let rhog = self
            .basis
            .density_grid()?
            .rho_r2g_1spin(&rho.of_r[..self.basis.nnr()])?;
        let g = self.basis.g().as_defined_slice()?;
        let sigmaloc = self.stres_loc(&rhog, g)?;
        let sigmahar = self.stres_har(&rhog, g, scf.potential.ehart);
        let mut sigmaxc = ZERO;
        diagonal(
            &mut sigmaxc,
            -(scf.potential.etxc - scf.potential.vtxc) / self.omega,
        );
        self.stres_gradcorr(rho, &mut sigmaxc)?;
        let sigmaxcc = self.stres_cc(rho, g)?;
        let sigmaewa = self.stres_ewa(g)?;
        let (sigmanlc, sigmakin) = self.stres_knl(scf)?;
        let mut sigma = std::array::from_fn(|l| {
            std::array::from_fn(|m| {
                sigmakin[l][m]
                    + sigmaloc[l][m]
                    + sigmahar[l][m]
                    + sigmaxc[l][m]
                    + sigmaxcc[l][m]
                    + sigmaewa[l][m]
                    + sigmanlc[l][m]
            })
        });
        if let Some(sym) = self.symmetry() {
            sym.symmatrix(&mut sigma)?;
        }
        if sigma.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite stress".into());
        }
        Ok(sigma)
    }

    fn stres_loc(&self, rhog: &[Z], g: &[f64]) -> Result<Tensor> {
        let mut sigmaloc = ZERO;
        let mut evloc = 0.;
        let start = self.basis.gstart() as usize - 1;
        if start == 1 {
            for sp in &self.species {
                evloc += complex_product(rhog[0], sp.strf[0]).re * sp.vloc[0];
            }
        }
        for sp in &self.species {
            for (ng, z) in rhog.iter().enumerate().skip(start) {
                evloc += complex_product(z.conj(), sp.strf[ng]).re * sp.vloc[ng];
            }
        }
        for sp in &self.species {
            let dvloc = sp.local_table.dvloc_of_g(self.basis.gg(), self.tpiba2)?;
            let mut partial = ZERO;
            for (ng, v) in g.chunks_exact(3).enumerate() {
                let spart = complex_product(rhog[ng].conj(), sp.strf[ng]).re * 2. * dvloc[ng];
                lower(&mut partial, |l, m| spart * v[l] * v[m]);
            }
            lower(&mut sigmaloc, |l, m| partial[l][m] * self.tpiba2);
        }
        diagonal(&mut sigmaloc, evloc);
        mirror(&mut sigmaloc);
        Ok(sigmaloc)
    }

    fn stres_har(&self, rhog: &[Z], g: &[f64], ehart: f64) -> Tensor {
        let mut sigmahar = ZERO;
        for (ig, v) in g
            .chunks_exact(3)
            .enumerate()
            .skip(self.basis.gstart() as usize - 1)
        {
            let g2 = self.basis.gg()[ig];
            let shart = complex_product(rhog[ig], rhog[ig].conj()).re / g2;
            lower(&mut sigmahar, |l, m| shart * 2. * v[l] * v[m] / g2);
        }
        for x in sigmahar.iter_mut().flatten() {
            *x = fpi * e2 * (*x / self.tpiba2) * 0.5;
        }
        diagonal(&mut sigmahar, -ehart / self.omega);
        mirror(&mut sigmahar);
        sigmahar.map(|row| row.map(|x| -x))
    }

    fn stres_gradcorr(&self, rho: &Density, sigmaxc: &mut Tensor) -> Result<()> {
        if !self.dft.isgradient {
            return Ok(());
        }
        let mut sigma_gradcorr = ZERO;
        if self.nspin == 1 {
            let (grho, terms) = self.gradient_terms(&mut rho.of_r.clone(), &rho.of_g)?;
            for (v, t) in grho.iter().zip(terms) {
                let v2xc = e2 * (t.v2x + t.v2c);
                lower(&mut sigma_gradcorr, |l, m| v[l] * v[m] * v2xc);
            }
        } else {
            let spins = self
                .spin_gradient_terms(&rho.of_r, &rho.of_g, |rho, m, core| (rho + m + core) / 2.0)?;
            for ([up, dw], t) in spins.grho.iter().zip(&spins.terms) {
                let v2xc_uu = e2 * (t.v2x[0] + t.v2c[0]);
                let v2xc_dd = e2 * (t.v2x[1] + t.v2c[1]);
                lower(&mut sigma_gradcorr, |l, m| up[l] * up[m] * v2xc_uu);
                lower(&mut sigma_gradcorr, |l, m| dw[l] * dw[m] * v2xc_dd);
                lower(&mut sigma_gradcorr, |l, m| {
                    (up[l] * dw[m] + dw[m] * up[l]) * t.v2c_ud * e2
                });
            }
        }
        let n = self.basis.nnr() as f64;
        lower(sigmaxc, |l, m| sigma_gradcorr[l][m] / n);
        mirror(sigmaxc);
        Ok(())
    }

    fn stres_cc(&self, rho: &Density, g: &[f64]) -> Result<Tensor> {
        let mut sigmaxcc = ZERO;
        if !self.has_nlcc() {
            return Ok(sigmaxcc);
        }
        let vaux = self.vxc_g(rho)?;
        let tpiba = tpi / self.cell.alat;
        let mut sigmadiag = 0.;
        for sp in &self.species {
            let Some(core) = &sp.rhocg else { continue };
            for (ng, v) in g.chunks_exact(3).enumerate() {
                let factor = complex_product(vaux[ng].conj(), sp.strf[ng]).re;
                sigmadiag += factor * core.rhocg[ng];
                if ng < self.basis.gstart() as usize - 1 {
                    continue;
                }
                let sigma_rid = factor * core.drhocg[ng] * tpiba / self.basis.gg()[ng].sqrt();
                // The source forms xy and xz with x first, and zy with z first.
                lower(&mut sigmaxcc, |l, m| {
                    if m == 0 {
                        sigma_rid * v[m] * v[l]
                    } else {
                        sigma_rid * v[l] * v[m]
                    }
                });
            }
        }
        diagonal(&mut sigmaxcc, sigmadiag);
        mirror(&mut sigmaxcc);
        Ok(sigmaxcc)
    }

    fn stres_ewa(&self, g: &[f64]) -> Result<Tensor> {
        let alpha = self.ewald_alpha(2.9, 1.0e-7)?;
        let mut sigmaewa = ZERO;
        let mut sdewald = tpi * e2 / 4. / alpha * (self.nelec / self.omega).powi(2);
        for (ng, v) in g
            .chunks_exact(3)
            .enumerate()
            .skip(self.basis.gstart() as usize - 1)
        {
            let g2 = self.basis.gg()[ng] * self.tpiba2;
            let g2a = g2 / 4. / alpha;
            // stres_ewa evaluates the phase directly in Cartesian coordinates.
            let mut rhostar = Z::default();
            for (na, &tau) in self.cell.tau.iter().enumerate() {
                let arg = dot([v[0], v[1], v[2]], tau) * tpi;
                rhostar = complex_sum(
                    rhostar,
                    real_complex_product(
                        self.site(na).zv,
                        Z {
                            re: arg.cos(),
                            im: arg.sin(),
                        },
                    ),
                );
            }
            rhostar = complex_quotient(rhostar, Z::from_real(self.omega));
            let sewald = tpi * e2 * (-g2a).exp() / g2 * rhostar.re.hypot(rhostar.im).powi(2);
            sdewald -= sewald;
            lower(&mut sigmaewa, |l, m| {
                sewald * self.tpiba2 * 2. * v[l] * v[m] / g2 * (g2a + 1.)
            });
        }
        diagonal(&mut sigmaewa, sdewald);
        self.ewald_pairs(alpha, true, |na, nb, rr, r| {
            let fac = -e2 / 2. / self.omega
                * self.cell.alat.powi(2)
                * self.site(na).zv
                * self.site(nb).zv
                / rr.powi(3)
                * (erfc(alpha.sqrt() * rr)
                    + rr * (8. * alpha / tpi).sqrt() * (-alpha * rr.powi(2)).exp());
            lower(&mut sigmaewa, |l, m| fac * r[l] * r[m]);
        })?;
        mirror(&mut sigmaewa);
        Ok(sigmaewa.map(|row| row.map(|x| -x)))
    }

    fn stres_knl(&self, scf: &ScfResult) -> Result<(Tensor, Tensor)> {
        let state = &scf.state;
        let mut sigmakin = ZERO;
        let mut sigmanlc = ZERO;
        let lda = self.basis.npwx() as usize;
        let nks = self.points.len();
        let nbnd = state.wg.len() / nks;
        storage(state.wg.len(), product(nbnd, nks)?)?;
        storage(state.solver.e.len(), state.wg.len())?;
        let count = product(lda, nbnd)?;
        storage(state.evc.len(), product(count, nks)?)?;
        // Projector storage is species-major. The scalar sum in stres_us_k
        // traverses atoms in input order, so index the same blocks by na.
        let mut sites = self.blocks.clone();
        sites.sort_by_key(|site| site.na);
        for (ik, point) in self.points.iter().enumerate() {
            let coupling = self.coupling(dimension(ik + 1)?, &scf.effective)?;
            let set = self.projector_set(dimension(ik + 1)?)?;
            let gk = set.gk()?;
            let evc = &state.evc[ik * count..(ik + 1) * count];
            let bands = ik * nbnd..(ik + 1) * nbnd;
            let (wg, et) = (&state.wg[bands.clone()], &state.solver.e[bands]);
            lower(&mut sigmakin, |l, m| {
                let mut sigma = 0.;
                for (column, &weight) in evc.chunks_exact(lda).zip(wg) {
                    for (&z, v) in column.iter().zip(&gk) {
                        sigma += weight * v[l] * v[m] * complex_product(z.conj(), z).re;
                    }
                }
                sigma
            });
            let stress = BandStress {
                p: &point.projectors,
                coupling,
                set,
                sites: &sites,
                gk: &gk,
                evc,
                wg,
                et,
            };
            stress.stres_us(&mut sigmanlc)?;
        }
        self.addusstress(&scf.potential.v, &state.becsum, &mut sigmanlc)?;
        mirror(&mut sigmakin);
        mirror(&mut sigmanlc);
        sigmakin = sigmakin.map(|row| row.map(|x| e2 / self.omega * x));
        sigmanlc = sigmanlc.map(|row| row.map(|x| -x / self.omega));
        if let Some(sym) = self.symmetry() {
            sym.symmatrix(&mut sigmakin)?;
            sym.symmatrix(&mut sigmanlc)?;
        }
        Ok((sigmanlc, sigmakin))
    }
}

struct BandStress<'a> {
    p: &'a Projectors,
    coupling: Coupling<'a>,
    set: ProjectorSet<'a>,
    sites: &'a [SiteBlock],
    gk: &'a [[f64; 3]],
    evc: &'a [Z],
    wg: &'a [f64],
    et: &'a [f64],
}

impl BandStress<'_> {
    fn stres_us(&self, sigmanlc: &mut Tensor) -> Result<()> {
        if self.p.nkb == 0 {
            return Ok(());
        }
        let npwx = self.set.basis.npwx() as usize;
        let becp = self
            .p
            .overlap_matrix(npwx, self.gk.len(), self.wg.len(), self.evc)?;
        let qm1 = self
            .gk
            .iter()
            .map(|&v| {
                let q = dot(v, v).sqrt();
                if q > eps8 { 1. / q } else { 0. }
            })
            .collect::<Vec<_>>();
        self.stres_us_k(sigmanlc, npwx, &becp, &qm1)
    }

    fn stres_us_k(
        &self,
        sigmanlc: &mut Tensor,
        npwx: usize,
        becp: &[Z],
        qm1: &[f64],
    ) -> Result<()> {
        let nkb = self.p.nkb;
        let nbnd = self.wg.len();
        let contract = |becd: &[Z]| -> Result<f64> {
            let mut sigmaij = 0.;
            for site in self.sites {
                site.contract(
                    nkb,
                    self.coupling,
                    self.et,
                    self.wg,
                    becp,
                    becd,
                    &mut sigmaij,
                )?;
            }
            Ok(sigmaij)
        };
        diagonal(sigmanlc, -contract(becp)?);
        let mut vkb = vec![Z::default(); product(npwx, nkb)?];
        let mut becd = FArray::uninitialized([nkb, nbnd], [1, 1])?;
        let mut add = |dvkb: &[Z], ipol: usize, radial: bool| -> Result<()> {
            storage(dvkb.len(), vkb.len())?;
            for jpol in ipol..3 {
                for (col, dcol) in vkb.chunks_exact_mut(npwx).zip(dvkb.chunks_exact(npwx)) {
                    for (i, g) in self.gk.iter().enumerate() {
                        col[i] = if radial {
                            let first = complex_real_product(dcol[i], g[ipol]);
                            complex_real_product(complex_real_product(first, g[jpol]), qm1[i])
                        } else {
                            complex_real_product(dcol[i], g[jpol])
                        };
                    }
                }
                calbec_k(self.gk.len(), &vkb, self.evc, &mut becd, Some(nbnd), npwx)?;
                sigmanlc[ipol][jpol] -= 2. * contract(becd.as_defined_slice()?)?;
            }
            Ok(())
        };
        let dvkb = self.set.gen_us_dj()?;
        for i in 0..3 {
            add(&dvkb, i, true)?;
        }
        if self.set.species.iter().any(|sp| sp.atom.lmaxkb > 0) {
            // The unit vectors xyz of the Cartesian axes.
            for i in 0..3 {
                let mut u = [0.; 3];
                u[i] = 1.;
                add(&self.set.gen_us_dy(u)?, i, false)?;
            }
        }
        for i in 0..3 {
            for j in 0..i {
                sigmanlc[i][j] = sigmanlc[j][i];
            }
        }
        Ok(())
    }
}
