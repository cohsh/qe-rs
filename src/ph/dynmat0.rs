//! Part of the dynamical matrix that needs no response, QE 7.6 PHonon/PH.
//! dynmat0.f90, Copyright (C) 2001-2018 Quantum ESPRESSO group.
//! dynmat_us.f90, Copyright (C) 2001-2007 Quantum ESPRESSO group.
//! d2ionq.f90, Copyright (C) 2001 PWSCF group. dynmatcc.f90, Copyright (C)
//! 2001-2016 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spin channel and norm-conserving projectors on a single FFT grid.
//! The augmentation term of addusdynmat, the two-dimensional cutoff, the
//! dispersion corrections, the Hubbard term, the selection of atoms, the
//! single-mode branch and MPI reductions are not included.

#![allow(
    non_upper_case_globals,
    clippy::needless_range_loop,
    reason = "Keep the original names and indices"
)]

use super::dfpt::shifted_shells;
use super::geometry::rotate_pattern_add;
use super::phonon::{Phonon, kplusg, set_drhoc};
use crate::cell::dot;
use crate::constants::{e2, fpi, tpi};
use crate::fortran::Complex64 as Z;
use crate::math::erfc;
use crate::precision::{
    complex_difference, complex_product, complex_real_product, complex_sum, real_complex_product,
};
use crate::pw::electrons::Result;
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::nonlocal::{dimension, phase};

const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// Subtract from the diagonal block of the atom na the sum over the G
/// vectors of term(ig, i, j), one Cartesian pair after the other.
fn subtract_g_sum(
    dynwrk: &mut [Z],
    nmodes: usize,
    na: usize,
    ngm: usize,
    term: impl Fn(usize, usize, usize) -> Z,
) {
    for i in 0..3 {
        for j in 0..3 {
            let entry = &mut dynwrk[3 * na + i + nmodes * (3 * na + j)];
            for ig in 0..ngm {
                *entry = complex_difference(*entry, term(ig, i, j));
            }
        }
    }
}

/// dy3(row+1:row+3, column+1:column+3) = op(dy3(...), block)
fn update_block(
    dy3: &mut [Z],
    nmodes: usize,
    row: usize,
    column: usize,
    block: &[[Z; 3]; 3],
    op: fn(Z, Z) -> Z,
) {
    for icart in 0..3 {
        for jcart in 0..3 {
            let entry = &mut dy3[row + icart + nmodes * (column + jcart)];
            *entry = op(*entry, block[icart][jcart]);
        }
    }
}

impl Phonon<'_> {
    /// Sum the terms of the dynamical matrix that need no response: the
    /// second derivative of the bare pseudopotential, the ionic term and
    /// the core correction. dyn_rec keeps a copy of the result.
    pub fn dynmat0_new(&mut self) -> Result<()> {
        self.r#dyn.copy_from_slice(&self.dyn00);
        self.dynmat_us()?;
        self.d2ionq()?;
        self.dynmatcc()?;
        self.dyn_rec.copy_from_slice(&self.r#dyn);
        Ok(())
    }

    /// Expectation value of the second derivative of the bare
    /// pseudopotential with respect to the displacements of one atom.
    pub fn dynmat_us(&mut self) -> Result<()> {
        let ground = &self.ground;
        let ions = ground.ions;
        let nat = self.nat;
        let nmodes = 3 * nat;
        let nbnd = ground.nbnd;
        let tpiba2 = ions.tpiba2;
        let g = ions.g_vectors()?;
        let ngm = g.len();
        let mut dynwrk = vec![ZERO; nmodes * nmodes];
        // rhog(dfftp%nl(ng)) of the valence charge.
        let rho = self
            .rho
            .of_r
            .get(..ions.basis.nnr())
            .ok_or("dynmat_us: truncated charge density")?;
        let rhog = ions.basis.density_grid()?.rho_r2g_1spin(rho)?;
        let mut fac = vec![0.0; ngm];
        for na in 0..nat {
            let tau = ions.cell.tau[na];
            let vloc = &ions.site(na).vloc;
            storage(vloc.len(), ngm)?;
            // gtau and fac do not depend on the Cartesian directions.
            for ng in 0..ngm {
                let gtau = tpi * dot(g[ng], tau);
                fac[ng] = ions.omega
                    * vloc[ng]
                    * tpiba2
                    * (rhog[ng].re * gtau.cos() - rhog[ng].im * gtau.sin());
            }
            subtract_g_sum(&mut dynwrk, nmodes, na, ngm, |ng, icart, jcart| {
                Z::from_real(fac[ng] * g[ng][icart] * g[ng][jcart])
            });
        }
        for ik in 0..ground.nksq() {
            let ikk = ground.ikks(ik);
            let vkb = &ions.points[ikk].projectors;
            let nkb = vkb.nkb;
            let evc = ground.evc_k(ikk);
            let kg = kplusg(ions, ikk)?;
            let mut gammap: [[Vec<Z>; 3]; 3] = Default::default();
            for icart in 0..3 {
                for jcart in 0..=icart {
                    gammap[icart][jcart] = self.weighted_overlaps(ikk, &kg, evc, |psi, kg| {
                        let value = complex_real_product(
                            complex_real_product(complex_real_product(psi, tpiba2), kg[icart]),
                            kg[jcart],
                        );
                        Z {
                            re: -value.re,
                            im: -value.im,
                        }
                    })?;
                    if jcart < icart {
                        gammap[jcart][icart] = gammap[icart][jcart].clone();
                    }
                }
            }
            let becp1 = &self.becp1[ik];
            let alphap = &self.alphap[ik];
            for ibnd in 0..ground.nbnd_occ[ikk] {
                let wgg = self.wg[ibnd + ikk * nbnd];
                let band = ibnd * nkb;
                // The blocks follow the species-major order of the
                // projectors, as the original loops over nt and na.
                for site in &ions.blocks {
                    for icart in 0..3 {
                        for jcart in 0..3 {
                            let gamma = &gammap[icart][jcart];
                            let entry =
                                &mut dynwrk[3 * site.na + icart + nmodes * (3 * site.na + jcart)];
                            for (ikb, jkb, deff) in site.pairs(site.block(&ions.dvan)?) {
                                let (ikb, jkb) = (ikb + band, jkb + band);
                                let terms = complex_sum(
                                    complex_sum(
                                        complex_sum(
                                            complex_product(gamma[ikb].conj(), becp1[jkb]),
                                            complex_product(becp1[ikb].conj(), gamma[jkb]),
                                        ),
                                        complex_product(
                                            alphap[icart][ikb].conj(),
                                            alphap[jcart][jkb],
                                        ),
                                    ),
                                    complex_product(alphap[jcart][ikb].conj(), alphap[icart][jkb]),
                                );
                                *entry =
                                    complex_sum(*entry, real_complex_product(deff * wgg, terms));
                            }
                        }
                    }
                }
            }
        }
        rotate_pattern_add(dimension(nat)?, &self.u, &mut self.r#dyn, &dynwrk)?;
        Ok(())
    }

    /// Second derivative of the Ewald energy of the ions with respect to
    /// the displacements at the wave vector q. The value of alpha that the
    /// original prints is kept in self.alpha.
    pub fn d2ionq(&mut self) -> Result<()> {
        const mxr: usize = 100;
        let ions = self.ground.ions;
        let nat = self.nat;
        let nmodes = 3 * nat;
        let alat = ions.cell.alat;
        let omega = ions.omega;
        let q = self.control.xq;
        let tpiba2 = ions.tpiba2;
        let g = ions.g_vectors()?;
        let gg = ions.basis.gg();
        let ngm = gg.len();
        let zv: Vec<f64> = (0..nat).map(|na| ions.site(na).zv).collect();
        let alpha = ions.ewald_alpha(2.9, 1.0e-9)?;
        self.alpha = alpha;
        let mut dy3 = vec![ZERO; nmodes * nmodes];
        // G-space sum
        let gtq = shifted_shells(ions, q)?;
        // - e2 * fpi * tpiba2 / omega * exp(-x / alpha / 4) / x, zero at x = 0
        let screened = |x: f64| {
            if x.abs() > 1.0e-8 {
                -e2 * fpi * tpiba2 / omega * (-x / alpha / 4.0).exp() / x
            } else {
                0.0
            }
        };
        let facq: Vec<f64> = gtq.iter().map(|&gtq2| screened(gtq2 * tpiba2)).collect();
        let fac: Vec<f64> = gg.iter().map(|&gg2| screened(gg2 * tpiba2)).collect();
        let tau = &ions.cell.tau;
        for na in 0..nat {
            let mut dy2 = [[ZERO; 3]; 3];
            for nb in 0..nat {
                let zvab = zv[na] * zv[nb];
                let dtau: [f64; 3] = std::array::from_fn(|i| tau[na][i] - tau[nb][i]);
                let argq = tpi * dot(q, dtau);
                let mut dy1 = [[ZERO; 3]; 3];
                for ng in 0..ngm {
                    let arg = tpi * dot(g[ng], dtau);
                    let fnat = real_complex_product(
                        fac[ng] * zvab,
                        Z {
                            re: arg.cos(),
                            im: 0.0,
                        },
                    );
                    let facg = real_complex_product(
                        facq[ng] * zvab,
                        Z {
                            re: (arg + argq).cos(),
                            im: (arg + argq).sin(),
                        },
                    );
                    for icart in 0..3 {
                        for jcart in 0..3 {
                            dy1[icart][jcart] = complex_sum(
                                dy1[icart][jcart],
                                complex_real_product(
                                    complex_real_product(facg, q[icart] + g[ng][icart]),
                                    q[jcart] + g[ng][jcart],
                                ),
                            );
                            dy2[icart][jcart] = complex_sum(
                                dy2[icart][jcart],
                                complex_real_product(
                                    complex_real_product(fnat, g[ng][icart]),
                                    g[ng][jcart],
                                ),
                            );
                        }
                    }
                }
                update_block(&mut dy3, nmodes, 3 * na, 3 * nb, &dy1, complex_sum);
            }
            update_block(&mut dy3, nmodes, 3 * na, 3 * na, &dy2, complex_difference);
        }
        // R-space sum
        let rmax = 5.0 / alpha.sqrt() / alat;
        ions.pair_shells(rmax, mxr, true, |na, nb, dtau, r2, r| {
            let rr = r2.sqrt() * alat;
            let ar = alpha.sqrt() * rr;
            let qrg =
                tpi * (q[0] * (r[0] + dtau[0]) + q[1] * (r[1] + dtau[1]) + q[2] * (r[2] + dtau[2]));
            let d2f = (3.0 * erfc(ar)
                + (8.0 / tpi).sqrt() * ar * (3.0 + 2.0 * ar.powi(2)) * (-ar.powi(2)).exp())
                / rr.powi(5);
            let df = (-erfc(ar) - (8.0 / tpi).sqrt() * ar * (-ar.powi(2)).exp()) / rr.powi(3);
            let charges = e2 * zv[na] * zv[nb];
            let wave = real_complex_product(
                charges,
                Z {
                    re: qrg.cos(),
                    im: qrg.sin(),
                },
            );
            // The pair block gains the term with the phase of q and the
            // diagonal block of na loses the same term without it.
            let mut couple = |icart: usize, jcart: usize, factor: f64| {
                let row = 3 * na + icart;
                let entry = &mut dy3[row + nmodes * (3 * nb + jcart)];
                *entry = complex_sum(*entry, complex_real_product(wave, factor));
                let entry = &mut dy3[row + nmodes * (3 * na + jcart)];
                *entry = complex_difference(*entry, Z::from_real(charges * factor));
            };
            for icart in 0..3 {
                for jcart in 0..3 {
                    couple(icart, jcart, d2f * alat * r[icart] * alat * r[jcart]);
                }
                couple(icart, icart, df);
            }
        })?;
        for value in &mut dy3 {
            *value = Z {
                re: -value.re,
                im: -value.im,
            };
        }
        rotate_pattern_add(dimension(nat)?, &self.u, &mut self.r#dyn, &dy3)?;
        Ok(())
    }

    /// Core-correction term of the dynamical matrix that needs no
    /// response. It vanishes without a core charge.
    pub fn dynmatcc(&mut self) -> Result<()> {
        if !self.nlcc_any {
            return Ok(());
        }
        let ions = self.ground.ions;
        let nat = self.nat;
        let nmodes = 3 * nat;
        let tpiba2 = ions.tpiba2;
        let g = ions.g_vectors()?;
        let ngm = g.len();
        let (v, _etxcd, _vtxcd) = ions.v_xc(&self.rho.of_r)?;
        // vxc(dfftp%nl(ig)) after the forward transform.
        let v = v
            .get(..ions.basis.nnr())
            .ok_or("dynmatcc: truncated potential")?;
        let vxc = ions.basis.density_grid()?.rho_r2g_1spin(v)?;
        let q0 = [0.0; 3];
        self.drc = set_drhoc(ions, q0)?;
        let mut dynwrk = vec![ZERO; nmodes * nmodes];
        let mut work = vec![ZERO; ngm];
        for na in 0..nat {
            let tau = ions.cell.tau[na];
            let drc = &self.drc[ions.cell.ityp[na]];
            storage(drc.len(), ngm)?;
            for ig in 0..ngm {
                let exc = complex_real_product(phase(tpi * dot(g[ig], tau)), tpiba2);
                work[ig] = complex_product(real_complex_product(drc[ig], exc), vxc[ig].conj());
            }
            subtract_g_sum(&mut dynwrk, nmodes, na, ngm, |ig, i, j| {
                real_complex_product(g[ig][i] * g[ig][j], work[ig])
            });
        }
        for value in &mut dynwrk {
            *value = complex_real_product(*value, ions.omega);
        }
        self.drc = set_drhoc(ions, self.control.xq)?;
        rotate_pattern_add(dimension(nat)?, &self.u, &mut self.r#dyn, &dynwrk)?;
        Ok(())
    }
}
