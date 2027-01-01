//! Ion forces for the complex, scalar, periodic branch of QE 7.6 with
//! norm-conserving or ultrasoft potentials.
//! PW/src/{force_lc,force_us,force_ew,force_corr,forces}.f90.
//! Copyright (C) 2001-2011, 2001-2024, 2001-2009, 2001-2023 and
//! 2001-2022 Quantum ESPRESSO group, respectively. Shared Ewald terms
//! also follow PW/src/ewald.f90, Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! PW/src/force_cc.f90, Copyright (C) 2001-2007 Quantum ESPRESSO group.
//! One or two collinear spin channels, no external field, constraints or
//! rigid rotation removal. Arrays use Cartesian components in Ry/bohr.
//! The SCF residual correction needs
//! the potential difference saved at the accepted iteration.

use super::{
    becmod::calbec_k,
    compute_becsum::Becsum,
    compute_deff::Coupling,
    electrons::{Result, StationaryIons},
    fft_scalar_FFTW::storage,
    gk_sort::{cartesian_column, cartesian_columns},
    nonlocal::{dimension, product},
    self_consistency::{EffectivePotential, ScfResult},
};
use crate::{
    cell::dot,
    constants::{e2, tpi},
    fortran::{Complex64 as Z, FArray},
    lattice::rgen,
    math::erfc,
    precision::{complex_product, complex_real_product, real_complex_product, scale_parts},
};

type Vectors = Vec<[f64; 3]>;

#[derive(Debug)]
pub struct ForceContributions {
    pub forcelc: Vectors,
    pub forcenl: Vectors,
    pub forceion: Vectors,
    pub forcescc: Vectors,
    pub forcecc: Vectors,
    /// Sum after removing the net force on the periodic cell.
    pub force: Vectors,
}

impl StationaryIons {
    /// QE starts from different trial values and requests different bounds
    /// in ewald and force_ew. Both use the same reciprocal tail estimate.
    pub(crate) fn ewald_alpha(&self, mut alpha: f64, tolerance: f64) -> Result<f64> {
        loop {
            alpha -= 0.1;
            if alpha <= 0. {
                return Err("ewald: optimal alpha not found".into());
            }
            let upperbound = e2
                * self.nelec.powi(2)
                * (2. * alpha / tpi).sqrt()
                * erfc((self.tpiba2 * self.cell.gcutm / 4. / alpha).sqrt());
            if upperbound <= tolerance {
                return Ok(alpha);
            }
        }
    }

    /// Unscaled reciprocal charge and damping factor. The force and
    /// energy divide by G² and tpiba² at different stages.
    pub(super) fn ewald_terms(
        &self,
        alpha: f64,
    ) -> impl Iterator<Item = (usize, f64, Z, f64)> + '_ {
        self.basis
            .gg()
            .iter()
            .enumerate()
            .skip(self.basis.gstart() as usize - 1)
            .map(move |(ig, &gg)| {
                let rhon = self.species.iter().fold(Z::default(), |sum, sp| {
                    crate::precision::complex_sum(
                        sum,
                        real_complex_product(sp.zv, sp.strf[ig].conj()),
                    )
                });
                let decay = (-gg * self.tpiba2 / alpha / 4.).exp();
                (ig, gg, rhon, decay)
            })
    }

    /// Each ordered ion pair uses the original rgen shell order. The
    /// energy includes periodic copies at the same site and radius 4,
    /// while the force skips those sites and uses radius 5.
    pub(super) fn ewald_pairs(
        &self,
        alpha: f64,
        include_self: bool,
        mut visit: impl FnMut(usize, usize, f64, [f64; 3]),
    ) -> Result<()> {
        let alat = self.cell.alat;
        let rmax = if include_self {
            4. / alpha.sqrt() / alat
        } else {
            5. / (alpha.sqrt() * alat)
        };
        self.pair_shells(rmax, 50, include_self, |na, nb, _, r2, r| {
            visit(na, nb, r2.sqrt() * alat, r)
        })
    }

    /// Cartesian G vectors in units of 2 pi / alat, in the order of gg.
    pub(crate) fn g_vectors(&self) -> Result<Vec<[f64; 3]>> {
        Ok(cartesian_columns(self.basis.g())?)
    }

    /// Cartesian G vectors of the plane waves at the zero-based k point
    /// ik, in units of 2 pi / alat and in the order of igk_k.
    fn g_at_k(&self, ik: usize) -> Result<Vec<[f64; 3]>> {
        let (_, igk) = self.basis.klist().plane_waves(dimension(ik + 1)?)?;
        igk.iter()
            .map(|&j| Ok(cartesian_column(self.basis.g(), j)?))
            .collect()
    }

    /// Lattice shells of every ordered ion pair inside rmax, in rgen
    /// order. The visitor receives the pair, dtau, the squared length and
    /// the shifted lattice vector, all in units of alat.
    pub(crate) fn pair_shells(
        &self,
        rmax: f64,
        mxr: usize,
        include_self: bool,
        mut visit: impl FnMut(usize, usize, [f64; 3], f64, [f64; 3]),
    ) -> Result<()> {
        let mut r = vec![[0.; 3]; mxr];
        let mut r2 = vec![0.; mxr];
        for (na, a) in self.cell.tau.iter().enumerate() {
            for (nb, b) in self.cell.tau.iter().enumerate() {
                if !include_self && na == nb {
                    continue;
                }
                let dtau = std::array::from_fn(|i| a[i] - b[i]);
                let nrm = rgen(
                    dtau,
                    rmax,
                    dimension(mxr)?,
                    self.cell.at,
                    self.bg,
                    &mut r,
                    &mut r2,
                )?;
                for n in 0..nrm {
                    visit(na, nb, dtau, r2[n], r[n]);
                }
            }
        }
        Ok(())
    }

    /// The three reciprocal force terms evaluate the same phase at an
    /// atomic position. Each closure preserves its own product order.
    fn reciprocal_force(
        &self,
        term: impl Fn(usize, usize, f64, f64, [f64; 3]) -> [f64; 3],
    ) -> Result<Vectors> {
        let g = self.basis.g().as_defined_slice()?;
        let mut result = vec![[0.; 3]; self.cell.tau.len()];
        for (na, &tau) in self.cell.tau.iter().enumerate() {
            for (ig, column) in g
                .chunks_exact(3)
                .enumerate()
                .skip(self.basis.gstart() as usize - 1)
            {
                let column: [f64; 3] = column.try_into()?;
                let arg = dot(column, tau) * tpi;
                let deltas = term(na, ig, arg.sin(), arg.cos(), column);
                for (component, value) in result[na].iter_mut().zip(deltas) {
                    *component += value;
                }
            }
        }
        Ok(result)
    }

    /// Local pseudopotential action on the output charge density. The
    /// reciprocal shell table was expanded by setlocal during cell setup.
    pub fn force_lc(&self, rho: &[f64]) -> Result<Vectors> {
        let aux = self.basis.density_grid()?.rho_r2g_1spin(rho)?;
        let mut forcelc = self.reciprocal_force(|na, ig, s, c, g| {
            let arg = self.site(na).vloc[ig] * (s * aux[ig].re + c * aux[ig].im);
            g.map(|x| x * arg)
        })?;
        for x in forcelc.iter_mut().flatten() {
            *x = *x * self.omega * tpi / self.cell.alat;
        }
        Ok(forcelc)
    }

    /// Ionic Ewald term with full complex G storage.
    pub fn force_ew(&self) -> Result<Vectors> {
        let alpha = self.ewald_alpha(1.1, 1.0e-6)?;
        let mut aux = vec![Z::default(); self.basis.gg().len()];
        for (ig, gg, rhon, decay) in self.ewald_terms(alpha) {
            let z = scale_parts(rhon, decay);
            let denominator = gg * self.tpiba2;
            aux[ig] = Z {
                re: z.re / denominator,
                im: z.im / denominator,
            };
        }
        let mut forceion = self.reciprocal_force(|_, ig, s, c, g| {
            let sumnb = c * aux[ig].im - s * aux[ig].re;
            g.map(|x| x * sumnb)
        })?;
        let fact = 2.;
        for (na, f) in forceion.iter_mut().enumerate() {
            for x in f {
                *x = -self.site(na).zv * fact * e2 * tpi.powi(2) / self.omega / self.cell.alat * *x;
            }
        }
        self.ewald_pairs(alpha, false, |na, nb, rr, r| {
            let fact = self.site(na).zv * self.site(nb).zv * e2 / rr.powi(2)
                * (erfc(alpha.sqrt() * rr) / rr
                    + (8. * alpha / tpi).sqrt() * (-alpha * rr.powi(2)).exp())
                * self.cell.alat;
            for (x, component) in forceion[na].iter_mut().zip(r) {
                *x -= fact * component;
            }
        })?;
        Ok(forceion)
    }

    /// The nonlocal matrices at one k point for the forces and the stress.
    pub(super) fn coupling<'a>(
        &'a self,
        ik: i32,
        potential: &'a EffectivePotential,
    ) -> Result<Coupling<'a>> {
        Ok(Coupling {
            deeq: self.spin_potential(ik, potential)?.deeq,
            qq_at: self.qq_at(),
        })
    }

    /// Nonlocal term of the bands evc(npwx,nbnd,nks) with their weights and
    /// energies et(nbnd,nks), without the change of the augmentation charges
    /// in the potential.
    fn force_us_k(
        &self,
        evc: &[Z],
        wg: &[f64],
        et: &[f64],
        potential: &EffectivePotential,
    ) -> Result<Vectors> {
        let nat = self.cell.tau.len();
        let mut forcenl = vec![[0.; 3]; nat];
        let nkb = self.points[0].projectors.nkb;
        if nkb == 0 {
            return Ok(forcenl);
        }
        let lda = self.basis.npwx() as usize;
        let nks = self.points.len();
        if nks == 0 || wg.len() % nks != 0 {
            return Err("inconsistent k points and weights".into());
        }
        let nbnd = wg.len() / nks;
        if nbnd == 0 {
            return Err("no force bands".into());
        }
        let count = product(lda, nbnd)?;
        storage(evc.len(), product(count, nks)?)?;
        storage(et.len(), wg.len())?;
        let tpiba = tpi / self.cell.alat;
        let mut vkb1 = vec![Z::default(); product(lda, nkb)?];
        let mut becd = FArray::uninitialized([nkb, nbnd], [1, 1])?;
        for (ik, point) in self.points.iter().enumerate() {
            let p = &point.projectors;
            let npw = point.npw;
            if npw > lda || p.nkb != nkb {
                return Err("inconsistent projector dimensions".into());
            }
            let coupling = self.coupling(dimension(ik + 1)?, potential)?;
            let evc = &evc[ik * count..(ik + 1) * count];
            let bands = ik * nbnd..(ik + 1) * nbnd;
            let (wg, et) = (&wg[bands.clone()], &et[bands]);
            let becp = p.overlap_matrix(lda, npw, nbnd, evc)?;
            let g = self.g_at_k(ik)?;
            for ipol in 0..3 {
                for jkb in 0..nkb {
                    for (ig, vector) in g.iter().enumerate() {
                        let j = ig + jkb * lda;
                        vkb1[j] = complex_real_product(
                            complex_product(p.vkb[j], Z { re: 0., im: -1. }),
                            vector[ipol],
                        );
                    }
                }
                calbec_k(npw, &vkb1, evc, &mut becd, Some(nbnd), lda)?;
                let deriv = becd.as_defined_slice()?;
                for site in &self.blocks {
                    let force = &mut forcenl[site.na];
                    let mut fnl = 0.;
                    site.contract(nkb, coupling, et, wg, &becp, deriv, &mut fnl)?;
                    force[ipol] -= 2. * tpiba * fnl;
                }
            }
        }
        Ok(forcenl)
    }

    /// Nonlocal term of the bands in the potential, with the augmentation
    /// charges becsum in the potential vr of the electrons.
    pub fn force_us(
        &self,
        evc: &[Z],
        [wg, et]: [&[f64]; 2],
        potential: &EffectivePotential,
        vr: &[f64],
        becsum: &Becsum,
    ) -> Result<Vectors> {
        let mut forcenl = self.force_us_k(evc, wg, et, potential)?;
        self.addusforce(vr, becsum, &mut forcenl)?;
        if let Some(symmetry) = self.symmetry() {
            symmetry.symvector(&mut forcenl)?;
        }
        Ok(forcenl)
    }

    /// Core and residual forces use the scalar projection of the potential.
    fn mean_potential_g(&self, v: &[f64]) -> Result<Vec<Z>> {
        let n = self.basis.nnr();
        storage(v.len(), product(n, self.nspin)?)?;
        let avg;
        let field = if self.nspin == 2 {
            avg = v[..n]
                .iter()
                .zip(&v[n..])
                .map(|(u, d)| (u + d) * 0.5)
                .collect::<Vec<_>>();
            avg.as_slice()
        } else {
            v
        };
        Ok(self.basis.density_grid()?.rho_r2g_1spin(field)?)
    }

    /// Correction for the difference V(out) - V(in) on the final SCF step.
    pub fn force_corr(&self, vnew: &[f64]) -> Result<Vectors> {
        let vauxg = self.mean_potential_g(vnew)?;
        let tpiba = tpi / self.cell.alat;
        self.reciprocal_force(|na, ig, s, c, g| {
            let phase =
                real_complex_product(self.omega * self.site(na).rhoatg[ig], Z { re: s, im: c });
            g.map(|x| {
                let z = complex_real_product(complex_real_product(phase, x), tpiba);
                complex_product(z, vauxg[ig].conj()).re
            })
        })
    }

    pub(super) fn vxc_g(&self, rho: &super::electrons::Density) -> Result<Vec<Z>> {
        let (vxc, _, _) = self.xc_field(&rho.of_r, Some(&rho.of_g))?;
        self.mean_potential_g(&vxc)
    }

    /// Nonlinear core charge displacement against the XC field.
    pub fn force_cc(&self, rho: &super::electrons::Density) -> Result<Vectors> {
        if !self.has_nlcc() {
            return Ok(vec![[0.; 3]; self.cell.tau.len()]);
        }
        let vaux = self.vxc_g(rho)?;
        let tpiba = tpi / self.cell.alat;
        self.reciprocal_force(|na, ig, s, c, g| {
            let Some(rhocg) = &self.site(na).rhocg else {
                return [0.; 3];
            };
            let prod = tpiba
                * self.omega
                * rhocg.rhocg[ig]
                * complex_product(vaux[ig].conj(), Z { re: s, im: c }).re;
            g.map(|x| x * prod)
        })
    }

    /// Combine only terms active for this restricted cell. A raw sum of
    /// contributions is retained separately from the zero-net-force result.
    pub fn forces(&self, scf: &ScfResult) -> Result<ForceContributions> {
        if !scf.converged {
            return Err("forces require a converged SCF calculation".into());
        }
        let state = &scf.state;
        let forcenl = self.force_us(
            &state.evc,
            [&state.wg, &state.solver.e],
            &scf.effective,
            &scf.potential.v,
            &state.becsum,
        )?;
        let forcelc = self.force_lc(&scf.state.rho.of_r[..self.basis.nnr()])?;
        let forceion = self.force_ew()?;
        let forcescc = self.force_corr(&scf.vnew)?;
        let forcecc = self.force_cc(&scf.state.rho)?;
        let nat = self.cell.tau.len();
        let mut force = vec![[0.; 3]; nat];
        for ipol in 0..3 {
            let mut sumfor = 0.;
            for na in 0..nat {
                let f = forcenl[na][ipol]
                    + forceion[na][ipol]
                    + forcelc[na][ipol]
                    + forcecc[na][ipol]
                    + forcescc[na][ipol];
                if !f.is_finite() {
                    return Err("nonfinite force component".into());
                }
                force[na][ipol] = f;
                sumfor += f;
            }
            for f in &mut force {
                f[ipol] -= sumfor / nat as f64;
            }
        }
        if let Some(symmetry) = self.symmetry() {
            symmetry.symvector(&mut force)?;
        }
        Ok(ForceContributions {
            forcelc,
            forcenl,
            forceion,
            forcescc,
            forcecc,
            force,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pw::electrons::CubicCell;
    use crate::pw::random_numbers::RandomNumbers;
    use std::path::Path;

    #[test]
    fn separate_local_and_nonlocal_forces_are_negative_energy_derivatives() -> Result<()> {
        // Keep the scalar density and trial orbital fixed. The first
        // derivative is taken on the grid, the second in the PW basis.
        let shifted = |dx: f64| {
            let mut cell = CubicCell::diagnostic();
            cell.tau = [0.13 + dx / cell.alat, 0.21, 0.07];
            cell.prepare(Path::new("tests/fixtures/upf/Ar_ONCV_PBE-1.0.upf"))
        };
        let ions = shifted(0.)?;
        let orbital = ions.init_wfc(1, 1, &mut RandomNumbers::default())?;
        let n = ions.basis.nnr();
        let mut density = vec![0.; n];
        density[0] = n as f64 / ions.omega;
        let zero = vec![0.; n];
        let nonlocal = EffectivePotential {
            vrs: zero.clone(),
            deeq: ions.dvan.clone(),
        };
        let energy = |dx| -> Result<[f64; 2]> {
            let ion = shifted(dx)?;
            let local = density
                .iter()
                .zip(&ion.vltot)
                .map(|(rho, v)| rho * v)
                .sum::<f64>()
                * ion.omega
                / n as f64;
            let [hpsi, _] = ion.apply(&nonlocal, &orbital)?;
            let expectation = orbital
                .iter()
                .zip(hpsi)
                .map(|(x, y)| complex_product(x.conj(), y).re)
                .sum();
            Ok([local, expectation])
        };
        let h = 1.0e-5;
        let (minus, plus) = (energy(-h)?, energy(h)?);
        // Without augmentation charges the energies of the bands and the
        // potential of the electrons do not enter.
        let force_us = |orbital: &[Z]| {
            let bands = [&[1.][..], &[0.]];
            ions.force_us(orbital, bands, &nonlocal, &zero, &Becsum::default())
        };
        let analytic = [ions.force_lc(&density)?[0][0], force_us(&orbital)?[0][0]];
        for j in 0..2 {
            let central = (minus[j] - plus[j]) / (2. * h);
            assert!((analytic[j] - central).abs() < 2.0e-7 * (1. + central.abs()));
        }
        assert_eq!(ions.force_corr(&zero)?, [[0.; 3]]);
        assert!(ions.force_lc(&density[1..]).is_err());
        assert!(force_us(&orbital[1..]).is_err());
        Ok(())
    }
}
