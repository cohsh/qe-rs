//! QE 7.6 PW/src/{addusdens,addusforce,addusstress}.f90, Copyright (C)
//! 2001-2025 Quantum ESPRESSO group. GPL-2.0-or-later. Rust translation,
//! 2026-12-31.
//!
//! Augmentation charge of ultrasoft and PAW atoms in reciprocal space, with
//! its contributions to the force and to the stress. The potential enters
//! with the local potential of the ions.

use super::compute_becsum::{Becsum, real_parts};
use super::electrons::{Result, Species, StationaryIons};
use super::fft_scalar_FFTW::storage;
use super::gk_sort::cartesian_columns;
use super::hamiltonian::PlaneWaveBasis;
use super::nonlocal::{AtomicProjectors, SiteBlock, dimension, dylmr2, product};
use super::qvan2::QVectors;
use super::random_numbers::RandomNumbers;
use super::uspp::{ClebschGordan, aainit};
use crate::blas::DGEMM;
use crate::constants::tpi;
use crate::fortran::{Complex64 as Z, extent};
use crate::precision::{complex_product, complex_sum, scale_parts};

/// What the augmentation charges of all species have in common.
pub struct Augmentation {
    pub aa: ClebschGordan,
    pub lmaxq: i32,
    /// Integrals of the augmentation functions of every atom, in the
    /// blocks of the coefficients deeq.
    pub qq_at: Vec<f64>,
    /// The vectors G of the density.
    pub g: Vec<[f64; 3]>,
    pub vectors: QVectors,
}

impl Augmentation {
    /// Complete init_us_1 for species with augmentation charges, None
    /// without them. qmax is the square root of the density cutoff, and
    /// ityp the species of each atom. The directions of aainit come from a
    /// random sequence of their own.
    pub(super) fn new(
        species: &mut [Species],
        ityp: &[usize],
        blocks: &[SiteBlock],
        basis: &PlaneWaveBasis,
        [qmax, omega, tpiba]: [f64; 3],
    ) -> Result<Option<Self>> {
        if !species.iter().any(|sp| sp.atom.has_augmentation()) {
            return Ok(None);
        }
        let lmaxkb = species.iter().map(|sp| sp.atom.lmaxkb).max();
        let lmaxkb = lmaxkb.ok_or("no species")?;
        let lmaxq = 2 * lmaxkb + 1;
        let aa = aainit(lmaxkb + 1, &mut RandomNumbers::default())?;
        for sp in species.iter_mut().filter(|sp| sp.atom.has_augmentation()) {
            sp.atom.init_augmentation(&aa, lmaxq, qmax, omega)?;
        }
        let qq_at = blocks
            .iter()
            .flat_map(|site| &species[ityp[site.na]].atom.qq_nt)
            .copied()
            .collect();
        let g = cartesian_columns(basis.g())?;
        let vectors = QVectors::new(lmaxq, &g, basis.gg(), tpiba)?;
        Ok(Some(Self {
            aa,
            lmaxq,
            qq_at,
            g,
            vectors,
        }))
    }
}

/// Pairs of one-based projectors ih<=jh with jh running fastest.
pub(super) fn pairs(nh: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..nh).flat_map(move |ih| (ih..nh).map(move |jh| (ih, jh)))
}

impl StationaryIons {
    /// The atoms of a species, counted from zero.
    fn atoms_of(&self, nt: usize) -> impl Iterator<Item = usize> {
        let ityp = self.cell.ityp.iter().enumerate();
        ityp.filter(move |&(_, &species)| species == nt)
            .map(|(na, _)| na)
    }

    /// The species with augmentation charges and their numbers.
    pub(super) fn augmented(&self) -> impl Iterator<Item = (usize, &Species)> {
        let species = self.species.iter().enumerate();
        species.filter(|(_, sp)| sp.atom.has_augmentation())
    }

    /// Q_ij(G) of all pairs, as reals (2,ngm,nij).
    pub(super) fn qgm(&self, us: &Augmentation, atom: &AtomicProjectors) -> Result<Vec<f64>> {
        let nh = atom.indv.len();
        let column = product(2, us.g.len())?;
        let mut qgm = vec![0.0; product(column, nh * (nh + 1) / 2)?];
        for ((ih, jh), qg) in pairs(nh).zip(qgm.chunks_exact_mut(column)) {
            atom.qvan2(&us.aa, ih, jh, &us.vectors, qg)?;
        }
        Ok(qgm)
    }

    /// The total potential vr+vltot (ngm,nspin) in reciprocal space.
    pub(super) fn vaux(&self, vr: &[f64]) -> Result<Vec<Z>> {
        let grid = self.basis.density_grid()?;
        let nnr = self.basis.nnr();
        storage(vr.len(), product(nnr, self.nspin)?)?;
        let mut vaux = Vec::new();
        for channel in vr.chunks_exact(nnr) {
            let total: Vec<f64> = channel
                .iter()
                .zip(&self.vltot)
                .map(|(v, vltot)| v + vltot)
                .collect();
            vaux.extend(grid.rho_r2g_1spin(&total)?);
        }
        Ok(vaux)
    }

    /// Add the augmentation charge to the density rho(ngm,nspin).
    pub(super) fn addusdens(&self, becsum: &Becsum, rho: &mut [Z]) -> Result<()> {
        self.addusdens_g(becsum, rho)
    }

    fn addusdens_g(&self, becsum: &Becsum, rho: &mut [Z]) -> Result<()> {
        let Some(us) = &self.augmentation else {
            return Ok(());
        };
        let ngm = us.g.len();
        storage(rho.len(), product(ngm, self.nspin)?)?;
        let ld = dimension(product(2, ngm)?)?;
        let mut aux = vec![Z::default(); rho.len()];
        let mut qg = vec![0.0; 2 * ngm];
        for (nt, sp) in self.augmented() {
            let nh = sp.atom.indv.len();
            let nij = nh * (nh + 1) / 2;
            let atoms: Vec<usize> = self.atoms_of(nt).collect();
            let skk = real_parts(
                atoms
                    .iter()
                    .flat_map(|&na| self.phases[na].products.iter().copied()),
            );
            let mut aux2 = vec![0.0; product(2 * ngm, nij)?];
            for (is, aux) in aux.chunks_exact_mut(ngm).enumerate() {
                let tbecsum: Vec<f64> = atoms
                    .iter()
                    .flat_map(|&na| &becsum.atom(na, is)[..nij])
                    .copied()
                    .collect();
                let (rows, nab) = (dimension(nij)?, dimension(atoms.len())?);
                DGEMM(
                    b'N', b'T', ld, rows, nab, 1.0, &skk, ld, &tbecsum, rows, 0.0, &mut aux2, ld,
                )?;
                for ((ih, jh), aux2) in pairs(nh).zip(aux2.chunks_exact(2 * ngm)) {
                    sp.atom.qvan2(&us.aa, ih, jh, &us.vectors, &mut qg)?;
                    let factors = aux2.chunks_exact(2).zip(qg.chunks_exact(2));
                    for (sum, (a, q)) in aux.iter_mut().zip(factors) {
                        let (a, q) = (Z { re: a[0], im: a[1] }, Z { re: q[0], im: q[1] });
                        *sum = complex_sum(*sum, complex_product(a, q));
                    }
                }
            }
        }
        for (rho, aux) in rho.iter_mut().zip(aux) {
            *rho = complex_sum(*rho, aux);
        }
        Ok(())
    }

    /// Add the force on the augmentation charges in the potential vr to
    /// the nonlocal one.
    pub(super) fn addusforce(
        &self,
        vr: &[f64],
        becsum: &Becsum,
        forcenl: &mut [[f64; 3]],
    ) -> Result<()> {
        self.addusforce_g(vr, becsum, forcenl)
    }

    fn addusforce_g(&self, vr: &[f64], becsum: &Becsum, forcenl: &mut [[f64; 3]]) -> Result<()> {
        let Some(us) = &self.augmentation else {
            return Ok(());
        };
        let ngm = us.g.len();
        let ld = dimension(product(2, ngm)?)?;
        let tpiba = tpi / self.cell.alat;
        let vg: Vec<Z> = self
            .vaux(vr)?
            .into_iter()
            .map(|v| complex_product(scale_parts(v, tpiba), Z { re: 0.0, im: -1.0 }))
            .collect();
        let mut forceq = vec![[0.0; 3]; forcenl.len()];
        for (nt, sp) in self.augmented() {
            let qgm = self.qgm(us, &sp.atom)?;
            let nij = qgm.len() / (2 * ngm);
            for (is, vg) in vg.chunks_exact(ngm).enumerate() {
                for na in self.atoms_of(nt) {
                    let cfac: Vec<Z> = vg
                        .iter()
                        .zip(&self.phases[na].products)
                        .map(|(&vg, phase)| complex_product(vg, phase.conj()))
                        .collect();
                    for ipol in 0..3 {
                        let aux1 = real_parts(
                            us.g.iter()
                                .zip(&cfac)
                                .map(|(g, &z)| scale_parts(z, g[ipol])),
                        );
                        let mut ddeeq = vec![0.0; nij];
                        let rows = dimension(nij)?;
                        DGEMM(
                            b'C', b'N', rows, 1, ld, self.omega, &qgm, ld, &aux1, ld, 0.0,
                            &mut ddeeq, rows,
                        )?;
                        let sum = ddeeq
                            .iter()
                            .zip(becsum.atom(na, is))
                            .fold(0.0, |sum, (d, becsum)| sum + d * becsum);
                        forceq[na][ipol] += sum;
                    }
                }
            }
        }
        for (force, added) in forcenl.iter_mut().flatten().zip(forceq.iter().flatten()) {
            *force += added;
        }
        Ok(())
    }

    /// Add the stress of the augmentation charges in the potential vr to
    /// the nonlocal one, sigmanlc[i][j] with Cartesian i and j.
    pub(super) fn addusstress(
        &self,
        vr: &[f64],
        becsum: &Becsum,
        sigmanlc: &mut [[f64; 3]; 3],
    ) -> Result<()> {
        self.addusstress_g(vr, becsum, sigmanlc)
    }

    fn addusstress_g(
        &self,
        vr: &[f64],
        becsum: &Becsum,
        sigmanlc: &mut [[f64; 3]; 3],
    ) -> Result<()> {
        let Some(us) = &self.augmentation else {
            return Ok(());
        };
        let ngm = us.g.len();
        let column = product(2, ngm)?;
        let ld = dimension(column)?;
        let tpiba = tpi / self.cell.alat;
        let nspin = dimension(self.nspin)?;
        let vg = self.vaux(vr)?;
        let mut sus = [[0.0; 3]; 3];
        let mut dylmk0 = vec![0.0; product(ngm, extent(us.lmaxq * us.lmaxq))?];
        for (ipol, sus) in sus.iter_mut().enumerate() {
            dylmr2(
                us.lmaxq * us.lmaxq,
                &us.g,
                self.basis.gg(),
                &mut dylmk0,
                ipol,
            )?;
            for (nt, sp) in self.augmented() {
                let nh = sp.atom.indv.len();
                let nij = nh * (nh + 1) / 2;
                let mut qgm = vec![0.0; product(column, nij)?];
                for ((ih, jh), dqg) in pairs(nh).zip(qgm.chunks_exact_mut(column)) {
                    sp.atom.dqvan2(
                        &us.aa,
                        ih,
                        jh,
                        ipol,
                        &us.g,
                        tpiba,
                        &us.vectors,
                        &dylmk0,
                        dqg,
                    )?;
                }
                for na in self.atoms_of(nt) {
                    let tbecsum: Vec<f64> = (0..self.nspin)
                        .flat_map(|is| &becsum.atom(na, is)[..nij])
                        .copied()
                        .collect();
                    let mut aux2 = vec![0.0; product(column, self.nspin)?];
                    let rows = dimension(nij)?;
                    DGEMM(
                        b'N', b'N', ld, nspin, rows, 1.0, &qgm, ld, &tbecsum, rows, 0.0, &mut aux2,
                        ld,
                    )?;
                    for (pair, vg) in aux2.chunks_exact_mut(2).zip(&vg) {
                        let z = complex_product(
                            Z {
                                re: pair[0],
                                im: pair[1],
                            },
                            vg.conj(),
                        );
                        pair.copy_from_slice(&[z.re, z.im]);
                    }
                    let cfac: Vec<Z> = self.phases[na]
                        .products
                        .iter()
                        .map(|phase| scale_parts(phase.conj(), tpiba))
                        .collect();
                    let aux1 = real_parts((0..3).flat_map(|jpol| {
                        cfac.iter()
                            .zip(&us.g)
                            .map(move |(&z, g)| scale_parts(z, g[jpol]))
                    }));
                    let mut fac = vec![0.0; 3 * self.nspin];
                    DGEMM(
                        b'T', b'N', 3, nspin, ld, 1.0, &aux1, ld, &aux2, ld, 0.0, &mut fac, 3,
                    )?;
                    for fac in fac.chunks_exact(3) {
                        for (sus, fac) in sus.iter_mut().zip(fac) {
                            *sus -= self.omega * fac;
                        }
                    }
                }
            }
        }
        for (sigma, sus) in sigmanlc.iter_mut().flatten().zip(sus.iter().flatten()) {
            *sigma += sus;
        }
        Ok(())
    }
}
