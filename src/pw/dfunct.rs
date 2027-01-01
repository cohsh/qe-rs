//! QE 7.6 PW/src/newd_acc.f90, module dfunct, Copyright (C) 2001-2025
//! Quantum ESPRESSO Foundation. GPL-2.0-or-later. Rust translation,
//! 2026-12-30 and 2026-12-31.
//!
//! Coefficients deeq of the nonlocal potential for collinear spin. Without
//! augmentation charges they are the matrices dvan of the species. The
//! blocks of the atoms have the order of the projectors, and the spin
//! channels follow each other. PW/src/add_paw_to_deeq_acc.f90, Copyright
//! (C) 2010-2025 Quantum ESPRESSO Foundation, adds the one-center
//! coefficients of the PAW method to these blocks.

use super::add_paw_to_deeq::add_paw_to_block;
use super::addusdens::{Augmentation, pairs};
use super::compute_becsum::{Becsum, real_parts};
use super::electrons::{Result, Species, StationaryIons};
use super::fft_scalar_FFTW::storage;
use super::nonlocal::{SiteBlock, dimension, nhm, product};
use crate::blas::DGEMM;
use crate::precision::complex_product;

/// The unscreened matrices of all atoms.
pub(super) fn newd_nous(species: &[Species], ityp: &[usize], blocks: &[SiteBlock]) -> Vec<f64> {
    blocks
        .iter()
        .flat_map(|site| &species[ityp[site.na]].atom.dvan)
        .copied()
        .collect()
}

impl StationaryIons {
    /// The coefficients in the potential vr(nnr,nspin) of the electrons,
    /// with the one-center coefficients ddd_paw of the PAW method.
    pub(super) fn newd(&self, vr: &[f64], ddd_paw: Option<&Becsum>) -> Result<Vec<f64>> {
        match &self.augmentation {
            Some(us) if !self.dvan.is_empty() => self.newd_us(us, vr, ddd_paw),
            _ => Ok(self.dvan.repeat(self.nspin)),
        }
    }

    /// Integrals of the augmentation functions with the total potential.
    fn newq_acc(&self, us: &Augmentation, vr: &[f64]) -> Result<Vec<f64>> {
        let ngm = us.g.len();
        let ld = dimension(product(2, ngm)?)?;
        let vaux = self.vaux(vr)?;
        let mut deeq = vec![0.0; product(self.dvan.len(), self.nspin)?];
        for (nt, sp) in self.augmented() {
            let qgm = self.qgm(us, &sp.atom)?;
            let nhnt = sp.atom.indv.len();
            let nij = nhnt * (nhnt + 1) / 2;
            let sites = self.blocks.iter();
            let sites: Vec<_> = sites.filter(|site| self.cell.ityp[site.na] == nt).collect();
            for (is, vaux) in vaux.chunks_exact(ngm).enumerate() {
                let aux = real_parts(sites.iter().flat_map(|site| {
                    vaux.iter()
                        .zip(&self.phases[site.na].products)
                        .map(|(&v, phase)| complex_product(v, phase.conj()))
                }));
                let mut deeaux = vec![0.0; product(nij, sites.len())?];
                let (rows, nab) = (dimension(nij)?, dimension(sites.len())?);
                DGEMM(
                    b'C',
                    b'N',
                    rows,
                    nab,
                    ld,
                    1.0,
                    &qgm,
                    ld,
                    &aux,
                    ld,
                    0.0,
                    &mut deeaux,
                    rows,
                )?;
                for (site, deeaux) in sites.iter().zip(deeaux.chunks_exact(nij)) {
                    let deeq = &mut deeq[self.dvan.len() * is + site.start..];
                    for ((ih, jh), value) in pairs(nhnt).zip(deeaux) {
                        deeq[ih + nhnt * jh] = self.omega * value;
                        deeq[jh + nhnt * ih] = deeq[ih + nhnt * jh];
                    }
                }
            }
        }
        Ok(deeq)
    }

    /// Add the coefficients ddd_paw(ijh,na,is) to the blocks of the PAW
    /// atoms, which stay symmetric.
    fn add_paw_to_deeq_acc(&self, ddd_paw: &Becsum, deeq: &mut [f64]) -> Result<()> {
        let nhm = nhm(self.species.iter().map(|sp| &sp.atom));
        let columns = product(self.cell.tau.len(), self.nspin)?;
        storage(ddd_paw.values.len(), product(nhm * (nhm + 1) / 2, columns)?)?;
        for (is, channel) in deeq.chunks_exact_mut(self.dvan.len()).enumerate() {
            for site in &self.blocks {
                if self.site(site.na).atom.upf.tpawp != Some(true) {
                    continue;
                }
                let block = &mut channel[site.start..][..site.nh * site.nh];
                add_paw_to_block(block, site.nh, site.nh, ddd_paw.atom(site.na, is));
            }
        }
        Ok(())
    }

    fn newd_us(&self, us: &Augmentation, vr: &[f64], ddd_paw: Option<&Becsum>) -> Result<Vec<f64>> {
        let mut deeq = self.newq_acc(us, vr)?;
        if let Some(ddd_paw) = ddd_paw {
            self.add_paw_to_deeq_acc(ddd_paw, &mut deeq)?;
        }
        for channel in deeq.chunks_exact_mut(self.dvan.len()) {
            for (deeq, dvan) in channel.iter_mut().zip(&self.dvan) {
                *deeq += dvan;
            }
        }
        Ok(deeq)
    }
}
