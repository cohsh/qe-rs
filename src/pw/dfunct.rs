//! QE 7.6 PW/src/newd_acc.f90, module dfunct, Copyright (C) 2001-2025
//! Quantum ESPRESSO Foundation. GPL-2.0-or-later. Rust translation,
//! 2026-12-30 and 2026-12-31.
//!
//! Coefficients deeq of the nonlocal potential for collinear spin. Without
//! augmentation charges they are the matrices dvan of the species. The
//! blocks of the atoms have the order of the projectors, and the spin
//! channels follow each other.

use super::addusdens::{Augmentation, pairs};
use super::compute_becsum::real_parts;
use super::electrons::{Result, Species, StationaryIons};
use super::nonlocal::{SiteBlock, dimension, product};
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
    /// The coefficients in the potential vr(nnr,nspin) of the electrons.
    pub(super) fn newd(&self, vr: &[f64]) -> Result<Vec<f64>> {
        match &self.augmentation {
            Some(us) if !self.dvan.is_empty() => self.newd_us(us, vr),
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

    fn newd_us(&self, us: &Augmentation, vr: &[f64]) -> Result<Vec<f64>> {
        let mut deeq = self.newq_acc(us, vr)?;
        for channel in deeq.chunks_exact_mut(self.dvan.len()) {
            for (deeq, dvan) in channel.iter_mut().zip(&self.dvan) {
                *deeq += dvan;
            }
        }
        Ok(deeq)
    }
}
