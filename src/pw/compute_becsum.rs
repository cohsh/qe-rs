//! QE 7.6 PW/src/compute_becsum.f90, Copyright (C) 2001-2025 Quantum
//! ESPRESSO Foundation. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Sums over the bands of the products of two projections, for collinear
//! spin at complex k points.

use super::electrons::{KPoint, Result, StationaryIons};
use super::fft_scalar_FFTW::storage;
use super::nonlocal::{dimension, nhm, product};
use crate::blas::DGEMM;
use crate::fortran::Complex64 as Z;
use crate::precision::real_complex_product;

/// Array becsum(ijh,na,is). The index ijh counts the pairs of projectors
/// ih<=jh of an atom, with jh running fastest, and off-diagonal pairs
/// contain both orders.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Becsum {
    /// Leading dimension, the number of pairs of the largest species.
    pairs: usize,
    nat: usize,
    pub values: Vec<f64>,
}

impl Becsum {
    pub fn new(nhm: usize, nat: usize, nspin: usize) -> Self {
        let pairs = nhm * (nhm + 1) / 2;
        Self {
            pairs,
            nat,
            values: vec![0.0; pairs * nat * nspin],
        }
    }

    fn start(&self, na: usize, is: usize) -> usize {
        self.pairs * (na + self.nat * is)
    }

    /// The column of an atom, both indices counted from zero.
    pub fn atom(&self, na: usize, is: usize) -> &[f64] {
        &self.values[self.start(na, is)..][..self.pairs]
    }

    fn atom_mut(&mut self, na: usize, is: usize) -> &mut [f64] {
        let start = self.start(na, is);
        &mut self.values[start..][..self.pairs]
    }
}

/// The real and imaginary parts of a list of numbers in memory order.
pub(super) fn real_parts(values: impl IntoIterator<Item = Z>) -> Vec<f64> {
    values.into_iter().flat_map(|z| [z.re, z.im]).collect()
}

impl StationaryIons {
    /// The sums becsum for the orbitals evc(npwx,nbnd,nks) with the weights
    /// wg(nbnd,nks) and the projectors at the present positions, followed
    /// by their symmetrized copy rho%bec for the PAW method. sum_band uses
    /// the same sums. The weights are those of the caller: the original
    /// computes them again from the same energies when iflag=1.
    pub(super) fn compute_becsum(
        &self,
        evc: &[Z],
        wg: &[f64],
        nbnd: usize,
    ) -> Result<(Becsum, Becsum)> {
        let mut becsum = Becsum::default();
        if self.okvan() {
            let nhm = nhm(self.species.iter().map(|sp| &sp.atom));
            becsum = Becsum::new(nhm, self.cell.tau.len(), self.nspin);
            let lda = self.basis.npwx() as usize;
            let nks = self.points.len();
            storage(evc.len(), product(product(lda, nbnd)?, nks)?)?;
            storage(wg.len(), product(nbnd, nks)?)?;
            let points = evc.chunks_exact(lda * nbnd).zip(wg.chunks_exact(nbnd));
            for (i, (evc, weights)) in points.enumerate() {
                let KPoint { projectors, npw } = &*self.points[i];
                let spin = self.current_spin(dimension(i + 1)?)?;
                let becp = projectors.overlap_matrix(lda, *npw, nbnd, evc)?;
                self.sum_bec(&becp, weights, spin, &mut becsum)?;
            }
        }
        let bec = self.paw_bec(&becsum)?;
        Ok((becsum, bec))
    }

    /// Add the bands of one k point in the spin channel is, given by their
    /// projections becp(nkb,nbnd) and their weights.
    fn sum_bec(&self, becp: &[Z], wg: &[f64], is: usize, becsum: &mut Becsum) -> Result<()> {
        let nbnd = wg.len();
        let nkb = self.points[0].projectors.nkb;
        storage(becp.len(), product(nkb, nbnd)?)?;
        let ld = dimension(product(2, nbnd)?)?;
        for site in &self.blocks {
            if !self.site(site.na).atom.has_augmentation() {
                continue;
            }
            let nhnt = site.nh;
            let row = |ih: usize| (0..nbnd).map(move |ibnd| becp[site.ofsbeta + ih + nkb * ibnd]);
            let auxk1 = real_parts((0..nhnt).flat_map(row));
            let auxk2 = real_parts((0..nhnt).flat_map(|ih| {
                row(ih)
                    .zip(wg)
                    .map(|(becp, &wg)| real_complex_product(wg, becp))
            }));
            let mut aux_gk = vec![0.0; nhnt * nhnt];
            let order = dimension(nhnt)?;
            DGEMM(
                b'C',
                b'N',
                order,
                order,
                ld,
                1.0,
                &auxk1,
                ld,
                &auxk2,
                ld,
                0.0,
                &mut aux_gk,
                order,
            )?;
            let mut becsum = becsum.atom_mut(site.na, is).iter_mut();
            for ih in 0..nhnt {
                for (jh, sum) in (ih..nhnt).zip(&mut becsum) {
                    let value = aux_gk[ih + nhnt * jh];
                    *sum += if jh == ih { value } else { value * 2.0 };
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atoms_and_spins_have_separate_columns() {
        let mut becsum = Becsum::new(3, 2, 2);
        assert_eq!(becsum.values.len(), 24);
        becsum.atom_mut(1, 0)[5] = 1.0;
        becsum.atom_mut(0, 1)[0] = 2.0;
        assert_eq!((becsum.values[11], becsum.values[12]), (1.0, 2.0));
        assert_eq!(becsum.atom(1, 0)[5], 1.0);
        assert_eq!(becsum.atom(1, 1), &[0.0; 6]);
    }
}
