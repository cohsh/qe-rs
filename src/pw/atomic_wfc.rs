//! QE 7.6 PW/src/atomic_wfc.f90. Copyright (C) 2023-2024 Quantum ESPRESSO
//! Foundation. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The noncollinear wrappers atomic_wfc_nc_updown and atomic_wfc_nc_proj
//! are not included.

use super::atomic_wfc_mod::{AtomicWfcContext, atomic_wfc_acc};
use super::electrons::{Result, StationaryIons};
use super::upf_ions::n_atom_wfc;
use crate::constants::tpi;
use crate::fortran::Complex64;

impl StationaryIons {
    /// Number of atomic orbitals listed by the pseudopotentials of the cell.
    pub fn natomwfc(&self) -> Result<usize> {
        let upf: Vec<_> = self.species.iter().map(|sp| &sp.atom.upf).collect();
        Ok(usize::try_from(n_atom_wfc(&self.cell.ityp, &upf, false)?)?)
    }

    /// Nonorthogonal atomic orbitals of the one-based k point ik in Fortran
    /// (npwx,natomwfc) order.
    pub fn atomic_wfc(&self, ik: i32) -> Result<Vec<Complex64>> {
        let (xk, igk_k) = self.basis.klist().plane_waves(ik)?;
        let species: Vec<_> = self
            .species
            .iter()
            .map(|sp| (&sp.atom.upf, &sp.atom.atwfc))
            .collect();
        let wfcatom = atomic_wfc_acc(
            xk,
            igk_k,
            &self.cell.ityp,
            &self.cell.tau,
            self.basis.npwx() as usize,
            self.natomwfc()?,
            AtomicWfcContext {
                species: &species,
                g: self.basis.g(),
                mill: self.basis.mill(),
                bg: &self.bg,
                tpiba: tpi / self.cell.alat,
            },
        )?;
        Ok(wfcatom)
    }
}

/// Starting columns of init_wfc and wfcinit in PW/src/wfcinit.f90.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::precision::{complex_product, complex_sum};
    use crate::pw::atwfc_mod::{AtwfcTable, tests::gaussian};
    use crate::pw::electrons::CubicCell;
    use crate::pw::random_numbers::RandomNumbers;
    use crate::pw::read_namelists_module::StartingWfc;
    use std::path::Path;

    fn argon() -> Result<StationaryIons> {
        CubicCell::diagnostic().prepare(Path::new("tests/fixtures/upf/Ar_ONCV_PBE-1.0.upf"))
    }

    /// The argon file lists no orbital. Add Gaussian s and p orbitals.
    fn with_orbitals(starting_wfc: StartingWfc) -> Result<StationaryIons> {
        let mut ions = argon()?;
        let (upf, rgrid) = gaussian(1.5, &[0, 1], &[2.0, 6.0]);
        let mut atwfc = AtwfcTable::default();
        let qmax = (ions.cell.gcutw * ions.tpiba2).sqrt();
        atwfc.init_tab_atwfc(qmax, ions.omega, &upf, &rgrid)?;
        let atom = &mut ions.species[0].atom;
        atom.upf = upf;
        atom.atwfc = atwfc;
        ions.starting_wfc = starting_wfc;
        Ok(ions)
    }

    #[test]
    fn species_without_orbitals_start_from_random_columns() -> Result<()> {
        let mut ions = argon()?;
        assert_eq!(ions.starting_wfc, StartingWfc::AtomicRandom);
        assert_eq!(ions.natomwfc()?, 0);
        assert!(ions.atomic_wfc(1)?.is_empty());
        let mut random = RandomNumbers::default();
        let first = ions.init_wfc(1, 4, &mut random)?;
        assert_eq!(first.len(), 4 * ions.basis.npwx() as usize);
        // The generator continues with the next k point.
        assert_ne!(ions.init_wfc(1, 4, &mut random)?, first);
        ions.starting_wfc = StartingWfc::Random;
        let mut random = RandomNumbers::default();
        assert_eq!(ions.init_wfc(1, 4, &mut random)?, first);
        Ok(())
    }

    #[test]
    fn missing_orbitals_are_completed_by_random_columns() -> Result<()> {
        let mut ions = with_orbitals(StartingWfc::AtomicRandom)?;
        let count = 4 * ions.basis.npwx() as usize;
        assert_eq!(ions.natomwfc()?, 4);
        let atomic = ions.atomic_wfc(1)?;
        assert_eq!(atomic.len(), count);
        // Fewer orbitals than bands are not randomized.
        let psi = ions.init_wfc(1, 6, &mut RandomNumbers::default())?;
        assert_eq!(psi[..count], atomic);
        ions.starting_wfc = StartingWfc::Random;
        let columns = ions.init_wfc(1, 2, &mut RandomNumbers::default())?;
        assert_eq!(psi[count..], columns);
        Ok(())
    }

    #[test]
    fn enough_orbitals_are_all_kept_and_randomized_on_request() -> Result<()> {
        let mut ions = with_orbitals(StartingWfc::Atomic)?;
        let lda = ions.basis.npwx() as usize;
        let atomic = ions.atomic_wfc(1)?;
        let mut random = RandomNumbers::default();
        assert_eq!(ions.init_wfc(1, 3, &mut random)?, atomic);
        ions.starting_wfc = StartingWfc::AtomicRandom;
        let psi = ions.init_wfc(1, 3, &mut random)?;
        assert_eq!(psi.len(), 4 * lda);
        // The unperturbed start has not used the generator, and the single
        // k point leaves no unused row.
        assert_eq!(ions.points[0].npw, lda);
        let mut numbers = RandomNumbers::default();
        for (z, x) in psi.iter().zip(&atomic) {
            let modulus = 0.05 * numbers.randy(None);
            let arg = tpi * numbers.randy(None);
            let factor = Complex64 {
                re: 1.0 + modulus * arg.cos(),
                im: modulus * arg.sin(),
            };
            let expected = complex_product(*x, factor);
            assert!((z.re - expected.re).abs() + (z.im - expected.im).abs() < 1.0e-14);
        }
        Ok(())
    }

    #[test]
    fn rotation_to_fewer_bands_keeps_the_lowest_orthonormal_states() -> Result<()> {
        let ions = with_orbitals(StartingWfc::Atomic)?;
        let lda = ions.basis.npwx() as usize;
        let potential = &ions.bare_potential()?;
        let wfcatom = ions.atomic_wfc(1)?;
        let (_, all) = ions.rotate_wfc(1, 4, &wfcatom, potential)?;
        let (evc, e) = ions.rotate_wfc(1, 2, &wfcatom, potential)?;
        assert!(all.is_sorted() && e.len() == 2);
        for (lowest, energy) in all.iter().zip(&e) {
            assert!((lowest - energy).abs() < 1.0e-10 * (1.0 + energy.abs()));
        }
        let start = ions.wfcinit(2, potential, &mut RandomNumbers::default())?;
        assert_eq!(start, evc);
        let [hpsi, _] = ions.apply(potential, &evc)?;
        let inner = |a: &[Complex64], b: &[Complex64]| {
            a.iter().zip(b).fold(Complex64::default(), |sum, (x, &y)| {
                complex_sum(sum, complex_product(x.conj(), y))
            })
        };
        for (i, left) in evc.chunks_exact(lda).enumerate() {
            for j in 0..2 {
                let right = lda * j..lda * (j + 1);
                let overlap = inner(left, &evc[right.clone()]);
                let matrix = inner(left, &hpsi[right]);
                let (one, energy) = if i == j { (1.0, e[i]) } else { (0.0, 0.0) };
                assert!((overlap.re - one).abs() + overlap.im.abs() < 1.0e-10);
                assert!((matrix.re - energy).abs() + matrix.im.abs() < 1.0e-10);
            }
        }
        Ok(())
    }
}
