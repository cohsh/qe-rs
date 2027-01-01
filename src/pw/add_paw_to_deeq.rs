//! QE 7.6 PW/src/add_paw_to_deeq.f90, Copyright (C) 2010 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Contribution of the one-center potential of the PAW method to the
//! coefficients deeq. The variant add_paw_to_deeq_acc for accelerators has
//! the same arithmetic.

use super::addusdens::pairs;
use super::compute_becsum::Becsum;
use super::electrons::Result;
use super::fft_scalar_FFTW::storage;
use super::paw_variables::PawAtoms;

/// Add the coefficients ddd_paw(ijh) of one atom with nh projectors to its
/// block deeq(ld,nh), which stays symmetric.
pub(super) fn add_paw_to_block(deeq: &mut [f64], ld: usize, nh: usize, ddd_paw: &[f64]) {
    for ((ih, jh), ddd_paw) in pairs(nh).zip(ddd_paw) {
        deeq[ih + ld * jh] += ddd_paw;
        deeq[jh + ld * ih] = deeq[ih + ld * jh];
    }
}

/// Add the coefficients ddd_paw of the PAW atoms to
/// deeq(nhm,nhm,nat,nspin).
pub fn add_paw_to_deeq(atoms: PawAtoms<'_>, ddd_paw: &Becsum, deeq: &mut [f64]) -> Result<()> {
    let (nhm, nat) = (atoms.nhm(), atoms.ityp.len());
    let size = nhm * nhm;
    storage(deeq.len(), size * nat * atoms.nspin)?;
    for (na, &nt) in atoms.ityp.iter().enumerate() {
        if !atoms.tpawp(nt)? {
            continue;
        }
        let nh = atoms.species[nt].indv.len();
        for (is, ddd_paw) in atoms.columns(ddd_paw, na)?.into_iter().enumerate() {
            let block = &mut deeq[size * (na + nat * is)..][..size];
            add_paw_to_block(block, nhm, nh, ddd_paw);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::paw_variables::example;
    use super::*;

    #[test]
    fn blocks_of_paw_atoms_receive_their_coefficients() {
        let unchanged = [0.5, 9.0, 0.25, 0.5];
        let expected = [
            unchanged,
            [3.5, 9.0, 0.25, 0.5],
            [6.5, 7.25, 7.25, 8.5],
            unchanged,
            [12.5, 9.0, 0.25, 0.5],
            [15.5, 16.25, 16.25, 17.5],
        ];
        let mut ddd_paw = Becsum::new(2, 3, 2);
        for (i, value) in ddd_paw.values.iter_mut().enumerate() {
            *value = i as f64;
        }
        // The lower triangle is not read.
        let mut deeq = [unchanged; 6].concat();
        example::with_atoms(&[0, 0], &[2, 1, 0], 2, |atoms| {
            add_paw_to_deeq(atoms, &ddd_paw, &mut deeq).unwrap();
            assert_eq!(deeq, expected.concat());
            assert!(add_paw_to_deeq(atoms, &ddd_paw, &mut deeq[1..]).is_err());
        });
    }
}
