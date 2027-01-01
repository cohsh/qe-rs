//! Bands at k and k+q in the potential of the ground state, QE 7.6.
//! PHonon/PH/run_nscf.f90, Copyright (C) 2001-2018 Quantum ESPRESSO group.
//! LR_Modules/non_scf_ph.f90, Copyright (C) 2001-2013 Quantum ESPRESSO
//! group. LR_Modules/c_bands_ph.f90, Copyright (C) 2001-2023 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The bands stay in memory. Reading them from an earlier run, restarts,
//! electric fields, Berry phases and the time-reversed orbitals of the
//! noncollinear magnetic case are not included.

use super::geometry::Cartesian;
use super::setup_nscf::setup_nscf;
use crate::fortran::Complex64 as Z;
use crate::pw::electrons::{Result, StationaryIons};
use crate::pw::random_numbers::RandomNumbers;
use crate::pw::read_namelists_module::StartingWfc;
use crate::pw::self_consistency::EffectivePotential;

/// Orbitals evc(npwx,nbnd,nks), energies et(nbnd,nks), occupation weights
/// wg(nbnd,nks), the Fermi energy ef and the smearing contribution demet,
/// with energies in Ry.
pub struct Bands {
    pub evc: Vec<Z>,
    pub et: Vec<f64>,
    pub wg: Vec<f64>,
    pub ef: f64,
    pub demet: f64,
}

/// Replace the k points of ions by those of setup_nscf and compute their
/// bands in the given potential. The starting orbitals continue the random
/// sequence of the run.
pub fn run_nscf(
    ions: &mut StationaryIons,
    potential: &EffectivePotential,
    newgrid: bool,
    xq: Cartesian,
    random: &mut RandomNumbers,
) -> Result<Bands> {
    ions.starting_wfc = StartingWfc::Atomic;
    // Threshold for the diagonalization, which should be good for all cases.
    let ethr_nscf = 1.0e-9 / ions.nelec;
    setup_nscf(ions, newgrid, xq)?;
    non_scf_ph(ions, potential, ethr_nscf, random)
}

/// Diagonalize the Hamiltonian in the non-self-consistent case. The points
/// without weight take part in the search of the Fermi energy only through
/// the range of their energies.
pub fn non_scf_ph(
    ions: &StationaryIons,
    potential: &EffectivePotential,
    ethr: f64,
    random: &mut RandomNumbers,
) -> Result<Bands> {
    let (evc, et) = c_bands_nscf_ph(ions, potential, ethr, random)?;
    let (wg, ef, demet) = ions.weights(&et)?;
    Ok(Bands {
        evc,
        et,
        wg,
        ef,
        demet,
    })
}

/// The scalar branch is the one of c_bands_nscf.
pub fn c_bands_nscf_ph(
    ions: &StationaryIons,
    potential: &EffectivePotential,
    ethr: f64,
    random: &mut RandomNumbers,
) -> Result<(Vec<Z>, Vec<f64>)> {
    let (evc, solver) = ions.c_bands_nscf(ions.nbnd, potential, ethr, random)?;
    Ok((evc, solver.e))
}

#[cfg(test)]
mod tests {
    use super::super::setup_nscf::tests::argon;
    use super::*;

    #[test]
    fn bands_at_equivalent_points_agree_with_those_of_the_ground_state() -> Result<()> {
        let mut ions = argon("automatic\n2 2 2 1 1 1")?;
        let rho = ions.potinit()?;
        let potential = ions.set_vrs(&ions.v_of_rho(&rho)?.v)?;
        let nbnd = ions.nbnd;
        let expected = ions.bands_from_density(&rho, nbnd, 1.0e-12)?.e;
        let mut random = RandomNumbers::default();
        // k+q is equivalent to k at this zone boundary.
        let bands = run_nscf(&mut ions, &potential, false, [0.5, 0.0, 0.0], &mut random)?;
        assert_eq!((expected.len(), bands.et.len()), (nbnd, 2 * nbnd));
        assert_eq!(bands.evc.len(), bands.et.len() * ions.basis.npwx() as usize);
        for et in bands.et.chunks_exact(nbnd) {
            for (e, expected) in et.iter().zip(&expected) {
                assert!((e - expected).abs() < 1.0e-9, "{e} {expected}");
            }
        }
        // Only k has a weight.
        let (at_k, at_kplusq) = bands.wg.split_at(nbnd);
        assert!(at_k.iter().all(|w| (w - 2.0).abs() < 1.0e-14));
        assert_eq!(at_kplusq, vec![0.0; nbnd]);
        Ok(())
    }
}
