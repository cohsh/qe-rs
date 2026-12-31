//! k points of the non-self-consistent run of a linear response, QE 7.6.
//! LR_Modules/setup_nscf.f90, Copyright (C) 2001-2018 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The k points are always reduced with the small group of q. The option
//! dont_use_ibz of the electron-phonon drivers, tetrahedra, noncollinear
//! magnetism and the distribution over pools are not included.

use super::geometry::Cartesian;
use super::response::set_kplusq;
use super::set_small_group_of_q::set_small_group_of_q;
use crate::pw::cartesian_column;
use crate::pw::electrons::{Result, StationaryIons};
use crate::pw::klist::KlistState;
use crate::pw::parameters::npk;

/// Let ions continue with the k points that the small group of q needs,
/// each followed by k+q away from the zone center. They come from the input
/// list of the ground state or, with newgrid, from the automatic grid, and
/// must have the full symmetry of the lattice. Returns nsymq, invsymq and
/// minus_q of set_small_group_of_q.
pub fn setup_nscf(
    ions: &mut StationaryIons,
    newgrid: bool,
    xq: Cartesian,
) -> Result<(usize, bool, bool)> {
    // Davidson
    ions.david = 4;
    let (nsymq, invsymq, minus_q) =
        set_small_group_of_q(&mut ions.symmetry, &ions.cell.tau, xq, 0)?;
    let symmetry = &ions.symmetry;
    let nrot = symmetry.nrot;
    let mut list = ions.start_k.starting_points(nrot, symmetry, newgrid)?;
    // Some operations of the lattice are missing in the small group.
    // irreducible_BZ adds the points that they would have generated.
    symmetry.irreducible_BZ(nrot, nsymq, minus_q, &mut list)?;
    let mut nkstot = usize::try_from(list.nks)?;
    let mut xk = (1..=list.nks)
        .map(|ik| cartesian_column(&list.xk, ik))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let weights = list.wk.as_mut().ok_or("setup_nscf: missing k weights")?;
    let mut wk = weights.defined_prefix_mut(nkstot)?.to_vec();
    // Add k+q to the list of k.
    let room = (2 * nkstot).min(usize::try_from(npk)?);
    xk.resize(room, [0.0; 3]);
    wk.resize(room, 0.0);
    set_kplusq(&mut xk, &mut wk, xq, &mut nkstot)?;
    ions.set_klist(KlistState::with_weights(&xk[..nkstot], &wk[..nkstot])?)?;
    Ok((nsymq, invsymq, minus_q))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::pw::read_cards_module::tests::crystal;

    /// One argon atom in a cube with the given K_POINTS card.
    pub(crate) fn argon(k_points: &str) -> Result<StationaryIons> {
        let text = include_str!("../../tests/pw/ar.in")
            .replace("nat = 2", "nat = 1")
            .replace("Ar 0.45 0.40 0.37\n", "")
            .replace("nosym = .true., noinv = .true.", "nosym = .false.");
        let (text, _) = text.split_once("K_POINTS").ok_or("missing K_POINTS")?;
        crystal(&format!("{text}K_POINTS {k_points}\n"))
    }

    fn points(ions: &StationaryIons) -> Result<(Vec<Cartesian>, Vec<f64>)> {
        let klist = ions.basis.klist();
        assert_eq!(klist.nks as usize, ions.points.len());
        let xk = (1..=klist.nks)
            .map(|ik| cartesian_column(&klist.xk, ik))
            .collect::<std::result::Result<_, _>>()?;
        let wk = klist.wk.as_ref().ok_or("missing weights")?;
        Ok((xk, wk.as_defined_slice()?.to_vec()))
    }

    #[test]
    fn every_k_point_is_followed_by_its_partner_without_weight() -> Result<()> {
        // One argon atom in a cube. The points of the shifted grid are
        // equivalent under the full group and under that of the zone
        // boundary. A mirror plane alone leaves four pairs of them.
        for (xq, nsymq, minus_q, nksq) in [
            ([0.5, 0.0, 0.0], 16, true, 1),
            ([0.1, 0.2, 0.0], 2, false, 4),
        ] {
            let mut ions = argon("automatic\n2 2 2 1 1 1")?;
            assert_eq!(ions.points.len(), 1);
            let found = setup_nscf(&mut ions, false, xq)?;
            assert_eq!((found.0, found.2), (nsymq, minus_q));
            let (xk, wk) = points(&ions)?;
            assert_eq!(xk.len(), 2 * nksq);
            for (xk, wk) in xk.chunks_exact(2).zip(wk.chunks_exact(2)) {
                for i in 0..3 {
                    assert_eq!(xk[1][i], xk[0][i] + xq[i]);
                }
                assert!((wk[0] - 2.0 / nksq as f64).abs() < 1.0e-14);
                assert_eq!(wk[1], 0.0);
            }
        }
        Ok(())
    }

    #[test]
    fn a_new_grid_replaces_the_list_at_the_zone_center() -> Result<()> {
        let mut ions = argon("tpiba\n1\n0.25 0.25 0.25 1.0")?;
        assert_eq!(setup_nscf(&mut ions, false, [0.0; 3])?.0, 48);
        assert_eq!(points(&ions)?.0, [[0.25; 3]]);
        assert!(ions.start_k.reset_grid(2, 2, 2, 0, 0, 0));
        setup_nscf(&mut ions, true, [0.0; 3])?;
        let (xk, wk) = points(&ions)?;
        assert_eq!(xk.len(), 4);
        assert!((wk.iter().sum::<f64>() - 2.0).abs() < 1.0e-14);
        Ok(())
    }
}
