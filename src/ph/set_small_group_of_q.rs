//! Small group of a wave vector, QE 7.6.
//! LR_Modules/set_small_group_of_q.f90, Copyright (C) 2001-2018 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The rotation matrices of the PAW partial waves are not included. The
//! Cartesian rotations are computed where they are needed.

use super::geometry::Cartesian;
use super::response::{mode_group, sgam_lr};
use super::symmetry::{Symmetry, equivalent, rotate};
use crate::cell::dot;
use crate::fortran::extent;
use crate::pw::electrons::Result;
use crate::pw::symm_base;

/// Order the operations of the crystal so that the first nsymq of them
/// leave q unchanged up to a reciprocal lattice vector. A one-based
/// modenum also restricts them to those that send this displacement into
/// itself. Returns nsymq, whether the inversion is one of these operations
/// and whether one of them sends q to -q + G.
pub fn set_small_group_of_q(
    symmetry: &mut symm_base::Symmetry,
    tau: &[Cartesian],
    xq: Cartesian,
    modenum: i32,
) -> Result<(usize, bool, bool)> {
    let nsym = symmetry.nsym;
    let mut sym = [false; 48];
    sym[..nsym].fill(true);
    let mut minus_q = smallg_q(xq, modenum, &symmetry.view(), &mut sym)?;
    if !symmetry.time_reversal {
        minus_q = false;
    }
    if modenum != 0 {
        // Remove also the operations that do not send the mode into itself.
        let (group, irt) = (symmetry.view(), symmetry.atom_images());
        let rtau = sgam_lr(&group, irt, tau)?;
        mode_group(modenum, xq, &group, irt, minus_q, &rtau, &mut sym)?;
    }
    let nsymq = symmetry.copy_sym(nsym, &mut sym);
    symmetry.inverse_s()?;
    // The first operation is always the identity.
    let inversion = symmetry.s[0].map(|column| column.map(|x| -x));
    let invsymq = symmetry.s[..nsymq].contains(&inversion);
    Ok((nsymq, invsymq, minus_q))
}

/// Keep in sym the operations that leave q unchanged up to a reciprocal
/// lattice vector and return whether one of them sends q to -q + G. At q=0
/// all of them stay. With modenum the operations have to leave q exactly
/// unchanged and time reversal is not used.
pub fn smallg_q(
    xq: Cartesian,
    modenum: i32,
    group: &Symmetry<'_>,
    sym: &mut [bool; 48],
) -> Result<bool> {
    let mut minus_q = true;
    if xq == [0.0; 3] {
        return Ok(minus_q);
    }
    minus_q = false;
    let aq = group.at.map(|column| dot(column, xq));
    for irot in 0..extent(group.nsym) {
        if !sym[irot] {
            continue;
        }
        let raq = rotate(&group.s[irot], aq, group.t_rev[irot] == 1, true);
        sym[irot] = equivalent(&raq, &aq)?;
        if modenum != 0 && sym[irot] {
            sym[irot] = (0..3).all(|ipol| (raq[ipol] - aq[ipol]).abs() < 1.0e-5);
        }
        if sym[irot] && !minus_q {
            minus_q = equivalent(&raq.map(|x| -x), &aq)?;
        }
    }
    if modenum != 0 {
        minus_q = false;
    }
    Ok(minus_q)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::lattice::recips;

    /// Diamond structure in the fcc cell, whose operations exchange the two
    /// atoms when they have a fractional translation.
    pub(crate) fn diamond() -> (symm_base::Symmetry, [Cartesian; 2]) {
        let at = [[-0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [-0.5, 0.5, 0.0]];
        let bg = recips(at[0], at[1], at[2]);
        let tau = [[0.0; 3], [0.25; 3]];
        let group = symm_base::Symmetry::crystal(at, bg, &tau, &[0, 0], false).unwrap();
        (group, tau)
    }

    #[test]
    fn special_points_of_the_fcc_zone_have_their_small_groups() {
        // Gamma, Delta, X, Lambda, L and a general point: order, inversion
        // and whether an operation sends q to -q + G.
        for (xq, nsymq, invsymq, minus_q) in [
            ([0.0, 0.0, 0.0], 48, true, true),
            ([0.0, 0.0, 0.5], 8, false, false),
            ([0.0, 0.0, 1.0], 16, true, true),
            ([0.25, 0.25, 0.25], 6, false, false),
            ([0.5, 0.5, 0.5], 12, true, true),
            ([0.1, 0.25, 0.45], 1, false, false),
        ] {
            let (mut group, tau) = diamond();
            let crystal = group.s;
            let found = set_small_group_of_q(&mut group, &tau, xq, 0).unwrap();
            assert_eq!(found, (nsymq, invsymq, minus_q), "{xq:?}");
            // Only the order of the operations of the crystal has changed.
            assert_eq!((group.nsym, group.nrot), (48, 48));
            assert!(crystal.iter().all(|s| group.s.contains(s)));
            // The atom images and translations follow the operations and
            // the inverses stay in the small group.
            for isym in 0..48 {
                let fractional = group.translations()[isym] != [0.0; 3];
                assert_eq!(group.atom_images()[0][isym] == 2, fractional);
                if isym < nsymq {
                    assert!(group.inverses()[isym] as usize <= nsymq);
                }
            }
            // A second call keeps the order.
            let before = group.s;
            set_small_group_of_q(&mut group, &tau, xq, 0).unwrap();
            assert_eq!(group.s, before);
        }
    }

    #[test]
    fn time_reversal_and_a_single_mode_restrict_the_group() {
        let (mut group, tau) = diamond();
        group.time_reversal = false;
        let x = [0.0, 0.0, 1.0];
        let found = set_small_group_of_q(&mut group, &tau, x, 0).unwrap();
        assert_eq!(found, (16, true, false));
        // Among the operations that leave X exactly unchanged, those that
        // keep the first atom in place and its displacement along X.
        let (mut group, tau) = diamond();
        let found = set_small_group_of_q(&mut group, &tau, x, 3).unwrap();
        assert_eq!(found, (4, false, false));
        let (mut group, tau) = diamond();
        assert!(set_small_group_of_q(&mut group, &tau, x, 7).is_err());
    }
}
