//! Point group of the small group of q with its character table, QE 7.6.
//! PHonon/PH/prepare_sym_analysis.f90, Copyright (C) 2010 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.

use super::geometry::{Image, Tensor};
use crate::diagnostics::QeError;
use crate::fortran::extent;
use crate::pw::divide_class::{RapPointGroup, divide_class, set_irr_rap};
use crate::pw::find_group::find_group;

/// Find the point group of the nsym rotations sr in Cartesian coordinates,
/// its irreducible representations and its classes. With magnetic_sym also
/// name the group of the operations that do not need the time reversal.
pub fn prepare_sym_analysis(
    nsym: i32,
    sr: &[Tensor],
    t_rev: &Image,
    magnetic_sym: bool,
) -> Result<RapPointGroup, QeError> {
    let mut rap = RapPointGroup::default();
    find_group(nsym, sr, &mut rap.gname, &mut rap.code_group)?;
    set_irr_rap(
        rap.code_group,
        &mut rap.nclass,
        &mut rap.char_mat,
        &mut rap.name_rap,
        &mut rap.name_class,
        &mut rap.ir_ram,
    )?;
    divide_class(
        rap.code_group,
        nsym,
        sr,
        &mut rap.nclass,
        &mut rap.nelem,
        &mut rap.elem,
        &mut rap.which_irr,
    )?;
    if magnetic_sym {
        let mut nsym_is = 0;
        let mut sr_is = Vec::new();
        for (sr, &t_rev) in sr.iter().zip(t_rev).take(extent(nsym)) {
            if t_rev == 0 {
                nsym_is += 1;
                sr_is.push(*sr);
            }
        }
        find_group(nsym_is, &sr_is, &mut rap.gname_is, &mut rap.code_group_is)?;
    }
    Ok(rap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pw::find_group::tests::point_group;

    #[test]
    fn a_magnetic_group_keeps_the_name_of_its_unitary_subgroup() {
        // C_4v, whose mirrors need the time reversal, leaves C_4.
        let sr = point_group(14);
        let mut t_rev = [0; 48];
        for (flag, s) in t_rev.iter_mut().zip(&sr) {
            let improper = s[0][0] * s[1][1] - s[0][1] * s[1][0] < 0.0;
            *flag = i32::from(improper);
        }
        let rap = prepare_sym_analysis(8, &sr, &t_rev, true).unwrap();
        assert_eq!((rap.code_group, rap.nclass), (14, 5));
        assert_eq!(rap.gname.to_string(), "C_4v (4mm)");
        assert_eq!(rap.code_group_is, 6);
        assert_eq!(rap.gname_is.to_string(), "C_4 (4)");
        let rap = prepare_sym_analysis(8, &sr, &t_rev, false).unwrap();
        assert_eq!(
            (rap.code_group_is, rap.gname_is.trimmed_bytes()),
            (0, &b""[..])
        );
        // The rotation by 90 degrees without its powers is not a group.
        assert!(prepare_sym_analysis(2, &sr, &t_rev, false).is_err());
    }
}
