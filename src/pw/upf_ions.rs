//! QE 7.6 upflib/upf_ions.f90. Copyright (C) 2001-2020 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.

use crate::upf::pseudo_types::pseudo_upf;
use crate::upf::upf_to_internal::{InternalError, array, need, plus, times};

/// Number of starting atomic orbitals. ityp holds the zero-based species
/// of each atom. An orbital with zero occupation counts, one with a
/// negative occupation does not.
pub fn n_atom_wfc(
    ityp: &[usize],
    upf: &[&pseudo_upf],
    noncolin: bool,
) -> Result<i32, InternalError> {
    let mut count = 0;
    for &nt in ityp {
        let upf = upf.get(nt).ok_or(InternalError::UndefinedField("upf"))?;
        for n in 1..=need(upf.nwfc, "nwfc")? {
            if *array(&upf.oc, "oc")?.get([n])? >= 0.0 {
                let lchi = *array(&upf.lchi, "lchi")?.get([n])?;
                let orbitals = times(2, lchi)?;
                let states = if !noncolin {
                    plus(orbitals, 1)?
                } else if need(upf.has_so, "has_so")? {
                    // 2j+1 states, which is 2l for j=l-1/2.
                    let jchi = *array(&upf.jchi, "jchi")?.get([n])?;
                    let upper = (jchi - f64::from(lchi) - 0.5).abs() < 1.0e-6;
                    plus(orbitals, if upper { 2 } else { 0 })?
                } else {
                    times(2, plus(orbitals, 1)?)?
                };
                count = plus(count, states)?;
            }
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fortran::FArray;

    fn species(lchi: &[i32], oc: &[f64], jchi: Option<&[f64]>) -> pseudo_upf {
        let n = lchi.len();
        let reals = |values: &[f64]| FArray::from_vec([n], [1], values.to_vec()).unwrap();
        pseudo_upf {
            nwfc: Some(n as i32),
            has_so: Some(jchi.is_some()),
            lchi: Some(FArray::from_vec([n], [1], lchi.to_vec()).unwrap()),
            oc: Some(reals(oc)),
            jchi: jchi.map(reals),
            ..Default::default()
        }
    }

    #[test]
    fn every_atom_adds_the_states_of_its_listed_orbitals() {
        let sp = species(&[0, 1, 2], &[2.0, 0.0, -1.0], None);
        let none = species(&[], &[], None);
        let upf = [&sp, &none];
        assert_eq!(n_atom_wfc(&[0], &upf, false).unwrap(), 4);
        assert_eq!(n_atom_wfc(&[0, 1, 0], &upf, false).unwrap(), 8);
        assert_eq!(n_atom_wfc(&[0, 1, 0], &upf, true).unwrap(), 16);
        assert_eq!(n_atom_wfc(&[1, 1], &upf, false).unwrap(), 0);
        assert!(n_atom_wfc(&[2], &upf, false).is_err());
    }

    #[test]
    fn spin_orbit_orbitals_have_two_j_plus_one_states() {
        let sp = species(&[0, 1, 1], &[1.0; 3], Some(&[0.5, 0.5, 1.5]));
        assert_eq!(n_atom_wfc(&[0], &[&sp], true).unwrap(), 2 + 2 + 4);
        assert_eq!(n_atom_wfc(&[0], &[&sp], false).unwrap(), 1 + 3 + 3);
    }
}
