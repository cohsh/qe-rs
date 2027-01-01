//! QE 7.6 atomic/src/occ_spin.f90, Copyright (C) 2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! States with two spins or two total angular momenta. The state n of the
//! original has the index n-1, and the length of the arrays is nwfx.
//! occ_spinorbps and occ_spin_tot, for pseudopotentials and frozen cores,
//! are not translated yet.

use super::el_config::States;
use crate::diagnostics::QeError;
use crate::fortran::FChar;
use crate::fortran::stream::Result;

/// This routine splits the occupations of the states between spin-up
/// and spin down. If the occupations are lower than 2*l+1 it does
/// nothing, otherwise 2*l+1 states are assumed with spin up and
/// the difference with spin down.
pub fn occ_spin(states: States<'_>) -> Result<()> {
    let States {
        nwf,
        el,
        nn,
        ll,
        oc,
        isw,
        ..
    } = states;
    let failure = |message| QeError {
        routine: "occ_spin",
        message,
        code: 1,
    };
    let nwf0 = *nwf;
    for n in 0..nwf0 {
        let full = f64::from(2 * ll[n] + 1);
        let new_occupation = if oc[n] > full {
            //
            //    check that the new state is not already available
            //
            if el[n + 1..nwf0].contains(&el[n]) {
                return Err(failure("wrong occupations").into());
            }
            Some((oc[n] - f64::from(2 * ll[n]) - 1.0, full))
        } else if (0..nwf0).all(|n1| n1 == n || el[n1] != el[n]) {
            Some((oc[n].min(0.0), oc[n]))
        } else {
            None
        };
        //
        //    and add it
        //
        if let Some((minority, majority)) = new_occupation {
            let new = *nwf;
            if new == el.len() {
                return Err(failure("too many wavefunctions").into());
            }
            *nwf += 1;
            el[new] = el[n];
            nn[new] = nn[n];
            ll[new] = ll[n];
            oc[new] = minority;
            oc[n] = majority;
            isw[new] = 3 - isw[n];
        }
    }
    Ok(())
}

/// This subroutine splits the states according to their j as needed to
/// make a spin orbit calculation.
pub fn occ_spinorb(
    States {
        nwf,
        el,
        nn,
        ll,
        oc,
        isw,
        jj,
    }: States<'_>,
    rel_dist: &FChar<20>,
) -> Result<()> {
    let without_j = |ll: i32, jj: f64| ll > 0 && jj.abs() < 1.0e-2;
    let average = matches!(
        rel_dist.trimmed_bytes(),
        b"average" | b"AVERAGE" | b"Average"
    );
    let nwftot = *nwf + (0..*nwf).filter(|&n| without_j(ll[n], jj[n])).count();
    let mut ok = true;
    let mut nwf0 = *nwf;
    for n in 0..nwftot {
        if !ok {
            ok = true;
            continue;
        }
        if without_j(ll[n], jj[n]) {
            ok = false;
            let l = f64::from(ll[n]);
            jj[n] = l - 0.5;
            nwf0 += 1;
            if nwf0 > el.len() {
                return Err(QeError {
                    routine: "occ_spinorb",
                    message: "too many wfc",
                    code: 1,
                }
                .into());
            }
            insert_copy(nn, n, nwf0);
            insert_copy(ll, n, nwf0);
            insert_copy(jj, n, nwf0);
            insert_copy(el, n, nwf0);
            insert_copy(isw, n, nwf0);
            insert_copy(oc, n, nwf0);
            jj[n + 1] = l + 0.5;
            if oc[n] > -1.0e-3 {
                if average {
                    let states = 2.0 * f64::from(2 * ll[n] + 1);
                    oc[n + 1] = oc[n] * (2.0 * f64::from(ll[n] + 1)) / states;
                    oc[n] = oc[n] * (2.0 * l) / states;
                } else {
                    oc[n + 1] = (oc[n] - (2.0 * l).min(oc[n])).max(0.0);
                    oc[n] = (2.0 * l).min(oc[n]);
                }
            }
        } else if jj[n].abs() < 1.0e-2 {
            jj[n] = 0.5;
        }
    }
    *nwf = nwf0;
    Ok(())
}

/// Move the values of the states after n by one place. The state n+1 becomes a
/// copy of n, and nwf0 is the number of the states with it.
fn insert_copy<T: Copy>(values: &mut [T], n: usize, nwf0: usize) {
    values.copy_within(n..nwf0 - 1, n + 1);
}

#[cfg(test)]
mod tests {
    use super::super::el_config::tests::{labels, states};
    use super::super::ld1inc::Ld1inc;
    use super::*;

    /// Split the states of a configuration for lsd or for the Dirac equation.
    fn split(config: &str, rel_dist: Option<&str>) -> Result<Ld1inc> {
        let (rel, lsd) = if rel_dist.is_some() { (2, 0) } else { (0, 1) };
        let mut ld1 = states(config, rel, lsd)?;
        if let Some(rel_dist) = rel_dist {
            occ_spinorb(ld1.states(), &FChar::from(rel_dist))?;
        } else {
            occ_spin(ld1.states())?;
        }
        Ok(ld1)
    }

    #[test]
    fn the_first_spin_is_filled_first() {
        let carbon = split("1s2 2p2 2s-1 3s1 3s1", None).unwrap();
        let names = ["1S", "2P", "2S", "3S", "3S", "1S", "2P", "2S"];
        assert_eq!(carbon.el[..carbon.nwf], labels(names));
        assert_eq!(carbon.oc[..8], [1.0, 2.0, -1.0, 1.0, 1.0, 1.0, 0.0, -1.0]);
        assert_eq!(carbon.isw[..8], [1, 1, 1, 1, 2, 2, 2, 2]);
        assert_eq!((carbon.nn[6], carbon.ll[6]), (2, 1));
        let error = split("2p4 2p1", None).err().unwrap();
        assert_eq!(error.to_string(), "occ_spin: wrong occupations (1)");
    }

    #[test]
    fn a_state_with_l_splits_into_two_total_angular_momenta() {
        let energy = split("1s2 2p3 3d-1 3s1", Some("energy")).unwrap();
        let names = ["1S", "2P", "2P", "3D", "3D", "3S"];
        assert_eq!(energy.el[..energy.nwf], labels(names));
        assert_eq!(energy.nn[..6], [1, 2, 2, 3, 3, 3]);
        assert_eq!(energy.ll[..6], [0, 1, 1, 2, 2, 0]);
        assert_eq!(energy.jj[..6], [0.5, 0.5, 1.5, 1.5, 2.5, 0.5]);
        assert_eq!(energy.oc[..6], [2.0, 2.0, 1.0, -1.0, -1.0, 1.0]);
        assert_eq!(energy.isw[..6], [1; 6]);
        let average = split("2p3 1s2 2s1", Some("average")).unwrap();
        assert_eq!(average.oc[..average.nwf], [1.0, 2.0, 2.0, 1.0]);
        // States with a given j stay as they are.
        let given = split("2p2 2p1", Some("energy")).unwrap();
        assert_eq!(given.oc[..given.nwf], [2.0, 1.0]);
        assert_eq!(given.jj[..2], [0.5, 1.5]);
    }
}
