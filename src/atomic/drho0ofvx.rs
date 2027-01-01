//! QE 7.6 atomic/src/drho0ofvx.f90. The file names no authors; Quantum
//! ESPRESSO is Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The first-order change of the density for potentials that depend on the
//! state. The state nu of the original has the index nu-1.

use super::drhoofv::state_response;
use super::ld1inc::Ld1inc;
use crate::fortran::stream::Result;
use std::io::Write;

/// The change drho of the density for the potentials dchi0, which are already
/// multiplied by the wavefunction of their state.
pub fn drho0ofvx(
    drho: &mut [Vec<f64>; 2],
    dchi0: &[Vec<f64>],
    ld1: &Ld1inc,
    output: &mut impl Write,
) -> Result<()> {
    drho.iter_mut().for_each(|drho| drho.fill(0.0));

    for nu in 0..ld1.nwf {
        let mut dvy = dchi0[nu].clone();
        state_response(nu, &mut dvy, drho, ld1, output)?;
    }
    //
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::drhoofv::tests::{check, linear_potential};
    use super::*;

    #[test]
    fn a_common_potential_gives_the_same_change_as_drhoofv() {
        let (ld1, v, expected) = linear_potential();
        let mesh = v[0].len();
        let dchi0: Vec<Vec<f64>> = (0..ld1.nwf)
            .map(|nu| (0..mesh).map(|i| v[nu][i] * ld1.psi[nu][0][i]).collect())
            .collect();
        let mut drho = [vec![9.0; mesh], vec![9.0; mesh]];
        drho0ofvx(&mut drho, &dchi0, &ld1, &mut Vec::new()).unwrap();
        check(&drho, &expected);
    }
}
