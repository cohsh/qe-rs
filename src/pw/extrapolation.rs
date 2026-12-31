//! Fixed-cell scalar branch of QE 7.6 PW/src/update_pot.f90.
//! Copyright (C) 2001-2016 Quantum ESPRESSO group. GPL-2.0-or-later.
//! Rust translation, 2026-12-30.

use super::electrons::{Density, Result, StationaryIons};
use super::geometry::check_atoms;
use super::nonlocal::dimension;
use crate::precision::{complex_difference, complex_sum};

impl StationaryIons {
    /// Charge extrapolation at fixed volume, with either the previous
    /// density or its difference from the superposed neutral atoms.
    pub(super) fn extrapolate_charge(
        &mut self,
        pos: Vec<f64>,
        mut rho: Density,
        atomic: bool,
    ) -> Result<Density> {
        let tau = super::move_ions::coordinates(pos, &self.cell.at, 1)?;
        check_atoms(dimension(self.cell.tau.len())?, &tau, &self.bg)?;
        let tau: Vec<_> = tau
            .as_defined_slice()?
            .chunks_exact(3)
            .map(|x| [x[0], x[1], x[2]])
            .collect();
        if let Some(group) = self.symmetry() {
            group.checkallsym(&tau, &self.cell.ityp)?;
        }
        if atomic {
            for (r, old) in rho.of_g.iter_mut().zip(self.atomic_rho_g()) {
                *r = complex_difference(*r, old);
            }
        }
        self.cell.tau = tau;
        self.hinit1()?;
        let grid = self.basis.density_grid()?;
        if atomic {
            for (r, new) in rho.of_g.iter_mut().zip(self.atomic_rho_g()) {
                *r = complex_sum(*r, new);
            }
            rho.of_r = grid.rho_g2r_1spin(&rho.of_g)?;
        }
        rho.of_g = grid.rho_r2g_1spin(&rho.of_r)?;
        Ok(rho)
    }
}
