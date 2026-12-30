//! BoltzWann transport distribution and Fermi-window weight.
//! Wannier90 src/postw90/boltzwann.F90 at 1d6b187374a2d50b509e5e79e2cab01a79ff7ce1.
//! Copyright (c) 1996-2020 The Wannier90 Developer Group and individual
//! contributors. GPL-2.0-or-later. Rust translation, 2026-12-30.
//! BoltzWann by G. Pizzi, D. Volja, B. Kozinsky, M. Fornari and N. Marzari.
//! Comput. Phys. Commun. 185, 422 (2014), doi:10.1016/j.cpc.2013.09.015.
#![allow(non_snake_case, reason = "Keep the original transport identifiers")]

use crate::fortran::{ArrayError, workspace};
use crate::precision::square;
use crate::w90_dos::{EnergyGrid, Smearing};
use crate::w90_postw90_common::{Result, check};

pub fn MinusFermiDerivative(E: f64, mu: f64, KT: f64) -> f64 {
    let MyExp = (E - mu) / KT;
    if MyExp.abs() > 36. {
        0.
    } else {
        1. / KT * MyExp.exp() / square(MyExp.exp() + 1.)
    }
}

/// Six tensor components are contiguous in XX, XY, YY, XZ, YZ, ZZ order.
pub fn TDF_kpt(
    grid: &EnergyGrid<'_>,
    deleig_k: &[[f64; 3]],
    boltz_TDF_smr_fixed_en_width: f64,
    boltz_relax_time: f64,
) -> Result<Vec<f64>> {
    check(grid.eig_k.len() == deleig_k.len(), "transport band count")?;
    let size = grid
        .length()?
        .checked_mul(6)
        .ok_or(ArrayError::SizeOverflow)?;
    let mut TDF_k = workspace(size, ArrayError::AllocationFailure)?;
    grid.weights(
        Smearing::Fixed(boltz_TDF_smr_fixed_en_width),
        |band, j, value| {
            let v = deleig_k[band];
            let mut component = 6 * j;
            for column in 0..3 {
                for row in 0..=column {
                    TDF_k[component] += value * v[row] * v[column];
                    component += 1;
                }
            }
        },
    )?;
    for entry in &mut TDF_k {
        *entry *= boltz_relax_time;
    }
    Ok(TDF_k)
}
