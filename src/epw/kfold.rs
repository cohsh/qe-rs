//! QE 7.6 `EPW/src/utilities/kfold.f90`.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2010-2016 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! Copyright (C) 2007-2009 Jesse Noffsinger, Brad Malone, Feliciano Giustino
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

//! Fold reciprocal-space mesh coordinates into the first Brillouin zone.

use super::interpolation::{Result, require};
use crate::fortran::{ArrayError, integer_conversion};

pub(super) type Grid = [i32; 3];
pub(super) type Point = [f64; 3];

pub(crate) fn grid_size(mesh: Grid) -> Result<i32> {
    require(mesh.into_iter().all(|n| n > 0), "mesh")?;
    mesh.into_iter()
        .try_fold(1_i32, i32::checked_mul)
        .ok_or(ArrayError::SizeOverflow.into())
}

// Retain the finite sequence of tests on NINT, including negative half ties.
#[allow(non_snake_case, reason = "Preserve the EPW routine name")]
pub fn backtoBZ(x: &mut Point, mesh: Grid) -> Result {
    grid_size(mesh)?;
    for ib in [-2_i32, -1, 0, 2, 1] {
        for (xx, n1) in x.iter_mut().zip(mesh) {
            let i = integer_conversion(*xx, true).ok_or(ArrayError::SizeOverflow)?;
            let bound = ib.checked_mul(n1).ok_or(ArrayError::SizeOverflow)?;
            if ib <= 0 && i < bound {
                *xx += f64::from((1 - ib).checked_mul(n1).ok_or(ArrayError::SizeOverflow)?);
            } else if ib > 0 && i >= bound {
                *xx -= f64::from(bound);
            }
        }
    }
    Ok(())
}
