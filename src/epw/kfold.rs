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

/// Coarse-grid transfer in serial EPW. Coordinates are Cartesian on
/// entry. xkq retains the unwrapped sums in lattice coordinates.
pub struct KMap {
    pub kmap: Vec<usize>,
    pub xkq: Vec<Point>,
}

pub fn createkmap2(
    xxq: &mut Point,
    xk_all: &mut [Point],
    mesh: Grid,
    at: &[Point; 3],
    bg: &[Point; 3],
) -> Result<KMap> {
    use crate::{cell::dot, ph::symmetry::cartesian};
    grid_size(mesh)?;
    let coordinates = |point: Point| at.map(|v| dot(point, v));
    let scaled = |v: Point, message: &'static str| -> Result<Point> {
        let grid = std::array::from_fn(|i| v[i] * f64::from(mesh[i]));
        for &x in &grid {
            let ix = integer_conversion(x, true).ok_or(ArrayError::SizeOverflow)?;
            require((x - f64::from(ix)).abs() <= 1e-5, message)?;
        }
        Ok(grid)
    };
    let q = coordinates(*xxq);
    scaled(q, "noncommensurate transfer")?;
    let mut entries = Vec::new();
    let mut xkq = Vec::new();
    for &point in xk_all.iter() {
        let k = coordinates(point);
        let indices = scaled(k, "nonuniform k mesh")?;
        require(
            indices.iter().all(|&x| x >= -1e-5),
            "negative coarse coordinate",
        )?;
        entries.push(indices.map(f64::round));
        xkq.push(std::array::from_fn(|i| k[i] + q[i]));
    }
    let mut kmap = Vec::new();
    for &point in &xkq {
        let mut candidate = scaled(point, "noncommensurate k+q")?;
        backtoBZ(&mut candidate, mesh)?;
        let index = entries
            .iter()
            .position(|k| *k == candidate.map(f64::round))
            .ok_or(super::interpolation::InterpolationError::Invalid(
                "missing k+q",
            ))?;
        kmap.push(index + 1);
    }
    *xxq = cartesian(bg, q);
    for point in xk_all {
        *point = cartesian(bg, coordinates(*point));
    }
    Ok(KMap { kmap, xkq })
}
