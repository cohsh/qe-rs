//! Wigner-Seitz lattice points and boundary multiplicities.
//! Wannier90 src/hamiltonian.F90 at 1d6b187374a2d50b509e5e79e2cab01a79ff7ce1.
//! Copyright (c) 1996-2020 The Wannier90 Developer Group and individual
//! contributors. GPL-2.0-or-later. Rust translation, 2026-12-30.

use crate::cell::ws::{length_squared, symmetric, translations};
use crate::constants::eps8;
use crate::fortran::{ArrayError, workspace};
use crate::precision::square;
use crate::w90_postw90_common::{Result, check};
use crate::w90_utility::Lattice;

#[derive(Debug, Default, PartialEq)]
pub struct WignerSeitz {
    pub nrpts: usize,
    pub irvec: Vec<[i32; 3]>,
    pub ndegen: Vec<i32>,
    /// One-based origin. Only defined in the storage pass.
    pub rpt_origin: Option<usize>,
}

pub(crate) fn search(
    grid: [i32; 3],
    metric: &Lattice,
    search_size: [i32; 3],
    tol2: f64,
    count_pts: bool,
    message: &'static str,
) -> Result<WignerSeitz> {
    check(
        grid.iter().all(|&n| n > 0) && search_size.iter().all(|&s| (0..i32::MAX).contains(&s)),
        "invalid Wigner-Seitz grid",
    )?;
    let size = grid
        .into_iter()
        .try_fold(1_i32, i32::checked_mul)
        .ok_or(ArrayError::SizeOverflow)?;
    let shifts = translations(grid, search_size.map(|v| v + 1))?;
    let mut dist = workspace(shifts.len(), ArrayError::AllocationFailure)?;
    let mut result = WignerSeitz::default();
    let bounds = std::array::from_fn(|i| search_size[i] * grid[i]);
    for point in symmetric(bounds) {
        let mut dist_min = f64::INFINITY;
        for (d, shift) in dist.iter_mut().zip(&shifts) {
            let ndiff = std::array::from_fn(|i| f64::from(point[i] - shift[i]));
            *d = length_squared(metric, ndiff);
            dist_min = dist_min.min(*d);
        }
        let nearest = |d: f64| (d - dist_min).abs() < tol2;
        if nearest(dist[shifts.len() / 2]) {
            result.nrpts += 1;
            if !count_pts {
                result.irvec.push(point);
                result
                    .ndegen
                    .push(dist.iter().filter(|&&d| nearest(d)).count() as i32);
                if point == [0; 3] {
                    result.rpt_origin = Some(result.nrpts);
                }
            }
        }
    }
    if !count_pts {
        let tot = result.ndegen.iter().fold(0., |s, &n| s + 1. / f64::from(n));
        check((tot - f64::from(size)).abs() <= eps8, message)?;
    }
    Ok(result)
}

pub fn hamiltonian_wigner_seitz(
    mp_grid: [i32; 3],
    real_metric: &Lattice,
    ws_search_size: [i32; 3],
    ws_distance_tol: f64,
    count_pts: bool,
) -> Result<WignerSeitz> {
    search(
        mp_grid,
        real_metric,
        ws_search_size,
        square(ws_distance_tol),
        count_pts,
        "ERROR in hamiltonian_wigner_seitz: error in finding Wigner-Seitz points",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundary_multiplicity_and_unstored_origin() {
        let cell = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let points =
            |count| hamiltonian_wigner_seitz([2, 1, 1], &cell, [1; 3], 1e-5, count).unwrap();
        let first = points(true);
        let second = points(false);
        assert_eq!(first.nrpts, 3);
        assert!(first.irvec.is_empty());
        assert_eq!(first.rpt_origin, None);
        assert_eq!(second.rpt_origin, Some(2));
        assert_eq!(second.ndegen, [2, 1, 2]);
    }
}
