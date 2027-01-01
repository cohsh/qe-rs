//! QE 7.6 atomic/src/start_scheq.f90, Copyright (C) 2010 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The solution of the radial equation in the first two points of the grid.
//! Two steps before it, which several callers of the original repeat, are
//! functions of their own here. The point i of the original has the index
//! i-1.

use super::ld1inc::{LogGrid, points};
use crate::fortran::stream::Result;
use crate::upf::radial_grids::{radial_grid_type, series};

/// series development near the origin of the potential without ze2/r, as the
/// callers of the original compute it. They keep its first values in al.
pub(super) fn regular_potential(
    vpot: &[f64],
    ze2: f64,
    grid: &LogGrid<'_>,
    al: &mut [f64],
) -> Result<[f64; 4]> {
    if grid.mesh < 4 || al.len() < 4 || vpot.len() < 4 {
        return Err("the radial potential expansion requires four points".into());
    }
    let mut b = [0.0; 4];
    for n in 0..4 {
        al[n] = vpot[n] - ze2 / grid.r[n];
    }
    series(al, &grid.r, &grid.r2, &mut b)?;
    Ok(b)
}

/// set up the f-function and determine the position of its last change of
/// sign, if there is one
///
/// f < 0 (approximatively) means classically allowed   region
/// f > 0         "           "        "      forbidden   "
pub(super) fn last_change_of_sign(
    f: &mut [f64],
    ddx12: f64,
    sqlhf: f64,
    vpot: &[f64],
    e: f64,
    grid: &LogGrid<'_>,
) -> Option<usize> {
    let mut ik = None;
    f[0] = ddx12 * (grid.r2[0] * (vpot[0] - e) + sqlhf);
    for i in 1..f.len() {
        f[i] = ddx12 * (grid.r2[i] * (vpot[i] - e) + sqlhf);
        if f[i] != f[i].copysign(f[i - 1]) {
            ik = Some(i);
        }
    }
    ik
}

/// Determine the wave-function in the first two points by series
/// development. Here lam is the angular momentum, e the energy in Ry, b the
/// coefficients of a polynomial that interpolates the potential in the first
/// points and ze2 the coefficient of 1/r in the potential. Return the
/// first two coefficients for the normalization in ascheq.
pub fn start_scheq(
    lam: i32,
    e: f64,
    b: &[f64; 4],
    grid: &radial_grid_type,
    ze2: f64,
    solution: &mut [f64],
) -> Result<(f64, f64)> {
    let grid = points(grid)?;
    start_series(lam, e, b, &grid, ze2, solution, None)
}

/// The inhomogeneous equation in green adds the source series a to the
/// numerators. Omit those additions for the homogeneous solution.
pub(super) fn start_series(
    lam: i32,
    e: f64,
    b: &[f64; 4],
    grid: &LogGrid<'_>,
    ze2: f64,
    solution: &mut [f64],
    a: Option<&[f64; 4]>,
) -> Result<(f64, f64)> {
    if grid.mesh < 2 || solution.len() < 2 {
        return Err("the radial solution requires two starting points".into());
    }
    let with_source = |value: f64, i: usize| a.map_or(value, |a| value + a[i]);
    //
    //  set up constants and initialize
    //
    let l1 = lam + 1;
    let lam = f64::from(lam);
    let xl1 = lam + 1.0;
    let x4l6 = 4.0 * lam + 6.0;
    let x6l12 = 6.0 * lam + 12.0;
    let x8l20 = 8.0 * lam + 20.0;
    //
    let b0e = b[0] - e;
    let c1 = 0.5 * ze2 / xl1;
    let c2 = with_source(c1 * ze2 + b0e, 0) / x4l6;
    let c3 = with_source(c2 * ze2 + c1 * b0e + b[1], 1) / x6l12;
    let c4 = with_source(c3 * ze2 + c2 * b0e + c1 * b[1] + b[2], 2) / x8l20;
    let rr = |r: f64| (1.0 + r * (c1 + r * (c2 + r * (c3 + r * c4)))) * r.powi(l1);
    let rr1 = rr(grid.r[0]);
    let rr2 = rr(grid.r[1]);
    solution[0] = rr1 / grid.sqr[0];
    solution[1] = rr2 / grid.sqr[1];
    Ok((c1, c2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomic::ld1inc::tests::coulomb_grid;

    #[test]
    fn the_series_starts_the_hydrogen_ground_state() {
        // u = r exp(-r) solves the equation with the energy -1 Ry and the
        // potential -2/r. The series leaves out r**5/120 of its factor.
        let grid = coulomb_grid(1.0);
        let mut y = [0.0; 2];
        start_scheq(0, -1.0, &[0.0; 4], &grid, -2.0, &mut y).unwrap();
        for (i, y) in (1..).zip(y) {
            let r = grid.r.get([i]).unwrap();
            let u = r * (-r).exp();
            assert!((y * r.sqrt() - u).abs() <= 4.0e-15 * u);
        }
    }
}
