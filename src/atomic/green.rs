//! QE 7.6 atomic/src/green.f90. The file names no authors; Quantum
//! ESPRESSO is Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The first-order change of a wavefunction. The point i of the original has
//! the index i-1. The original uses an undefined matching point, or values
//! outside of the grid, without a classically allowed region that ends
//! before the last two points. This is an error here.

use super::int_0_inf_dr::int_0_inf_dr;
use super::inward::inward;
use super::ld1inc::points;
use super::outward::outward;
use super::start_scheq::{last_change_of_sign, regular_potential, start_series};
use crate::fortran::stream::Result;
use crate::precision::square;
use crate::upf::radial_grids::{radial_grid_type, series};
use std::io::Write;

/// The solution y of the radial equation with the angular momentum lam and
/// the energy e for the change dvy of the potential times the wavefunction
/// chi, orthogonal to chi.
pub fn green(
    y: &mut [f64],
    lam: i32,
    e: f64,
    dvy: &[f64],
    chi: &[f64],
    vpot: &[f64],
    ze2: f64,
    grid: &radial_grid_type,
    output: &mut impl Write,
) -> Result<()> {
    let radial_grid = grid;
    let grid = points(grid)?;
    let mesh = grid.mesh;
    // set up constants and initialize
    let ddx12 = grid.dx * grid.dx / 12.0;
    let l1 = lam + 1;
    let sqlhf = square(f64::from(lam) + 0.5);
    // series developement of the potential and r.h.s. term near the origin
    let b = regular_potential(vpot, ze2, &grid, y)?;
    let mut a = [0.0; 4];
    for i in 0..4 {
        y[i] = dvy[i] / grid.r[i].powi(l1);
    }
    series(y, &grid.r, &grid.r2, &mut a)?;
    //
    // determine the position of the last change of sign of the f-function
    // set up the f-, g- and y-functions
    //
    let (mut f, mut g) = (vec![0.0; mesh], vec![0.0; mesh]);
    let imatch = last_change_of_sign(&mut f, ddx12, sqlhf, vpot, e, &grid);
    let Some(imatch) = imatch.filter(|imatch| imatch + 2 < mesh) else {
        return Err("green: no classically allowed region ends inside the grid".into());
    };

    for i in 0..mesh {
        f[i] = 1.0 - f[i];
        g[i] = ddx12 * dvy[i] * grid.r[i] * grid.sqr[i];
        y[i] = 0.0;
    }
    // The regular solution starts with c0 = 1, as in start_scheq.
    start_series(lam, e, &b, &grid, ze2, y, Some(&a))?;
    //
    // new set up of the g- function
    let mut gim1 = g[0];
    for i in 1..mesh - 1 {
        let gi = g[i];
        g[i] = gim1 + 10.0 * gi + g[i + 1];
        gim1 = gi;
    }
    // outward integration: numerov's algorithm
    outward(y, &f, &g, imatch, output)?;

    // inward integration: froese's algorithm
    inward(y, &f, &g, mesh, imatch);

    //-orthogonalize to the 0^th order eigenvector
    let mut work = vec![0.0; mesh];
    for i in 0..mesh {
        y[i] *= grid.sqr[i];
        work[i] = y[i] * chi[i];
    }

    let fac = int_0_inf_dr(&work, radial_grid, mesh, 2 * lam + 2)?;
    for i in 0..mesh {
        y[i] -= fac * chi[i];
    }
    //
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::{circular_state, close, coulomb_grid, nucleus};
    use super::*;

    #[test]
    fn a_linear_potential_changes_the_hydrogen_states() {
        // The state n = l + 1 with u = r**n exp(-z r/n) is an eigenfunction,
        // and the potential 4 z r/n without its average 4 n + 2 changes it by
        // (<r**2> - r**2) u.
        let z = 2.0;
        let (grid, vpot) = nucleus(z);
        let r = points(&grid).unwrap().r.to_vec();
        for n in 1..4 {
            let x = f64::from(n);
            let chi = circular_state(z, n, &r);
            let times = |factor: &dyn Fn(f64) -> f64| -> Vec<f64> {
                r.iter().zip(&chi).map(|(&r, u)| factor(r) * u).collect()
            };
            let dvy = times(&|r| 4.0 * z * r / x - (4.0 * x + 2.0));
            let average = x * x * (x + 1.0) * (2.0 * x + 1.0) / (2.0 * z * z);
            let expected = times(&|r| average - r * r);
            let mut y = vec![9.0; r.len()];
            let mut output = Vec::new();
            green(
                &mut y,
                n - 1,
                -square(z / x),
                &dvy,
                &chi,
                &vpot,
                -2.0 * z,
                &grid,
                &mut output,
            )
            .unwrap();
            assert!(output.is_empty());
            close(&y, &expected, 1.0e-7);
        }
    }

    #[test]
    fn a_repulsive_potential_has_no_matching_point() {
        let grid = coulomb_grid(1.0);
        let one = vec![1.0; points(&grid).unwrap().mesh];
        let mut y = one.clone();
        let result = green(
            &mut y,
            0,
            0.0,
            &one,
            &one,
            &one,
            0.0,
            &grid,
            &mut Vec::new(),
        );
        assert!(result.is_err());
    }
}
