//! QE 7.6 atomic/src/int_0_inf_dr.f90, Copyright (C) 2004-2008 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Integration on the radial grid. The point i of the original has the
//! index i-1.

use super::ld1inc::points;
use crate::diagnostics::QeError;
use crate::fortran::stream::Result;
use crate::upf::radial_grids::{radial_grid_type, series};

/// Integral of f from 0 to infinity. f is given on a logarithmic mesh, and
/// f(r) is assumed to be proportional to r**nst for small r.
pub fn int_0_inf_dr(f: &[f64], grid: &radial_grid_type, mesh: usize, nst: i32) -> Result<f64> {
    let grid = points(grid)?;
    let (r, dx) = (&grid.r, grid.dx);
    //
    // series development: contribution for small r
    //
    if mesh > grid.mesh {
        return Err(QeError {
            routine: "int_0_inf_dr",
            message: "value of mesh is larger than expected",
            code: mesh as i32,
        }
        .into());
    }
    let (mut fs, mut b) = ([0.0; 4], [0.0; 4]);
    for i in 0..4 {
        fs[i] = f[i] / r[i].powi(nst);
    }
    series(&fs, r, &grid.r2, &mut b)?;
    let nst1 = f64::from(nst + 1);
    let nst2 = f64::from(nst + 2);
    let nst3 = f64::from(nst + 3);
    let result = (b[0] / nst1 + r[0] * (b[1] / nst2 + r[0] * b[2] / nst3)) * r[0].powi(nst + 1);
    //
    // simpson integration (logarithmic mesh: dr ==> r dx)
    //
    let mut sum1 = 0.0;
    for i in (0..mesh.saturating_sub(2)).step_by(2) {
        sum1 = sum1 + f[i] * r[i] + 4.0 * f[i + 1] * r[i + 1] + f[i + 2] * r[i + 2];
    }
    Ok(result + sum1 * dx / 3.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomic::ld1inc::tests::coulomb_grid;

    #[test]
    fn powers_times_an_exponential_give_factorials() {
        let grid = coulomb_grid(1.0);
        let (mesh, r) = {
            let grid = points(&grid).unwrap();
            (grid.mesh, grid.r.to_vec())
        };
        // As a function of log(r) the integrand vanishes smoothly at both
        // ends, so that only the roundoff remains.
        for (nst, factorial) in [(0, 1.0), (1, 1.0), (2, 2.0), (4, 24.0)] {
            let f: Vec<_> = r.iter().map(|r| r.powi(nst) * (-r).exp()).collect();
            let integral = int_0_inf_dr(&f, &grid, mesh, nst).unwrap();
            assert!((integral / factorial - 1.0).abs() < 1.0e-12);
        }
        let error = int_0_inf_dr(&r, &grid, mesh + 1, 0).unwrap_err();
        let error = error.downcast_ref::<QeError>().unwrap();
        assert_eq!((error.routine, error.code), ("int_0_inf_dr", 1452));
    }
}
