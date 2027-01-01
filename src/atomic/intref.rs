//! QE 7.6 atomic/src/intref.f90, Copyright (C) 2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The solution of the nonrelativistic radial equation that is regular at
//! the origin. The point n of the original has the index n-1.

use super::ld1inc::points;
use super::outward::numerov;
use super::start_scheq::{regular_potential, start_scheq};
use crate::diagnostics::QeError;
use crate::fortran::stream::Result;
use crate::precision::square;
use crate::upf::radial_grids::radial_grid_type;

/// numerical integration of the radial schroedinger equation
/// computing logarithmic derivatives
///
/// chi is the solution for the angular momentum lam and the energy e in the
/// first mesh points. ze2 is the nuclear charge in Ry units.
pub fn intref(
    lam: i32,
    e: f64,
    mesh: usize,
    grid: &radial_grid_type,
    vpot: &[f64],
    ze2: f64,
    chi: &mut [f64],
) -> Result<()> {
    let radial_grid = grid;
    let grid = points(grid)?;
    if mesh > grid.mesh {
        return Err(QeError {
            routine: "intref",
            message: "mesh dimension is too large",
            code: 1,
        }
        .into());
    }
    let mut al = vec![0.0; mesh];
    let b = regular_potential(vpot, ze2, &grid, &mut al)?;

    let lamsq = square(f64::from(lam) + 0.5);
    //
    //     b) find the value of solution s in the first two points
    //
    start_scheq(lam, e, &b, radial_grid, ze2, chi)?;

    for n in 0..mesh {
        al[n] = ((vpot[n] - e) * grid.r2[n] + lamsq) * square(grid.dx) / 12.0;
        al[n] = 1.0 - al[n];
    }
    //
    //     Integrate forward the equation:
    //     c) integrate the equation from 0 to matching radius
    //
    numerov(chi, &al, |_| 0.0, mesh - 1);
    //
    //     set the correct r dependence
    //
    for n in 0..mesh {
        chi[n] *= grid.sqr[n];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::nucleus;
    use super::*;

    #[test]
    fn the_regular_solution_at_a_level_is_its_wavefunction() {
        // In the potential -2/r the function r**(l+1) exp(-r/(l+1)) belongs
        // to the energy -1/(l+1)**2.
        let (radial_grid, vpot) = nucleus(1.0);
        let grid = points(&radial_grid).unwrap();
        let mut chi = vec![9.0; grid.mesh];
        for l in 0..3 {
            let n = f64::from(l + 1);
            let e = -1.0 / square(n);
            intref(l, e, 1000, &radial_grid, &vpot, -2.0, &mut chi).unwrap();
            for i in [0, 1, 500, 999] {
                let r = grid.r[i];
                let u = r.powi(l + 1) * (-r / n).exp();
                assert!((chi[i] / u - 1.0).abs() < 1.0e-8, "{l} {i}");
            }
            assert_eq!(chi[1000], 9.0);
        }
        let error = intref(0, -1.0, 1452, &radial_grid, &vpot, -2.0, &mut chi).unwrap_err();
        assert_eq!(error.to_string(), "intref: mesh dimension is too large (1)");
    }
}
