//! QE 7.6 atomic/src/dir_outward.f90, Copyright (C) 2002 Vanderbilt group.
//! Modified in order to be compatible with the ld1 code, ADC Nov 2003 and
//! Sep 2007. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The solution of the Dirac equation that is regular at the origin. The
//! coefficients and the start are those of dirsol. The point ir of the
//! original has the index ir-1. The dimension idim1 is not an argument.

use super::cfdsol::cfdsol;
use super::dirsol::Dirac;
use super::ld1inc::points;
use crate::fortran::stream::Result;
use crate::upf::radial_grids::radial_grid_type;
use std::io::Write;

/// subroutine to compute solutions to the full dirac equation, which
/// dirsol describes
///
/// The solution has the quantum numbers lcur and jcur and the energy e0 on
/// the first mesh points of the grid. ruae is the all electron potential,
/// cau_fact the speed of light and zed the charge of the nucleus. The first
/// component of the result is the MAJOR and the second one the MINOR
/// component.
pub fn dir_outward(
    mesh: usize,
    lcur: i32,
    jcur: f64,
    e0: f64,
    grid: &radial_grid_type,
    ruae: &[f64],
    cau_fact: f64,
    zed: f64,
    output: &mut impl Write,
) -> Result<[Vec<f64>; 2]> {
    let grid = points(grid)?;
    let mut equation = Dirac::new(mesh, lcur, jcur, cau_fact, &grid);
    equation.set_energy(e0, ruae, &grid);
    equation.start(e0, zed, ruae, &grid);
    //
    //         ===========================
    //         outward integration to mesh
    //         ===========================
    //
    //         fifth order predictor corrector integration routine
    cfdsol(&equation.zz, &mut equation.yy, 5, mesh - 1, output)?;
    let [minor, major] = equation.yy;
    Ok([major, minor])
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::nucleus;
    use super::*;
    use crate::precision::square;

    #[test]
    fn the_solution_at_the_lowest_level_is_known() {
        // The components of 1s are r**gamma exp(-z r) times 1 and times
        // (gamma-1) c/z with gamma = sqrt(1-(z/c)**2). Its energy is
        // 2 c**2 (gamma-1). For 2p3/2 the exponent is sqrt(4-(z/c)**2). The
        // minor component has an error of the order z r at the first points,
        // where the coefficients leave out the nuclear potential.
        let (z, c) = (1.0, 137.0);
        let (radial_grid, ruae) = nucleus(z);
        let grid = points(&radial_grid).unwrap();
        for (l, k) in [(0, 1.0), (1, 2.0)] {
            let gamma = f64::sqrt(square(k) - square(z / c));
            let e = 2.0 * c * c * (gamma / k - 1.0);
            let mut output = Vec::new();
            let components =
                dir_outward(900, l, k - 0.5, e, &radial_grid, &ruae, c, z, &mut output);
            let [major, minor] = components.unwrap();
            assert_eq!((major.len(), output.len()), (900, 0));
            for i in [500, 899] {
                let r = grid.r[i];
                let u = r.powf(gamma) * (-z / k * r).exp();
                assert!((major[i] / u - 1.0).abs() < 3.0e-6, "{l} {i}");
                let ratio = (gamma - k) * c / z;
                assert!(
                    (minor[i] / major[i] / ratio - 1.0).abs() < 1.0e-6,
                    "{l} {i}"
                );
            }
        }
    }
}
