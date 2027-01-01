//! QE 7.6 atomic/src/compute_relpert.f90, Copyright (C) 2001-2012 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Relativistic corrections of the eigenvalues. The point i and the state
//! iwf of the original have the indices i-1 and iwf-1. The results evel,
//! edar and eso are fields of ld1.

use super::{
    grad_log::grad_log,
    int_0_inf_dr::int_0_inf_dr,
    ld1inc::{Ld1inc, points},
};
use crate::{
    diagnostics::QeError,
    fortran::stream::Result,
    precision::square,
    upf::{radial_gradients::radial_gradient, radial_grids::series},
};

/// Starting from the all-electron wave-functions and eigenvalues
/// (calculated with rel=0 and lsd=0), computes the relativistic
/// corrections to the eigenvalues in perturbation theory (in v/c).
///
/// For each wavefunction iwf:
/// - evel(iwf): velocity (p^4) correction
/// - edar(iwf): Darwin term
/// - eso(iwf):  spin-orbit term
///
/// Formulas and notation follow the Herman-Skillman book:
///
/// Herman, Frank and Skillman, Sherwood, "Atomic Structure Calculations",
/// Prentice-Hall, Inc., Englewood Cliffs, New Jersey, 1963
pub fn compute_relpert(ld1: &mut Ld1inc) -> Result<()> {
    let grid = points(&ld1.grid)?;
    let nrx = grid.mesh;
    let (r, r2, rm1) = (&grid.r, &grid.r2, &grid.rm1);
    let vpot = &ld1.vpot[0][..nrx];
    let pre = 0.25 / square(ld1.cau_fact);
    let (mut gvpot, mut vtmp) = (vec![0.0; nrx], vec![0.0; nrx]);
    let mut b = [0.0; 4];

    if ld1.isic == 0 {
        // calculate d/dr[ V(r) ], where V = V_ion + V_H + V_xc + V_ext
        grad_log(vpot, &mut gvpot, rm1, grid.dx, nrx, 4)?;
    }

    // loop on the wave functions
    for iwf in 0..ld1.nwf {
        let l = ld1.ll[iwf]; // angular quantum number
        let psi = &ld1.psi[iwf][0];

        // if SIC allowed, every wfc has a different potential
        if ld1.isic != 0 {
            // calculate d/dr[ V(r) ], where V = V_ion + V_H + V_xc + V_ext
            let v: Vec<_> = vpot
                .iter()
                .zip(&ld1.vsic[iwf])
                .map(|(v, vsic)| v - vsic)
                .collect();
            grad_log(&v, &mut gvpot, rm1, grid.dx, nrx, 2)?;
        }

        // if calculation has no relativistic terms (rel==0)
        if ld1.rel == 0 {
            //
            // calculate velocity (p^4) correction
            let enl = ld1.enl[iwf];
            for i in 0..nrx {
                vtmp[i] = if ld1.isic == 0 {
                    square(enl - vpot[i]) * square(psi[i])
                } else {
                    square(enl - vpot[i] - ld1.vsic[iwf][i]) * square(psi[i])
                };
            }
            ld1.evel[iwf] = pre * int_0_inf_dr(&vtmp, &ld1.grid, nrx, 2 * l)?;
            //
            // compute Darwin term:
            // A) "hydrogrenoid" term (vanishes for ang. mom. GT 0)
            let relct1 = if l == 0 {
                let ratio: [f64; 4] = std::array::from_fn(|i| psi[i] * rm1[i]);
                series(&ratio, r, r2, &mut b)?;
                // lim_{r\to 0}[ r^2 * dV/dr ] = 2*zed
                -ld1.zed * pre * b[0] * b[0]
            } else {
                0.0
            };
            // B)
            // calculate d/dr[ r^2 * dV/dr ]
            for i in 0..nrx {
                vtmp[i] = gvpot[i] * r2[i];
            }
            // third order polynomial extrapolation for the first point
            series(&vtmp[1..5], &r[1..5], &r2[1..5], &mut b)?;
            vtmp[0] = b[0] + b[1] * r[0] + b[2] * r2[0] + b[3] * r[0] * r2[0];
            let mut gtmp = vec![0.0; nrx];
            radial_gradient(&vtmp, &mut gtmp, r, nrx, 1)?;
            for i in 0..nrx {
                vtmp[i] = gtmp[i] * square(psi[i] * rm1[i]);
            }
            // in the hydrogenoid atom (one electron and isic=1),
            //  this term should be vanishing (xmin-> -\inf)
            ld1.edar[iwf] = -0.5 * pre * int_0_inf_dr(&vtmp, &ld1.grid, nrx, 2 * l + 1)?;
            ld1.edar[iwf] += relct1;
            //
        }

        // compute spin-orbit term (only for ang. mom. greater than zero)
        if l == 0 {
            ld1.eso[iwf] = 0.0;
        } else if ld1.rel == 0 {
            for i in 0..nrx {
                vtmp[i] = rm1[i] * gvpot[i] * square(psi[i]);
            }
            ld1.eso[iwf] = -pre * int_0_inf_dr(&vtmp, &ld1.grid, nrx, 2 * l - 1)?;
        } else {
            return Err(QeError {
                routine: "compute_relpert",
                message: "not programmed for rel>0!!!",
                code: 1,
            }
            .into());
        }
    }
    // end loop on the wave functions
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::bare_atom;
    use super::*;
    use crate::fortran::extent;
    use crate::upf::radial_grids::ndmx;

    #[test]
    fn the_hydrogen_levels_have_the_terms_of_the_first_order() {
        // With p = 1/(4 c**2): the average of (e + 2 z/r)**2 is 5 z**4 for
        // 1s and 7 z**4/48 for 2p. The density of 1s at the nucleus gives
        // the Darwin term 4 z**4 p, and the average of 1/r**3, z**3/24, the
        // spin-orbit term of 2p. The one-sided formulas at the first points
        // leave an error of 5e-5 in the second derivative of 1s.
        let (z, c) = (3.0_f64, 100.0);
        for isic in [0, 1] {
            let mut ld1 = bare_atom(z, &[(1, 1.0, 1), (2, 1.0, 1)]);
            ld1.cau_fact = c;
            ld1.isic = isic;
            ld1.vsic = vec![vec![0.0; extent(ndmx)]; 2];
            compute_relpert(&mut ld1).unwrap();
            let unit = z.powi(4) / (4.0 * c * c);
            for (found, expected) in [
                (ld1.evel[0], 5.0),
                (ld1.evel[1], 7.0 / 48.0),
                (ld1.edar[0], -4.0),
                (ld1.edar[1], 0.0),
                (ld1.eso[0], 0.0),
                (ld1.eso[1], -1.0 / 12.0),
            ] {
                assert!((found / unit - expected).abs() < 1.0e-4, "{expected}");
            }
        }
    }

    #[test]
    fn a_relativistic_calculation_has_no_such_terms() {
        let mut ld1 = bare_atom(1.0, &[(1, 1.0, 1), (2, 1.0, 1)]);
        (ld1.cau_fact, ld1.rel) = (137.0, 1);
        let error = compute_relpert(&mut ld1).unwrap_err();
        let text = "compute_relpert: not programmed for rel>0!!! (1)";
        assert_eq!(error.to_string(), text);
    }
}
