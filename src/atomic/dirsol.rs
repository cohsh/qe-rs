//! QE 7.6 atomic/src/dirsol.f90, Copyright (C) 2002 Vanderbilt group.
//! Modified in order to be compatible with the ld1 code, ADC Nov 2003.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Bound states of the Dirac equation. The point i of the original has the
//! index i-1, and zz(i,1,2) is zz[0][1][i-1]. The dimension idim1 and the
//! unused iteration it of the original are not arguments. The coefficients
//! and the start at the origin, which the original repeats in dir_outward,
//! are the type Dirac.

use super::cfdsol::cfdsol;
use super::int_0_inf_dr::int_0_inf_dr;
use super::ld1inc::{LogGrid, points};
use super::nodenum::nodeno;
use crate::diagnostics::QeError;
use crate::fortran::formatted_write::{list_integer, list_number};
use crate::fortran::stream::Result;
use crate::precision::square;
use crate::upf::radial_grids::radial_grid_type;
use std::io::Write;

/// The dirac equation for one state. yy\[0\] is the small and yy\[1\] the
/// large component.
pub(super) struct Dirac {
    /// The quantum number k.
    pub kcur: i32,
    /// ( 2 / fine structure constant )
    pub tbya: f64,
    /// ( fine structure constant / 2 )
    abyt: f64,
    pub zz: [[Vec<f64>; 2]; 2],
    pub yy: [Vec<f64>; 2],
}

impl Dirac {
    /// define the elements of the zz array that do not contain the energy
    pub fn new(mesh: usize, lcur: i32, jcur: f64, cau_fact: f64, grid: &LogGrid<'_>) -> Self {
        let tbya = 2.0 * cau_fact;
        let kcur = if jcur == f64::from(lcur) + 0.5 {
            -(lcur + 1)
        } else {
            lcur
        };
        let zeros = || vec![0.0; mesh];
        let mut zz = [[zeros(), zeros()], [zeros(), zeros()]];
        for ir in 0..mesh {
            zz[0][0][ir] = grid.rab[ir] * f64::from(kcur) / grid.r[ir];
            zz[1][1][ir] = -zz[0][0][ir];
        }
        Self {
            kcur,
            tbya,
            abyt: 1.0 / tbya,
            zz,
            yy: [zeros(), zeros()],
        }
    }

    /// define the elements of the zz array for the energy ecur
    pub fn set_energy(&mut self, ecur: f64, ruae: &[f64], grid: &LogGrid<'_>) {
        for ir in 0..self.yy[0].len() {
            self.zz[0][1][ir] = -grid.rab[ir] * (ecur - ruae[ir]) * self.abyt;
            self.zz[1][0][ir] = -self.zz[0][1][ir] + grid.rab[ir] * self.tbya;
        }
    }

    /// analytic start up of minor and major components from origin
    ///
    /// The boundary conditions are for the Coulomb nuclear potential
    /// ADC 05/10/2007
    pub fn start(&mut self, ecur: f64, zed: f64, ruae: &[f64], grid: &LogGrid<'_>) {
        let (tbya, abyt) = (self.tbya, self.abyt);
        let (kcur, k) = (self.kcur, f64::from(self.kcur));
        let vzero = ruae[0] + zed * 2.0 / grid.r[0];
        //
        let gamma0 = (f64::from(kcur * kcur) - 4.0 * square(abyt * zed)).sqrt();
        let (f0, g0) = if kcur < 0 {
            ((k + gamma0) / (2.0 * abyt * zed), 1.0)
        } else {
            (1.0, (k - gamma0) / (2.0 * abyt * zed))
        };
        //
        let f1 = -(ecur - vzero) * abyt * g0 / (gamma0 - k + 1.0);
        let g1 = (ecur - vzero + square(tbya)) * abyt * f0 / (gamma0 + k + 1.0);
        let f2 = -(ecur - vzero) * abyt * g1 / (gamma0 - k + 2.0);
        let g2 = (ecur - vzero + square(tbya)) * abyt * f1 / (gamma0 + k + 2.0);
        //
        let [small, large] = &mut self.yy;
        small.fill(0.0);
        large.fill(0.0);
        for ir in 0..5 {
            let r = grid.r[ir];
            small[ir] = r.powf(gamma0) * (f0 + r * (f1 + r * f2));
            large[ir] = r.powf(gamma0) * (g0 + r * (g1 + r * g2));
        }
    }

    /// major component and its gradient at nctp
    fn major(&self, nctp: usize, grid: &LogGrid<'_>) -> (f64, f64) {
        let [small, large] = [self.yy[0][nctp], self.yy[1][nctp]];
        let gradient = self.zz[1][0][nctp] * small + self.zz[1][1][nctp] * large;
        (large, gradient / grid.rab[nctp])
    }
}

/// subroutine to compute solutions to the full dirac equation
///
/// the dirac equation in rydberg units reads:
///
///  df(r)/dr = + k/r f(r) - ( e - v(r) ) alpha/2 g(r)
///  dg(r)/dr = - k/r g(r) + ( e - v(r) + 4/alpha**2 ) alpha/2 f(r)
///
/// where alpha is the fine structure constant, f(r) is r*minor component,
/// g(r) is r*major component and k is quantum number
///  k = - (l+1)    if  j = l+0.5
///  k = + l        if  j = l-0.5
///
/// IMPORTANT: on output, snl\[0\] contains the MAJOR component
///                       snl\[1\] contains the MINOR component
///
/// ncur, lcur and jcur are the quantum numbers of the state, e0 the starting
/// energy eigenvalue, ruae the all electron potential, cau_fact the speed of
/// light and zed the charge of the nucleus. The result is nstop: 0 if all
/// ok, 1 otherwise.
pub fn dirsol(
    mesh: usize,
    ncur: i32,
    lcur: i32,
    jcur: f64,
    e0: &mut f64,
    thresh: f64,
    grid: &radial_grid_type,
    snl: &mut [Vec<f64>; 2],
    ruae: &[f64],
    cau_fact: f64,
    zed: f64,
    output: &mut impl Write,
) -> Result<i32> {
    let failure = |message| QeError {
        routine: "dirsol",
        message,
        code: 1,
    };
    let zero = |snl: &mut [Vec<f64>; 2]| {
        for component in snl {
            component.fill(0.0);
        }
    };
    let radial_grid = grid;
    let grid = points(grid)?;
    //
    //               r o u t i n e  i n i t i a l i s a t i o n
    if mesh != grid.mesh {
        return Err(failure("mesh dimension is not as expected").into());
    }
    //
    //     set the maximum number of iterations for improving wavefunctions
    //
    let itmax = 100;
    //
    let mut equation = Dirac::new(mesh, lcur, jcur, cau_fact, &grid);
    let (kcur, tbya) = (equation.kcur, equation.tbya);
    let k = f64::from(kcur);
    //
    //       set initial upper and lower bounds for the eigen value
    let mut emin = -1.0e10;
    let mut emax = 1.0;
    let mut ecur = *e0;
    let mut f = vec![0.0; mesh];
    //
    let mut iter = 0;
    let factor = loop {
        iter += 1;
        equation.set_energy(ecur, ruae, &grid);
        //
        //   ==============================================
        //   classical turning point and practical infinity
        //   ==============================================
        //
        let allowed = |&nctp: &usize| equation.zz[0][1][nctp] < 0.0;
        let Some(nctp) = (9..mesh).rev().find(allowed) else {
            return Err(failure("no classical turning point found").into());
        };

        if nctp + 11 > mesh {
            writeln!(
                output,
                " classical turning point too close to mesh{}",
                [ncur, lcur, kcur]
                    .map(|n| list_integer(n as usize))
                    .concat()
            )?;
            zero(snl);
            *e0 -= 0.2;
            return Ok(1);
        }
        //
        let tolinf = square(thresh.ln());
        let ninf = (nctp + 10..mesh)
            .find(|&ninf| {
                let alpha2 = (ruae[ninf] - ecur) * square(grid.r[ninf] - grid.r[nctp]);
                alpha2 > tolinf
            })
            .unwrap_or(mesh - 1);
        //
        equation.start(ecur, zed, ruae, &grid);
        //
        //         ===========================
        //         outward integration to nctp
        //         ===========================
        //
        //         fifth order predictor corrector integration routine
        cfdsol(&equation.zz, &mut equation.yy, 5, nctp, output)?;
        //
        //         save major component and its gradient at nctp
        let (gout, gpout) = equation.major(nctp, &grid);
        //
        //   ==============================================
        //   start up of wavefunction at practical infinity
        //   ==============================================
        //
        let yy = &mut equation.yy;
        for ir in (ninf - 4..=ninf).rev() {
            let alpha = (ruae[ir] - ecur).sqrt();
            yy[1][ir] = (-alpha * (grid.r[ir] - grid.r[nctp])).exp();
            yy[0][ir] =
                (k / grid.r[ir] - alpha) * yy[1][ir] * tbya / (ecur - ruae[ir] + square(tbya));
        }
        //
        //         ==========================
        //         inward integration to nctp
        //         ==========================
        //
        //         fifth order predictor corrector integration routine
        cfdsol(&equation.zz, &mut equation.yy, ninf - 5, nctp, output)?;
        //
        //         save major component and its gradient at nctp
        let (gin, mut gpin) = equation.major(nctp, &grid);
        //
        //         ===============================================
        //         rescale tail to make major component continuous
        //         ===============================================
        //
        let factor = gout / gin;
        let yy = &mut equation.yy;
        for ir in nctp..=ninf {
            yy[0][ir] = factor * yy[0][ir];
            yy[1][ir] = factor * yy[1][ir];
        }
        //
        gpin *= factor;
        //
        //         =================================
        //         check that the number of nodes ok
        //         =================================
        //
        //         count the number of nodes in major component
        let nodes = nodeno(&yy[1], 0, ninf);

        if nodes < ncur - lcur - 1 {
            //           energy is too low
            emin = ecur;
            if ecur * 0.9 > emax {
                ecur = 0.5 * ecur + 0.5 * emax;
            } else {
                ecur *= 0.9;
            }
        } else if nodes > ncur - lcur - 1 {
            //           energy is too high
            emax = ecur;
            if ecur * 1.1 < emin {
                ecur = 0.5 * ecur + 0.5 * emin;
            } else {
                ecur *= 1.1;
            }
        } else {
            //
            //         =======================================================
            //         find normalisation of wavefunction
            //         =======================================================
            //
            for ir in 0..=ninf {
                f[ir] = square(yy[0][ir]) + square(yy[1][ir]);
            }
            let factor = int_0_inf_dr(&f, radial_grid, ninf + 1, 2 * kcur.abs())?;
            //
            //         =========================================
            //         variational improvement of the eigenvalue
            //         =========================================
            //
            let decur = gout * (gpout - gpin) / factor;
            //
            //         to prevent convergence problems:
            //         do not allow decur to exceed 20% of | ecur |
            //         do not allow decur to exceed 70% of distance to emin or emax
            let decurp = if decur > 0.0 {
                emin = ecur;
                decur.min(-0.2 * ecur).min(0.7 * (emax - ecur))
            } else {
                emax = ecur;
                -(-decur).min(-0.2 * ecur).min(0.7 * (ecur - emin))
            };
            //
            //         test to see whether eigenvalue converged
            if decur.abs() < thresh {
                break factor;
            }

            ecur += decurp;
        }
        //
        //         =======================================================
        //         check that the iterative loop is not about to terminate
        //         =======================================================
        //
        if iter == itmax {
            //           eigenfunction has not converged in allowed number of iterations
            writeln!(
                output,
                " state nlj{}{}{}  not converged",
                list_integer(ncur as usize),
                list_integer(lcur as usize),
                list_number(jcur)
            )?;
            zero(snl);
            return Ok(1);
        }
    };
    //
    //   normalize the wavefunction and exit. Note also that in this routine
    //   yy(.,1) is the small component
    //   yy(.,2) is the large component
    //
    zero(snl);
    let [small, large] = &equation.yy;
    for ir in 0..mesh {
        snl[0][ir] = large[ir] / factor.sqrt();
        snl[1][ir] = small[ir] / factor.sqrt();
    }
    *e0 = ecur;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomic::ld1inc::tests::nucleus;
    use crate::atomic::outward::largest;

    const c: f64 = 137.0;

    fn state(z: f64, n: i32, l: i32, j: f64, e: f64) -> (i32, f64, [Vec<f64>; 2], Vec<u8>) {
        let (grid, v) = nucleus(z);
        let mesh = v.len();
        let (mut e, mut output) = (e, Vec::new());
        let mut snl = [vec![1.0; mesh + 9], vec![1.0; mesh + 9]];
        let nstop = dirsol(
            mesh,
            n,
            l,
            j,
            &mut e,
            1.0e-10,
            &grid,
            &mut snl,
            &v,
            c,
            z,
            &mut output,
        );
        (nstop.unwrap(), e, snl, output)
    }

    #[test]
    fn the_coulomb_levels_are_those_of_sommerfeld() {
        let z = 20.0;
        for (n, l, j) in [(1, 0, 0.5), (2, 0, 0.5), (2, 1, 0.5), (2, 1, 1.5)] {
            let start = -0.9 * square(z / f64::from(n));
            let (nstop, e, snl, output) = state(z, n, l, j, start);
            assert_eq!((nstop, output), (0, vec![]));
            let gamma = (square(j + 0.5) - square(z / c)).sqrt();
            let ratio = z / c / (f64::from(n) - j - 0.5 + gamma);
            let exact = 2.0 * c * c * (1.0 / (1.0 + square(ratio)).sqrt() - 1.0);
            assert!((e / exact - 1.0).abs() < 1.0e-7, "{e} {exact}");
            // The minor component is of the order z / 2 c.
            assert!(largest(&snl[1]) < 0.1 * largest(&snl[0]));
            assert_eq!(snl[0][snl[0].len() - 1], 0.0);
        }
    }

    #[test]
    fn a_state_that_does_not_fit_on_the_mesh_is_zero() {
        // The potential is below this energy up to the last point.
        let (nstop, e, snl, output) = state(1.0, 1, 0, 0.5, -0.001);
        assert_eq!((nstop, e), (1, -0.201));
        assert!(snl.iter().flatten().all(|&u| u == 0.0));
        assert_eq!(
            output,
            b" classical turning point too close to mesh           1           0          -1\n"
        );
    }
}
