//! QE 7.6 atomic/src/ascheq.f90, Copyright (C) 2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Bound states of the nonrelativistic radial equation. The point i of the
//! original has the index i-1. The original leaves the matching point ik
//! undefined when f has no change of sign. Here it is then the last point,
//! which gives the exit code 302.

use super::inward::{eliminate, substitute};
use super::ld1inc::points;
use super::outward::{largest, numerov};
use super::start_scheq::{last_change_of_sign, regular_potential, start_scheq};
use crate::fortran::stream::Result;
use crate::precision::square;
use crate::upf::radial_grids::radial_grid_type;
use std::ops::Range;

/// Continue the sum of Simpson's rule for the norm of y from one of the
/// points to the last one. f2 is the function at the point that is reached.
fn add_norm(points: Range<usize>, r2: &[f64], y: &[f64], f2: &mut f64, mut sum: f64) -> f64 {
    for n in points.step_by(2) {
        let f0 = *f2;
        let f1 = r2[n + 1] * y[n + 1] * y[n + 1];
        *f2 = r2[n + 2] * y[n + 2] * y[n + 2];
        sum = sum + f0 + *f2 + 4.0 * f1;
    }
    sum
}

/// Numerical integration of the radial schroedinger equation for bound
/// states in a local potential. thresh0 determines the absolute accuracy for
/// the eigenvalue. The result is nstop: 0, 50 if the eigenvalue did not
/// converge, 200 for a potential without a well, 300 without a function with
/// the right number of nodes, or 302 without room for the inward integration.
pub fn ascheq(
    nn: i32,
    lam: i32,
    e: &mut f64,
    mesh: usize,
    grid: &radial_grid_type,
    vpot: &[f64],
    ze2: f64,
    thresh0: f64,
    y: &mut [f64],
) -> Result<i32> {
    const maxter: i32 = 50;
    let radial_grid = grid;
    let grid = points(grid)?;
    //
    //  set up constants and initialize
    //
    let mut c = vec![0.0; mesh];
    let mut f = vec![0.0; mesh];
    let mut el = vec![0.0; mesh];

    let mut thresh = thresh0;
    if *e < -5.0e2 {
        thresh = thresh0 * 10.0;
    }
    let mut iter = 0;
    let ddx12 = grid.dx * grid.dx / 12.0;
    let l1 = lam + 1;
    let sqlhf = square(f64::from(lam) + 0.5);
    let ndcr = nn - lam - 1;
    //
    //  set initial lower and upper bounds to the eigenvalue
    //
    let mut eup = vpot[mesh - 1] + sqlhf / grid.r2[mesh - 1];
    let mut elw = eup;
    for i in 0..mesh {
        elw = elw.min(vpot[i] + sqlhf / grid.r2[i]);
    }
    if eup == elw {
        return Ok(200);
    }
    if *e > eup {
        *e = 0.9 * eup + 0.1 * elw;
    }
    if *e < elw {
        *e = 0.9 * elw + 0.1 * eup;
    }
    //
    //  series developement of the potential near the origin
    //
    let b = regular_potential(vpot, ze2, &grid, y)?;
    //
    let mut ik = mesh - 1;
    let (nstop, nstart, mut f2, mut sum) = loop {
        iter += 1;
        if iter > maxter {
            return Ok(300);
        }
        //
        //  set up the f-function and determine the position of its last
        //  change of sign
        //
        if let Some(i) = last_change_of_sign(&mut f, ddx12, sqlhf, vpot, *e, &grid) {
            ik = i;
        }

        if ik + 3 >= mesh {
            return Ok(302);
        }
        for i in 0..mesh {
            f[i] = 1.0 - f[i];
        }
        //
        y.fill(0.0);
        //
        //  determination of the wave-function in the first two points by
        //  series developement
        //
        let (c1, c2) = start_scheq(lam, *e, &b, radial_grid, ze2, y)?;
        //
        //  start outward integration and count number of crossings
        //
        let ncross = numerov(y, &f, |_| 0.0, ik);
        let ymx = largest(&y[2..=ik]);
        //
        //  matching radius has been reached going out. if ncross is not
        //  equal to ndcr, modify the trial eigenvalue.
        //
        if ndcr != ncross {
            // Too many crossings give an upper bound, too few a lower bound.
            let (bound, other) = if ndcr < ncross {
                (&mut eup, elw)
            } else {
                (&mut elw, eup)
            };
            *bound = *e;
            let rap = square(f64::from(ncross + l1) / f64::from(nn));
            *e = (*e - vpot[mesh - 1]) * rap + vpot[mesh - 1];
            if (ndcr < ncross && *e < other) || (ndcr > ncross && *e > other) {
                *e = 0.9 * other + 0.1 * *bound;
            }
            continue;
        }
        //
        //  prepare inward integration
        //  charlotte froese can j phys 41,1895(1963)
        //
        //            start at  min( rmax, 10*rmatch )
        //
        let mut nstart = mesh - 1;
        let ns = 10.0;
        let rstart = ns * grid.r[ik];
        if rstart < grid.r[mesh - 1] {
            for i in ik..mesh {
                nstart = i;
                if grid.r[i] >= rstart {
                    break;
                }
            }
            // The number of points up to nstart becomes odd.
            nstart = 2 * nstart.div_ceil(2);
            if nstart >= mesh {
                return Err("ascheq: the odd starting point lies beyond the radial grid".into());
            }
        }
        //
        //  set up a, l, and c vectors
        //
        eliminate(y[ik], &f, |_| 0.0, ik, nstart, &mut el, &mut c);
        //
        //  start inward integration by the froese's tail procedure
        //
        let expn = (-(12.0 * (1.0 - f[nstart - 1]).abs()).sqrt()).exp();
        y[nstart - 1] = c[nstart - 1] / (el[nstart - 1] + f[nstart] * expn);
        y[nstart] = expn * y[nstart - 1];
        substitute(y, &f, &el, &c, ik + 1..=nstart - 2);
        //
        //  if necessary, improve the trial eigenvalue by the cooley's
        //  procedure. jw cooley math of comp 15,363(1961)
        //
        let fe = (12.0 - 10.0 * f[ik]) * y[ik] - f[ik - 1] * y[ik - 1] - f[ik + 1] * y[ik + 1];
        //
        //  calculate the normalization
        //
        if ymx >= 1.0e10 {
            for y in &mut y[..mesh] {
                *y /= ymx;
            }
        }
        let a0 = 1.0 / f64::from(2 * lam + 3);
        let a1 = c1 / f64::from(lam + 2);
        let a2 = (c1 * c1 + c2 + c2) / f64::from(2 * lam + 5);
        let sum0 = (a0 + grid.r[0] * (a1 + grid.r[0] * a2)) * grid.r[0].powi(2 * lam + 3);
        let mut f2 = grid.r2[0] * y[0] * y[0];
        let sum = grid.r[0] * f2 / f64::from(2 * l1 + 1);
        let sum = add_norm(0..nstart - 1, &grid.r2, y, &mut f2, sum);
        let sum = sum0 + grid.dx * sum / 3.0;
        let dfe = -y[ik] * f[ik] / grid.dx / sum;
        let mut de = -fe * dfe;
        let eps = (de / *e).abs();
        if de.abs() < thresh {
            break (302, nstart, f2, sum);
        }
        if eps > 0.25 {
            de = 0.25 * de / eps;
        }
        if de > 0.0 {
            elw = *e;
        }
        if de < 0.0 {
            eup = *e;
        }
        *e += de;
        if *e > eup {
            *e = 0.9 * eup + 0.1 * elw;
        }
        if *e < elw {
            *e = 0.9 * elw + 0.1 * eup;
        }
        if iter >= maxter {
            break (50, nstart, f2, sum);
        }
    };
    //
    //  normalize the eigenfunction and exit
    //
    for n in nstart..mesh - 1 {
        y[n + 1] = 0.0;
        if y[n] == 0.0 {
            continue;
        }
        let yln = y[n].abs().ln();
        let xp = -(12.0 * (1.0 - f[n]).abs()).sqrt();
        let expn = yln + xp;
        if expn < -80.0 {
            continue;
        }
        y[n + 1] = expn.exp().copysign(y[n]);
    }
    let sum1 = add_norm(nstart..mesh - 2, &grid.r2, y, &mut f2, 0.0);
    sum += grid.dx * sum1 / 3.0;
    sum = sum.sqrt();
    for n in 0..mesh {
        y[n] = grid.sqr[n] * y[n] / sum;
    }
    if nstop < 100 {
        return Ok(nstop);
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomic::ld1inc::tests::{coulomb_grid, nucleus};

    #[test]
    fn the_levels_of_the_helium_ion_are_minus_4_over_n_squared() {
        let (grid, vpot) = nucleus(2.0);
        let mesh = vpot.len();
        for (nn, lam, start) in [(1, 0, -3.0), (2, 0, -1.5), (2, 1, -0.9), (3, 2, -0.5)] {
            let mut e = start;
            let mut y = vec![0.0; mesh];
            let nstop = ascheq(nn, lam, &mut e, mesh, &grid, &vpot, -4.0, 1e-10, &mut y).unwrap();
            assert_eq!(nstop, 0);
            let exact = -4.0 / square(f64::from(nn));
            // The error of the Numerov method is of the order dx**4 = 4e-9.
            assert!((e - exact).abs() < 1.0e-6, "{e} {exact}");
            let nodes = y.windows(2).filter(|y| y[0] * y[1] < 0.0).count();
            assert_eq!(nodes, (nn - lam - 1) as usize);
        }
    }

    #[test]
    fn a_potential_without_a_well_has_no_bound_state() {
        let grid = coulomb_grid(1.0);
        let mesh = points(&grid).unwrap().mesh;
        let (mut e, mut y) = (-1.0, vec![0.0; mesh]);
        // The centrifugal term alone is lowest in the last point.
        let vpot = vec![0.0; mesh];
        let nstop = ascheq(1, 0, &mut e, mesh, &grid, &vpot, 0.0, 1.0e-10, &mut y);
        assert_eq!((nstop.unwrap(), e), (200, -1.0));
    }
}
