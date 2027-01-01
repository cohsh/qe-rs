//! QE 7.6 Modules/radial_gradients.f90, Copyright (C) 2009 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The derivative of a radial function. The point i of the original has the
//! index i-1, and so do the counters of the polynomial fit.

#![allow(clippy::needless_range_loop, reason = "Keep the loops of the original")]

use crate::diagnostics::QeError;
use crate::fortran::stream::Result;
use crate::lapack::lu::DGESV;
use crate::precision::square;

/// This subroutine calculates the derivative with respect to r of a
/// radial function defined on the mesh r.
///
/// * If iflag=0 it uses all mesh points.
/// * If iflag=1 it uses only a coarse grained mesh close to the
///   origin, to avoid large errors in the derivative when the function
///   is too smooth.
pub fn radial_gradient(
    f: &[f64],
    gf: &mut [f64],
    r: &[f64],
    mesh: usize,
    iflag: i32,
) -> Result<()> {
    // The derivative at the point i from a point k on its left and a point
    // j on its right.
    let derivative = |k: usize, i: usize, j: usize| {
        (square(r[j] - r[i]) * (f[k] - f[i]) - square(r[k] - r[i]) * (f[j] - f[i]))
            / ((r[j] - r[i]) * (r[k] - r[i]) * (r[j] - r[k]))
    };
    //
    // ... This formula is used in the all-electron case.
    //
    if iflag == 0 {
        for i in 1..mesh - 1 {
            gf[i] = derivative(i - 1, i, i + 1);
        }
        gf[mesh - 1] = 0.0;
        gf[0] = gf[1] + (gf[2] - gf[1]) * (r[0] - r[1]) / (r[2] - r[1]);
        return Ok(());
    }
    //
    // ... If the input function is slowly changing (as the pseudocharge),
    // ... the previous formula is affected by numerical errors close to the
    // ... origin where the r points are too close one to the other. Therefore
    // ... we calculate the gradient on a coarser mesh. This gradient is often
    // ... more accurate but still does not remove all instabilities observed
    // ... with the GGA.
    // ... At larger r the distances between points become larger than delta
    // ... and this formula coincides with the previous one.
    // ... (ADC 08/2007)
    //
    let delta = 0.00001;
    let mut imin = 0;
    for i in 1..mesh {
        let Some(j) = (i + 1..mesh).find(|&j| r[j] > r[i] + delta) else {
            // ... There are not enough points on the right.
            // ... It should happen only at mesh.
            // ... NB: the f function is assumed to be vanishing for large r,
            // ...     so the gradient in the last points is taken as zero.
            gf[i] = 0.0;
            continue;
        };
        if let Some(k) = (0..i).rev().find(|&k| r[k] < r[i] - delta) {
            gf[i] = derivative(k, i, j);
        } else {
            // ... There are not enough points on the left:
            // ... r(i)-delta is smaller than r(1).
            imin = i;
        }
    }
    //
    // ... In the first imin points the previous formula cannot be
    // ... used. We interpolate with a polynomial the points already found
    // ... and extrapolate in the points from 1 to imin.
    // ... Presently we fit 5 points with a 3rd degree polynomial.
    //
    const npoint: usize = 5;
    let (mut raux, mut faux) = ([0.0; npoint], [0.0; npoint]);
    faux[0] = gf[imin + 1];
    raux[0] = r[imin + 1];
    let mut j = imin + 1;
    for k in 1..npoint {
        for i in j..mesh - 1 {
            if r[i] > r[imin + 1] + k as f64 * delta {
                faux[k] = gf[i];
                raux[k] = r[i];
                j = i + 1;
                break;
            }
        }
    }
    let b = fit_pol(&raux, &faux, npoint, 3)?;
    for i in 0..=imin {
        gf[i] = b[0] + r[i] * (b[1] + r[i] * (b[2] + r[i] * b[3]));
    }
    Ok(())
}

/// This routine finds the coefficients of the least-square polynomial which
/// interpolates the n input data points.
fn fit_pol(xdata: &[f64], ydata: &[f64], n: usize, degree: usize) -> Result<Vec<f64>> {
    let order = degree + 1;
    let mut amat = vec![vec![1.0; n]; order];
    for i in 1..order {
        for j in 0..n {
            amat[i][j] = amat[i - 1][j] * xdata[j];
        }
    }
    let mut b = vec![0.0; order];
    for i in 0..order {
        for k in 0..n {
            b[i] += ydata[k] * xdata[k].powi(i as i32);
        }
    }
    // The element i, j is bmat[i + order * j].
    let mut bmat = vec![0.0; order * order];
    for i in 0..order {
        for j in 0..order {
            for k in 0..n {
                bmat[i + order * j] += amat[i][k] * amat[j][k];
            }
        }
    }
    //
    //  This lapack routine solves the linear system that gives the
    //  coefficients of the interpolating polynomial.
    //
    let (lda, mut ipiv) = (order as i32, vec![0; order]);
    let info = DGESV(lda, 1, &mut bmat, lda, &mut ipiv, &mut b, lda)?;
    if info != 0 {
        return Err(QeError {
            routine: "pol_fit",
            message: "problems with the linear system",
            code: info.abs(),
        }
        .into());
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_parabola_has_a_linear_derivative() {
        // Below 1.25e-3 the points are closer than 1e-5.
        let r: Vec<f64> = (0..1000)
            .map(|i| 1.0e-3 * (0.008 * f64::from(i)).exp())
            .collect();
        let f: Vec<f64> = r.iter().map(|r| 0.5 - 3.0 * r + 2.0 * r * r).collect();
        for (iflag, tolerance) in [(0, 1.0e-8), (1, 1.0e-6)] {
            let mut gf = vec![1.0; r.len()];
            radial_gradient(&f, &mut gf, &r, r.len(), iflag).unwrap();
            for (r, gf) in r[..999].iter().zip(&gf) {
                let error = gf - (4.0 * r - 3.0);
                assert!(error.abs() < tolerance, "{iflag} {r}: {error}");
            }
            assert_eq!(gf[999], 0.0);
        }
    }

    #[test]
    fn a_fit_to_a_cubic_polynomial_returns_its_coefficients() {
        let xdata = [-1.0, 0.0, 1.0, 2.0, 3.0];
        let ydata = xdata.map(|x: f64| 1.0 - 2.0 * x + 0.5 * x * x * x);
        let b = fit_pol(&xdata, &ydata, 5, 3).unwrap();
        for (b, expected) in b.iter().zip([1.0, -2.0, 0.0, 0.5]) {
            assert!((b - expected).abs() < 1.0e-12, "{b}");
        }
        // Equal points do not determine a polynomial.
        assert!(fit_pol(&[0.0; 5], &ydata, 5, 3).is_err());
    }
}
