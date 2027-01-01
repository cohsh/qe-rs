//! QE 7.6 atomic/src/inward.f90. The file names no authors; Quantum
//! ESPRESSO is Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Inward integration of a radial equation with a source. The point i of
//! the original has the index i-1, also in the argument imatch. At least two
//! points have to follow imatch. ascheq has another start of the tail and
//! takes the other steps without a source from here.

use std::ops::RangeInclusive;

/// set up el, and c vectors from imatch, where y has the value yim, to last.
/// With them y(n) = (c(n)-f(n+1)*y(n+1))/el(n) solves the equation.
pub(super) fn eliminate(
    yim: f64,
    f: &[f64],
    g: impl Fn(usize) -> f64,
    imatch: usize,
    last: usize,
    el: &mut [f64],
    c: &mut [f64],
) {
    let imp1 = imatch + 1;
    el[imp1] = 10.0 * f[imp1] - 12.0;
    c[imp1] = g(imp1) - f[imatch] * yim;
    let imp2 = imatch + 2;
    for n in imp2..=last {
        let di = 10.0 * f[n] - 12.0;
        el[n] = di - f[n] * f[n - 1] / el[n - 1];
        c[n] = g(n) - c[n - 1] * f[n - 1] / el[n - 1];
    }
}

/// inward integration over some points from the value after them
pub(super) fn substitute(
    y: &mut [f64],
    f: &[f64],
    el: &[f64],
    c: &[f64],
    points: RangeInclusive<usize>,
) {
    for n in points.rev() {
        y[n] = (c[n] - f[n + 1] * y[n + 1]) / el[n];
    }
}

/// inward integration, charlotte froese can j phys 41,1895(1963)
pub fn inward(y: &mut [f64], f: &[f64], g: &[f64], mesh: usize, imatch: usize) {
    let (mut el, mut c) = (vec![0.0; mesh], vec![0.0; mesh]);
    let nm1 = mesh - 2;
    eliminate(y[imatch], f, |n| g[n], imatch, nm1, &mut el, &mut c);
    // start with y=aexp(-ax)-b, with b="g"/f
    let ff = 12.0 * (1.0 - f[nm1]).abs();
    let expn = (-ff.sqrt()).exp();
    y[mesh - 1] =
        (c[nm1] * expn + g[nm1] * el[nm1] * (expn - 1.0) / ff) / (el[nm1] + f[mesh - 1] * expn);
    // inward integration
    substitute(y, f, &el, &c, imatch + 1..=nm1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_solution_satisfies_the_equation_and_the_outer_condition() {
        // With constant f and g the solution is a constant -b, b = g/ff, if
        // it starts there, and otherwise it decays to this value.
        let (f, g, b) = ([0.9; 12], [0.3; 12], 0.25);
        let mut y = [-b; 12];
        y[4..].fill(7.0);
        inward(&mut y, &f, &g, 12, 3);
        assert!(y.iter().all(|y| (y + b).abs() < 1.0e-14));

        let mut y = [1.0; 12];
        inward(&mut y, &f, &g, 12, 3);
        for n in 4..11 {
            let residual = f[n + 1] * y[n + 1] + (10.0 * f[n] - 12.0) * y[n] + f[n - 1] * y[n - 1];
            assert!((residual - g[n]).abs() < 1.0e-13);
            assert!(y[n] < y[n - 1]);
        }
        let expn = (-f64::sqrt(1.2)).exp();
        assert!((y[11] + b - expn * (y[10] + b)).abs() < 1.0e-14);
        assert_eq!(y[..4], [1.0; 4]);
    }
}
