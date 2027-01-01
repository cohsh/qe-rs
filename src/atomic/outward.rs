//! QE 7.6 atomic/src/outward.f90. The file names no authors; Quantum
//! ESPRESSO is Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Outward integration of a radial equation with a source. The point i of
//! the original has the index i-1, also in the argument imatch. The number
//! of points, which the original only checks, is not an argument. ascheq and
//! intref take the steps without a source from here.

use crate::fortran::stream::Result;
use std::io::Write;

/// The steps of the numerov method from the first two points to imatch. The
/// result is the number of axis crosses.
pub(super) fn numerov(y: &mut [f64], f: &[f64], g: impl Fn(usize) -> f64, imatch: usize) -> i32 {
    let mut ncross = 0;
    for n in 1..imatch {
        y[n + 1] = ((12.0 - 10.0 * f[n]) * y[n] - f[n - 1] * y[n - 1] + g(n)) / f[n + 1];
        if y[n] != y[n].copysign(y[n + 1]) {
            ncross += 1;
        }
    }
    ncross
}

/// max value of the function over a part of the grid
pub(super) fn largest(y: &[f64]) -> f64 {
    y.iter().fold(0.0_f64, |ymx, y| ymx.max(y.abs()))
}

/// outward integration. numerov method. The result is ncross, the number of
/// axis crosses.
pub fn outward(
    y: &mut [f64],
    f: &[f64],
    g: &[f64],
    imatch: usize,
    output: &mut impl Write,
) -> Result<i32> {
    let ncross = numerov(y, f, |n| g[n], imatch);
    if largest(&y[1..imatch]) >= 1.0e10 {
        writeln!(output, "  ******** ymx.ge.1.0e10 ********")?;
    }
    //
    Ok(ncross)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_constant_source_gives_a_parabola() {
        // With f = 1 the second differences of y are g = 2, and y is
        // n^2 - 5 n + 5. The points after imatch stay as they are.
        let mut y = [5.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0];
        let mut output = Vec::new();
        let ncross = outward(&mut y, &[1.0; 8], &[2.0; 8], 6, &mut output).unwrap();
        assert_eq!(y, [5.0, 1.0, -1.0, -1.0, 1.0, 5.0, 11.0, 9.0]);
        assert_eq!((ncross, output.len()), (2, 0));
        // The largest value is that of the points up to imatch - 1.
        for (large, text) in [
            (0.9e10, ""),
            (1.0e10, "  ******** ymx.ge.1.0e10 ********\n"),
        ] {
            let mut y = [0.0, large, 0.0, 0.0];
            let mut output = Vec::new();
            outward(&mut y, &[1.0; 4], &[0.0; 4], 2, &mut output).unwrap();
            assert_eq!(y, [0.0, large, 2.0 * large, 0.0]);
            assert_eq!(String::from_utf8(output).unwrap(), text);
        }
    }
}
