//! QE 7.6 atomic/src/grad_log.f90. The file names no authors; Quantum
//! ESPRESSO is Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The derivative on a logarithmic grid. The point i of the original has the
//! index i-1.

use super::lschps::five_points;
use crate::diagnostics::QeError;
use crate::fortran::stream::Result;

/// Computes derivative of a function v(:) on a radial logarithmic mesh
/// using d/dr = 1/r d/dx, since r \propto exp(x). rm1 is 1/r and dx the step
/// of the log. mesh.
/// Two methods are available (method=2,4), the second (method=4)
/// is more precise (but more sensitive to noise)
pub fn grad_log(
    v: &[f64],
    dv: &mut [f64],
    rm1: &[f64],
    dx: f64,
    nx: usize,
    method: i32,
) -> Result<()> {
    match method {
        2 => {
            // "leap frog" derivative O(dx^2)
            // use 2 points for each derivative
            for i in 1..nx - 1 {
                dv[i] = 0.5 / dx * (v[i + 1] - v[i - 1]) * rm1[i];
            }

            // this formula has the same error coefficient in front of dx^2
            dv[0] = 0.5 / dx * (-4.0 * (v[0] + v[2]) + 7.0 * v[1] + v[3]) * rm1[0];

            // backward O(dx^2) formula (with different error coeff.)
            let i = nx - 1;
            dv[i] = -0.5 / dx * (4.0 * v[i - 1] - 3.0 * v[i] - v[i - 2]) * rm1[i];
        }
        4 => {
            // use 4 points for each derivative
            //
            // calculate dv/dr (taken from subroutine lschps.f90)
            for i in 0..nx {
                let (sum, factor) = five_points(&v[..nx], i);
                dv[i] = sum / (factor * dx) * rm1[i];
            }
        }
        _ => {
            return Err(QeError {
                routine: "grad_log",
                message: "method unknown",
                code: 1,
            }
            .into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polynomials_of_the_index_have_exact_derivatives() {
        // The methods are exact for the powers 2 and 4. The first one has
        // the error dx**2/6 times the third derivative at the points up to
        // the last but one, and twice the opposite error at the last one.
        let dx = 0.5;
        let values =
            |power: i32| -> Vec<f64> { (0..9).map(|i| (f64::from(i) * dx).powi(power)).collect() };
        let rm1 = [2.0; 9];
        let mut dv = [0.0; 9];
        for (method, power, error) in [(2, 2, 0.0), (2, 3, 0.25), (4, 4, 0.0)] {
            grad_log(&values(power), &mut dv, &rm1, dx, 9, method).unwrap();
            for (i, dv) in (0..).zip(dv) {
                let x = f64::from(i) * dx;
                let error = if i == 8 { -2.0 * error } else { error };
                let expected = 2.0 * (f64::from(power) * x.powi(power - 1) + error);
                assert!((dv - expected).abs() < 1.0e-12, "{method} {power} {i}");
            }
        }
        let error = grad_log(&rm1, &mut dv, &rm1, dx, 9, 3).unwrap_err();
        assert_eq!(error.to_string(), "grad_log: method unknown (1)");
    }
}
