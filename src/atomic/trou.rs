//! QE 7.6 atomic/src/trou.f90, Copyright (C) 2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The numerical derivative for logarithmic derivatives. The other routines
//! of this file construct pseudopotentials and are not translated yet.

/// evaluates the first derivative of function f, the function
/// is given numerically on logarithmic mesh r.
///
/// ik is the index of the point in which the derivative will be evaluated,
/// rc its radius and h the distance between x(i) and x(i+1) where
/// r(i) = exp(x(i))/znesh
pub fn deriv_7pts(f: &[f64], ik: usize, rc: f64, h: f64) -> f64 {
    //      coefficients for the formula in abramowitz & stegun p.914
    let a = [-12.0, 108.0, -540.0, 0.0, 540.0, -108.0, 12.0];

    // formula for linear mesh
    let mut sum = 0.0;
    for i in 0..7 {
        sum += a[i] * f[ik + i - 3];
    }
    let deriv = sum / (720.0 * h);
    // transform to logarithmic mesh
    deriv / rc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polynomials_up_to_the_sixth_degree_are_exact() {
        // With r = exp(x) the derivative of p(x) is p'(x)/r.
        let h = 0.25;
        let x = |i: usize| h * (i as f64 - 4.0);
        for degree in 1..=6 {
            let f: Vec<_> = (0..12).map(|i| x(i).powi(degree)).collect();
            for ik in [3, 6, 8] {
                let rc = x(ik).exp();
                let expected = f64::from(degree) * x(ik).powi(degree - 1) / rc;
                let found = deriv_7pts(&f, ik, rc, h);
                assert!((found - expected).abs() < 1.0e-12, "{degree} {ik}");
            }
        }
    }
}
