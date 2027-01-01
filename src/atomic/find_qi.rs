//! QE 7.6 atomic/src/find_qi.f90, Copyright (C) 2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The logarithmic derivative of a function on the grid. The routine
//! find_qi itself constructs pseudopotentials and is not translated yet.

use super::trou::deriv_7pts;

/// The logarithmic derivative in the fourth of seven points j1, at the
/// radius rj.
pub fn compute_log(j1: &[f64], rj: f64, dx: f64) -> f64 {
    deriv_7pts(j1, 3, rj, dx) / j1[3]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_power_of_the_radius_has_its_exponent_over_the_radius() {
        let (dx, rj) = (0.01, 2.0);
        let r = |i: i32| rj * (dx * f64::from(i - 3)).exp();
        for n in 1..4 {
            let j1: Vec<_> = (0..7).map(|i| 5.0 * r(i).powi(n)).collect();
            let expected = f64::from(n) / rj;
            assert!((compute_log(&j1, rj, dx) - expected).abs() < 1.0e-10);
        }
    }
}
