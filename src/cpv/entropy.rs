//! QE 7.6 CPV/src/entropy.f90, Copyright (C) 2002-2005 FPMD-CPV groups.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

/// Sum the occupations in their original order, including the two
/// regularized logarithms at empty and fully occupied states.
pub fn entropy(f: &[f64], temp: f64) -> f64 {
    let eps = 1.0e-10;
    let mut ent = 0.;
    for &occupation in f {
        let fm = 0.5 * occupation;
        ent = ent + fm * (eps + fm).ln() + (1. - fm) * (eps + 1. - fm).ln();
    }
    -2. * temp * ent
}

/// The spin entry point uses the same expression and occupation scaling.
pub fn entropy_s(f: &[f64], temp: f64) -> f64 {
    entropy(f, temp)
}
