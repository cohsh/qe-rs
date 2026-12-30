//! QE 7.6 CPV/src/cp_emass.f90, Copyright (C) 2002-2005 FPMD-CPV groups.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

/// Electronic mass preconditioner with diagnostic printing disabled.
/// The size of the supplied reciprocal vector slice provides ngw.
pub fn emass_precond(ggp: &[f64], tpiba2: f64, emaec: f64) -> Vec<f64> {
    ggp.iter()
        .map(|g| 1. / (1.0f64).max(tpiba2 * g / emaec))
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_low_kinetic_energy_mass_is_constant() {
        assert_eq!(
            super::emass_precond(&[0., 1., 2., 4.], 2., 4.),
            [1., 1., 1., 0.5]
        );
    }
}
