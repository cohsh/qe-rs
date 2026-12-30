//! Serial reaction paths with coordinates and forces supplied by the caller.
//! The electronic structure engine and distributed image dispatch are external.
pub mod engine;
pub mod fcp_opt_routines;
pub mod path_base;
pub mod path_opt_routines;
pub mod path_reparametrisation;
pub mod path_variables;
pub use path_opt_routines::Scheme;
pub use path_variables::Path;

use crate::basic_algebra_routines::{Result, norm};

fn difference(next: &[f64], previous: &[f64]) -> Vec<f64> {
    next.iter().zip(previous).map(|(a, b)| a - b).collect()
}

fn separation(next: &[f64], previous: &[f64]) -> Result<f64> {
    norm(&difference(next, previous))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_climbing_image_inverts_the_tangent_force_without_spring() {
        let mut path = Path::path_allocation(2, 3).unwrap();
        path.pos.copy_from_slice(&[0., 0., 2., 0., 5., 0.]);
        path.mass.fill(1.);
        path.grad_pes[2..4].copy_from_slice(&[2., 1.]);
        path.pes.copy_from_slice(&[0., 1., 0.]);
        path.climbing[1] = true;
        path.new_tangent().unwrap();
        path.neb_gradient(1., 2., 0., 1.).unwrap();
        assert_eq!(&path.tangent[..2], &[2., 0.]);
        assert_eq!(&path.grad[2..4], &[-2., 1.]);
        assert_eq!(&path.tangent[4..], &[3., 0.]);
    }

    #[test]
    fn quick_min_clips_the_step_and_freezing_leaves_the_endpoints_fixed() {
        let mut path = Path::path_allocation(1, 3).unwrap();
        path.pos.copy_from_slice(&[-1., 0., 1.]);
        path.grad.copy_from_slice(&[10., 2., -10.]);
        path.compute_error(false, true, 0., true).unwrap();
        path.optimisation_step(Scheme::QuickMin, 1.).unwrap();
        assert_eq!(path.pos, [-1., -0.6, 1.]);
    }

    #[test]
    fn climbing_splits_the_spline_and_freezes_its_anchor() {
        let mut path = Path::path_allocation(1, 5).unwrap();
        path.pos.copy_from_slice(&[0., 1., 4., 6., 10.]);
        path.climbing[2] = true;
        path.reparametrise().unwrap();
        assert_eq!(path.pos[2], 4.);
        assert!((path.pos[1] - 2.).abs() < 1.0e-14);
        assert!((path.pos[3] - 7.).abs() < 1.0e-14);
    }
}
pub mod path_input_parameters_module;
