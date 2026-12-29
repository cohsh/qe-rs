//! Rust-only safety at source table accesses; no original invalid call is run.
use qe_rs::xc::corr_gga::{CorrGgaIndexError, pbec, pbec_spin};

#[test]
fn pbec_preserves_the_original_selector_in_bounds_errors() {
    for iflag in [i32::MIN, -1, 0, 4, i32::MAX] {
        for (rho, grho) in [(1.0, 1.0), (f64::NAN, -1.0)] {
            assert_eq!(
                pbec(rho, grho, iflag).unwrap_err(),
                CorrGgaIndexError {
                    routine: "pbec",
                    argument: "iflag",
                    value: iflag,
                    lower: 1,
                    upper: 3,
                }
            );
        }
    }
}

#[test]
fn pbec_spin_uses_its_original_two_entry_table() {
    for iflag in [i32::MIN, -1, 0, 3, i32::MAX] {
        for (rho, zeta, grho) in [(1.0, 0.25, 1.0), (f64::NAN, f64::NAN, -1.0)] {
            assert_eq!(
                pbec_spin(rho, zeta, grho, iflag).unwrap_err(),
                CorrGgaIndexError {
                    routine: "pbec_spin",
                    argument: "iflag",
                    value: iflag,
                    lower: 1,
                    upper: 2,
                }
            );
        }
    }
}
