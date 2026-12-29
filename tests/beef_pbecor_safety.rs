//! Rust pointer/control contracts only; these are not C differential numerical tests.
use qe_rs::xc::pbecor::{PbecorPointerAccess, PbecorPointerError, corpbe, corpbespin};
use std::cell::Cell;

#[test]
fn corpbe_reports_only_the_first_reached_null_store() {
    assert_eq!(
        corpbe(1.0, 0.25, 0, 0, None, None, None, None, None),
        Err(PbecorPointerError {
            routine: "corpbe",
            argument: "ec",
            access: PbecorPointerAccess::Store,
        })
    );
}

#[test]
fn corpbespin_reports_the_original_output_argument() {
    let ec = Cell::new(f64::from_bits(0x7ff8_0000_0000_0041));
    assert_eq!(
        corpbespin(
            1.0,
            0.25,
            0.2,
            0,
            0,
            Some(&ec),
            None,
            None,
            None,
            None,
            None,
            None
        ),
        Err(PbecorPointerError {
            routine: "corpbespin",
            argument: "vcup",
            access: PbecorPointerAccess::Store,
        })
    );
    // The ec store precedes this failure; the API must not roll it back.
    assert_ne!(ec.get().to_bits(), 0x7ff8_0000_0000_0041);
}

#[test]
fn unused_null_outputs_are_accepted_at_both_early_returns() {
    let ec = Cell::new(0.0);
    let vc = Cell::new(0.0);
    let h__ = Cell::new(0.0);
    for lpot in [i32::MIN, 0, 1, i32::MAX] {
        assert_eq!(
            corpbe(1.0, 0.25, 0, lpot, Some(&ec), Some(&vc), None, None, None),
            Ok(())
        );
        assert_eq!(
            corpbespin(
                1.0,
                0.25,
                0.2,
                0,
                lpot,
                Some(&ec),
                Some(&vc),
                Some(&vc),
                None,
                None,
                None,
                None
            ),
            Ok(())
        );
    }
    for lgga in [i32::MIN, -1, 1, i32::MAX] {
        assert_eq!(
            corpbe(
                1.0,
                0.25,
                lgga,
                0,
                Some(&ec),
                Some(&vc),
                Some(&h__),
                None,
                None
            ),
            Ok(())
        );
        assert_eq!(
            corpbespin(
                1.0,
                0.25,
                0.2,
                lgga,
                0,
                Some(&ec),
                Some(&vc),
                Some(&vc),
                Some(&h__),
                None,
                None,
                None
            ),
            Ok(())
        );
    }
}

#[test]
fn nonzero_flags_reach_the_store_without_eager_null_checks() {
    let ec = Cell::new(0.0);
    let vc = Cell::new(0.0);
    let h__ = Cell::new(0.0);
    for lgga in [i32::MIN, -1, 1, i32::MAX] {
        assert_eq!(
            corpbe(1.0, 0.25, lgga, 0, Some(&ec), Some(&vc), None, None, None),
            Err(PbecorPointerError {
                routine: "corpbe",
                argument: "h__",
                access: PbecorPointerAccess::Store
            })
        );
        for lpot in [i32::MIN, -1, 1, i32::MAX] {
            assert_eq!(
                corpbespin(
                    1.0,
                    0.25,
                    0.2,
                    lgga,
                    lpot,
                    Some(&ec),
                    Some(&vc),
                    Some(&vc),
                    Some(&h__),
                    None,
                    None,
                    None
                ),
                Err(PbecorPointerError {
                    routine: "corpbespin",
                    argument: "dvcup",
                    access: PbecorPointerAccess::Store
                })
            );
        }
    }
}

#[test]
fn nonreached_cells_keep_their_seed_bits() {
    let ec = Cell::new(0.0);
    let vc = Cell::new(0.0);
    let h__ = Cell::new(f64::from_bits(0x8000_0000_0000_0000));
    let dvc = Cell::new(f64::from_bits(0x7ff8_0000_0000_0042));
    let dv2rho = Cell::new(f64::from_bits(0x7ff0_0000_0000_0000));
    assert_eq!(
        corpbe(
            1.0,
            0.25,
            0,
            1,
            Some(&ec),
            Some(&vc),
            Some(&h__),
            Some(&dvc),
            Some(&dv2rho)
        ),
        Ok(())
    );
    assert_eq!(h__.get().to_bits(), 0x8000_0000_0000_0000);
    assert_eq!(dvc.get().to_bits(), 0x7ff8_0000_0000_0042);
    assert_eq!(dv2rho.get().to_bits(), 0x7ff0_0000_0000_0000);
}

#[test]
fn defined_output_aliases_remain_accepted() {
    let shared = Cell::new(0.0);
    // These pointers share a live object, which the original C API permits.
    assert_eq!(
        corpbe(
            1.0,
            0.25,
            1,
            1,
            Some(&shared),
            Some(&shared),
            Some(&shared),
            Some(&shared),
            Some(&shared)
        ),
        Ok(())
    );
    assert_eq!(
        corpbespin(
            1.0,
            0.25,
            0.2,
            1,
            1,
            Some(&shared),
            Some(&shared),
            Some(&shared),
            Some(&shared),
            Some(&shared),
            Some(&shared),
            Some(&shared)
        ),
        Ok(())
    );
}
