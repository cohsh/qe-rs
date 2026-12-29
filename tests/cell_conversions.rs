use qe_rs::cell::{abc2celldm, at2celldm, at2ibrav, celldm2abc};
use qe_rs::constants::BOHR_RADIUS_ANGS;

// These small, well-conditioned geometries require only elementary operations.
// 32 epsilon permits their accumulated rounding error, not physical disagreement.
fn close(actual: f64, expected: f64) {
    let bound = 32.0 * f64::EPSILON * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= bound,
        "{actual:?} != {expected:?}"
    );
}

fn close_cell(actual: [f64; 6], expected: [f64; 6]) {
    for (value, reference) in actual.into_iter().zip(expected) {
        close(value, reference);
    }
}

type Fixture = (i32, [[f64; 3]; 3], [f64; 6]);

fn fixtures() -> Vec<Fixture> {
    let root3 = 3.0_f64.sqrt();
    let rh_x = 0.375_f64.sqrt();
    let rh_y = 0.125_f64.sqrt();
    let rh_z = 0.5_f64.sqrt();
    let rh_diag = (1.5_f64.sqrt() - 2.0 * 0.75_f64.sqrt()) / 3.0;
    let rh_off = (1.5_f64.sqrt() + 0.75_f64.sqrt()) / 3.0;
    let mono_y = 3.75_f64.sqrt();
    let mono_z = 8.4375_f64.sqrt();
    vec![
        (
            1,
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (
            2,
            [[-0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [-0.5, 0.5, 0.0]],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (
            3,
            [[0.5, 0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, -0.5, 0.5]],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (
            -3,
            [[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (
            4,
            [[1.0, 0.0, 0.0], [-0.5, root3 / 2.0, 0.0], [0.0, 0.0, 3.0]],
            [1.0, 0.0, 3.0, 0.0, 0.0, 0.0],
        ),
        (
            5,
            [
                [rh_x, -rh_y, rh_z],
                [0.0, 2.0 * rh_y, rh_z],
                [-rh_x, -rh_y, rh_z],
            ],
            [1.0, 0.0, 0.0, 0.25, 0.0, 0.0],
        ),
        (
            -5,
            [
                [rh_diag, rh_off, rh_off],
                [rh_off, rh_diag, rh_off],
                [rh_off, rh_off, rh_diag],
            ],
            [1.0, 0.0, 0.0, 0.25, 0.0, 0.0],
        ),
        (
            6,
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]],
            [1.0, 0.0, 3.0, 0.0, 0.0, 0.0],
        ),
        (
            7,
            [[0.5, -0.5, 1.5], [0.5, 0.5, 1.5], [-0.5, -0.5, 1.5]],
            [1.0, 0.0, 3.0, 0.0, 0.0, 0.0],
        ),
        (
            8,
            [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        ),
        (
            9,
            [[0.5, 1.0, 0.0], [-0.5, 1.0, 0.0], [0.0, 0.0, 3.0]],
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        ),
        (
            -9,
            [[0.5, -1.0, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 3.0]],
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        ),
        (
            91,
            [[1.0, 0.0, 0.0], [0.0, 1.0, -1.5], [0.0, 1.0, 1.5]],
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        ),
        (
            10,
            [[0.5, 0.0, 1.5], [0.5, 1.0, 0.0], [0.0, 1.0, 1.5]],
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        ),
        (
            11,
            [[0.5, 1.0, 1.5], [-0.5, 1.0, 1.5], [-0.5, -1.0, 1.5]],
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        ),
        (
            12,
            [[1.0, 0.0, 0.0], [0.5, mono_y, 0.0], [0.0, 0.0, 3.0]],
            [1.0, 2.0, 3.0, 0.25, 0.0, 0.0],
        ),
        (
            -12,
            [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.75, 0.0, mono_z]],
            [1.0, 2.0, 3.0, 0.0, 0.25, 0.0],
        ),
        (
            13,
            [[0.5, 0.0, -1.5], [0.5, mono_y, 0.0], [0.5, 0.0, 1.5]],
            [1.0, 2.0, 3.0, 0.25, 0.0, 0.0],
        ),
        (
            -13,
            [[0.5, 1.0, 0.0], [-0.5, 1.0, 0.0], [0.75, 0.0, mono_z]],
            [1.0, 2.0, 3.0, 0.0, 0.25, 0.0],
        ),
    ]
}

#[test]
fn every_canonical_bravais_cell_recovers_its_conventional_parameters() {
    for (ibrav, vectors, mut expected) in fixtures() {
        expected[0] *= 6.0;
        let (actual, messages) = at2celldm(ibrav, 6.0, vectors);
        assert!(messages.is_empty(), "ibrav {ibrav}");
        close_cell(actual, expected);
        assert_eq!(at2ibrav(vectors), ibrav, "ibrav {ibrav}");
    }
}

#[test]
fn cell_recovery_preserves_physical_units_under_rescaling_and_full_inversion() {
    for (ibrav, vectors, _) in fixtures() {
        let original = at2celldm(ibrav, 6.0, vectors).0;
        let enlarged = vectors.map(|v| v.map(|x| x * 2.0));
        close_cell(at2celldm(ibrav, 3.0, enlarged).0, original);
        close_cell(
            at2celldm(ibrav, 6.0, vectors.map(|v| v.map(|x| -x))).0,
            original,
        );
    }
}

#[test]
fn triclinic_parameters_are_the_lengths_and_gram_angles() {
    let vectors = [[1.0, 0.0, 0.0], [0.5, 2.0, 0.0], [0.75, 0.25, 3.0]];
    let b = 4.25_f64.sqrt();
    let c = 9.625_f64.sqrt();
    let expected = [6.0, b, c, 0.875 / b / c, 0.75 / c, 0.5 / b];
    close_cell(at2celldm(14, 6.0, vectors).0, expected);
    assert_eq!(at2ibrav(vectors), 14);
}

#[test]
fn zero_ibrav_ignores_vectors_and_unknown_ibrav_reports_the_original_message() {
    assert_eq!(
        at2celldm(0, 6.0, [[f64::NAN; 3]; 3]),
        ([6.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![])
    );
    let (cell, messages) = at2celldm(999, 6.0, [[1.0; 3]; 3]);
    assert_eq!(cell, [0.0; 6]);
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].routine, "at2celldm");
    assert_eq!(messages[0].message, "wrong ibrav?");
    assert!(at2celldm(999, f64::INFINITY, [[1.0; 3]; 3]).0[0].is_nan());
    assert_eq!(
        at2celldm(999, -1.0, [[1.0; 3]; 3]).0[0].to_bits(),
        (-0.0_f64).to_bits()
    );
}

#[test]
fn degenerate_vectors_retain_ieee_results_and_original_recognition_quirks() {
    let cell = at2celldm(14, 1.0, [[0.0; 3]; 3]).0;
    assert_eq!(cell[0], 0.0);
    assert!(cell[1..].iter().all(|x| x.is_nan()));
    // Equal zero lengths reach the upstream self-comparison and return 11.
    assert_eq!(at2ibrav([[0.0; 3]; 3]), 11);
    assert_eq!(at2ibrav([[f64::NAN; 3]; 3]), 14);
    assert_eq!(at2ibrav([[f64::INFINITY; 3]; 3]), 14);
}

#[test]
fn recognition_preserves_the_upstream_self_comparison() {
    let vectors = [[1.0, 2.0, 3.0], [1.0, -3.0, 2.0], [3.0, 1.0, 2.0]];
    // |a2_y| != |a3_y|, but the upstream code compares a2_y with itself.
    assert_eq!(at2ibrav(vectors), 11);
}

#[test]
fn recognition_covers_alternate_bcc_orientation_and_unrecognized_angle_patterns() {
    let r = 0.5_f64.sqrt();
    assert_eq!(at2ibrav([[-r, 0.0, 0.5], [0.0, r, 0.5], [0.0, -r, 0.5]]), 3);
    for vectors in [
        [[1.0, 2.0, 3.0], [2.0, -3.0, 1.0], [3.0, 1.0, 2.0]],
        [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 3.0]],
        [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [1.0, 1.0, 3.0]],
        [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 1.0, 3.0]],
    ] {
        assert_eq!(at2ibrav(vectors), 14);
    }
}

#[test]
fn crystallographic_roundtrips_preserve_lengths_and_only_the_selected_angles() {
    for ibrav in [0, 14, -12, -13, -5, 5, 12, 13, 1, 91, 999] {
        let cell = abc2celldm(ibrav, 3.0, 4.0, 5.0, 0.25, -0.375, 0.5).unwrap();
        let angles = match ibrav {
            0 | 14 => [0.25, -0.375, 0.5],
            -12 | -13 => [0.0, -0.375, 0.0],
            -5 | 5 | 12 | 13 => [0.25, 0.0, 0.0],
            _ => [0.0; 3],
        };
        close_cell(
            celldm2abc(ibrav, cell),
            [3.0, 4.0, 5.0, angles[0], angles[1], angles[2]],
        );
        close(cell[0], 3.0 / BOHR_RADIUS_ANGS);
    }
}

#[test]
fn crystallographic_validation_uses_the_original_order_even_for_unused_angles() {
    let cases = [
        ([0.0, -1.0, -1.0, 2.0, 2.0, 2.0], "a"),
        ([1.0, -1.0, -1.0, 2.0, 2.0, 2.0], "b"),
        ([1.0, 0.0, -1.0, 2.0, 2.0, 2.0], "c"),
        ([1.0, 0.0, 0.0, 2.0, 2.0, 2.0], "cosab"),
        ([1.0, 0.0, 0.0, 1.0, 2.0, 2.0], "cosac"),
        ([1.0, 0.0, 0.0, -1.0, 1.0, 2.0], "cosbc"),
    ];
    for ([a, b, c, ab, ac, bc], parameter) in cases {
        let error = abc2celldm(1, a, b, c, ab, ac, bc).unwrap_err();
        assert_eq!(error.routine, "abc2celldm");
        assert_eq!(error.code, 1);
        assert_eq!(
            error.message,
            format!("incorrect lattice parameter ({parameter})")
        );
    }
    assert!(abc2celldm(14, 1.0, 0.0, -0.0, -1.0, 1.0, 0.0).is_ok());
    assert!(abc2celldm(14, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0).is_err());
    let next = f64::from_bits(1.0_f64.to_bits() + 1);
    assert!(abc2celldm(1, 1.0, 0.0, 0.0, next, 0.0, 0.0).is_err());
}

#[test]
fn nan_inputs_are_not_replaced_by_stricter_validation_than_the_reference() {
    let cell = abc2celldm(
        14,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
    )
    .unwrap();
    assert!(cell.iter().all(|x| x.is_nan()));
    let infinite = abc2celldm(
        14,
        f64::INFINITY,
        f64::INFINITY,
        f64::INFINITY,
        0.0,
        0.0,
        0.0,
    )
    .unwrap();
    assert!(infinite[0].is_infinite());
    assert!(infinite[1].is_nan());
    assert!(infinite[2].is_nan());
    assert!(abc2celldm(14, f64::NEG_INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0).is_err());
    let negative_zero = abc2celldm(14, 1.0, -0.0, -0.0, -0.0, -0.0, -0.0).unwrap();
    assert_eq!(negative_zero[1].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(negative_zero[2].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(
        celldm2abc(14, negative_zero)[3].to_bits(),
        (-0.0_f64).to_bits()
    );
}
