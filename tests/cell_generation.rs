use qe_rs::cell::{LatgenOutput, latgen_lib, volume};
use qe_rs::diagnostics::InfoMessage;

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
const GENERATED_BRAVAIS: [i32; 20] = [
    1, 2, 3, -3, 4, 5, -5, 6, 7, 8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14,
];
const SHAPE: [f64; 6] = [2.0, 1.5, 2.5, 0.2, -0.3, 0.4];

fn generated(ibrav: i32, mut celldm: [f64; 6]) -> (LatgenOutput, [[f64; 3]; 3]) {
    let mut vectors = [[71.0; 3]; 3];
    let output = latgen_lib(ibrav, &mut celldm, &mut vectors);
    (output, vectors)
}

fn close(actual: f64, expected: f64) {
    // This geometric check uses true sqrt(3), whereas QE intentionally rounds
    // its sqrt constants to 13 decimal places. Its bound covers that known
    // approximation, not a relaxed oracle comparison policy.
    assert!(
        (actual - expected).abs() <= 3.0e-12 * expected.abs().max(1.0),
        "{actual:.17e} != {expected:.17e}"
    );
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
fn all_twenty_generated_cells_have_their_primitive_volumes_and_right_handed_axes() {
    let a: f64 = SHAPE[0];
    let b = a * SHAPE[1];
    let c = a * SHAPE[2];
    let rectangular_volume = a * b * c;
    let trigonal_factor = (1.0 + 2.0 * SHAPE[3].powi(3) - 3.0 * SHAPE[3].powi(2)).sqrt();
    let triclinic_factor = (1.0 + 2.0 * SHAPE[3] * SHAPE[4] * SHAPE[5]
        - SHAPE[3].powi(2)
        - SHAPE[4].powi(2)
        - SHAPE[5].powi(2))
    .sqrt();
    for ibrav in GENERATED_BRAVAIS {
        let (result, _) = generated(ibrav, SHAPE);
        assert_eq!(result.ierr, 0, "ibrav={ibrav}");
        assert!(result.messages.is_empty(), "ibrav={ibrav}");
        let expected = match ibrav {
            1 => a.powi(3),
            2 => a.powi(3) / 4.0,
            3 | -3 => a.powi(3) / 2.0,
            4 => a * a * c * 3.0_f64.sqrt() / 2.0,
            5 | -5 => a.powi(3) * trigonal_factor,
            6 => a * a * c,
            7 => a * a * c / 2.0,
            8 => rectangular_volume,
            9 | -9 | 91 | 11 => rectangular_volume / 2.0,
            10 => rectangular_volume / 4.0,
            12 => rectangular_volume * (1.0 - SHAPE[3].powi(2)).sqrt(),
            -12 => rectangular_volume * (1.0 - SHAPE[4].powi(2)).sqrt(),
            13 => rectangular_volume * (1.0 - SHAPE[3].powi(2)).sqrt() / 2.0,
            -13 => rectangular_volume * (1.0 - SHAPE[4].powi(2)).sqrt() / 2.0,
            14 => rectangular_volume * triclinic_factor,
            _ => unreachable!(),
        };
        close(result.omega, expected);
    }
}

#[test]
fn trigonal_conventions_preserve_the_requested_metric_with_different_axes() {
    for ibrav in [5, -5] {
        let (_, vectors) = generated(ibrav, SHAPE);
        for (i, vector) in vectors.into_iter().enumerate() {
            for (j, other) in vectors.into_iter().enumerate() {
                let expected = SHAPE[0].powi(2) * if i == j { 1.0 } else { SHAPE[3] };
                close(dot(vector, other), expected);
            }
        }
        if ibrav == 5 {
            assert_eq!(vectors[0][2], vectors[1][2]);
            assert_eq!(vectors[1][2], vectors[2][2]);
        } else {
            assert_eq!(vectors[0], [vectors[1][1], vectors[1][2], vectors[1][0]]);
        }
    }
}

#[test]
fn positive_and_negative_bcc_indices_retain_distinct_axis_conventions() {
    let (_, positive) = generated(3, [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let (_, negative) = generated(-3, [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(
        positive,
        [[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, -1.0, 1.0]]
    );
    assert_eq!(
        negative,
        [[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]
    );
}

#[test]
fn simple_cubic_erases_previous_vectors_without_changing_celldm() {
    let mut celldm = SHAPE;
    let mut vectors = [[71.0; 3]; 3];
    let result = latgen_lib(1, &mut celldm, &mut vectors);
    assert_eq!(result.omega, 8.0);
    assert_eq!(celldm, SHAPE);
    assert_eq!(
        vectors,
        IDENTITY.map(|vector| vector.map(|value| 2.0 * value))
    );
}

#[test]
fn negative_thirteen_retains_a_warning_string_even_with_success() {
    let (result, _) = generated(-13, SHAPE);
    assert_eq!(result.ierr, 0);
    assert_eq!(
        result.errormsg,
        "BEWARE: axis for ibrav=-13 changed, see documentation!"
    );
    assert!(result.messages.is_empty());
}

#[test]
fn supplied_vectors_scale_from_alat_or_define_alat_in_atomic_units() {
    let mut scaled = IDENTITY;
    let mut celldm = SHAPE;
    let result = latgen_lib(0, &mut celldm, &mut scaled);
    assert_eq!(result.omega, 8.0);
    assert_eq!(celldm, SHAPE);
    assert_eq!(
        scaled,
        IDENTITY.map(|vector| vector.map(|value| value * 2.0))
    );

    let original = [[3.0, 4.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
    let mut atomic = original;
    celldm[0] = 0.0;
    let result = latgen_lib(0, &mut celldm, &mut atomic);
    assert_eq!(result.omega, 18.0);
    assert_eq!(atomic, original);
    assert_eq!(celldm, [5.0, 1.5, 2.5, 0.2, -0.3, 0.4]);
}

#[test]
fn free_cell_zero_vector_errors_precede_scaling_and_leave_inputs_untouched() {
    for first_zero in 0..3 {
        let mut vectors = IDENTITY;
        for vector in vectors.iter_mut().skip(first_zero) {
            *vector = [0.0; 3];
        }
        let original = vectors;
        let mut celldm = SHAPE;
        let result = latgen_lib(0, &mut celldm, &mut vectors);
        assert_eq!(result.ierr, first_zero as i32 + 1);
        assert_eq!(result.errormsg, "wrong at for ibrav=0");
        assert_eq!(result.omega, 0.0);
        assert!(result.messages.is_empty());
        assert_eq!(vectors, original);
        assert_eq!(celldm, SHAPE);
    }
}

#[test]
fn free_cell_norm_underflow_is_not_replaced_with_hypot() {
    let mut vectors = IDENTITY;
    vectors[0][0] = f64::MIN_POSITIVE;
    let mut celldm = SHAPE;
    let result = latgen_lib(0, &mut celldm, &mut vectors);
    assert_eq!(result.ierr, 1);
    assert_eq!(vectors[0][0], f64::MIN_POSITIVE);
}

#[test]
fn erroneous_negative_free_cell_scale_keeps_mutations_and_zero_error_code() {
    let mut celldm = SHAPE;
    celldm[0] = -2.0;
    let mut vectors = IDENTITY;
    let result = latgen_lib(0, &mut celldm, &mut vectors);
    assert_eq!(result.ierr, 0);
    assert_eq!(result.errormsg, "wrong celldm(1)");
    assert_eq!(result.omega, 0.0);
    assert!(result.messages.is_empty());
    assert_eq!(
        vectors,
        IDENTITY.map(|vector| vector.map(|value| value * -2.0))
    );
}

#[test]
fn nonpositive_generated_scale_resets_vectors_before_returning() {
    for ibrav in GENERATED_BRAVAIS {
        for scale in [0.0, -1.0, f64::NEG_INFINITY] {
            let mut celldm = SHAPE;
            celldm[0] = scale;
            let original = celldm;
            let mut vectors = [[71.0; 3]; 3];
            let result = latgen_lib(ibrav, &mut celldm, &mut vectors);
            assert_eq!(result.ierr, ibrav.abs());
            assert_eq!(result.errormsg, "wrong celldm(1)");
            assert_eq!(result.omega, 0.0);
            assert_eq!(celldm, original);
            assert_eq!(vectors, [[0.0; 3]; 3]);
        }
    }
}

#[test]
fn every_ratio_error_branch_returns_the_correct_parameter_and_index() {
    let b_required = [8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14];
    let c_required = [4, 6, 7, 8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14];
    for (parameter, indices, message) in [
        (1, b_required.as_slice(), "wrong celldm(2)"),
        (2, c_required.as_slice(), "wrong celldm(3)"),
    ] {
        for &ibrav in indices {
            for invalid in [0.0, -1.0, f64::NEG_INFINITY] {
                let mut celldm = SHAPE;
                celldm[parameter] = invalid;
                let (result, vectors) = generated(ibrav, celldm);
                assert_eq!(result.ierr, ibrav.abs(), "ibrav={ibrav}");
                assert_eq!(result.errormsg, message, "ibrav={ibrav}");
                assert_eq!(result.omega, 0.0);
                assert!(result.messages.is_empty());
                assert_eq!(vectors, [[0.0; 3]; 3]);
            }
        }
    }
}

#[test]
fn every_angle_error_branch_retains_exclusive_boundaries() {
    for (parameter, ibrav, message) in [
        (3, 12, "wrong celldm(4)"),
        (3, 13, "wrong celldm(4)"),
        (3, 14, "wrong celldm(4)"),
        (4, -12, "wrong celldm(5)"),
        (4, -13, "wrong celldm(5)"),
        (4, 14, "wrong celldm(5)"),
        (5, 14, "wrong celldm(6)"),
    ] {
        for invalid in [-1.0, 1.0, f64::NEG_INFINITY, f64::INFINITY] {
            let mut celldm = SHAPE;
            celldm[parameter] = invalid;
            let (result, vectors) = generated(ibrav, celldm);
            assert_eq!(result.ierr, ibrav.abs());
            assert_eq!(result.errormsg, message);
            assert_eq!(vectors, [[0.0; 3]; 3]);
        }
    }
    for ibrav in [5, -5] {
        for invalid in [-0.5, 1.0, f64::NEG_INFINITY, f64::INFINITY] {
            let mut celldm = SHAPE;
            celldm[3] = invalid;
            let (result, vectors) = generated(ibrav, celldm);
            assert_eq!(result.ierr, 5);
            assert_eq!(result.errormsg, "wrong celldm(4)");
            assert_eq!(vectors, [[0.0; 3]; 3]);
        }
    }
}

#[test]
fn validation_order_reports_the_first_bad_parameter() {
    for ibrav in [12, -12, 13, -13, 14] {
        let (result, _) = generated(ibrav, [2.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        assert_eq!(result.errormsg, "wrong celldm(2)");
        let (result, _) = generated(ibrav, [2.0, 1.0, 0.0, 1.0, 1.0, 1.0]);
        assert_eq!(result.errormsg, "wrong celldm(3)");
    }
    let (result, _) = generated(14, [2.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
    assert_eq!(result.errormsg, "wrong celldm(4)");
    let (result, _) = generated(14, [2.0, 1.0, 1.0, 0.0, 1.0, 1.0]);
    assert_eq!(result.errormsg, "wrong celldm(5)");
}

#[test]
fn triclinic_gram_determinant_rejects_impossible_angles_but_allows_zero() {
    let (result, vectors) = generated(14, [2.0, 1.0, 1.0, 0.9, 0.9, -0.9]);
    assert_eq!(result.ierr, 14);
    assert_eq!(result.errormsg, "celldm do not make sense, check your data");
    assert_eq!(vectors, [[0.0; 3]; 3]);

    let (result, _) = generated(14, [2.0, 1.0, 1.0, -0.5, -0.5, -0.5]);
    assert_eq!(result.ierr, 0);
    assert_eq!(result.errormsg, "");
    assert_eq!(result.omega, 0.0);
}

#[test]
fn representable_angles_just_inside_bounds_are_accepted() {
    let below_one = f64::from_bits(1.0_f64.to_bits() - 1);
    let above_minus_half = f64::from_bits((-0.5_f64).to_bits() - 1);
    for ibrav in [5, -5] {
        for angle in [below_one, above_minus_half] {
            let mut celldm = SHAPE;
            celldm[3] = angle;
            let (result, _) = generated(ibrav, celldm);
            assert_eq!(result.ierr, 0);
            assert!(result.omega.is_finite() && result.omega > 0.0);
        }
    }
    for (ibrav, angle_index) in [(12, 3), (-12, 4), (13, 3), (-13, 4), (14, 5)] {
        let mut celldm = [2.0, 1.5, 2.5, 0.0, 0.0, 0.0];
        celldm[angle_index] = below_one;
        let (result, _) = generated(ibrav, celldm);
        assert_eq!(result.ierr, 0);
        assert!(result.omega.is_finite() && result.omega > 0.0);
    }
}

#[test]
fn invalid_bravais_indices_are_reported_after_resetting_vectors() {
    for ibrav in [-91, -14, -4, 15, i32::MAX, i32::MIN] {
        let (result, vectors) = generated(ibrav, SHAPE);
        assert_eq!(result.ierr, ibrav.wrapping_abs());
        assert_eq!(result.errormsg, "nonexistent bravais lattice");
        assert_eq!(result.omega, 0.0);
        assert_eq!(vectors, [[0.0; 3]; 3]);
    }
}

#[test]
fn nan_inputs_follow_ordered_comparisons_instead_of_extra_validation() {
    let mut celldm = SHAPE;
    celldm[0] = f64::NAN;
    let mut vectors = IDENTITY;
    let result = latgen_lib(0, &mut celldm, &mut vectors);
    assert_eq!(result.ierr, 0);
    assert_eq!(result.errormsg, "");
    assert!(result.omega.is_nan());
    assert!(vectors.into_iter().flatten().all(f64::is_nan));

    for (ibrav, parameter) in [(5, 3), (12, 3), (-12, 4), (14, 5)] {
        let mut celldm = SHAPE;
        celldm[parameter] = f64::NAN;
        let (result, _) = generated(ibrav, celldm);
        assert_eq!(result.ierr, 0);
        assert!(result.omega.is_nan());
        assert!(result.messages.is_empty());
    }
}

#[test]
fn volume_preserves_diagnostic_order_before_scaling() {
    let left_handed = [[-1.0, 0.0, 0.0], IDENTITY[1], IDENTITY[2]];
    let result = volume(0.5, left_handed);
    assert_eq!(result.omega, 0.125);
    assert_eq!(
        result.messages,
        [
            InfoMessage {
                routine: "volume",
                message: "axis vectors are left-handed"
            },
            InfoMessage {
                routine: "volume",
                message: "strange lattice parameter"
            },
        ]
    );
    let result = volume(-2.0, left_handed);
    assert_eq!(result.omega, -8.0);
    assert_eq!(result.messages.len(), 2);
}

#[test]
fn free_left_handed_cells_return_positive_volume_and_structured_message() {
    let mut vectors = [[-1.0, 0.0, 0.0], IDENTITY[1], IDENTITY[2]];
    let mut celldm = SHAPE;
    let result = latgen_lib(0, &mut celldm, &mut vectors);
    assert_eq!(result.omega, 8.0);
    assert_eq!(
        result.messages,
        [InfoMessage {
            routine: "volume",
            message: "axis vectors are left-handed",
        }]
    );
}

#[test]
fn volume_does_not_canonicalize_negative_zero_or_reject_nan() {
    let vectors = [[-0.0, 0.0, -0.0], IDENTITY[1], IDENTITY[2]];
    let result = volume(1.0, vectors);
    assert_eq!(result.omega.to_bits(), (-0.0_f64).to_bits());
    assert!(result.messages.is_empty());

    let result = volume(f64::NAN, IDENTITY);
    assert!(result.omega.is_nan());
    assert!(result.messages.is_empty());
    let result = volume(f64::INFINITY, IDENTITY);
    assert_eq!(result.omega, f64::INFINITY);
    assert!(result.messages.is_empty());
}
