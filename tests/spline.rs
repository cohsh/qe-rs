use qe_rs::upf::splinelib::{
    SplineError, dosplineint_1D, dosplineint_2D, spline, splint, splint_deriv, splint_eq,
};

// Analytic polynomial identities below use well-conditioned small inputs.
// 64 epsilon times the reference scale bounds their elementary rounding steps.
fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 64.0 * f64::EPSILON * expected.abs().max(1.0),
        "{actual:?} != {expected:?}"
    );
}

#[test]
fn natural_spline_preserves_affine_functions_in_both_grid_directions_and_extrapolation() {
    for xdata in [vec![-2.0, -1.0, 1.0, 4.0], vec![4.0, 1.0, -1.0, -2.0]] {
        let y: Vec<_> = xdata.iter().map(|x| 2.0 * x + 3.0).collect();
        let mut d2y = [99.0; 4];
        spline(&xdata, &y, 0.0, 0.0, &mut d2y).unwrap();
        assert_eq!(d2y, [0.0; 4]);
        for x in [-6.0, -2.0, -1.25, -1.0, 0.0, 1.0, 4.0, 8.0] {
            close(splint(&xdata, &y, &d2y, x).unwrap(), 2.0 * x + 3.0);
            close(splint_deriv(&xdata, &y, &d2y, x).unwrap(), 2.0);
        }
    }
}

#[test]
fn explicit_quadratic_curvature_has_exact_interpolants_and_derivatives() {
    for xdata in [[0.0, 1.0, 3.0], [3.0, 1.0, 0.0]] {
        let y = xdata.map(|x| x * x - 2.0 * x + 4.0);
        for x in [-3.0, 0.0, 0.25, 1.0, 2.0, 3.0, 8.0] {
            close(
                splint(&xdata, &y, &[2.0; 3], x).unwrap(),
                x * x - 2.0 * x + 4.0,
            );
            close(
                splint_deriv(&xdata, &y, &[2.0; 3], x).unwrap(),
                2.0 * x - 2.0,
            );
        }
    }
}

#[test]
fn spline_initial_conditions_and_zero_right_curvature_are_not_reinterpreted() {
    let mut d2y = [99.0; 3];
    spline(&[0.0, 1.0, 2.0], &[0.0, 1.0, 4.0], 0.0, 0.0, &mut d2y).unwrap();
    assert_eq!(d2y, [0.0, 3.0, 0.0]);
    spline(&[0.0, 1.0, 2.0], &[0.0, 1.0, 4.0], 1.0, -0.5, &mut d2y).unwrap();
    close(d2y[0], -4.0 / 7.0);
    close(d2y[1], 22.0 / 7.0);
    assert_eq!(d2y[2].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn one_and_two_point_spline_do_not_read_xdata_or_silently_change_start_parameters() {
    let mut one = [9.0];
    spline(&[], &[f64::NAN], f64::NAN, f64::INFINITY, &mut one).unwrap();
    assert_eq!(one, [0.0]);
    let mut two = [9.0; 2];
    spline(&[], &[7.0, 8.0], 3.0, 4.0, &mut two).unwrap();
    assert_eq!(two, [3.0, 0.0]);
    spline(&[], &[7.0, 8.0], 3.0, f64::INFINITY, &mut two).unwrap();
    assert!(two[0].is_nan());
    assert_eq!(two[1], 0.0);
}

#[test]
fn endpoints_and_direction_select_the_reference_intervals() {
    // Different local slopes expose which side of an exact knot locate chooses.
    let x = [0.0, 1.0, 2.0, 3.0];
    let y = [0.0, 1.0, 4.0, 9.0];
    assert_eq!(splint_deriv(&x, &y, &[0.0; 4], 1.0), Ok(3.0));
    assert_eq!(splint_deriv(&x, &y, &[0.0; 4], 0.0), Ok(1.0));
    assert_eq!(splint_deriv(&x, &y, &[0.0; 4], 3.0), Ok(5.0));
    assert_eq!(
        splint_deriv(&[3.0, 2.0, 1.0, 0.0], &[9.0, 4.0, 1.0, 0.0], &[0.0; 4], 1.0),
        Ok(3.0)
    );
}

#[test]
fn selected_interval_checks_do_not_require_unused_ydata_and_curvature() {
    assert_eq!(
        splint(&[0.0, 1.0, 2.0], &[0.0, 1.0], &[0.0; 2], 0.5),
        Ok(0.5)
    );
    assert!(matches!(
        splint(&[0.0, 1.0, 2.0], &[0.0, 1.0], &[0.0; 2], 1.5),
        Err(SplineError::Bounds { .. })
    ));
}

#[test]
fn uniform_grid_keeps_truncation_toward_zero_negative_spacing_and_extrapolation() {
    for dq in [0.5, -0.5] {
        let xdata = [0.0, dq, 2.0 * dq, 3.0 * dq];
        let y = xdata.map(|x| x * x);
        let queries = [
            -2.25 * dq,
            -0.25 * dq,
            -0.0,
            0.0,
            1.25 * dq,
            3.0 * dq,
            5.0 * dq,
        ];
        let mut out = [9.0; 7];
        splint_eq(dq, &y, &[2.0; 4], &queries, &mut out).unwrap();
        for (value, x) in out.into_iter().zip(queries) {
            close(value, x * x);
        }
    }
}

#[test]
fn uniform_empty_work_returns_before_all_bounds_and_int_checks() {
    let mut output = [f64::from_bits(0x7ff0_0000_0000_0001)];
    let bits = output.map(f64::to_bits);
    splint_eq(f64::NAN, &[], &[], &[], &mut output).unwrap();
    assert_eq!(output.map(f64::to_bits), bits);
}

#[test]
fn undefined_uniform_int_domains_are_explicit_errors_before_any_output_mutation() {
    for (dq, x) in [
        (0.0, 0.0),
        (1.0, f64::NAN),
        (1.0, f64::INFINITY),
        (1.0, 2147483647.0),
        (1.0, -2147483649.0),
    ] {
        let mut output = [7.0; 2];
        assert!(matches!(
            splint_eq(dq, &[1.0; 3], &[0.0; 3], &[0.0, x], &mut output),
            Err(SplineError::UndefinedReferenceDomain { .. })
        ));
        assert_eq!(output, [7.0; 2]);
    }
    // INT discards the fractional part before the integer range is considered.
    assert!(
        splint_eq(
            1.0,
            &[1.0; 2],
            &[0.0; 2],
            &[-2147483648.5, 2147483646.5],
            &mut [0.0; 2]
        )
        .is_ok()
    );
}

#[test]
fn rank_one_generic_interpolation_preserves_affine_values() {
    let mesh = [3.0, 1.0, 0.0];
    let mut out = [0.0; 5];
    let queries = [-1.0, 0.0, 0.5, 2.0, 4.0];
    dosplineint_1D(&mesh, &[7.0, 3.0, 1.0], &queries, &mut out).unwrap();
    for (value, x) in out.into_iter().zip(queries) {
        close(value, 2.0 * x + 1.0);
    }
}

#[test]
fn rank_two_generic_uses_strided_component_rows_in_column_major_storage() {
    let mesh = [0.0, 1.0, 3.0];
    let old = [1.0, -2.0, 3.0, 1.0, 7.0, 7.0];
    let mut output = [99.0; 10];
    let queries = [-1.0, 0.5, 2.0, 4.0];
    dosplineint_2D(&mesh, &old, [2, 3], &queries, &mut output, [2, 4]).unwrap();
    for (j, x) in queries.into_iter().enumerate() {
        close(output[2 * j], 2.0 * x + 1.0);
        close(output[2 * j + 1], 3.0 * x - 2.0);
    }
    assert_eq!(output[8..], [99.0; 2]);
}

#[test]
fn generic_error_order_is_original_rows_then_old_mesh_then_new_mesh() {
    let SplineError::Upf(error) = dosplineint_1D(&[0.0], &[0.0; 2], &[0.0], &mut []).unwrap_err()
    else {
        panic!()
    };
    assert_eq!(
        error.message,
        "dimensions of old_mesh and old_vec do not match"
    );
    let cases = [
        (
            [2, 3],
            [1, 4],
            "dimensions of old_vec and new_vec do not match",
        ),
        (
            [2, 3],
            [2, 4],
            "dimensions of old_mesh and old_vec do not match",
        ),
        (
            [2, 1],
            [2, 4],
            "dimensions of new_mesh and new_vec do not match",
        ),
    ];
    for (old_shape, new_shape, message) in cases {
        let SplineError::Upf(error) =
            dosplineint_2D(&[0.0], &[], old_shape, &[0.0], &mut [], new_shape).unwrap_err()
        else {
            panic!()
        };
        assert_eq!(
            (error.routine, error.message, error.code),
            ("dosplineint", message, 1)
        );
    }
}

#[test]
fn empty_component_and_empty_query_branches_do_not_manufacture_outputs() {
    dosplineint_2D(&[], &[], [0, 0], &[0.0], &mut [], [0, 1]).unwrap();
    dosplineint_1D(&[0.0], &[1.0], &[], &mut []).unwrap();
    dosplineint_2D(&[0.0], &[1.0], [1, 1], &[], &mut [], [1, 0]).unwrap();
    assert!(matches!(
        dosplineint_1D(&[], &[], &[], &mut []),
        Err(SplineError::UndefinedReferenceDomain { .. })
    ));
}

#[test]
fn repeated_and_nonfinite_grid_values_are_not_silently_repaired() {
    assert!(
        splint(&[0.0, 0.0], &[1.0, 2.0], &[0.0; 2], 0.0)
            .unwrap()
            .is_nan()
    );
    assert!(
        splint(&[0.0, 1.0], &[1.0, 2.0], &[0.0; 2], f64::NAN)
            .unwrap()
            .is_nan()
    );
    let mut d2y = [0.0; 3];
    spline(&[0.0, 0.0, 1.0], &[1.0, 2.0, 3.0], 0.0, 0.0, &mut d2y).unwrap();
    assert!(d2y[0].is_nan());
    assert!(d2y[1].is_infinite());
    assert_eq!(d2y[2], 0.0);
}

#[test]
fn checked_lengths_leave_rust_outputs_unchanged() {
    let mut output = [7.0; 3];
    assert!(spline(&[0.0; 2], &[0.0; 3], 0.0, 0.0, &mut output).is_err());
    assert_eq!(output, [7.0; 3]);
    assert!(splint_eq(1.0, &[1.0; 3], &[0.0; 1], &[0.5], &mut output).is_err());
    assert_eq!(output, [7.0; 3]);
    let suffix = f64::from_bits(0x7ff0_0000_0000_0001);
    let mut d2y = [9.0, 9.0, suffix];
    spline(&[], &[1.0; 2], 0.0, 0.0, &mut d2y).unwrap();
    assert_eq!(d2y[2].to_bits(), suffix.to_bits());
}
