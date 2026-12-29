use qe_rs::diagnostics::QeError;
use qe_rs::upf::quadrature::{QuadratureError, herman_skillman_int, simpson, simpson_cp90};

fn close(value: f64, expected: f64, bound: f64) {
    assert!(
        (value - expected).abs() <= bound,
        "{value:?} != {expected:?}"
    );
}

#[test]
fn odd_simpson_is_cubic_exact_and_even_correction_is_quadratic_exact() {
    // Polynomial exactness is analytic; these small integer-valued samples allow
    // 16 epsilon times the exact integral for accumulated arithmetic. QE's even
    // endpoint correction is quadratic exact, unlike the odd cubic rule.
    for mesh in [3, 4, 5, 6, 9, 10, 41, 42] {
        let degree = if mesh % 2 == 1 { 3 } else { 2 };
        let func: Vec<_> = (0..mesh).map(|i| (i as f64).powi(degree)).collect();
        let rab = vec![1.0; mesh];
        let length = (mesh - 1) as f64;
        let exact = length.powi(degree + 1) / f64::from(degree + 1);
        close(
            simpson(mesh as i32, &func, &rab).unwrap(),
            exact,
            16.0 * f64::EPSILON * exact,
        );
    }
}

#[test]
fn simpson_single_point_and_even_endpoint_correction_preserve_upstream_behavior() {
    assert_eq!(simpson(1, &[3.0], &[2.0]), Ok(4.0));
    // The 4-point weights are 1/3, 5/4, 1, 5/12, not an odd-mesh truncation.
    for (index, weight) in [1.0 / 3.0, 1.25, 1.0, 5.0 / 12.0].into_iter().enumerate() {
        let mut impulse = [0.0; 4];
        impulse[index] = 1.0;
        close(
            simpson(4, &impulse, &[1.0; 4]).unwrap(),
            weight,
            f64::EPSILON,
        );
    }
}

#[test]
fn open_simpson_preserves_its_missing_origin_and_endpoint_weights() {
    for mesh in [8, 9, 41, 80] {
        // The open formula includes the omitted origin: constant-integrand
        // length is mesh+1 for a unit-spaced mesh, rather than mesh-1.
        close(
            simpson_cp90(mesh, &vec![1.0; mesh as usize], &vec![1.0; mesh as usize]).unwrap(),
            f64::from(mesh + 1),
            16.0 * f64::EPSILON * f64::from(mesh),
        );
    }
    let expected = [109.0 / 48.0, -5.0 / 48.0, 63.0 / 48.0, 49.0 / 48.0];
    for index in 0..8 {
        let mut impulse = [0.0; 8];
        impulse[index] = 1.0;
        assert_eq!(
            simpson_cp90(8, &impulse, &[1.0; 8]),
            Ok(expected[index.min(7 - index)])
        );
    }
}

#[test]
fn cp90_original_error_precedes_checked_slice_boundaries() {
    for mesh in [-1, 0, 1, 7] {
        assert_eq!(
            simpson_cp90(mesh, &[], &[]),
            Err(QuadratureError::Qe(QeError {
                routine: "simpson_cp90",
                message: "few mesh points",
                code: 8
            }))
        );
    }
}

#[test]
fn invalid_meshes_and_short_slices_return_structured_errors_without_mutation() {
    for mesh in [-1, 0, 2] {
        assert!(matches!(
            simpson(mesh, &[1.0; 3], &[1.0; 3]),
            Err(QuadratureError::InvalidMesh { .. })
        ));
    }
    for mesh in [-1, 0, 40, 80, 120] {
        let mut values = [9.0; 121];
        assert!(matches!(
            herman_skillman_int(mesh, &mut values, &[1.0; 121]),
            Err(QuadratureError::InvalidMesh { .. })
        ));
        assert_eq!(values, [9.0; 121]);
    }
    assert!(matches!(
        simpson(3, &[1.0; 2], &[1.0; 3]),
        Err(QuadratureError::SliceTooShort {
            slice: "func",
            required: 3,
            actual: 2,
            ..
        })
    ));
    assert!(matches!(
        simpson_cp90(8, &[1.0; 8], &[1.0; 7]),
        Err(QuadratureError::SliceTooShort {
            slice: "rab",
            required: 8,
            actual: 7,
            ..
        })
    ));
    let mut values = [3.0; 40];
    assert!(matches!(
        herman_skillman_int(41, &mut values, &[1.0; 41]),
        Err(QuadratureError::SliceTooShort { .. })
    ));
    assert_eq!(values, [3.0; 40]);
}

#[test]
fn herman_skillman_has_block_local_integration_and_retains_tail_and_slice_suffix_bits() {
    for mesh in [1, 39, 41, 42, 79, 81, 82, 119, 121] {
        let n = mesh as usize;
        let mut func = vec![1.0; n + 3];
        let last = 40 * (n / 40);
        for (index, value) in func.iter_mut().enumerate().skip(last + 1) {
            *value = f64::from_bits(0x7ff8_0000_0000_0001 + index as u64);
        }
        let before: Vec<_> = func.iter().map(|x| x.to_bits()).collect();
        let result = herman_skillman_int(mesh, &mut func, &vec![1.0; n + 3]).unwrap();
        assert_eq!(func[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            func[last + 1..]
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            before[last + 1..]
        );
        if last == 0 {
            assert_eq!(result, 0.0);
        } else {
            assert_eq!(result, func[last]);
            // Constant input is integrated after a zero-valued boundary, giving
            // the analytic endpoint correction of one third of a grid interval.
            close(
                result,
                last as f64 - 1.0 / 3.0,
                64.0 * f64::EPSILON * last as f64,
            );
        }
    }
}

#[test]
fn herman_skillman_quadratic_cumulative_integrals_cross_40_point_blocks() {
    for mesh in [41, 81, 121] {
        let mut func: Vec<_> = (0..mesh).map(|i| f64::from(i).powi(2)).collect();
        let result = herman_skillman_int(mesh, &mut func, &vec![1.0; mesh as usize]).unwrap();
        for (i, value) in func.iter().enumerate() {
            let exact = (i as f64).powi(3) / 3.0;
            close(*value, exact, 64.0 * f64::EPSILON * exact.max(1.0));
        }
        assert_eq!(result.to_bits(), func[mesh as usize - 1].to_bits());
    }
}

#[test]
fn unused_suffixes_and_nonfinite_values_keep_reference_semantics() {
    assert_eq!(simpson(3, &[1.0, 1.0, 1.0, f64::NAN], &[1.0; 4]), Ok(2.0));
    assert!(
        simpson(3, &[0.0, f64::INFINITY, 0.0], &[1.0; 3])
            .unwrap()
            .is_infinite()
    );
    assert!(simpson_cp90(8, &[f64::NAN; 8], &[1.0; 8]).unwrap().is_nan());
    let mut func = [f64::INFINITY; 39];
    assert_eq!(herman_skillman_int(39, &mut func, &[f64::NAN; 39]), Ok(0.0));
    assert_eq!(func[0].to_bits(), 0.0_f64.to_bits());
    assert!(func[1..].iter().all(|x| x.is_infinite()));
}
