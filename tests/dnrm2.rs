use qe_rs::blas::{DNRM2, Dnrm2Error};

#[test]
fn exact_pythagorean_norm_and_stride() {
    assert_eq!(DNRM2(2, &[3.0, -4.0], 1), Ok(5.0));
    assert_eq!(DNRM2(2, &[3.0, f64::NAN, -4.0], 2), Ok(5.0));
    assert_eq!(DNRM2(3, &[2.0, 3.0, 6.0], 1), Ok(7.0));
}

#[test]
fn scaling_avoids_naive_square_overflow_and_underflow() {
    for scale in [1.0e300, 1.0e-300] {
        let actual = DNRM2(2, &[3.0 * scale, 4.0 * scale], 1).unwrap();
        assert!((actual / scale - 5.0).abs() < 8.0 * f64::EPSILON);
    }
}

#[test]
fn quick_returns_do_not_read_the_slice() {
    assert_eq!(DNRM2(0, &[], 1), Ok(0.0));
    assert_eq!(DNRM2(-1, &[], 1), Ok(0.0));
    assert_eq!(DNRM2(100, &[], 0), Ok(0.0));
    assert_eq!(DNRM2(100, &[], -1), Ok(0.0));
    assert_eq!(DNRM2(1, &[-3.0], i32::MAX), Ok(3.0));
    assert_eq!(DNRM2(1, &[-0.0], 1).unwrap().to_bits(), 0.0_f64.to_bits());
}

#[test]
fn reference_infinity_and_nan_propagation_is_retained() {
    assert_eq!(DNRM2(2, &[f64::INFINITY, 2.0], 1), Ok(f64::INFINITY));
    assert!(
        DNRM2(2, &[f64::INFINITY, f64::INFINITY], 1)
            .unwrap()
            .is_nan()
    );
    assert!(DNRM2(2, &[f64::NAN, 0.0], 1).unwrap().is_nan());
    assert_eq!(DNRM2(3, &[0.0, -0.0, 0.0], 1), Ok(0.0));
}

#[test]
fn invalid_reference_bounds_are_explicit_safe_api_errors() {
    assert_eq!(
        DNRM2(1, &[], 1),
        Err(Dnrm2Error::Bounds {
            required: 1,
            actual: 0
        })
    );
    assert_eq!(
        DNRM2(2, &[1.0], 2),
        Err(Dnrm2Error::Bounds {
            required: 3,
            actual: 1
        })
    );
    assert_eq!(
        DNRM2(3, &[1.0], i32::MAX),
        Err(Dnrm2Error::IndexOverflow {
            n: 3,
            incx: i32::MAX
        })
    );
}
