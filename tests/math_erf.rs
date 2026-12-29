use qe_rs::math::erf;

#[test]
fn special_values_and_signed_zero() {
    assert_eq!(erf(0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(erf(-0.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(erf(f64::INFINITY), 1.0);
    assert_eq!(erf(f64::NEG_INFINITY), -1.0);
    for word in [0x7ff8_0000_0000_0001, 0xfff0_0000_0000_0042] {
        assert!(erf(f64::from_bits(word)).is_nan());
    }
}

#[test]
fn oddness_range_and_monotonicity_across_piecewise_boundaries() {
    let mut previous = 0.0;
    for x in [
        0.0,
        f64::MIN_POSITIVE,
        1e-8,
        0.5,
        0.84375,
        1.0,
        1.25,
        2.0,
        2.857143,
        5.0,
        6.0,
        100.0,
    ] {
        let y = erf(x);
        assert!((0.0..=1.0).contains(&y));
        assert!(y >= previous);
        assert_eq!(erf(-x).to_bits(), (-y).to_bits());
        previous = y;
    }
}
