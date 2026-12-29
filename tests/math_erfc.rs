use qe_rs::math::{erf, erfc};

#[test]
fn erfc_middle_interval_roundoff_regression() {
    // Check the middle interval near the original three-step discrepancy.
    // The acceptance limit remains two ordered binary64 steps.
    let x = f64::from_bits(0x3ff3ae0000000000);
    let reference: u64 = 0x3fb4fafc8cefb6b5;
    let actual = erfc(x).to_bits();
    assert!(actual.abs_diff(reference) <= 2);
    // Independent 160/220-digit integral-series diagnosis rounds to this word.
    assert_eq!(actual, 0x3fb4fafc8cefb6b3);
}

#[test]
fn complementary_error_function_special_values() {
    for x in [0.0_f64, -0.0] {
        assert_eq!(erfc(x).to_bits(), 1.0_f64.to_bits());
    }
    assert_eq!(erfc(f64::INFINITY).to_bits(), 0.0_f64.to_bits());
    assert_eq!(erfc(f64::NEG_INFINITY).to_bits(), 2.0_f64.to_bits());
    for word in [
        0x7ff8_0000_0000_0000,
        0x7ff0_0000_0000_0001,
        0xfff8_0000_0000_1357,
    ] {
        assert!(erfc(f64::from_bits(word)).is_nan());
    }
}

#[test]
fn complementary_error_function_preserves_positive_tails() {
    // Direct evaluation must retain tails after subtraction from one loses them.
    for x in [10.0, 20.0, 26.0] {
        assert_eq!(1.0 - erf(x), 0.0);
        let y = erfc(x);
        assert!(y.is_finite() && y > 0.0 && y < 1.0);
        assert_eq!(erfc(-x), 2.0);
    }
}
