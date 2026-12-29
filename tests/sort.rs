use qe_rs::sort::{hpsort, hpsort_eps, ihpsort};

#[test]
fn default_indices_are_one_based_and_follow_sorted_values() {
    let mut values = [3.0, -2.0, 3.0, 1.0];
    let mut indices = [0, 91, 92, 93];
    hpsort(4, &mut values, &mut indices).unwrap();
    assert_eq!(values, [-2.0, 1.0, 3.0, 3.0]);
    assert_eq!(indices, [2, 4, 1, 3]);
}

#[test]
fn existing_indices_break_exact_ties_including_negative_indices() {
    let mut values = [2.0; 5];
    let mut indices = [9, -1, 3, i32::MIN, 0];
    hpsort(5, &mut values, &mut indices).unwrap();
    assert_eq!(indices, [i32::MIN, -1, 0, 3, 9]);
}

#[test]
fn integer_extremes_and_ties_do_not_require_subtraction() {
    let mut values = [i32::MAX, i32::MIN, 0, i32::MIN];
    let mut indices = [4, 3, 2, 1];
    ihpsort(4, &mut values, &mut indices).unwrap();
    assert_eq!(values, [i32::MIN, i32::MIN, 0, i32::MAX]);
    assert_eq!(indices, [1, 3, 2, 4]);
}

#[test]
fn requested_prefix_alone_is_sorted_and_initialized() {
    let mut values = [3, 1, 2, -9, -8];
    let mut indices = [0, 80, 81, 82, 83, 84];
    ihpsort(3, &mut values, &mut indices).unwrap();
    assert_eq!(values, [1, 2, 3, -9, -8]);
    assert_eq!(indices, [2, 3, 1, 82, 83, 84]);
}

#[test]
fn zero_and_negative_n_still_require_the_first_index() {
    for n in [i32::MIN, -1, 0] {
        let mut values = [];
        let mut indices = [0, -17];
        hpsort(n, &mut values, &mut indices).unwrap();
        assert_eq!(indices, [0, -17]);
        assert!(hpsort(n, &mut values, &mut []).is_err());
        assert!(hpsort_eps(n, &mut values, &mut [], 1.0).is_err());
        assert!(ihpsort(n, &mut [], &mut []).is_err());
    }
}

#[test]
fn singleton_initialization_precedes_early_return() {
    let mut values = [f64::from_bits(0x7ff0_0000_0000_0001)];
    let mut indices = [0];
    hpsort_eps(1, &mut values, &mut indices, f64::NAN).unwrap();
    assert_eq!(indices, [1]);
    assert_eq!(values[0].to_bits(), 0x7ff0_0000_0000_0001);
    indices[0] = -99;
    hpsort(1, &mut values, &mut indices).unwrap();
    assert_eq!(indices, [-99]);
}

#[test]
fn invalid_lengths_return_a_bounds_error_without_mutation() {
    let mut values = [3.0, 1.0];
    let mut indices = [0, 42, 43];
    let error = hpsort(3, &mut values, &mut indices).unwrap_err();
    assert_eq!(error.required_values, 3);
    assert_eq!(error.required_indices, 3);
    assert_eq!(values, [3.0, 1.0]);
    assert_eq!(indices, [0, 42, 43]);
    let error = hpsort_eps(2, &mut values, &mut indices[..1], 0.0).unwrap_err();
    assert_eq!(error.indices_len, 1);
    assert_eq!(indices, [0, 42, 43]);
    let mut integers = [2, 1];
    assert!(ihpsort(3, &mut integers, &mut indices).is_err());
    assert_eq!(integers, [2, 1]);
    assert_eq!(indices, [0, 42, 43]);
}

#[test]
fn zero_epsilon_keeps_the_reference_difference_from_exact_tie_sorting() {
    let mut exact_values = [1.0; 2];
    let mut exact_indices = [1, 2];
    hpsort(2, &mut exact_values, &mut exact_indices).unwrap();
    let mut eps_values = [1.0; 2];
    let mut eps_indices = [1, 2];
    hpsort_eps(2, &mut eps_values, &mut eps_indices, 0.0).unwrap();
    assert_eq!(exact_indices, [1, 2]);
    assert_eq!(eps_indices, [2, 1]);
}

#[test]
fn non_transitive_epsilon_retains_the_upstream_known_ordering_bug() {
    let mut values = [1.2, 0.6, 0.0];
    let mut indices = [0; 3];
    hpsort_eps(3, &mut values, &mut indices, 1.0).unwrap();
    // Adjacent inputs are within eps, although the endpoints are not. The
    // oracle's result retains an inversion instead of defining a total order.
    assert_eq!(values, [0.6, 0.0, 1.2]);
    assert_eq!(indices, [2, 3, 1]);
}

#[test]
fn nan_epsilon_orders_by_indices_and_preserves_value_bits() {
    let bits = [
        0x7ff0_0000_0000_0001,
        (-0.0_f64).to_bits(),
        f64::INFINITY.to_bits(),
    ];
    let mut values = bits.map(f64::from_bits);
    let mut indices = [3, 1, 2];
    hpsort_eps(3, &mut values, &mut indices, f64::NAN).unwrap();
    assert_eq!(indices, [1, 2, 3]);
    assert_eq!(values.map(f64::to_bits), [bits[1], bits[2], bits[0]]);
}

#[test]
fn signed_zero_exact_ties_follow_indices_without_normalizing_bits() {
    let mut values = [-0.0, 0.0];
    let mut indices = [2, 1];
    hpsort(2, &mut values, &mut indices).unwrap();
    assert_eq!(indices, [1, 2]);
    assert_eq!(
        values.map(f64::to_bits),
        [0.0_f64.to_bits(), (-0.0_f64).to_bits()]
    );
}
