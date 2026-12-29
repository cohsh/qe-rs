use qe_rs::lapack::LapackError;
use qe_rs::lapack::inverse::{DGETRI, DTRTI2, DTRTRI};

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn singular_scan_precedes_every_mutation_but_unblocked_division_is_retained() {
    let mut a = [0.0, f64::from_bits(0x7ff8000000000042), 3.0, 2.0];
    let original = bits(&a);
    assert_eq!(DTRTRI(b'U', b'N', 2, &mut a, 2).unwrap(), 1);
    assert_eq!(bits(&a), original);
    assert_eq!(DTRTI2(b'U', b'N', 2, &mut a, 2).unwrap(), 0);
    assert_eq!(a[0], f64::INFINITY);
    assert_eq!(a[3], 0.5);
}

#[test]
fn unit_diagonal_and_opposite_triangle_keep_every_input_bit() {
    let x = f64::from_bits(0xfff8000000000042);
    let mut upper = [x, -0.0, 2.0, x];
    assert_eq!(DTRTRI(b'u', b'u', 2, &mut upper, 2).unwrap(), 0);
    assert_eq!(
        bits(&upper),
        vec![
            x.to_bits(),
            (-0.0f64).to_bits(),
            (-2.0f64).to_bits(),
            x.to_bits()
        ]
    );
    let mut lower = [x, 2.0, -0.0, x];
    assert_eq!(DTRTI2(b'L', b'U', 2, &mut lower, 2).unwrap(), 0);
    assert_eq!(
        bits(&lower),
        vec![
            x.to_bits(),
            (-2.0f64).to_bits(),
            (-0.0f64).to_bits(),
            x.to_bits()
        ]
    );
}

#[test]
fn query_and_zero_size_assign_work_before_returning() {
    let mut a = [7.0];
    let mut work = [9.0, -0.0];
    assert_eq!(DGETRI(3, &mut a, 3, &[], &mut work, -1).unwrap(), 0);
    assert_eq!(work, [192.0, -0.0]);
    assert_eq!(a, [7.0]);
    assert_eq!(DGETRI(0, &mut [], 1, &[], &mut work, 1).unwrap(), 0);
    assert_eq!(work[0].to_bits(), 0.0f64.to_bits());
}

#[test]
fn illegal_argument_still_preserves_the_preceding_work_assignment() {
    for (n, lda, lwork, info) in [(-1, 1, 1, -1), (3, 2, -1, -3), (3, 3, 0, -6)] {
        let mut work = [9.0];
        let error = DGETRI(n, &mut [], lda, &[], &mut work, lwork).unwrap_err();
        assert!(matches!(error, LapackError::Xerbla { info: actual, .. } if actual == info));
        assert_eq!(work[0], f64::from(n * 64));
    }
}

#[test]
fn singular_lu_leaves_a_and_workspace_suffix_unchanged() {
    let mut a = [2.0, 0.5, 1.0, -0.0];
    let original = bits(&a);
    let mut work = [11.0, f64::from_bits(0x7ff8000000000042)];
    assert_eq!(DGETRI(2, &mut a, 2, &[], &mut work, 2).unwrap(), 2);
    assert_eq!(bits(&a), original);
    assert_eq!(work[0], 128.0);
    assert_eq!(work[1].to_bits(), 0x7ff8000000000042);
}

#[test]
fn inverse_from_dyadic_lu_has_exact_result_and_last_pivot_is_unused() {
    let mut a = [2.0, 0.5, 1.0, 4.0];
    let mut work = [9.0, 8.0, -0.0];
    assert_eq!(DGETRI(2, &mut a, 2, &[1], &mut work, 2).unwrap(), 0);
    assert_eq!(a, [0.5625, -0.125, -0.125, 0.25]);
    assert_eq!(work, [2.0, 0.5, -0.0]);
    let mut a = [2.0, 0.5, 1.0, 4.0];
    DGETRI(2, &mut a, 2, &[2, i32::MIN], &mut work, 2).unwrap();
    assert_eq!(a, [-0.125, 0.25, 0.5625, -0.125]);
}

#[test]
fn initial_integer_product_overflow_precedes_work_assignment() {
    let mut work = [7.0];
    assert_eq!(
        DGETRI(i32::MAX, &mut [], i32::MAX, &[], &mut work, -1),
        Err(LapackError::IntegerOverflow)
    );
    assert_eq!(work, [7.0]);
}

#[test]
fn triangular_argument_order_and_zero_size_do_not_touch_storage() {
    for operation in [DTRTI2, DTRTRI] {
        assert_eq!(operation(b'U', b'N', 0, &mut [], 1).unwrap(), 0);
        assert!(matches!(
            operation(b'?', b'?', -1, &mut [], 0),
            Err(LapackError::Xerbla { info: -1, .. })
        ));
    }
}
