use qe_rs::blas::{DASUM, DAXPY, DCOPY, DDOT, DSCAL, DSWAP, IDAMAX, VectorError};

#[test]
fn reversed_and_zero_stride_copy_and_dot() {
    let x = [1.0, 999.0, 2.0, 999.0, 3.0, 999.0, 4.0];
    let mut y = [99.0; 5];
    DCOPY(4, &x, -2, &mut y, 1).unwrap();
    assert_eq!(y, [4.0, 3.0, 2.0, 1.0, 99.0]);
    assert_eq!(DDOT(4, &x, -2, &y, 1).unwrap(), 30.0);
    DCOPY(4, &x, 2, &mut y, 0).unwrap();
    assert_eq!(y, [4.0, 3.0, 2.0, 1.0, 99.0]);
    assert_eq!(DDOT(4, &[2.0], 0, &[3.0], 0).unwrap(), 24.0);
}

#[test]
fn updates_follow_reference_traversal_and_leave_gaps() {
    let mut y = [1.0, 81.0, 2.0, 82.0, 3.0];
    DAXPY(3, 0.5, &[2.0, 4.0, 6.0], -1, &mut y, 2).unwrap();
    assert_eq!(y, [4.0, 81.0, 4.0, 82.0, 4.0]);
    DSCAL(3, -2.0, &mut y, 2).unwrap();
    assert_eq!(y, [-8.0, 81.0, -8.0, 82.0, -8.0]);
    let mut x = [10.0];
    DSWAP(3, &mut x, 0, &mut y, 2).unwrap();
    assert_eq!(x, [-8.0]);
    assert_eq!(y, [10.0, 81.0, -8.0, 82.0, -8.0]);
}

#[test]
fn short_circuit_paths_never_read_unused_arrays() {
    for n in [i32::MIN, -1, 0] {
        assert_eq!(DASUM(n, &[], 1).unwrap().to_bits(), 0);
        assert_eq!(DDOT(n, &[], i32::MAX, &[], i32::MIN).unwrap(), 0.0);
        DCOPY(n, &[], 1, &mut [], 1).unwrap();
        DSWAP(n, &mut [], 1, &mut [], 1).unwrap();
    }
    DAXPY(i32::MAX, -0.0, &[], i32::MIN, &mut [], i32::MAX).unwrap();
    assert_eq!(DASUM(9, &[], -1).unwrap(), 0.0);
    DSCAL(9, f64::NAN, &mut [], 0).unwrap();
    assert_eq!(IDAMAX(9, &[], 0).unwrap(), 0);
    assert_eq!(IDAMAX(1, &[], i32::MAX).unwrap(), 1);
}

#[test]
fn idamax_retains_first_tie_and_ordered_nan_comparison() {
    assert_eq!(IDAMAX(4, &[1.0, -4.0, 4.0, 3.0], 1).unwrap(), 2);
    assert_eq!(IDAMAX(3, &[f64::NAN, 99.0, f64::INFINITY], 1).unwrap(), 1);
    assert_eq!(IDAMAX(3, &[1.0, f64::NAN, -4.0], 1).unwrap(), 3);
    assert_eq!(IDAMAX(3, &[1.0, 0.0, -4.0, 0.0, 2.0], 2).unwrap(), 2);
}

#[test]
fn no_op_does_not_quiet_or_replace_nan_payloads() {
    let bits = [0x7ff0000000000001, 0xfff8000000000123, 0x8000000000000000];
    let x: Vec<_> = bits.map(f64::from_bits).into();
    let mut y = x.clone();
    DAXPY(3, 0.0, &x, 1, &mut y, 1).unwrap();
    assert_eq!(y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), bits);
    let mut z = [0.0; 3];
    DCOPY(3, &x, -1, &mut z, 1).unwrap();
    assert_eq!(z.map(f64::to_bits), [bits[2], bits[1], bits[0]]);
}

#[test]
fn storage_errors_are_transactional_and_overflow_is_separate() {
    let mut y = [9.0, 8.0];
    assert_eq!(
        DAXPY(3, 1.0, &[1.0; 3], 1, &mut y, 1),
        Err(VectorError::InsufficientStorage {
            array: "y",
            required: 3,
            actual: 2
        })
    );
    assert_eq!(y, [9.0, 8.0]);
    assert_eq!(
        DDOT(2, &[], i32::MIN, &[], 1),
        Err(VectorError::IndexOverflow)
    );
    assert_eq!(DASUM(i32::MAX, &[], 2), Err(VectorError::IndexOverflow));
}

#[test]
fn unrolled_reductions_preserve_cancellation_and_subnormals() {
    let x = [1e16, 1.0, -1e16, 1.0, 1.0];
    assert_eq!(DDOT(5, &x, 1, &[1.0; 5], 1).unwrap(), 2.0);
    let small = f64::from_bits(1);
    assert_eq!(DASUM(6, &[-small; 6], 1).unwrap().to_bits(), 6);
    assert_eq!(DDOT(1, &[-0.0], 1, &[1.0], 1).unwrap().to_bits(), 0);
}
