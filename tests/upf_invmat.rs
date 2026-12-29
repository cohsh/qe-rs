use qe_rs::fortran::{ArrayError, FArray};
use qe_rs::lapack::LapackError;
use qe_rs::upf::error::upf_error;
use qe_rs::upf::upf_invmat::{InvmatError, invmat};

fn matrix(shape: [usize; 2], lower: [i32; 2], values: &[f64]) -> FArray<f64, 2> {
    FArray::from_vec(shape, lower, values.to_vec()).unwrap()
}

#[test]
fn inverse_preserves_input_and_actual_shape_bounds() {
    let a = matrix([1, 4], [-2, 7], &[4., 0., 0., 2.]);
    let before = a.clone();
    let mut b = matrix([4, 1], [0, -7], &[99.; 4]);
    invmat(2, &a, &mut b).unwrap();
    assert_eq!(a, before);
    assert_eq!(b.shape(), [4, 1]);
    assert_eq!(b.lower_bounds(), [0, -7]);
    assert_eq!(b.as_defined_slice().unwrap(), &[0.25, 0., 0., 0.5]);
}

#[test]
fn whole_actual_out_is_undefined_but_only_prefix_redefined() {
    let a = matrix([5, 1], [3, -4], &[4., 0., 0., 2., 77.]);
    let before = a.clone();
    let mut b = matrix([2, 3], [-1, 5], &[99.; 6]);
    invmat(2, &a, &mut b).unwrap();
    assert_eq!(a, before);
    assert_eq!(b.defined(), &[true, true, true, true, false, false]);
    for (i, v) in [0.25, 0., 0., 0.5].into_iter().enumerate() {
        assert_eq!(b.data()[i], v);
    }
    assert!(matches!(
        b.get([-1, 7]),
        Err(ArrayError::UndefinedElement { offset: 4 })
    ));
}

#[test]
fn unused_undefined_input_suffix_is_not_read() {
    let mut a = matrix([5, 1], [1, 1], &[4., 0., 0., 2., 77.]);
    a.set_linear_undefined(4).unwrap();
    let mut b = FArray::uninitialized([2, 2], [1, 1]).unwrap();
    invmat(2, &a, &mut b).unwrap();
    assert_eq!(b.as_defined_slice().unwrap(), &[0.25, 0., 0., 0.5]);
    assert!(!a.defined()[4]);
}

#[test]
fn undefined_input_prefix_is_safe_error_after_partial_copy() {
    let mut a = matrix([2, 2], [1, 1], &[4., 0., 0., 2.]);
    a.set_linear_undefined(1).unwrap();
    let mut b = matrix([2, 3], [1, 1], &[99.; 6]);
    assert!(matches!(
        invmat(2, &a, &mut b),
        Err(InvmatError::Array(ArrayError::UndefinedElement {
            offset: 1
        }))
    ));
    assert_eq!(b.defined(), &[true, false, false, false, false, false]);
    assert_eq!(b.data()[0], 4.);
}

#[test]
fn singular_stop_preserves_original_event_and_input() {
    let a = matrix([2, 2], [1, 1], &[1., 0., 0., 0.]);
    let before = a.clone();
    let mut b = FArray::uninitialized([2, 2], [1, 1]).unwrap();
    let Err(InvmatError::Stop(event)) = invmat(2, &a, &mut b) else {
        panic!("expected original UPF STOP")
    };
    assert_eq!(event.code, 2);
    assert_eq!(event.routine, b"invmat");
    assert_eq!(event.message, b"error in DGETRF");
    assert_eq!(a, before);
    // The original terminates here: no output values are interpreted.
}

#[test]
fn zero_negative_and_integer_overflow_have_distinct_errors() {
    for (n, info) in [(0, -4), (-1, -1)] {
        let a = matrix([1, 1], [1, 1], &[2.]);
        let mut b = matrix([2, 2], [1, 1], &[99.; 4]);
        assert!(
            matches!(invmat(n,&a,&mut b),Err(InvmatError::Lapack(LapackError::Xerbla{info:i,..}))if i==info)
        );
        assert!(b.defined().iter().all(|&v| !v));
    }
    for n in [i32::MIN, i32::MAX] {
        let a = matrix([0, 0], [1, 1], &[]);
        let mut b = matrix([1, 1], [1, 1], &[99.]);
        assert!(matches!(
            invmat(n, &a, &mut b),
            Err(InvmatError::IntegerOverflow)
        ));
        assert_eq!(b.defined(), &[false]);
    }
}

#[test]
fn short_actual_storage_is_not_original_lapack_info() {
    let a = matrix([1, 1], [1, 1], &[2.]);
    let mut b = matrix([2, 2], [1, 1], &[99.; 4]);
    assert!(matches!(invmat(2, &a, &mut b), Err(InvmatError::Array(_))));
    assert!(b.defined().iter().all(|&v| !v));
}

#[test]
fn serial_error_bytes_trimming_i6_and_zero_noop() {
    assert!(upf_error(&[0, 255], b"anything", 0).is_ok());
    for (code, text) in [
        (1, "1"),
        (-1, "-1"),
        (999999, "999999"),
        (-99999, "-99999"),
        (1000000, "******"),
        (-100000, "******"),
        (i32::MIN, "******"),
        (i32::MAX, "******"),
    ] {
        let event = upf_error(b" \xff\0r  ", b" \tmessage\0\r\n  ", code).unwrap_err();
        assert_eq!(event.routine, b" \xff\0r");
        assert_eq!(event.message, b" \tmessage\0\r\n");
        assert_eq!(event.code, code);
        let mut needle = b"Error in routine  \xff\0r (".to_vec();
        needle.extend(text.as_bytes());
        needle.extend(b"):\n");
        assert!(event.stdout.windows(needle.len()).any(|w| w == needle));
        assert!(event.stdout.ends_with(b"\n     stopping ...\n"));
    }
}
