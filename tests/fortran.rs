use qe_rs::fortran::list_read::{ListValue, RecordFile, parse_f64, parse_i32, parse_logical};
use qe_rs::fortran::{ArrayError, FArray, FChar};

#[test]
fn character_assignment_preserves_byte_width_and_fortran_trim() {
    let mut text = FChar::<4>::from_bytes(b"abcdef");
    assert_eq!(text.as_bytes(), b"abcd");
    text.assign(b"x\t");
    assert_eq!(text.as_bytes(), b"x\t  ");
    assert_eq!(text.trimmed_bytes(), b"x\t");
    assert_eq!(
        FChar::<3>::from_bytes(&[0xff, 0, 0x80]).as_bytes(),
        &[0xff, 0, 0x80]
    );
    assert!(FChar::<0>::from_bytes(b"x").is_empty());
}

#[test]
fn column_major_indexing_retains_zero_and_negative_lower_bounds() {
    let mut array = FArray::from_vec([2, 3], [-1, 0], vec![11, 12, 21, 22, 31, 32]).unwrap();
    assert_eq!(*array.get([-1, 0]).unwrap(), 11);
    assert_eq!(*array.get([0, 1]).unwrap(), 22);
    array.set([-1, 2], 99).unwrap();
    assert_eq!(array.data(), &[11, 12, 21, 22, 99, 32]);
    assert!(matches!(
        array.get([1, 1]),
        Err(ArrayError::IndexOutOfBounds { axis: 0, .. })
    ));
}

#[test]
fn undefined_storage_never_becomes_a_computed_zero() {
    let mut array = FArray::<f64, 1>::uninitialized([3], [1]).unwrap();
    assert_eq!(array.defined(), &[false, false, false]);
    assert!(matches!(
        array.get([1]),
        Err(ArrayError::UndefinedElement { offset: 0 })
    ));
    array.set([2], -0.0).unwrap();
    assert_eq!(array.get([2]).unwrap().to_bits(), (-0.0_f64).to_bits());
    assert!(array.as_defined_slice().is_err());
    array.fill(2.0);
    assert_eq!(array.as_defined_slice().unwrap(), &[2.0; 3]);
    array.set_linear_undefined(1).unwrap();
    assert!(matches!(
        array.get([2]),
        Err(ArrayError::UndefinedElement { offset: 1 })
    ));
}

#[test]
fn zero_extent_and_integer_overflow_are_separate_states() {
    let huge = i32::MAX as usize;
    let empty = FArray::<i32, 4>::from_vec([huge, huge, huge, 0], [1, 1, 1, -5], vec![]).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.lower_bounds(), [1, 1, 1, 1]);
    assert!(matches!(
        empty.offset([1, 1, 1, 1]),
        Err(ArrayError::IndexOutOfBounds { axis: 3, .. })
    ));
    assert_eq!(
        FArray::<i32, 3>::from_vec([huge; 3], [1; 3], vec![]),
        Err(ArrayError::SizeOverflow)
    );
    assert!(matches!(
        FArray::from_vec([2], [i32::MAX], vec![0, 0]),
        Err(ArrayError::BoundOverflow { axis: 0 })
    ));
}

#[test]
fn decimal_tokens_keep_exponents_subnormals_and_negative_zero() {
    assert_eq!(parse_f64(b"1.25D+2").unwrap(), 125.0);
    assert_eq!(parse_f64(b"1.25-2").unwrap(), 0.0125);
    assert_eq!(parse_f64(b"-0").unwrap().to_bits(), 1_u64 << 63);
    assert_eq!(parse_f64(b"4.9406564584124654e-324").unwrap().to_bits(), 1);
    assert_eq!(parse_f64(b"1e999").unwrap(), f64::INFINITY);
    assert_eq!(parse_i32(b"-2147483648").unwrap(), i32::MIN);
    assert!(parse_i32(b"2147483648").is_err());
    assert!(!parse_logical(b".FALSE.").unwrap());
}

#[test]
fn repeated_nulls_slash_and_read_record_discard_follow_reference_order() {
    let mut file = RecordFile::from_bytes(b"2*1.5, , / ignored\n42\n");
    let mut values = vec![ListValue::Real(Some(7.0)); 5];
    let result = file.read_values(&mut values);
    assert_eq!(result.iostat, 0);
    assert_eq!(
        values,
        vec![
            ListValue::Real(Some(1.5)),
            ListValue::Real(Some(1.5)),
            ListValue::Real(Some(7.0)),
            ListValue::Real(Some(7.0)),
            ListValue::Real(Some(7.0))
        ]
    );
    assert_eq!(file.read_record(), Some(b"42".to_vec()));
}

#[test]
fn successful_nulls_keep_undefined_items_and_quoted_strings_cross_records() {
    let mut file = RecordFile::from_bytes(b", 'ab\ncd''e'\n");
    let mut values = [
        ListValue::Integer(None),
        ListValue::Character {
            width: 7,
            value: None,
        },
    ];
    assert_eq!(file.read_values(&mut values).iostat, 0);
    assert_eq!(
        values,
        [
            ListValue::Integer(None),
            ListValue::Character {
                width: 7,
                value: Some(b"abcd'e ".to_vec())
            }
        ]
    );
}

#[test]
fn failed_input_marks_the_whole_input_list_undefined() {
    let mut file = RecordFile::from_bytes(b"1 bad\n");
    let mut values = [ListValue::Integer(Some(7)), ListValue::Integer(Some(8))];
    assert_eq!(file.read_values(&mut values).iostat, 5010);
    assert_eq!(values, [ListValue::Integer(None), ListValue::Integer(None)]);
}

#[test]
fn form_feed_is_a_token_byte_and_not_a_list_separator() {
    let mut file = RecordFile::from_bytes(b"1\x0c2\n");
    let mut values = [ListValue::Integer(Some(7)), ListValue::Integer(Some(8))];
    assert_eq!(file.read_values(&mut values).iostat, 5010);
    assert_eq!(values, [ListValue::Integer(None), ListValue::Integer(None)]);
    assert!(parse_i32(b"\x0c1").is_err());
}

#[test]
fn endfile_position_backspace_and_rewind_are_explicit() {
    let mut file = RecordFile::from_bytes(b"17\n");
    let mut value = [ListValue::Integer(None)];
    assert_eq!(file.read_values(&mut value).iostat, 0);
    assert_eq!(file.read_values(&mut value).iostat, -1);
    value[0] = ListValue::Integer(Some(99));
    assert_eq!(file.read_values(&mut value).iostat, 5001);
    assert_eq!(value, [ListValue::Integer(None)]);
    file.backspace();
    assert_eq!(file.position(), 1);
    file.backspace();
    assert_eq!(file.read_values(&mut value).iostat, 0);
    assert_eq!(value, [ListValue::Integer(Some(17))]);
    file.rewind();
    assert_eq!(file.position(), 0);
}

#[test]
fn gnu_undotted_word_and_whitespace_comma_preserve_null_field() {
    let mut file = RecordFile::from_bytes(b"true , F\n");
    let mut values = [
        ListValue::Logical(None),
        ListValue::Logical(None),
        ListValue::Logical(None),
    ];
    assert_eq!(file.read_values(&mut values).iostat, 0);
    assert_eq!(
        values,
        [
            ListValue::Logical(Some(true)),
            ListValue::Logical(None),
            ListValue::Logical(Some(false))
        ]
    );
}
