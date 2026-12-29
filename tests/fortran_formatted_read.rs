use qe_rs::fortran::format::{Format, FormatErrorKind};
use qe_rs::fortran::formatted_read::read_formatted;
use qe_rs::fortran::list_read::{ListValue, RecordFile};

fn read(format: &[u8], data: &[u8], values: &mut [ListValue]) -> (i32, RecordFile) {
    let mut file = RecordFile::from_bytes(data);
    let result = read_formatted(&mut file, &Format::parse(format).unwrap(), values).unwrap();
    (result.iostat, file)
}

#[test]
fn implied_decimal_scale_and_explicit_exponent_round_once() {
    let mut values = vec![ListValue::Real(None); 4];
    let (status, _) = read(
        b"(1p4f12.2)",
        b"         123        1.23        1E+2        1-2\n",
        &mut values,
    );
    assert_eq!(status, 0);
    let expected = [0.123_f64, 0.123, 1.0, 0.0001];
    for (actual, expected) in values.iter().zip(expected) {
        let ListValue::Real(Some(actual)) = actual else {
            panic!("defined real expected")
        };
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

#[test]
fn adjacent_fixed_fields_do_not_use_list_separators() {
    let mut values = vec![ListValue::Real(None); 3];
    let (status, _) = read(b"(3f6.2)", b"  1.25 -2.50 00375\n", &mut values);
    assert_eq!(status, 0);
    assert_eq!(
        values,
        [
            ListValue::Real(Some(1.25)),
            ListValue::Real(Some(-2.5)),
            ListValue::Real(Some(3.75))
        ]
    );
}

#[test]
fn real_conversion_preserves_negative_zero_and_subnormal() {
    let mut values = vec![ListValue::Real(None); 2];
    let (status, _) = read(
        b"(2e30.0)",
        b"                            -0       4.9406564584124654e-324\n",
        &mut values,
    );
    assert_eq!(status, 0);
    assert!(matches!(values[0], ListValue::Real(Some(v)) if v.to_bits() == (-0.0_f64).to_bits()));
    assert_eq!(values[1], ListValue::Real(Some(f64::from_bits(1))));
}

#[test]
fn null_blanks_and_comma_terminate_numeric_fields() {
    let mut values = vec![ListValue::Integer(None); 3];
    let (status, _) = read(b"(3i8)", b"1,2,3\n", &mut values);
    assert_eq!(status, 0);
    assert_eq!(
        values,
        [
            ListValue::Integer(Some(1)),
            ListValue::Integer(Some(2)),
            ListValue::Integer(Some(3))
        ]
    );
    let (status, _) = read(b"(3i3)", b" 12      \n", &mut values);
    assert_eq!(status, 0);
    assert_eq!(
        values,
        [
            ListValue::Integer(Some(12)),
            ListValue::Integer(Some(0)),
            ListValue::Integer(Some(0))
        ]
    );
}

#[test]
fn character_input_selects_right_end_and_pads_right() {
    let mut values = [
        ListValue::Character {
            width: 3,
            value: None,
        },
        ListValue::Character {
            width: 5,
            value: None,
        },
    ];
    let (status, _) = read(b"(a5,a2)", b"abcdeXY\n", &mut values);
    assert_eq!(status, 0);
    assert_eq!(
        values[0],
        ListValue::Character {
            width: 3,
            value: Some(b"cde".to_vec())
        }
    );
    assert_eq!(
        values[1],
        ListValue::Character {
            width: 5,
            value: Some(b"XY   ".to_vec())
        }
    );
}

#[test]
fn short_records_have_blank_padding_and_suffix_is_discarded() {
    let mut values = [ListValue::Integer(None), ListValue::Integer(None)];
    let (status, mut file) = read(b"(2i3)", b"12\n345678suffix\nnext\n", &mut values);
    assert_eq!(status, 0);
    assert_eq!(
        values,
        [ListValue::Integer(Some(12)), ListValue::Integer(Some(0))]
    );
    assert_eq!(file.position(), 1);
    assert_eq!(
        read_formatted(
            &mut file,
            &Format::parse(b"(i3)").unwrap(),
            &mut values[..1]
        )
        .unwrap()
        .iostat,
        0
    );
    assert_eq!(values[0], ListValue::Integer(Some(345)));
    assert_eq!(file.read_raw_result().1, Some(b"next".to_vec()));
}

#[test]
fn reversion_restarts_last_group_and_preserves_scale() {
    let mut values = vec![ListValue::Real(None); 5];
    let (status, file) = read(
        b"(1p,f3.1,2(f3.1))",
        b" 10 20 30\n 40 50\nnext\n",
        &mut values,
    );
    assert_eq!(status, 0);
    assert_eq!(
        values,
        [
            ListValue::Real(Some(0.1)),
            ListValue::Real(Some(0.2)),
            ListValue::Real(Some(0.3)),
            ListValue::Real(Some(0.4)),
            ListValue::Real(Some(0.5))
        ]
    );
    assert_eq!(file.position(), 2);
}

#[test]
fn trailing_slash_executes_unless_colon_terminates() {
    for (fmt, position) in [(b"(i2,/)".as_slice(), 2), (b"(i2,:,/)".as_slice(), 1)] {
        let mut values = [ListValue::Integer(None)];
        let (status, file) = read(fmt, b"12\n34\n56\n", &mut values);
        assert_eq!(status, 0);
        assert_eq!(file.position(), position);
    }
}

#[test]
fn empty_input_list_consumes_record_and_record_controls() {
    let (status, file) = read(b"()", b"one\ntwo\n", &mut []);
    assert_eq!(status, 0);
    assert_eq!(file.position(), 1);
    let (status, file) = read(b"(/)", b"one\ntwo\n", &mut []);
    assert_eq!(status, 0);
    assert_eq!(file.position(), 2);
}

#[test]
fn failed_input_undefines_whole_list_and_eof_is_shared() {
    let mut values = [ListValue::Integer(Some(7)), ListValue::Integer(Some(8))];
    let (status, _) = read(b"(2i12)", b"           12147483648  \n", &mut values);
    assert_eq!(status, 5011);
    assert_eq!(values, [ListValue::Integer(None), ListValue::Integer(None)]);
    let (status, mut file) = read(b"(i2)", b"", &mut values[..1]);
    assert_eq!(status, -1);
    assert_eq!(file.read_raw_result().0, 5001);
    file.backspace();
    assert_eq!(file.read_raw_result().0, -1);
}

#[test]
fn unsupported_literal_and_type_mismatch_are_safe_errors() {
    let mut file = RecordFile::from_bytes(b"text\n");
    let error =
        read_formatted(&mut file, &Format::parse(b"('text')").unwrap(), &mut []).unwrap_err();
    assert!(matches!(error.kind, FormatErrorKind::UnsupportedEdit(_)));
    let mut file = RecordFile::from_bytes(b"1\n");
    let error = read_formatted(
        &mut file,
        &Format::parse(b"(i1)").unwrap(),
        &mut [ListValue::Real(None)],
    )
    .unwrap_err();
    assert!(matches!(
        error.kind,
        FormatErrorKind::TypeMismatch { item: 0, .. }
    ));
}

#[test]
fn gnu_short_character_field_selects_actual_bytes_before_padding() {
    let mut values = [ListValue::Character {
        width: 2,
        value: None,
    }];
    let (status, _) = read(b"(a20)", b"abc\n", &mut values);
    assert_eq!(status, 0);
    assert_eq!(
        values[0],
        ListValue::Character {
            width: 2,
            value: Some(b"bc".to_vec())
        }
    );
}

#[test]
fn sign_only_real_blank_and_integer_error_priority_match_gnu() {
    let mut values = [ListValue::Real(None)];
    let (status, _) = read(b"(f5.2)", b"-\n", &mut values);
    assert_eq!(status, 0);
    assert!(matches!(values[0], ListValue::Real(Some(v)) if v.to_bits() == 0));
    let mut values = [ListValue::Integer(None)];
    let (status, _) = read(b"(i20)", b"2147483648x\n", &mut values);
    assert_eq!(status, 5011);
    assert_eq!(values, [ListValue::Integer(None)]);
}

#[test]
fn formatted_exponent_limit_applies_after_implied_decimal_correction() {
    let mut values = [ListValue::Real(None)];
    let (status, _) = read(b"(f20.2)", b"1E10000\n", &mut values);
    assert_eq!(status, 0);
    assert_eq!(values[0], ListValue::Real(Some(f64::INFINITY)));
    let (status, _) = read(b"(f20.2)", b"1.E10000\n", &mut values);
    assert_eq!(status, 5010);
    assert_eq!(values[0], ListValue::Real(None));
}

#[test]
fn zero_length_effective_character_and_empty_list_observe_unterminated_eof() {
    let (status, file) = read(b"()", b"last", &mut []);
    assert_eq!(status, -1);
    assert_eq!(file.position(), 1);
    let mut values = [ListValue::Character {
        width: 0,
        value: None,
    }];
    let (status, _) = read(b"(a)", b"last", &mut values);
    assert_eq!(status, -1);
    assert_eq!(
        values[0],
        ListValue::Character {
            width: 0,
            value: None
        }
    );
    let (status, _) = read(b"(1x)", b"last", &mut []);
    assert_eq!(status, 0);
}

#[test]
fn logical_blank_is_error_and_integer_extremes_are_exact() {
    let mut values = [ListValue::Logical(None), ListValue::Logical(None)];
    let (status, _) = read(b"(2l5)", b"    T     \n", &mut values);
    assert_eq!(status, 5010);
    assert_eq!(values, [ListValue::Logical(None), ListValue::Logical(None)]);
    let mut values = [ListValue::Integer(None), ListValue::Integer(None)];
    let (status, _) = read(b"(2i11)", b" 2147483647-2147483648\n", &mut values);
    assert_eq!(status, 0);
    assert_eq!(
        values,
        [
            ListValue::Integer(Some(i32::MAX)),
            ListValue::Integer(Some(i32::MIN))
        ]
    );
}

#[test]
fn unsupported_internal_input_is_rejected_before_mutation() {
    let mut file = RecordFile::from_internal_bytes(b"123");
    let mut values = [ListValue::Integer(Some(77))];
    let error =
        read_formatted(&mut file, &Format::parse(b"(i3)").unwrap(), &mut values).unwrap_err();
    assert!(matches!(error.kind, FormatErrorKind::UnsupportedEdit(_)));
    assert_eq!(file.position(), 0);
    assert_eq!(values, [ListValue::Integer(Some(77))]);
}

#[test]
fn unsupported_zero_width_numeric_edits_are_explicit_safe_errors() {
    for format in [b"(i0)".as_slice(), b"(f0.0)"] {
        let mut file = RecordFile::from_bytes(b"123\n");
        let mut values = if format[1] == b'i' {
            vec![ListValue::Integer(None)]
        } else {
            vec![ListValue::Real(None)]
        };
        let error =
            read_formatted(&mut file, &Format::parse(format).unwrap(), &mut values).unwrap_err();
        assert!(matches!(error.kind, FormatErrorKind::UnsupportedEdit(_)));
    }
}
