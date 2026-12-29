use qe_rs::fortran::list_read::{ListValue, RecordFile};

fn internal(bytes: &[u8], values: &mut [ListValue]) -> i32 {
    let mut record = bytes.to_vec();
    record.resize(80, b' ');
    RecordFile::from_internal_bytes(&record)
        .read_values(values)
        .iostat
}

#[test]
fn internal_ff_and_external_ff_have_distinct_statuses() {
    let mut value = [ListValue::Integer(Some(17))];
    assert_eq!(internal(b"\xff", &mut value), -1);
    assert_eq!(value, [ListValue::Integer(None)]);
    value[0] = ListValue::Integer(Some(17));
    assert_eq!(
        RecordFile::from_bytes(b"\xff\n")
            .read_values(&mut value)
            .iostat,
        5010
    );
}

#[test]
fn replayed_ff_does_not_permanently_truncate_the_internal_record() {
    let mut values = [ListValue::Integer(None), ListValue::Integer(None)];
    assert_eq!(internal(b"1\xff2", &mut values), 0);
    assert_eq!(
        values,
        [ListValue::Integer(Some(1)), ListValue::Integer(Some(2))]
    );
    values = [ListValue::Integer(None), ListValue::Integer(Some(77))];
    assert_eq!(internal(b"12\xff", &mut values), 0);
    assert_eq!(
        values,
        [ListValue::Integer(Some(12)), ListValue::Integer(Some(77))]
    );
}

#[test]
fn required_sign_and_exponent_characters_report_end() {
    for text in [b"+\xff12".as_slice(), b"-\xff12"] {
        assert_eq!(internal(text, &mut [ListValue::Integer(Some(4))]), -1);
    }
    for text in [b"1.25D\xff+2".as_slice(), b"1.25D+\xff2"] {
        assert_eq!(internal(text, &mut [ListValue::Real(Some(4.))]), -1);
    }
    assert_eq!(internal(b".\xff", &mut [ListValue::Real(None)]), 5010);
}

#[test]
fn prefix_replay_sentinels_are_not_global_whitespace() {
    for prefix in [0, 254] {
        let mut values = [ListValue::Integer(None)];
        assert_eq!(internal(&[prefix, b'1', b'2'], &mut values), 0);
        assert_eq!(values, [ListValue::Integer(Some(12))]);
        assert_eq!(internal(&[b'1', prefix, b'2'], &mut values), 5010);
    }
    let mut values = [ListValue::Integer(None)];
    assert_eq!(
        RecordFile::from_bytes(b"\xfe12\n")
            .read_values(&mut values)
            .iostat,
        5010
    );
    assert_eq!(
        RecordFile::from_bytes(b"\x0012\n")
            .read_values(&mut values)
            .iostat,
        0
    );
}

#[test]
fn repeats_cannot_start_a_second_repeat_inside_the_value() {
    for text in [b"1*2*3".as_slice(), b"1*1*2", b"1**"] {
        let mut values = [const { ListValue::Integer(Some(1)) }; 3];
        assert_eq!(internal(text, &mut values), 5010);
        assert_eq!(values, [const { ListValue::Integer(None) }; 3]);
    }
    let mut values = [const { ListValue::Real(None) }; 3];
    assert_eq!(internal(b"2*1.25,2.5", &mut values), 0);
    assert_eq!(
        values,
        [
            ListValue::Real(Some(1.25)),
            ListValue::Real(Some(1.25)),
            ListValue::Real(Some(2.5))
        ]
    );
}

#[test]
fn logical_prefix_rules_keep_null_fields_and_length_limit() {
    let mut values = [const { ListValue::Logical(None) }; 3];
    assert_eq!(internal(b"true , F", &mut values), 0);
    assert_eq!(
        values,
        [
            ListValue::Logical(Some(true)),
            ListValue::Logical(None),
            ListValue::Logical(Some(false))
        ]
    );
    let mut text = vec![b'T'];
    text.extend(vec![b'x'; 63]);
    assert_eq!(internal(&text, &mut [ListValue::Logical(None)]), 0);
    text.push(b'x');
    assert_eq!(internal(&text, &mut [ListValue::Logical(None)]), 5010);
    text[0] = b'.';
    text[1] = b'T';
    assert_eq!(internal(&text, &mut [ListValue::Logical(None)]), 0);
}

#[test]
fn internal_statement_restarts_and_null_does_not_invent_a_value() {
    let mut file = RecordFile::from_internal_bytes(b"9");
    let mut value = [ListValue::Integer(None)];
    assert_eq!(file.read_values(&mut value).iostat, 0);
    assert_eq!(file.read_values(&mut value).iostat, 0);
    assert_eq!(value, [ListValue::Integer(Some(9))]);
    for text in [b"/".as_slice(), b","] {
        let mut value = [ListValue::Integer(None)];
        assert_eq!(internal(text, &mut value), 0);
        assert_eq!(value, [ListValue::Integer(None)]);
    }
}

#[test]
fn blank_internal_records_are_end_for_all_three_numeric_kinds() {
    for text in [b"".as_slice(), b" ", b"\t\t", b" \t "] {
        for value in [
            ListValue::Integer(Some(4)),
            ListValue::Real(Some(4.)),
            ListValue::Logical(Some(true)),
        ] {
            assert_eq!(internal(text, &mut [value]), -1);
        }
    }
}

#[test]
fn cached_external_view_tracks_record_repositioning() {
    let mut file = RecordFile::from_bytes(b"1,100\n2 200\r\n3\n");
    let mut value = [ListValue::Integer(None)];
    for (expected, position) in [(1, 1), (2, 2)] {
        assert_eq!(file.read_values(&mut value).iostat, 0);
        assert_eq!(value, [ListValue::Integer(Some(expected))]);
        assert_eq!(file.position(), position);
    }
    file.backspace();
    assert_eq!(file.read_values(&mut value).iostat, 0);
    assert_eq!(value, [ListValue::Integer(Some(2))]);
    file.set_position(2).unwrap();
    assert_eq!(file.read_values(&mut value).iostat, 0);
    assert_eq!(value, [ListValue::Integer(Some(3))]);
    file.rewind();
    assert_eq!(file.read_values(&mut value).iostat, 0);
    assert_eq!(value, [ListValue::Integer(Some(1))]);
}
