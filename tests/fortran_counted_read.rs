use qe_rs::fortran::list_read::{CountedReadError, ListValue, RecordFile};

fn prefix(count: Option<i32>) -> [ListValue; 2] {
    [ListValue::Real(Some(-7.0)), ListValue::Integer(count)]
}

#[test]
fn count_controls_the_same_statement_and_discards_record_remainder() {
    let mut file = RecordFile::from_bytes(b"0.25 2 1.5 -2.5 extra\nnext\n");
    let mut p = prefix(None);
    let mut tail = [Some(0.0); 4];
    let result = file.read_counted_reals(&mut p, 1, &mut tail).unwrap();
    assert_eq!(result.iostat, 0);
    assert_eq!(
        p,
        [ListValue::Real(Some(0.25)), ListValue::Integer(Some(2))]
    );
    assert_eq!(tail, [Some(1.5), Some(-2.5), Some(0.0), Some(0.0)]);
    assert_eq!(file.position(), 1);
    assert_eq!(file.read_raw_result().1, Some(b"next".to_vec()));
}

#[test]
fn count_zero_and_negative_transfer_no_tail_items() {
    for count in [0, -1, i32::MIN] {
        let mut file =
            RecordFile::from_bytes(format!("1 {count} invalid-unused\nnext\n").as_bytes());
        let mut p = prefix(None);
        let mut tail = [Some(-0.0), Some(2.0)];
        assert_eq!(
            file.read_counted_reals(&mut p, 1, &mut tail)
                .unwrap()
                .iostat,
            0
        );
        assert_eq!(tail[0].unwrap().to_bits(), (-0.0_f64).to_bits());
        assert_eq!(tail[1], Some(2.0));
        assert_eq!(file.read_raw_result().1, Some(b"next".to_vec()));
    }
}

#[test]
fn numeric_tokens_can_span_multiple_records_within_one_read() {
    let mut file = RecordFile::from_bytes(b"0.5\n3\n1.25 2.5\n5.0 unused\nnext\n");
    let mut p = prefix(None);
    let mut tail = [Some(0.0); 4];
    assert_eq!(
        file.read_counted_reals(&mut p, 1, &mut tail)
            .unwrap()
            .iostat,
        0
    );
    assert_eq!(tail, [Some(1.25), Some(2.5), Some(5.0), Some(0.0)]);
    assert_eq!(file.position(), 4);
    assert_eq!(file.read_raw_result().1, Some(b"next".to_vec()));
}

#[test]
fn repeat_null_crosses_count_boundary_without_a_second_read() {
    let mut file = RecordFile::from_bytes(b"0.5 2* 7.0 9.0 unused\nnext\n");
    let mut p = prefix(Some(3));
    let mut tail = [Some(11.0), Some(12.0), Some(13.0), Some(14.0)];
    assert_eq!(
        file.read_counted_reals(&mut p, 1, &mut tail)
            .unwrap()
            .iostat,
        0
    );
    assert_eq!(tail, [Some(11.0), Some(7.0), Some(9.0), Some(14.0)]);
    assert_eq!(file.position(), 1);
}

#[test]
fn repeat_value_cannot_change_type_between_count_and_reals() {
    let mut file = RecordFile::from_bytes(b"0.5 2*2 1.0\nnext\n");
    let mut p = prefix(Some(3));
    let mut tail = [Some(11.0), Some(12.0), Some(13.0), Some(14.0)];
    assert_eq!(
        file.read_counted_reals(&mut p, 1, &mut tail)
            .unwrap()
            .iostat,
        5010
    );
    assert_eq!(p, [ListValue::Real(None), ListValue::Integer(None)]);
    assert_eq!(tail, [None, None, Some(13.0), Some(14.0)]);
}

#[test]
fn null_and_slash_retain_initialized_tail_and_count_values() {
    for input in [
        b"0.5,3,1.0,,/ discard\nnext\n".as_slice(),
        b"0.5,3,1.0 / discard\nnext\n",
    ] {
        let mut file = RecordFile::from_bytes(input);
        let mut p = prefix(None);
        let mut tail = [Some(11.0), Some(12.0), Some(13.0), Some(14.0)];
        assert_eq!(
            file.read_counted_reals(&mut p, 1, &mut tail)
                .unwrap()
                .iostat,
            0
        );
        assert_eq!(tail, [Some(1.0), Some(12.0), Some(13.0), Some(14.0)]);
    }
}

#[test]
fn invalid_tail_and_eof_undefine_selected_list_without_touching_suffix() {
    for (input, expected_status) in [
        (b"0.5 2 1.0 bad\nnext\n".as_slice(), 5010),
        (b"0.5 2 1.0\n".as_slice(), -1),
    ] {
        let mut file = RecordFile::from_bytes(input);
        let mut p = prefix(None);
        let mut tail = [Some(11.0), Some(12.0), Some(13.0), Some(14.0)];
        assert_eq!(
            file.read_counted_reals(&mut p, 1, &mut tail)
                .unwrap()
                .iostat,
            expected_status
        );
        assert_eq!(p, [ListValue::Real(None), ListValue::Integer(None)]);
        assert_eq!(tail, [None, None, Some(13.0), Some(14.0)]);
        if expected_status < 0 {
            assert_eq!(file.read_raw_result().0, 5001);
        }
    }
}

#[test]
fn prefix_failure_has_an_explicit_conservative_unknown_selection_mask() {
    let mut file = RecordFile::from_bytes(b"bad 2 1.0 2.0\nnext\n");
    let mut p = prefix(None);
    let mut tail = [Some(0.0); 4];
    assert_eq!(
        file.read_counted_reals(&mut p, 1, &mut tail)
            .unwrap()
            .iostat,
        5010
    );
    assert_eq!(p, [ListValue::Real(None), ListValue::Integer(None)]);
    assert_eq!(tail, [None; 4]);
}

#[test]
fn undefined_count_is_a_safe_error_and_preserves_prior_updates() {
    let mut file = RecordFile::from_bytes(b"0.25 /\nnext\n");
    let mut p = prefix(None);
    let mut tail = [Some(0.0); 4];
    assert_eq!(
        file.read_counted_reals(&mut p, 1, &mut tail),
        Err(CountedReadError::UndefinedCount { item: 1 })
    );
    assert_eq!(p, [ListValue::Real(Some(0.25)), ListValue::Integer(None)]);
    assert_eq!(tail, [Some(0.0); 4]);
}

#[test]
fn bounds_are_checked_at_the_next_element_after_valid_prefix_updates() {
    let mut file = RecordFile::from_bytes(b"0.5 5 1 2 3 4 5\nnext\n");
    let mut p = prefix(None);
    let mut tail = [Some(0.0); 4];
    assert_eq!(
        file.read_counted_reals(&mut p, 1, &mut tail),
        Err(CountedReadError::TailBounds {
            index: 5,
            extent: 4
        })
    );
    assert_eq!(p, [ListValue::Real(Some(0.5)), ListValue::Integer(Some(5))]);
    assert_eq!(tail, [Some(1.0), Some(2.0), Some(3.0), Some(4.0)]);
}

#[test]
fn internal_and_invalid_signatures_are_rejected_before_mutation() {
    let mut file = RecordFile::from_internal_bytes(b"1 2 3 4");
    let mut p = prefix(Some(2));
    let mut tail = [Some(0.0); 4];
    assert_eq!(
        file.read_counted_reals(&mut p, 1, &mut tail),
        Err(CountedReadError::InternalFile)
    );
    assert_eq!(file.position(), 0);
    let mut file = RecordFile::from_bytes(b"1 2 3 4\n");
    assert!(matches!(
        file.read_counted_reals(&mut p, 0, &mut tail),
        Err(CountedReadError::CountIsNotInteger { item: 0 })
    ));
    assert_eq!(file.position(), 0);
}

fn partial_error_file() -> RecordFile {
    let mut file = RecordFile::from_bytes(b"0.5 2*2 1.25\n12 0\nfinal\n");
    let mut p = prefix(Some(2));
    let mut tail = [Some(0.0); 4];
    assert_eq!(
        file.read_counted_reals(&mut p, 1, &mut tail)
            .unwrap()
            .iostat,
        5010
    );
    file
}

#[test]
fn raw_recovery_consumes_pending_column_once() {
    let mut file = partial_error_file();
    assert_eq!(file.position(), 0);
    assert_eq!(file.read_raw_result().1, Some(b".25".to_vec()));
    assert_eq!(file.read_raw_result().1, Some(b"12 0".to_vec()));
    assert_eq!(file.read_raw_result().1, Some(b"final".to_vec()));
}

#[test]
fn fixed_recovery_consumes_pending_column_once() {
    use qe_rs::fortran::format::Format;
    let mut file = partial_error_file();
    let mut values = [ListValue::Character {
        width: 3,
        value: None,
    }];
    assert_eq!(
        file.read_formatted(&Format::parse(b"(a3)").unwrap(), &mut values)
            .unwrap()
            .iostat,
        0
    );
    assert_eq!(
        values[0],
        ListValue::Character {
            width: 3,
            value: Some(b".25".to_vec())
        }
    );
    assert_eq!(file.read_raw_result().1, Some(b"12 0".to_vec()));
}

#[test]
fn new_list_statement_discards_pending_remainder_without_replay() {
    let mut file = partial_error_file();
    let mut values = [ListValue::Integer(None)];
    assert_eq!(file.read_values(&mut values).iostat, 0);
    assert_eq!(values[0], ListValue::Integer(Some(12)));
    assert_eq!(file.read_raw_result().1, Some(b"final".to_vec()));
    let mut file = partial_error_file();
    let mut p = prefix(None);
    let mut tail = [Some(0.0); 4];
    assert_eq!(
        file.read_counted_reals(&mut p, 1, &mut tail)
            .unwrap()
            .iostat,
        0
    );
    assert_eq!(
        p,
        [ListValue::Real(Some(12.0)), ListValue::Integer(Some(0))]
    );
    assert_eq!(file.read_raw_result().1, Some(b"final".to_vec()));
}

#[test]
fn position_controls_clear_pending_column_without_stale_data() {
    for operation in 0..3 {
        let mut file = partial_error_file();
        match operation {
            0 => file.rewind(),
            1 => file.backspace(),
            _ => file.set_position(0).unwrap(),
        }
        assert_eq!(file.read_raw_result().1, Some(b"0.5 2*2 1.25".to_vec()));
        assert_eq!(file.read_raw_result().1, Some(b"12 0".to_vec()));
    }
}

#[test]
fn exclamation_is_invalid_list_input_and_error_discards_its_record() {
    let mut file = RecordFile::from_bytes(b"0.5 4 1 2 !comment\n3!comment\n4 remainder\nnext\n");
    let mut p = prefix(None);
    let mut tail = [Some(0.0); 4];
    assert_eq!(
        file.read_counted_reals(&mut p, 1, &mut tail)
            .unwrap()
            .iostat,
        5010
    );
    assert_eq!(tail, [None; 4]);
    assert_eq!(file.read_raw_result().1, Some(b"3!comment".to_vec()));
}
