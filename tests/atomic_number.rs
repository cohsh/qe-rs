use qe_rs::upf::atomic_number::{AtomicNumberError, atom_name, atomic_number};

#[test]
fn all_hundred_and_twenty_names_round_trip_with_original_padding() {
    for z in 1..=120 {
        let (name, warning) = atom_name(z);
        assert!(warning.is_empty());
        assert_eq!(atomic_number(name.as_bytes()).unwrap(), (z, Vec::new()));
    }
    assert_eq!(atom_name(1).0.as_bytes(), b" H");
    assert_eq!(atom_name(118).0.as_bytes(), b"Og");
    assert_eq!(atom_name(119).0.as_bytes(), b"Un");
    assert_eq!(atom_name(120).0.as_bytes(), b"Ub");
}

#[test]
fn source_branch_order_keeps_suffix_and_leading_blank_rules() {
    for label in [
        b"h".as_slice(),
        b"H   ",
        b"H1extra",
        b"H-long",
        b"H_label",
        b" htail",
    ] {
        assert_eq!(atomic_number(label).unwrap(), (1, Vec::new()));
    }
    for label in [b"he".as_slice(), b"hE5", b"HE_suffix"] {
        assert_eq!(atomic_number(label).unwrap(), (2, Vec::new()));
    }
    // The numeric-second-byte branch precedes the leading-blank branch.
    assert_eq!(
        atomic_number(b" 1H").unwrap(),
        (0, b"WARNING: Atom    not found\n".to_vec())
    );
}

#[test]
fn unknown_labels_and_non_ascii_warnings_preserve_raw_bytes() {
    assert_eq!(
        atomic_number(b"Xx").unwrap(),
        (0, b"WARNING: Atom Xx not found\n".to_vec())
    );
    let (_, warning) = atomic_number(&[0xff, b'A', b'x']).unwrap();
    assert_eq!(warning, b"WARNING: Atom \xffa not found\n");
    assert_eq!(
        atomic_number(b" ").unwrap(),
        (0, b"WARNING: Atom    not found\n".to_vec())
    );
}

#[test]
fn invalid_atomic_numbers_keep_list_directed_integer_width() {
    let (name, warning) = atom_name(0);
    assert_eq!(name.as_bytes(), b"XX");
    assert_eq!(warning, b" Invalid atomic number:            0\n");
    assert_eq!(
        atom_name(i32::MIN).1,
        b" Invalid atomic number:  -2147483648\n"
    );
    assert_eq!(
        atom_name(i32::MAX).1,
        b" Invalid atomic number:   2147483647\n"
    );
}

#[test]
fn empty_label_is_a_safe_error_outside_the_source_bounds() {
    assert_eq!(atomic_number(b""), Err(AtomicNumberError::EmptyLabel));
}
