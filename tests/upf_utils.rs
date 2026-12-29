use qe_rs::fortran::FChar;
use qe_rs::upf::upf_utils::*;

#[test]
fn all_bytes_preserve_non_ascii_meanings() {
    for b in 0..=255 {
        assert_eq!(
            capital(&[b]),
            vec![if b.is_ascii_lowercase() { b - 32 } else { b }]
        );
        assert_eq!(
            lowercase(b),
            if b.is_ascii_uppercase() { b + 32 } else { b }
        );
        assert_eq!(isnumeric(b), b"0123456789".contains(&b));
    }
    assert_eq!(capital(b"a \0\xffZ"), b"A \0\xffZ");
    assert!(matches(b"", b""));
    assert!(matches(b" ", b"x "));
    assert!(!matches(b"x ", b"x"));
    assert!(imatches(b"Aa", b"bAAc"));
    assert!(!imatches(b"\xe4", b"\xc4"));
}

#[test]
fn orbital_mapping_has_original_optional_flag_and_invalid_sentinels() {
    for l in 0..=3 {
        assert_eq!(spdf_to_l(l_to_spdf(l, None)), l);
        assert_eq!(l_to_spdf(l, None), l_to_spdf(l, Some(true)));
        assert_eq!(spdf_to_l(l_to_spdf(l, Some(false))), l);
    }
    for l in [i32::MIN, -1, 4, i32::MAX] {
        assert_eq!(l_to_spdf(l, None), b'?');
    }
    assert_eq!(spdf_to_l(b'g'), -1);
}

#[test]
fn versions_use_fixed_ten_byte_parts_and_original_packed_order() {
    assert_eq!(
        version_compare(b"1.2.3", b"1.2.3").unwrap(),
        FChar::from_bytes(b"equal")
    );
    assert_eq!(
        version_compare(b"1.1000.0", b"2.0.0").unwrap(),
        FChar::from_bytes(b"equal")
    );
    assert_eq!(
        version_compare(b"1.2.3", b"1.2.4").unwrap(),
        FChar::from_bytes(b"older")
    );
    assert_eq!(
        version_compare(b"2.0.0", b"1.999.999").unwrap(),
        FChar::from_bytes(b"newer")
    );
    assert_eq!(version_compare(b"bad", b"1.0.0").unwrap(), FChar::blank());
    assert_eq!(version_compare(b"", b"1.0.0").unwrap(), FChar::blank());
    assert!(version_compare(b"2148.0.0", b"1.0.0").is_err());
    let parsed = version_parse(b"00000000001.2.3");
    assert_eq!(
        (parsed.major, parsed.minor, parsed.patch, parsed.ierr),
        (Some(0), Some(2), Some(3), 0)
    );
}

#[test]
fn version_parse_preserves_prior_reads_and_marks_failed_target_undefined() {
    let p = version_parse(b"4.5.bad");
    assert_eq!((p.major, p.minor, p.patch), (Some(4), Some(5), None));
    assert_ne!(p.ierr, 0);
    for input in [&b"/.2.3"[..], &b",.2.3"[..]] {
        let p = version_parse(input);
        assert_eq!(
            (p.major, p.minor, p.patch, p.ierr),
            (Some(0), Some(2), Some(3), 0)
        );
    }
    let p = version_parse(b" \t");
    assert_eq!(p.ierr, 1);
    assert_eq!(version_parse(b"   ").ierr, -1);
}
