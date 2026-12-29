// SPDX-License-Identifier: GPL-2.0-or-later
use qe_rs::xc::error::{xclib_error, xclib_infomsg};

#[test]
fn nonpositive_errors_return_without_a_stop_or_character_processing() {
    for code in [i32::MIN, -1_000_000, -1, 0] {
        assert_eq!(xclib_error(b"\0\xff   ", b"\n\r\t  ", code), Ok(()));
    }
}

#[test]
fn positive_error_keeps_argument_code_separate_from_stop_one() {
    let stop = xclib_error(b"start_exx   ", b"wrong functional   ", 12).unwrap_err();
    assert_eq!(stop.code, 12);
    assert_eq!(stop.routine, b"start_exx");
    assert_eq!(stop.message, b"wrong functional");
    assert_eq!(stop.to_string(), "XClib STOP 1: error code 12");
    let lines: Vec<_> = stop.stdout.split(|&byte| byte == b'\n').collect();
    assert_eq!(lines.len(), 8);
    assert!(lines[0].is_empty());
    assert_eq!(lines[1], [b" ".as_slice(), &[b'%'; 78]].concat());
    assert_eq!(lines[2], b"     Error in routine start_exx (12):");
    assert_eq!(lines[3], b"     wrong functional");
    assert_eq!(lines[4], lines[1]);
    assert!(lines[5].is_empty());
    assert_eq!(lines[6], b"     stopping ...");
    assert!(lines[7].is_empty());
}

#[test]
fn i6_boundary_and_overflow_do_not_change_stored_code() {
    for (code, shown) in [
        (1, b"1".as_slice()),
        (99_999, b"99999"),
        (100_000, b"100000"),
        (999_999, b"999999"),
        (1_000_000, b"******"),
        (i32::MAX, b"******"),
    ] {
        let stop = xclib_error(b"r", b"m", code).unwrap_err();
        assert_eq!(stop.code, code);
        let expected = [b"routine r (".as_slice(), shown, b"):\n"].concat();
        assert!(stop.stdout.windows(expected.len()).any(|v| v == expected));
    }
}

#[test]
fn error_trim_removes_only_right_ascii_spaces() {
    let stop = xclib_error(b"  r\t\xff   ", b" \0m\t\r   ", 1).unwrap_err();
    assert_eq!(stop.routine, b"  r\t\xff");
    assert_eq!(stop.message, b" \0m\t\r");
    assert!(stop.stdout.windows(5).any(|v| v == b" \0m\t\r"));
}

#[test]
fn empty_and_all_blank_error_arguments_are_zero_length_a_fields() {
    for (routine, message) in [(b"".as_slice(), b"".as_slice()), (b"   ", b"     ")] {
        let stop = xclib_error(routine, message, 7).unwrap_err();
        assert!(stop.routine.is_empty());
        assert!(stop.message.is_empty());
        let expected = b"     Error in routine  (7):\n     \n";
        assert!(stop.stdout.windows(expected.len()).any(|v| v == expected));
    }
}

#[test]
fn information_retains_trailing_spaces_and_zero_length_arguments() {
    assert_eq!(
        xclib_infomsg(b"r   ", b"m  "),
        b"     Message from routine r   :\n     m  \n"
    );
    assert_eq!(
        xclib_infomsg(b"", b""),
        b"     Message from routine :\n     \n"
    );
}

#[test]
fn information_preserves_every_byte_without_unicode_conversion() {
    let all_bytes: Vec<_> = (0..=255).collect();
    let output = xclib_infomsg(&all_bytes, &all_bytes);
    let prefix = b"     Message from routine ";
    assert_eq!(&output[prefix.len()..prefix.len() + 256], &all_bytes);
    assert_eq!(&output[output.len() - 257..output.len() - 1], &all_bytes);
}

#[test]
fn sequential_caller_can_keep_information_before_a_fatal_diagnostic() {
    let mut output = xclib_infomsg(b"first ", b"before  ");
    assert!(xclib_error(b"ignored", b"ignored", -1).is_ok());
    let stop = xclib_error(b"last ", b"fatal  ", 1_000_000).unwrap_err();
    output.extend(&stop.stdout);
    assert!(output.starts_with(b"     Message from routine first :\n     before  \n\n %"));
    assert!(output.ends_with(b"\n\n     stopping ...\n"));
}
