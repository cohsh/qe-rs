use qe_rs::fortran::Complex64;
use qe_rs::fortran::format::{Format, FormatErrorKind};
use qe_rs::fortran::formatted_write::{write_formatted, write_internal};
use qe_rs::fortran::list_read::ListValue;

fn write(format: &[u8], values: &[ListValue]) -> Vec<u8> {
    write_formatted(&Format::parse(format).unwrap(), values).unwrap()
}

#[test]
fn integers_use_width_minimum_and_asterisks() {
    let values = [
        ListValue::Integer(Some(i32::MIN)),
        ListValue::Integer(Some(0)),
        ListValue::Integer(Some(0)),
        ListValue::Integer(Some(-12)),
        ListValue::Integer(Some(1234)),
    ];
    assert_eq!(
        write(b"(I12,'|',I0.0,'|',I3.0,'|',I5.4,'|',I3)", &values),
        b" -2147483648| |   |-0012|***\n"
    );
}

#[test]
fn fixed_rounding_is_decimal_ties_to_even() {
    let values = [0.125, 0.375, -0.125, 1.5, 2.5, -0.0].map(|x| ListValue::Real(Some(x)));
    assert_eq!(
        write(b"(3(F6.2,'|'),3(F4.0,'|'))", &values),
        b"  0.12|  0.38| -0.12|  2.|  2.| -0.|\n"
    );
}

#[test]
fn leading_zero_can_be_omitted_and_nonfinite_fields_fit() {
    let values = [
        0.125,
        -0.125,
        -0.125,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ]
    .map(|x| ListValue::Real(Some(x)));
    assert_eq!(
        write(
            b"(F0.2,'|',F4.2,'|',F3.2,'|',F8.2,'|',F4.2,'|',F2.0)",
            &values
        ),
        b".12|-.12|***|Infinity|-Inf|**\n"
    );
}

#[test]
fn scale_is_decimal_without_an_intermediate_binary_rounding() {
    let values = [1.125, 1.125, 125.0, 150.0, 250.0].map(|x| ListValue::Real(Some(x)));
    assert_eq!(
        write(b"(1P,F0.2,'|',-1P,F0.4,'|',-2P,3(F0.0,'|'))", &values),
        b"11.25|.1125|1.|2.|2.|\n"
    );
}

#[test]
fn character_bytes_and_declared_lengths_are_preserved() {
    let value = ListValue::Character {
        width: 4,
        value: Some(vec![b'a', 0xff, b' ', b'z']),
    };
    assert_eq!(
        write(b"(A2,'|',A6,'|',A)", &[value.clone(), value.clone(), value]),
        vec![
            b'a', 0xff, b'|', b' ', b' ', b'a', 0xff, b' ', b'z', b'|', b'a', 0xff, b' ', b'z',
            b'\n'
        ]
    );
}

#[test]
fn reversion_and_trailing_controls_follow_format_order() {
    let values = [1, 2, 3].map(|x| ListValue::Integer(Some(x)));
    assert_eq!(
        write(b"('prefix',2(I2,'x'))", &values),
        b"prefix 1x 2x\n 3x\n"
    );
    assert_eq!(write(b"('a',3X,/)", &[]), b"a\n\n");
    assert_eq!(write(b"(4X)", &[]), b"\n");
    assert_eq!(write(b"('a',:,'ignored')", &[]), b"a\n");
}

#[test]
fn internal_format_900_is_blank_padded_to_sixty_bytes() {
    let format = Format::parse(b"('(4x,\"|  rinner =\",',I1,'f8.4,',I2,'x,\"|\")')").unwrap();
    let bytes = write_internal(
        &format,
        &[ListValue::Integer(Some(3)), ListValue::Integer(Some(24))],
        60,
    )
    .unwrap();
    let expected = b"(4x,\"|  rinner =\",3f8.4,24x,\"|\")";
    assert_eq!(&bytes[..expected.len()], expected);
    assert_eq!(bytes.len(), 60);
    assert!(bytes[expected.len()..].iter().all(|&b| b == b' '));
    let report = write_formatted(
        &Format::parse(&bytes).unwrap(),
        &[0.0, 0.125, 0.25].map(|x| ListValue::Real(Some(x))),
    )
    .unwrap();
    assert_eq!(
        report,
        b"    |  rinner =  0.0000  0.1250  0.2500                        |\n"
    );
}

#[test]
fn undefined_and_internal_overflow_keep_structured_partial_output() {
    let error = write_formatted(
        &Format::parse(b"('x',I3)").unwrap(),
        &[ListValue::Integer(None)],
    )
    .unwrap_err();
    assert!(matches!(
        error.kind,
        FormatErrorKind::UndefinedInput { item: 0 }
    ));
    assert_eq!(error.partial_output, b"x");
    let error = write_internal(&Format::parse(b"('abcd')").unwrap(), &[], 3).unwrap_err();
    assert!(matches!(error.kind, FormatErrorKind::InternalOverflow));
    assert!(error.partial_output.is_empty());
}

#[test]
fn complex_items_consume_two_real_edits_without_defined_value_fabrication() {
    assert_eq!(
        write(
            b"(F5.2,'|',F5.2)",
            &[ListValue::Complex(Some(Complex64 {
                re: 0.125,
                im: -0.5
            }))]
        ),
        b" 0.12|-0.50\n"
    );
    let error = write_formatted(
        &Format::parse(b"(2F5.2)").unwrap(),
        &[ListValue::Complex(None)],
    )
    .unwrap_err();
    assert!(matches!(
        error.kind,
        FormatErrorKind::UndefinedInput { item: 0 }
    ));
}

#[test]
fn exponents_have_the_stated_width() {
    let values = [0.0, -1.25e-7, -1.25e-7].map(|x| ListValue::Real(Some(x)));
    assert_eq!(
        write(b"(1pe22.15e3,'|',1pe23.15e3,'|',1pe22.15e3)", &values),
        b"0.000000000000000E+000|-1.250000000000000E-007|**********************\n"
    );
    let values = [1.5e100; 2].map(|x| ListValue::Real(Some(x)));
    assert_eq!(
        write(b"(es9.1e2,'|',e10.2e3)", &values),
        b"*********| 0.15E+101\n"
    );
}

#[test]
fn extreme_precision_reports_overflow_without_signed_negation_panic() {
    let Ok(precision) = usize::try_from(i64::MAX) else {
        return;
    };
    let format = Format {
        edits: vec![
            qe_rs::fortran::format::Edit::Scale(1),
            qe_rs::fortran::format::Edit::Real {
                width: 1,
                precision,
                exponent: None,
                kind: qe_rs::fortran::format::RealKind::F,
            },
        ],
        reversion: 0,
    };
    let error = write_formatted(&format, &[ListValue::Real(Some(1.0))]).unwrap_err();
    assert!(matches!(error.kind, FormatErrorKind::IntegerOverflow));
}
