//! Advancing, sequential formatted READ for the fixed edit descriptors used by QE.
//!
//! Input uses PAD=YES and the default BLANK=NULL. Conversion constructs a
//! decimal representation before its single binary64 conversion; it does not
//! multiply an already rounded binary number by a power of ten. GNU IOSTAT
//! numbers are observations of the independently validated runtime, rather
//! than processor-independent Fortran constants. Unsupported runtime features
//! return `FormatError`, separately from a completed Fortran READ's IOSTAT.

use super::format::{Edit, Format, FormatError, FormatErrorKind};
use super::list_read::{ListValue, ReadResult, RecordFile};

fn failure(destinations: &mut [ListValue], mut result: ReadResult, iostat: i32) -> ReadResult {
    destinations.iter_mut().for_each(ListValue::undefine);
    result.iostat = iostat;
    result
}

fn overflow() -> FormatError {
    FormatError::new(FormatErrorKind::InternalOverflow)
}

/// Read a numeric field. A comma terminates I/F/E input before its declared
/// width, and the next edit begins immediately after that comma. Padding is
/// blank and therefore contributes no bytes under BLANK=NULL.
fn numeric_field(record: &[u8], column: &mut usize, width: usize) -> Result<Vec<u8>, FormatError> {
    let end = column.checked_add(width).ok_or_else(overflow)?;
    let available = &record[(*column).min(record.len())..end.min(record.len())];
    let stop = available.iter().position(|&b| b == b',');
    let bytes = stop.map_or(available, |stop| &available[..stop]);
    *column = match stop {
        Some(stop) => column.checked_add(stop + 1).ok_or_else(overflow)?,
        None => end,
    };
    Ok(bytes.to_vec())
}

fn integer(bytes: &[u8]) -> Result<i32, i32> {
    // libgfortran's integer field converter treats NUL as its terminator;
    // real input, by contrast, rejects an embedded NUL.
    let field = bytes
        .iter()
        .copied()
        .filter(|&b| b != b' ')
        .collect::<Vec<_>>();
    let bytes = field.split(|&b| b == 0).next().unwrap_or_default();
    if bytes.is_empty() {
        return Ok(0);
    }
    let negative = bytes[0] == b'-';
    let digits = if matches!(bytes[0], b'+' | b'-') {
        &bytes[1..]
    } else {
        bytes
    };
    if digits.is_empty() {
        return Err(5010);
    }
    let limit = if negative {
        2_147_483_648_u64
    } else {
        2_147_483_647_u64
    };
    let mut value = 0_u64;
    for &digit in digits {
        if !digit.is_ascii_digit() {
            return Err(5010);
        }
        value = value
            .checked_mul(10)
            .and_then(|v| v.checked_add(u64::from(digit - b'0')))
            .filter(|&v| v <= limit)
            .ok_or(5011)?;
    }
    if negative {
        Ok((-(value as i64)) as i32)
    } else {
        Ok(value as i32)
    }
}

fn special_real(bytes: &[u8]) -> Result<Option<f64>, i32> {
    let negative = bytes.first() == Some(&b'-');
    let bytes = if matches!(bytes.first(), Some(b'+' | b'-')) {
        &bytes[1..]
    } else {
        bytes
    };
    let bytes = bytes
        .iter()
        .position(|&b| b != b' ')
        .map_or(&b""[..], |n| &bytes[n..]);
    if !matches!(bytes.first(), Some(b'i' | b'I' | b'n' | b'N')) {
        return Ok(None);
    }
    let end = bytes
        .iter()
        .position(|&b| b == b' ' || b == b'(')
        .unwrap_or(bytes.len());
    let word = &bytes[..end];
    let nan = word.eq_ignore_ascii_case(b"nan");
    if !nan && !word.eq_ignore_ascii_case(b"inf") && !word.eq_ignore_ascii_case(b"infinity") {
        return Err(5010);
    }
    let mut parentheses = 0_u8;
    for &byte in bytes {
        match byte {
            b'(' if nan && parentheses == 0 => parentheses = 1,
            b')' if parentheses == 1 => parentheses = 2,
            b' ' if parentheses != 1 => {}
            byte if byte.is_ascii_alphanumeric() => {}
            _ => return Err(5010),
        }
    }
    if parentheses == 1 {
        return Err(5010);
    }
    let bits = if nan {
        0x7ff8_0000_0000_0000
    } else {
        0x7ff0_0000_0000_0000
    };
    Ok(Some(f64::from_bits(
        bits | if negative { 1_u64 << 63 } else { 0 },
    )))
}

fn real(bytes: &[u8], precision: usize, scale: i32) -> Result<f64, i32> {
    let bytes = bytes
        .iter()
        .position(|&b| b != b' ')
        .map_or(&b""[..], |n| &bytes[n..]);
    if let Some(value) = special_real(bytes)? {
        return Ok(value);
    }
    let bytes = bytes
        .iter()
        .copied()
        .filter(|&b| b != b' ')
        .collect::<Vec<_>>();
    if bytes.is_empty() {
        return Ok(0.0);
    }
    let negative = bytes[0] == b'-';
    let mut position = usize::from(matches!(bytes[0], b'+' | b'-'));
    let mut digits = Vec::new();
    while bytes.get(position).is_some_and(u8::is_ascii_digit) {
        digits.push(bytes[position]);
        position += 1;
    }
    let decimal = bytes.get(position) == Some(&b'.');
    let mut fractional = 0_usize;
    if decimal {
        position += 1;
        while bytes.get(position).is_some_and(u8::is_ascii_digit) {
            digits.push(bytes[position]);
            fractional += 1;
            position += 1;
        }
    }
    let explicit_exponent = position < bytes.len();
    let mut exponent = 0_i64;
    if explicit_exponent {
        if matches!(bytes[position], b'e' | b'E' | b'd' | b'D' | b'q' | b'Q') {
            position += 1;
        } else if !matches!(bytes[position], b'+' | b'-') {
            return Err(5010);
        }
        let exponent_negative = bytes.get(position) == Some(&b'-');
        if bytes
            .get(position)
            .is_some_and(|b| matches!(b, b'+' | b'-'))
        {
            position += 1;
        }
        let start = position;
        while bytes.get(position).is_some_and(u8::is_ascii_digit) {
            exponent = exponent
                .checked_mul(10)
                .and_then(|v| v.checked_add(i64::from(bytes[position] - b'0')))
                .ok_or(5010)?;
            position += 1;
        }
        if position == start || position != bytes.len() {
            return Err(5010);
        }
        if exponent_negative {
            exponent = -exponent;
        }
    }
    let decimal_places =
        i64::try_from(if decimal { fractional } else { precision }).map_err(|_| 5010)?;
    if !explicit_exponent {
        exponent = exponent.checked_sub(i64::from(scale)).ok_or(5010)?;
    }
    // GNU's formatted converter emits at most four exponent digits. The
    // precision correction applies to an implied decimal point, whereas a
    // written decimal point keeps its fractional digits in the mantissa.
    let runtime_exponent = if decimal {
        exponent
    } else {
        exponent.checked_sub(decimal_places).ok_or(5010)?
    };
    if !(-9999..=9999).contains(&runtime_exponent) {
        return Err(5010);
    }
    exponent = exponent.checked_sub(decimal_places).ok_or(5010)?;
    let mut normalized = String::new();
    // A sign alone is GNU blank numeric input (+0); a decimal point or an
    // actual mantissa preserves a negative zero sign.
    if negative && (!digits.is_empty() || decimal || explicit_exponent) {
        normalized.push('-');
    }
    if digits.is_empty() {
        normalized.push('0');
    } else {
        for digit in digits {
            normalized.push(char::from(digit));
        }
    }
    normalized.push('e');
    normalized.push_str(&exponent.to_string());
    normalized.parse().map_err(|_| 5010)
}

fn logical(record: &[u8], column: &mut usize, width: usize) -> Result<Option<bool>, FormatError> {
    let end = column.checked_add(width).ok_or_else(overflow)?;
    let bytes = &record[(*column).min(record.len())..end.min(record.len())];
    *column = end;
    let bytes = bytes
        .iter()
        .position(|&b| b != b' ')
        .map_or(&b""[..], |n| &bytes[n..]);
    let bytes = bytes.strip_prefix(b".").unwrap_or(bytes);
    Ok(match bytes.first() {
        Some(b't' | b'T') => Some(true),
        Some(b'f' | b'F') => Some(false),
        _ => None,
    })
}

fn character(
    record: &[u8],
    column: &mut usize,
    width: usize,
    target: usize,
) -> Result<Vec<u8>, FormatError> {
    let end = column.checked_add(width).ok_or_else(overflow)?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(target)
        .map_err(|_| FormatError::new(FormatErrorKind::AllocationFailure))?;
    output.resize(target, b' ');
    let actual = width.min(record.len().saturating_sub(*column));
    let begin = column
        .checked_add(actual.saturating_sub(target))
        .ok_or_else(overflow)?;
    // GNU selects the rightmost actual input bytes before blank padding a
    // short physical record. The declared field width still advances the
    // column; this measured behavior is covered separately by the oracle.
    let copied = target.min(actual);
    if copied != 0 {
        output[..copied].copy_from_slice(&record[begin..begin + copied]);
    }
    *column = end;
    Ok(output)
}

/// Execute one external advancing formatted READ. On a nonzero IOSTAT its
/// entire input list becomes undefined; counters retain only the conversions
/// completed before the error and must not be interpreted as defined values.
pub fn read_formatted(
    file: &mut RecordFile,
    format: &Format,
    destinations: &mut [ListValue],
) -> Result<ReadResult, FormatError> {
    if file.is_internal() {
        return Err(FormatError::new(FormatErrorKind::UnsupportedEdit(
            b"internal formatted READ".to_vec(),
        )));
    }
    destinations.iter_mut().for_each(ListValue::undefine);
    let (status, record) = file.read_raw_result();
    if status != 0 {
        return Ok(failure(destinations, ReadResult::default(), status));
    }
    let mut record = record.unwrap_or_default();
    let mut column = 0_usize;
    let mut accessed_record = false;
    let mut scale = 0_i32;
    let mut result = ReadResult::default();
    let mut cursor = format.cursor();
    loop {
        let edit = match cursor.next_edit() {
            Some(edit) => edit,
            None if result.consumed_values == destinations.len() => break,
            None => {
                cursor.revert()?;
                let (status, next) = file.read_raw_result();
                if status != 0 {
                    return Ok(failure(destinations, result, status));
                }
                record = next.unwrap_or_default();
                column = 0;
                accessed_record = false;
                continue;
            }
        };
        match edit {
            Edit::Scale(value) => scale = *value,
            Edit::Space(width) => {
                column = column.checked_add(*width).ok_or_else(overflow)?;
                accessed_record |= *width != 0;
            }
            Edit::Slash => {
                let (status, next) = file.read_raw_result();
                if status != 0 {
                    return Ok(failure(destinations, result, status));
                }
                record = next.unwrap_or_default();
                column = 0;
                accessed_record = false;
            }
            Edit::Colon if result.consumed_values == destinations.len() => break,
            Edit::Colon => {}
            Edit::Literal(_) => {
                return Err(FormatError::new(FormatErrorKind::UnsupportedEdit(
                    b"READ literal".to_vec(),
                )));
            }
            Edit::Group { .. } => unreachable!("format cursor yields terminal edits"),
            edit => {
                if result.consumed_values == destinations.len() {
                    break;
                }
                let item = result.consumed_values;
                let destination = &mut destinations[item];
                let status = match (edit, destination) {
                    (Edit::Integer { width, .. }, ListValue::Integer(slot)) => {
                        if *width == 0 {
                            return Err(FormatError::new(FormatErrorKind::UnsupportedEdit(
                                b"zero-width numeric READ".to_vec(),
                            )));
                        } else {
                            integer(&numeric_field(&record, &mut column, *width)?)
                                .map(|value| *slot = Some(value))
                        }
                    }
                    (
                        Edit::Real {
                            width, precision, ..
                        },
                        ListValue::Real(slot),
                    ) => {
                        if *width == 0 {
                            return Err(FormatError::new(FormatErrorKind::UnsupportedEdit(
                                b"zero-width numeric READ".to_vec(),
                            )));
                        } else {
                            real(
                                &numeric_field(&record, &mut column, *width)?,
                                *precision,
                                scale,
                            )
                            .map(|value| *slot = Some(value))
                        }
                    }
                    (Edit::Logical { width }, ListValue::Logical(slot)) => {
                        if *width == 0 {
                            return Err(FormatError::new(FormatErrorKind::UnsupportedEdit(
                                b"L0 READ".to_vec(),
                            )));
                        }
                        if let Some(value) = logical(&record, &mut column, *width)? {
                            *slot = Some(value);
                            Ok(())
                        } else {
                            Err(5010)
                        }
                    }
                    (
                        Edit::Character { width },
                        ListValue::Character {
                            width: target,
                            value,
                        },
                    ) => {
                        if *width == Some(0) {
                            return Err(FormatError::new(FormatErrorKind::UnsupportedEdit(
                                b"A0 READ".to_vec(),
                            )));
                        }
                        *value = Some(character(
                            &record,
                            &mut column,
                            width.unwrap_or(*target),
                            *target,
                        )?);
                        Ok(())
                    }
                    _ => {
                        return Err(FormatError::new(FormatErrorKind::TypeMismatch {
                            item,
                            expected: "input edit and destination with matching type",
                        }));
                    }
                };
                if let Err(status) = status {
                    return Ok(failure(destinations, result, status));
                }
                accessed_record |= !matches!(edit, Edit::Character { width: None })
                    || !matches!(destinations[item], ListValue::Character { width: 0, .. });
                result.assigned += 1;
                result.consumed_values += 1;
            }
        }
    }
    if !accessed_record && !file.current_record_terminated() {
        let (status, _) = file.read_raw_result();
        return Ok(failure(destinations, result, status));
    }
    Ok(result)
}
