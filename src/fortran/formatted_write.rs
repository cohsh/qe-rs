//! The fixed formatted output used by the legacy pseudopotential readers.
//!
//! F editing converts the exact binary64 value with integer decimal arithmetic,
//! then rounds to nearest with ties to even. This models the measured default
//! GNU output mode; arbitrary ROUND=/SIGN= connection modes are not implemented.

use super::format::{Edit, Format, FormatError, FormatErrorKind, RealKind};
use super::list_read::ListValue;
use crate::upf::xmltools::list_field;

fn failure(kind: FormatErrorKind) -> FormatError {
    FormatError::new(kind)
}

fn reserve(bytes: &mut Vec<u8>, additional: usize) -> Result<(), FormatError> {
    bytes
        .try_reserve(additional)
        .map_err(|_| failure(FormatErrorKind::AllocationFailure))
}

fn padded(field: &[u8], width: usize) -> Result<Vec<u8>, FormatError> {
    if width == 0 {
        return Ok(field.to_vec());
    }
    let mut out = Vec::new();
    reserve(&mut out, width)?;
    if field.len() > width {
        out.resize(width, b'*');
    } else {
        out.resize(width - field.len(), b' ');
        out.extend_from_slice(field);
    }
    Ok(out)
}

pub(crate) fn integer_field(
    value: i32,
    width: usize,
    minimum: Option<usize>,
) -> Result<Vec<u8>, FormatError> {
    if value == 0 && minimum == Some(0) {
        return padded(b"", width.max(1));
    }
    let magnitude = i64::from(value).unsigned_abs().to_string();
    let minimum = minimum.unwrap_or(1);
    let mut field = Vec::new();
    let length = minimum
        .max(magnitude.len())
        .checked_add(usize::from(value < 0))
        .ok_or_else(|| failure(FormatErrorKind::IntegerOverflow))?;
    reserve(&mut field, length)?;
    if value < 0 {
        field.push(b'-');
    }
    field.resize(length - magnitude.len(), b'0');
    field.extend_from_slice(magnitude.as_bytes());
    padded(&field, width)
}

// A little-endian decimal integer; the decimal point is handled separately.
fn multiply_small(digits: &mut Vec<u8>, multiplier: u16) {
    let mut carry = 0;
    for digit in digits.iter_mut() {
        let value = u16::from(*digit) * multiplier + carry;
        *digit = (value % 10) as u8;
        carry = value / 10;
    }
    while carry != 0 {
        digits.push((carry % 10) as u8);
        carry /= 10;
    }
}

fn exact_decimal(value: f64) -> (Vec<u8>, i64) {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let mut significand = bits & 0x000f_ffff_ffff_ffff;
    let mut binary_exponent = if exponent == 0 {
        -1074
    } else {
        significand |= 1_u64 << 52;
        exponent - 1023 - 52
    };
    if significand == 0 {
        return (vec![0], 0);
    }
    if binary_exponent < 0 {
        let shift = significand.trailing_zeros().min((-binary_exponent) as u32);
        significand >>= shift;
        binary_exponent += shift as i32;
    }
    let mut digits: Vec<u8> = significand
        .to_string()
        .bytes()
        .rev()
        .map(|b| b - b'0')
        .collect();
    let (multiplier, count, fractional) = if binary_exponent < 0 {
        (5, -binary_exponent, i64::from(-binary_exponent))
    } else {
        (2, binary_exponent, 0)
    };
    for _ in 0..count {
        multiply_small(&mut digits, multiplier);
    }
    (digits, fractional)
}

fn fixed_decimal(value: f64, precision: usize, scale: i32) -> Result<Vec<u8>, FormatError> {
    let (mut digits, fractional) = exact_decimal(value);
    let precision_i64 =
        i64::try_from(precision).map_err(|_| failure(FormatErrorKind::IntegerOverflow))?;
    let removed = fractional
        .checked_sub(i64::from(scale))
        .and_then(|n| n.checked_sub(precision_i64))
        .ok_or_else(|| failure(FormatErrorKind::IntegerOverflow))?;
    if removed > 0 {
        let removed =
            usize::try_from(removed).map_err(|_| failure(FormatErrorKind::IntegerOverflow))?;
        let first = digits.get(removed - 1).copied().unwrap_or(0);
        let sticky = digits[..(removed - 1).min(digits.len())]
            .iter()
            .any(|&x| x != 0);
        let odd = digits.get(removed).copied().unwrap_or(0) % 2 != 0;
        let up = first > 5 || first == 5 && (sticky || odd);
        digits.drain(..removed.min(digits.len()));
        if digits.is_empty() {
            digits.push(0);
        }
        if up {
            let mut carry = true;
            for digit in &mut digits {
                if *digit == 9 {
                    *digit = 0;
                } else {
                    *digit += 1;
                    carry = false;
                    break;
                }
            }
            if carry {
                digits.push(1);
            }
        }
    } else if removed < 0 {
        let zeros = removed
            .checked_neg()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| failure(FormatErrorKind::IntegerOverflow))?;
        let mut extended = Vec::new();
        let total = zeros
            .checked_add(digits.len())
            .ok_or_else(|| failure(FormatErrorKind::IntegerOverflow))?;
        reserve(&mut extended, total)?;
        extended.resize(zeros, 0);
        extended.extend(digits);
        digits = extended;
    }
    while digits.len() > 1 && digits.last() == Some(&0) {
        digits.pop();
    }
    let total_digits = digits.len().max(
        precision
            .checked_add(1)
            .ok_or_else(|| failure(FormatErrorKind::IntegerOverflow))?,
    );
    let mut field = Vec::new();
    let total = total_digits
        .checked_add(1 + usize::from(value.is_sign_negative()))
        .ok_or_else(|| failure(FormatErrorKind::IntegerOverflow))?;
    reserve(&mut field, total)?;
    if value.is_sign_negative() {
        field.push(b'-');
    }
    for position in (0..total_digits).rev() {
        field.push(b'0' + digits.get(position).copied().unwrap_or(0));
        if position == precision {
            field.push(b'.');
        }
    }
    Ok(field)
}

pub(crate) fn real_field(
    value: f64,
    width: usize,
    precision: usize,
    scale: i32,
) -> Result<Vec<u8>, FormatError> {
    if value.is_nan() {
        return padded(b"NaN", width);
    }
    if value.is_infinite() {
        let negative = value.is_sign_negative();
        let word: &[u8] = if width >= 8 + usize::from(negative) {
            if negative { b"-Infinity" } else { b"Infinity" }
        } else if negative {
            b"-Inf"
        } else {
            b"Inf"
        };
        return padded(word, width);
    }
    let mut field = fixed_decimal(value, precision, scale)?;
    let zero = usize::from(value.is_sign_negative());
    if precision > 0
        && field.get(zero..zero + 2) == Some(b"0.")
        && (width == 0 || field.len() > width)
    {
        field.remove(zero);
    }
    padded(&field, width)
}

pub(crate) fn exponent_parts(value: f64, precision: usize) -> (String, i32) {
    let text = format!("{value:.precision$E}");
    let (mantissa, exponent) = text
        .split_once('E')
        .expect("finite scientific representation");
    (
        mantissa.into(),
        exponent.parse().expect("scientific exponent"),
    )
}

/// Unscaled Ew.dEe and ESw.dEe. The default exponent has two digits, or
/// three without the letter.
pub(crate) fn scientific_field(
    value: f64,
    width: usize,
    precision: usize,
    exponent: Option<usize>,
    normalized: bool,
) -> Result<Vec<u8>, FormatError> {
    if !value.is_finite() {
        return real_field(value, width, precision, 0);
    }
    if precision == 0 && !normalized || precision > 1074 {
        return Err(failure(FormatErrorKind::UnsupportedEdit(
            b"E precision".to_vec(),
        )));
    }
    let (mut mantissa, mut exp) = exponent_parts(value, precision - usize::from(!normalized));
    if !normalized {
        if value != 0. {
            exp += 1;
        }
        mantissa.retain(|c| c != '.');
        mantissa.insert_str(usize::from(value.is_sign_negative()), "0.");
    } else if precision == 0 {
        mantissa.push('.');
    }
    match exponent {
        Some(digits) if exp.unsigned_abs().to_string().len() > digits => {
            return Ok(vec![b'*'; width]);
        }
        Some(digits) => mantissa.push_str(&format!("E{exp:+0places$}", places = digits + 1)),
        None if exp.abs() > 99 => mantissa.push_str(&format!("{exp:+04}")),
        None => mantissa.push_str(&format!("E{exp:+03}")),
    }
    if !normalized && width > 0 && mantissa.len() > width {
        mantissa.remove(usize::from(value.is_sign_negative()));
    }
    padded(mantissa.as_bytes(), width)
}

struct Output {
    completed: Vec<u8>,
    record: Vec<u8>,
    position: usize,
    internal_width: Option<usize>,
}

impl Output {
    fn new(internal_width: Option<usize>) -> Self {
        Self {
            completed: Vec::new(),
            record: Vec::new(),
            position: 0,
            internal_width,
        }
    }

    fn partial(&self) -> Vec<u8> {
        let mut bytes = self.completed.clone();
        bytes.extend_from_slice(&self.record);
        bytes
    }

    fn put(&mut self, bytes: &[u8]) -> Result<(), FormatError> {
        let end = self
            .position
            .checked_add(bytes.len())
            .ok_or_else(|| failure(FormatErrorKind::IntegerOverflow))?;
        if self.internal_width.is_some_and(|width| end > width) {
            return Err(failure(FormatErrorKind::InternalOverflow));
        }
        if end > self.record.len() {
            let additional = end - self.record.len();
            reserve(&mut self.record, additional)?;
            self.record.resize(end, b' ');
        }
        self.record[self.position..end].copy_from_slice(bytes);
        self.position = end;
        Ok(())
    }

    fn advance_record(&mut self) -> Result<(), FormatError> {
        if self.internal_width.is_some() {
            return Err(failure(FormatErrorKind::InternalOverflow));
        }
        let additional = self
            .record
            .len()
            .checked_add(1)
            .ok_or_else(|| failure(FormatErrorKind::IntegerOverflow))?;
        reserve(&mut self.completed, additional)?;
        self.completed.append(&mut self.record);
        self.completed.push(b'\n');
        self.position = 0;
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<u8>, FormatError> {
        if let Some(width) = self.internal_width {
            let additional = width.saturating_sub(self.record.len());
            reserve(&mut self.record, additional)?;
            self.record.resize(width, b' ');
            Ok(self.record)
        } else {
            self.advance_record()?;
            Ok(self.completed)
        }
    }
}

fn execute(
    format: &Format,
    values: &[ListValue],
    internal_width: Option<usize>,
) -> Result<Vec<u8>, FormatError> {
    // A complex effective item consumes two real edit descriptors.
    let mut expanded = Vec::new();
    for value in values {
        match value {
            ListValue::Complex(Some(value)) => {
                expanded.push(ListValue::Real(Some(value.re)));
                expanded.push(ListValue::Real(Some(value.im)));
            }
            ListValue::Complex(None) => {
                expanded.push(ListValue::Real(None));
                expanded.push(ListValue::Real(None));
            }
            _ => expanded.push(value.clone()),
        }
    }
    let mut output = Output::new(internal_width);
    let result = (|| {
        let mut cursor = format.cursor();
        let mut item = 0;
        let mut scale = 0;
        loop {
            let Some(edit) = cursor.next_edit() else {
                if item == expanded.len() {
                    break;
                }
                cursor.revert()?;
                output.advance_record()?;
                continue;
            };
            match edit {
                Edit::Space(n) => {
                    output.position = output
                        .position
                        .checked_add(*n)
                        .ok_or_else(|| failure(FormatErrorKind::IntegerOverflow))?;
                }
                Edit::Slash => output.advance_record()?,
                Edit::Literal(bytes) => output.put(bytes)?,
                Edit::Scale(value) => scale = *value,
                Edit::Colon if item == expanded.len() => break,
                Edit::Colon => {}
                Edit::Group { .. } => unreachable!("format cursor expands groups"),
                _ => {
                    let Some(value) = expanded.get(item) else {
                        break;
                    };
                    let mismatch =
                        |expected| failure(FormatErrorKind::TypeMismatch { item, expected });
                    let undefined = || failure(FormatErrorKind::UndefinedInput { item });
                    let field = match (edit, value) {
                        (Edit::Integer { width, minimum }, ListValue::Integer(value)) => {
                            integer_field(value.ok_or_else(undefined)?, *width, *minimum)?
                        }
                        (
                            Edit::Real {
                                width,
                                precision,
                                kind: RealKind::F,
                                ..
                            },
                            ListValue::Real(value),
                        ) => real_field(value.ok_or_else(undefined)?, *width, *precision, scale)?,
                        (
                            Edit::Real {
                                width,
                                precision,
                                kind: kind @ (RealKind::E | RealKind::Es),
                                exponent,
                            },
                            ListValue::Real(value),
                        ) if scale == 0 || (scale == 1 && *kind == RealKind::E) => {
                            // With 1P one digit precedes the decimal point.
                            scientific_field(
                                value.ok_or_else(undefined)?,
                                *width,
                                *precision,
                                *exponent,
                                *kind == RealKind::Es || scale == 1,
                            )?
                        }
                        (Edit::Character { width }, ListValue::Character { width: len, value }) => {
                            let value = value.as_ref().ok_or_else(undefined)?;
                            let field_width = width.unwrap_or(*len);
                            let mut field = Vec::new();
                            reserve(&mut field, field_width)?;
                            if field_width > *len {
                                field.resize(field_width - *len, b' ');
                            }
                            let copy = field_width.min(*len).min(value.len());
                            field.extend_from_slice(&value[..copy]);
                            field.resize(field_width, b' ');
                            field
                        }
                        (Edit::Logical { width }, ListValue::Logical(value)) => {
                            if *width == 0 {
                                return Err(failure(FormatErrorKind::UnsupportedEdit(
                                    b"L0".to_vec(),
                                )));
                            }
                            padded(
                                if value.ok_or_else(undefined)? {
                                    b"T"
                                } else {
                                    b"F"
                                },
                                *width,
                            )?
                        }
                        (Edit::Integer { .. }, _) => return Err(mismatch("integer")),
                        (
                            Edit::Real {
                                kind: RealKind::F, ..
                            },
                            _,
                        ) => return Err(mismatch("real")),
                        (Edit::Character { .. }, _) => return Err(mismatch("character")),
                        (Edit::Logical { .. }, _) => return Err(mismatch("logical")),
                        (Edit::Real { .. }, _) => {
                            return Err(failure(FormatErrorKind::UnsupportedEdit(
                                b"non-F real output".to_vec(),
                            )));
                        }
                        _ => unreachable!("control edit handled before effective item"),
                    };
                    output.put(&field)?;
                    item += 1;
                }
            }
        }
        Ok(())
    })();
    if let Err(error) = result {
        return Err(error.with_partial_output(output.partial()));
    }
    output.finish()
}

/// Write external advancing records, including the terminating LF of each one.
pub fn write_formatted(format: &Format, values: &[ListValue]) -> Result<Vec<u8>, FormatError> {
    execute(format, values, None)
}

/// One formatted WRITE of integers and then real numbers, with the end of
/// its last record. The formats are constants of this port.
pub(crate) fn formatted(format: &str, integers: &[i32], reals: &[f64]) -> String {
    let integers = integers.iter().map(|&n| ListValue::Integer(Some(n)));
    let reals = reals.iter().map(|&x| ListValue::Real(Some(x)));
    let values: Vec<_> = integers.chain(reals).collect();
    let format = Format::parse(format.as_bytes()).expect("a valid format");
    let record = write_formatted(&format, &values).expect("values of the types in the format");
    ascii(record)
}

/// One list-directed INTEGER with its leading separator.
pub(crate) fn list_integer(value: usize) -> String {
    ascii(integer_field(value as i32, 12, None).expect("the width of a default integer"))
}

/// One list-directed REAL(8) with its leading separator.
pub(crate) fn list_number(value: f64) -> String {
    ascii(list_field(value))
}

fn ascii(field: Vec<u8>) -> String {
    String::from_utf8(field).expect("numbers are ASCII")
}

/// Write a scalar CHARACTER internal file, including its trailing blank padding.
/// After an error that internal file is undefined; partial bytes are diagnostic
/// observations only, not source-defined output values.
pub fn write_internal(
    format: &Format,
    values: &[ListValue],
    width: usize,
) -> Result<Vec<u8>, FormatError> {
    execute(format, values, Some(width))
}
