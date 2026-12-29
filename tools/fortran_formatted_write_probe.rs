//! Independent-process HEX protocol for fixed formatted output validation.
use qe_rs::fortran::Complex64;
use qe_rs::fortran::format::{Format, FormatError, FormatErrorKind};
use qe_rs::fortran::formatted_write::{write_formatted, write_internal};
use qe_rs::fortran::list_read::ListValue;
use std::io::{self, BufRead, Write};

fn decode(raw: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if raw == "-" {
        return Ok(Vec::new());
    }
    if raw.len() % 2 != 0 {
        return Err("odd HEX length".into());
    }
    (0..raw.len())
        .step_by(2)
        .map(|i| Ok(u8::from_str_radix(&raw[i..i + 2], 16)?))
        .collect()
}

fn hex(raw: &[u8]) -> String {
    if raw.is_empty() {
        return "-".to_owned();
    }
    raw.iter().map(|b| format!("{b:02X}")).collect()
}

fn error_name(error: &FormatError) -> &'static str {
    match &error.kind {
        FormatErrorKind::Syntax { .. } => "Syntax",
        FormatErrorKind::UnsupportedEdit(_) => "UnsupportedEdit",
        FormatErrorKind::TypeMismatch { .. } => "TypeMismatch",
        FormatErrorKind::UndefinedInput { .. } => "UndefinedInput",
        FormatErrorKind::InternalOverflow => "InternalOverflow",
        FormatErrorKind::IntegerOverflow => "IntegerOverflow",
        FormatErrorKind::AllocationFailure => "AllocationFailure",
        FormatErrorKind::NoDataEdit => "NoDataEdit",
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut out = io::BufWriter::new(io::stdout().lock());
    while let Some(header) = lines.next() {
        let header = header?;
        if header.is_empty() {
            continue;
        }
        let words: Vec<_> = header.split_whitespace().collect();
        if words.len() != 5 {
            return Err("expected mode width format-length value-count signature".into());
        }
        let mode: i32 = words[0].parse()?;
        let width: usize = words[1].parse()?;
        let format_len: usize = words[2].parse()?;
        let count: usize = words[3].parse()?;
        let format = decode(&lines.next().ok_or("missing format")??)?;
        if format.len() != format_len {
            return Err("format length mismatch".into());
        }
        let mut values = Vec::new();
        for _ in 0..count {
            let record = lines.next().ok_or("missing value")??;
            let value: Vec<_> = record.split_whitespace().collect();
            values.push(match value.first().copied() {
                Some("I") => ListValue::Integer(Some(value[1].parse()?)),
                Some("R") => {
                    ListValue::Real(Some(f64::from_bits(u64::from_str_radix(value[1], 16)?)))
                }
                Some("L") => ListValue::Logical(Some(value[1] == "1")),
                Some("Z") => ListValue::Complex(Some(Complex64 {
                    re: f64::from_bits(u64::from_str_radix(value[1], 16)?),
                    im: f64::from_bits(u64::from_str_radix(value[2], 16)?),
                })),
                Some("C") => {
                    let len = value[1].parse()?;
                    let raw_len: usize = value[2].parse()?;
                    let bytes = decode(value[3])?;
                    if bytes.len() != raw_len {
                        return Err("character byte length mismatch".into());
                    }
                    ListValue::Character {
                        width: len,
                        value: Some(bytes),
                    }
                }
                _ => return Err("unknown value type".into()),
            });
        }
        let result = Format::parse(&format).and_then(|format| {
            if mode == 0 {
                write_formatted(&format, &values)
            } else {
                write_internal(&format, &values, width)
            }
        });
        match result {
            Ok(bytes) => writeln!(out, "OK {} {}", bytes.len(), hex(&bytes))?,
            Err(error) => writeln!(
                out,
                "ERR {} {} {}",
                error_name(&error),
                error.partial_output.len(),
                hex(&error.partial_output)
            )?,
        }
    }
    Ok(())
}
