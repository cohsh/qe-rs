//! Independent-process validation probe for the formatted input foundation.

use qe_rs::fortran::Complex64;
use qe_rs::fortran::list_read::{ListValue, RecordFile};
use std::io::{self, BufRead, Write};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn decode(word: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if word == "-" {
        return Ok(Vec::new());
    }
    if word.len() % 2 != 0 {
        return Err(invalid("odd hex record").into());
    }
    (0..word.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&word[i..i + 2], 16).map_err(Into::into))
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() != 5 {
            return Err(invalid("expected mode n width reads hex").into());
        }
        let mode: usize = fields[0].parse()?;
        let n: usize = fields[1].parse()?;
        let width: usize = fields[2].parse()?;
        let reads: usize = fields[3].parse()?;
        let input = decode(fields[4])?;
        let mut file = RecordFile::from_bytes(&input);
        let mut values: Vec<_> = (0..n)
            .map(|i| match if mode == 5 { i } else { mode } {
                0 => Ok(ListValue::Integer(Some(-777))),
                1 => Ok(ListValue::Real(Some(f64::from_bits(0x7ff8_0000_0000_0042)))),
                2 => Ok(ListValue::Logical(Some(i % 2 == 1))),
                3 => Ok(ListValue::Character {
                    width,
                    value: Some(vec![b'?'; width]),
                }),
                4 => Ok(ListValue::Complex(Some(Complex64 {
                    re: f64::from_bits(0x7ff8_0000_0000_0042),
                    im: -0.0,
                }))),
                _ => Err(invalid("invalid mode or mixed field count")),
            })
            .collect::<Result<_, _>>()?;
        write!(output, "case")?;
        let mut failed = false;
        for _ in 0..reads {
            let result = file.read_values(&mut values);
            write!(output, " | {}", result.iostat)?;
            if result.iostat != 0 {
                write!(output, " undefined")?;
                failed = true;
                break;
            }
            for value in &values {
                match value {
                    ListValue::Integer(Some(value)) => write!(output, " I{value}")?,
                    ListValue::Real(Some(value)) => write!(output, " R{:016x}", value.to_bits())?,
                    ListValue::Logical(Some(value)) => write!(output, " L{}", i32::from(*value))?,
                    ListValue::Character {
                        value: Some(value), ..
                    } => {
                        write!(output, " C")?;
                        for b in value {
                            write!(output, "{b:02x}")?;
                        }
                    }
                    ListValue::Complex(Some(value)) => write!(
                        output,
                        " Z{:016x}:{:016x}",
                        value.re.to_bits(),
                        value.im.to_bits()
                    )?,
                    _ => return Err(invalid("unexpected uninitialized probe destination").into()),
                }
            }
        }
        if failed {
            writeln!(output, " | raw unverified")?;
            continue;
        }
        let (iostat, raw) = file.read_raw_result();
        if iostat != 0 {
            writeln!(output, " | raw {iostat} undefined")?;
            continue;
        }
        let mut raw = raw.unwrap_or_default();
        raw.resize(64, b' ');
        raw.truncate(64);
        write!(output, " | raw {iostat} ")?;
        for byte in raw {
            write!(output, "{byte:02x}")?;
        }
        writeln!(output)?;
    }
    output.flush()?;
    Ok(())
}
