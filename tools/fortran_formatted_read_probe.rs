//! Separate-process probe; the production implementation has no oracle calls.
use qe_rs::fortran::format::Format;
use qe_rs::fortran::formatted_read::read_formatted;
use qe_rs::fortran::list_read::{ListValue, RecordFile};
use std::io::{self, BufRead, Write};

fn decode(word: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if word == "-" {
        return Ok(Vec::new());
    }
    if word.len() % 2 != 0 {
        return Err("odd hexadecimal input".into());
    }
    (0..word.len())
        .step_by(2)
        .map(|p| Ok(u8::from_str_radix(&word[p..p + 2], 16)?))
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let words = line.split_whitespace().collect::<Vec<_>>();
        if words.len() != 5 {
            return Err("expected layout width actions formathex datahex".into());
        }
        let width: usize = words[1].parse()?;
        let format = Format::parse(&decode(words[3])?)?;
        let mut file = RecordFile::from_bytes(&decode(words[4])?);
        let mut values = if words[0] == "-" {
            Vec::new()
        } else {
            words[0]
                .bytes()
                .map(|kind| match kind {
                    b'I' => Ok(ListValue::Integer(Some(-777))),
                    b'R' => Ok(ListValue::Real(Some(f64::from_bits(0x7ff8_0000_0000_0042)))),
                    b'L' => Ok(ListValue::Logical(Some(false))),
                    b'C' => Ok(ListValue::Character {
                        width,
                        value: Some(vec![b'?'; width]),
                    }),
                    _ => Err("unknown destination kind"),
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        write!(output, "case")?;
        for action in words[2].bytes() {
            match action {
                b'B' => file.backspace(),
                b'W' => file.rewind(),
                b'R' => {
                    let result = read_formatted(&mut file, &format, &mut values)?;
                    write!(output, " | {}", result.iostat)?;
                    for value in &values {
                        match value {
                            ListValue::Integer(Some(value)) => write!(output, " I{value}")?,
                            ListValue::Real(Some(value)) => {
                                write!(output, " R{:016x}", value.to_bits())?
                            }
                            ListValue::Logical(Some(value)) => {
                                write!(output, " L{}", i32::from(*value))?
                            }
                            ListValue::Character {
                                value: Some(value), ..
                            } => {
                                write!(output, " C")?;
                                for byte in value {
                                    write!(output, "{byte:02x}")?;
                                }
                            }
                            _ => write!(output, " U")?,
                        }
                    }
                }
                _ => return Err("unknown action".into()),
            }
        }
        let position = file.position();
        let (status, raw) = file.read_raw_result();
        let mut remaining = usize::from(status == 0);
        if status == 0 {
            while file.read_raw_result().0 == 0 {
                remaining += 1;
            }
        }
        write!(output, " | tail {status} {remaining} {position} ")?;
        if let Some(mut raw) = raw {
            raw.resize(128, b' ');
            for byte in &raw[..128] {
                write!(output, "{byte:02x}")?;
            }
        } else {
            write!(output, "-")?;
        }
        writeln!(output)?;
    }
    output.flush()?;
    Ok(())
}
