//! One GTH-style implied-DO READ per fixed-byte input; no reference subprocess.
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
fn real(out: &mut impl Write, value: Option<f64>) -> io::Result<()> {
    if let Some(value) = value {
        write!(out, " R{:016X}", value.to_bits())
    } else {
        write!(out, " U")
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let words = line.split_whitespace().collect::<Vec<_>>();
        if words.len() != 6 {
            return Err("expected capacity radiusbits seedcount tailbits selection datahex".into());
        }
        let capacity: usize = words[0].parse()?;
        let mut prefix = [
            ListValue::Real(Some(f64::from_bits(u64::from_str_radix(words[1], 16)?))),
            ListValue::Integer(Some(words[2].parse()?)),
        ];
        let mut tail = vec![Some(f64::from_bits(u64::from_str_radix(words[3], 16)?)); capacity];
        let mut file = RecordFile::from_bytes(&decode(words[5])?);
        match file.read_counted_reals(&mut prefix, 1, &mut tail) {
            Ok(result) => write!(out, "OK {}", result.iostat)?,
            Err(error) => write!(out, "SAFE {error:?}")?,
        }
        write!(out, " P")?;
        let ListValue::Real(radius) = prefix[0] else {
            unreachable!()
        };
        real(&mut out, radius)?;
        if let ListValue::Integer(Some(count)) = prefix[1] {
            write!(out, " I{count}")?;
        } else {
            write!(out, " U")?;
        }
        write!(out, " T")?;
        for value in tail {
            real(&mut out, value)?;
        }
        let position = file.position();
        let (status, record) = file.read_raw_result();
        let mut remaining = usize::from(status == 0);
        if status == 0 {
            while file.read_raw_result().0 == 0 {
                remaining += 1;
            }
        }
        write!(out, " | tail {status} {remaining} {position} ")?;
        if let Some(mut record) = record {
            record.resize(512, b' ');
            for byte in &record[..512] {
                write!(out, "{byte:02X}")?;
            }
        } else {
            write!(out, "-")?;
        }
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}
