//! Separate-process oracle interface for the CPU spherical-harmonics routine.
//!
//! Four lines per case: `lmax2 ng vectors_len norms_len out_len`, vector-major
//! hexadecimal f64 words, norm words, and initial column-major output words.

use qe_rs::upf::spherical::{YlmError, ylmr2};
use std::io::{self, BufRead, Write};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn read_values(
    lines: &mut impl Iterator<Item = Result<String, io::Error>>,
    expected: usize,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let line = lines
        .next()
        .ok_or_else(|| invalid("missing value line"))??;
    let values: Vec<_> = line
        .split_whitespace()
        .map(|word| u64::from_str_radix(word, 16).map(f64::from_bits))
        .collect::<Result<_, _>>()?;
    if values.len() != expected {
        return Err(invalid("value count does not match header").into());
    }
    Ok(values)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    while let Some(header) = lines.next() {
        let header = header?;
        let words: Vec<_> = header.split_whitespace().collect();
        if words.len() != 5 {
            return Err(invalid("expected lmax2 ng vectors_len norms_len out_len").into());
        }
        let lmax2 = words[0].parse()?;
        let ng = words[1].parse()?;
        let nv: usize = words[2].parse()?;
        let nn: usize = words[3].parse()?;
        let no: usize = words[4].parse()?;
        let flat = read_values(
            &mut lines,
            nv.checked_mul(3)
                .ok_or_else(|| invalid("vector count overflow"))?,
        )?;
        let g: Vec<_> = flat.chunks_exact(3).map(|v| [v[0], v[1], v[2]]).collect();
        let gg = read_values(&mut lines, nn)?;
        let mut out = read_values(&mut lines, no)?;
        match ylmr2(lmax2, ng, &g, &gg, &mut out) {
            Ok(()) => write!(stdout, "ok")?,
            Err(YlmError::Upf(error)) => {
                writeln!(
                    stdout,
                    "fatal|{}|{}|{}",
                    error.code, error.routine, error.message
                )?;
                continue;
            }
            Err(YlmError::Bounds(_)) => write!(stdout, "bounds")?,
        }
        for value in out {
            write!(stdout, " {:016x}", value.to_bits())?;
        }
        writeln!(stdout)?;
    }
    stdout.flush()?;
    Ok(())
}
