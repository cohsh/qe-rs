//! Separate-process oracle probe; never used for production calculations.
//!
//! Each record has three lines: `mode n values_len indices_len eps_bits`,
//! value words, and decimal indices. Modes 0/1/2 select eps/real/integer sort.
//! Real words are 16 hexadecimal digits; integer values are signed decimal.

use qe_rs::sort::{hpsort, hpsort_eps, ihpsort};
use std::io::{self, BufRead, Write};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    while let Some(header) = lines.next() {
        let header = header?;
        let words: Vec<_> = header.split_whitespace().collect();
        if words.len() != 5 {
            return Err(invalid("expected mode, n, values_len, indices_len, eps_bits").into());
        }
        let mode: u8 = words[0].parse()?;
        let n: i32 = words[1].parse()?;
        let nv: usize = words[2].parse()?;
        let ni: usize = words[3].parse()?;
        let eps = f64::from_bits(u64::from_str_radix(words[4], 16)?);
        let values = lines
            .next()
            .ok_or_else(|| invalid("missing value record"))??;
        let values: Vec<_> = values.split_whitespace().collect();
        let indices = lines
            .next()
            .ok_or_else(|| invalid("missing index record"))??;
        let mut indices: Vec<i32> = indices
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        if values.len() != nv || indices.len() != ni {
            return Err(invalid("array length does not match header").into());
        }
        if mode == 2 {
            let mut values: Vec<i32> = values
                .into_iter()
                .map(str::parse)
                .collect::<Result<_, _>>()?;
            match ihpsort(n, &mut values, &mut indices) {
                Ok(()) => {
                    write!(stdout, "ok")?;
                    for value in values {
                        write!(stdout, " {value}")?;
                    }
                }
                Err(error) => {
                    writeln!(
                        stdout,
                        "bounds {} {}",
                        error.required_values, error.required_indices
                    )?;
                    continue;
                }
            }
        } else if mode <= 1 {
            let mut values: Vec<f64> = values
                .into_iter()
                .map(|word| u64::from_str_radix(word, 16).map(f64::from_bits))
                .collect::<Result<_, _>>()?;
            let result = if mode == 0 {
                hpsort_eps(n, &mut values, &mut indices, eps)
            } else {
                hpsort(n, &mut values, &mut indices)
            };
            match result {
                Ok(()) => {
                    write!(stdout, "ok")?;
                    for value in values {
                        write!(stdout, " {:016x}", value.to_bits())?;
                    }
                }
                Err(error) => {
                    writeln!(
                        stdout,
                        "bounds {} {}",
                        error.required_values, error.required_indices
                    )?;
                    continue;
                }
            }
        } else {
            return Err(invalid("mode must be 0, 1, or 2").into());
        }
        for index in indices {
            write!(stdout, " {index}")?;
        }
        writeln!(stdout)?;
    }
    stdout.flush()?;
    Ok(())
}
