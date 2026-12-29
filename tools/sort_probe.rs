//! Separate-process oracle probe; never used for production calculations.
//!
//! Each record has three lines: `mode n values_len indices_len eps_bits`,
//! value words, and decimal indices. Modes 0/1/2 select eps/real/integer sort.
//! Real words are 16 hexadecimal digits; integer values are signed decimal.

pub mod probe_values;
use probe_values::{fields, invalid, parse_values, parse_word};
use qe_rs::sort::{SortBoundsError, hpsort, hpsort_eps, ihpsort};
use std::io::Write;

fn bounds(stdout: &mut impl Write, error: SortBoundsError) -> probe_values::ProbeResult {
    writeln!(
        stdout,
        "bounds {} {}",
        error.required_values, error.required_indices
    )?;
    Ok(())
}

fn main() -> probe_values::ProbeResult {
    probe_values::records(|header, lines, stdout| {
        let words = fields::<5>(header)
            .ok_or_else(|| invalid("expected mode, n, values_len, indices_len, eps_bits"))?;
        let mode: u8 = words[0].parse()?;
        let n: i32 = words[1].parse()?;
        let (nv, ni) = probe_values::pair::<usize>(words[2], words[3])?;
        let eps = parse_word(words[4])?;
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
                Err(error) => return bounds(stdout, error),
            }
        } else if mode <= 1 {
            let mut values = parse_values(values)?;
            let result = if mode == 0 {
                hpsort_eps(n, &mut values, &mut indices, eps)
            } else {
                hpsort(n, &mut values, &mut indices)
            };
            match result {
                Ok(()) => {
                    write!(stdout, "ok")?;
                    probe_values::write_values(stdout, values)?;
                }
                Err(error) => return bounds(stdout, error),
            }
        } else {
            return Err(invalid("mode must be 0, 1, or 2").into());
        }
        for index in indices {
            write!(stdout, " {index}")?;
        }
        writeln!(stdout)?;
        Ok(())
    })
}
