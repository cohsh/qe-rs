//! Binary64 protocol for separate-process BLAS/rgen oracle validation.
#[path = "../../tools/probe_values.rs"]
pub mod probe_values;
use probe_values::{parse_values, vectors};
use qe_rs::{
    blas::DNRM2,
    lattice::{RgenError, rgen},
};
use std::io::Write;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let words: Vec<_> = line.split_whitespace().collect();
        if words.len() < 4 {
            return Err("expected operation and integer fields".into());
        }
        let op = words[0];
        let (first, second) = probe_values::pair::<i32>(words[1], words[2])?;
        let length: usize = words[3].parse()?;
        if words.len() != length + 4 {
            return Err("invalid input value count".into());
        }
        let values = parse_values(words[4..].iter().copied())?;
        let (code, out) = match op {
            "norm" => (0, vec![DNRM2(first, &values, second)?]),
            "rgen" if length == 22 => {
                let dtau = [values[1], values[2], values[3]];
                let at = vectors(&values, 4);
                let bg = vectors(&values, 13);
                let capacity = usize::try_from(first).unwrap_or(0);
                let mut r = vec![[0.0; 3]; capacity];
                let mut r2 = vec![0.0; capacity];
                match rgen(dtau, values[0], first, at, bg, &mut r, &mut r2) {
                    Ok(count) => (
                        i32::try_from(count)?,
                        r[..count]
                            .iter()
                            .copied()
                            .flatten()
                            .chain(r2[..count].iter().copied())
                            .collect(),
                    ),
                    Err(RgenError::Qe(error)) => {
                        writeln!(output, "{}", probe_values::error_record(error))?;
                        output.flush()?;
                        return Ok(());
                    }
                    Err(error) => return Err(error.into()),
                }
            }
            _ => return Err("unknown operation or wrong rgen input length".into()),
        };
        write!(output, "OK {code} {}", out.len())?;
        probe_values::write_line(output, out)?;
        output.flush()?;
        Ok(())
    })
}
