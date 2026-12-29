//! Separate-process CPU oracle interface, never used by calculations.
//! Each case has a mode/n/l/q_bits/length header followed by r, jl and output
//! bit-word lines. Modes 0/1/2 select sph_bes/sph_dbes/semifact.

use qe_rs::upf::spherical_bessel::{BesselError, semifact, sph_bes, sph_dbes};
use std::io::{self, BufRead, Write};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn read_values(
    lines: &mut impl Iterator<Item = Result<String, io::Error>>,
    count: usize,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let line = lines
        .next()
        .ok_or_else(|| invalid("missing array record"))??;
    let result: Vec<_> = line
        .split_whitespace()
        .map(|word| u64::from_str_radix(word, 16).map(f64::from_bits))
        .collect::<Result<_, _>>()?;
    if result.len() != count {
        return Err(invalid("array count mismatch").into());
    }
    Ok(result)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    while let Some(header) = lines.next() {
        let header = header?;
        let words: Vec<_> = header.split_whitespace().collect();
        if words.len() != 5 {
            return Err(invalid("expected mode n l q_bits length").into());
        }
        let mode: u8 = words[0].parse()?;
        let n: i32 = words[1].parse()?;
        let l: i32 = words[2].parse()?;
        let q = f64::from_bits(u64::from_str_radix(words[3], 16)?);
        let count: usize = words[4].parse()?;
        let r = read_values(&mut lines, count)?;
        let jl = read_values(&mut lines, count)?;
        let mut out = read_values(&mut lines, count)?;
        if mode == 2 {
            writeln!(stdout, "integer {}", semifact(n))?;
            continue;
        }
        let result = match mode {
            0 => sph_bes(n, &r, q, l, &mut out),
            1 => sph_dbes(n, &r, q, l, &jl, &mut out),
            _ => return Err(invalid("mode must be 0, 1 or 2").into()),
        };
        match result {
            Ok(()) => write!(stdout, "ok")?,
            Err(BesselError::Stop(reason)) => {
                writeln!(stdout, "stop|{reason:?}")?;
                continue;
            }
            Err(BesselError::Upf(error)) => {
                writeln!(
                    stdout,
                    "fatal|{}|{}|{}",
                    error.code, error.routine, error.message
                )?;
                continue;
            }
            Err(BesselError::Bounds { .. }) => {
                writeln!(stdout, "bounds")?;
                continue;
            }
        }
        for value in out {
            write!(stdout, " {:016x}", value.to_bits())?;
        }
        write!(stdout, " |")?;
        for radius in r.iter().take(usize::try_from(n).unwrap_or(0)) {
            let x = q * radius;
            for value in [
                x.sin(),
                x.cos(),
                x.powi(2),
                x.powi(3),
                x.powi(4),
                x.powi(5),
                x.powi(6),
            ] {
                write!(stdout, " {:016x}", value.to_bits())?;
            }
        }
        writeln!(stdout)?;
    }
    stdout.flush()?;
    Ok(())
}
