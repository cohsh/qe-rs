//! Independent-process quadrature interface; never a production calculation path.

use qe_rs::upf::quadrature::{QuadratureError, herman_skillman_int, simpson, simpson_cp90};
use std::io::{self, BufRead, Write};

fn parse_values(line: &str, n: usize) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let values: Result<Vec<_>, _> = line
        .split_whitespace()
        .map(|word| u64::from_str_radix(word, 16).map(f64::from_bits))
        .collect();
    let values = values?;
    if values.len() != n {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "incorrect vector length").into());
    }
    Ok(values)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut output = io::BufWriter::new(io::stdout().lock());
    while let Some(header) = lines.next() {
        let header = header?;
        let words: Vec<_> = header.split_whitespace().collect();
        if words.len() != 3 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "expected OP MESH N").into());
        }
        let mesh: i32 = words[1].parse()?;
        let n: usize = words[2].parse()?;
        let mut func = parse_values(&lines.next().ok_or("missing func")??, n)?;
        let rab = parse_values(&lines.next().ok_or("missing rab")??, n)?;
        let result = match words[0] {
            "S" => simpson(mesh, &func, &rab),
            "C" => simpson_cp90(mesh, &func, &rab),
            "H" => herman_skillman_int(mesh, &mut func, &rab),
            _ => {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "unknown operation").into());
            }
        };
        match result {
            Ok(asum) => {
                write!(output, "OK {:016x} {n}", asum.to_bits())?;
                for value in func {
                    write!(output, " {:016x}", value.to_bits())?;
                }
                writeln!(output)?;
            }
            Err(QuadratureError::Qe(error)) => writeln!(
                output,
                "QE {} {} {}",
                error.routine, error.code, error.message
            )?,
            Err(error) => writeln!(output, "BOUNDS {error:?}")?,
        }
    }
    output.flush()?;
    Ok(())
}
