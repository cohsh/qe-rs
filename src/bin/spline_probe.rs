//! Standalone validation protocol, never used by production calculations.

use qe_rs::upf::splinelib::{
    SplineError, dosplineint_1D, dosplineint_2D, spline, splint, splint_deriv, splint_eq,
};
use std::io::{self, BufRead, Write};

fn values(
    lines: &mut impl Iterator<Item = io::Result<String>>,
    n: usize,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let line = lines.next().ok_or("missing value record")??;
    let values: Result<Vec<_>, _> = line
        .split_whitespace()
        .map(|word| u64::from_str_radix(word, 16).map(f64::from_bits))
        .collect();
    let values = values?;
    if values.len() != n {
        return Err("incorrect value count".into());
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
        if words.len() != 10 {
            return Err("expected OP and nine dimensions".into());
        }
        let sizes: Result<Vec<usize>, _> = words[1..].iter().map(|word| word.parse()).collect();
        let sizes = sizes?;
        let scalars = values(&mut lines, 4)?;
        let x = values(&mut lines, sizes[4])?;
        let y = values(&mut lines, sizes[5])?;
        let mut d2y = values(&mut lines, sizes[6])?;
        let queries = values(&mut lines, sizes[7])?;
        let mut output = values(&mut lines, sizes[8])?;
        let result = match words[0] {
            "S" => {
                spline(&x, &y, scalars[0], scalars[1], &mut d2y).map(|()| d2y[..y.len()].to_vec())
            }
            "I" => splint(&x, &y, &d2y, scalars[2]).map(|value| vec![value]),
            "D" => splint_deriv(&x, &y, &d2y, scalars[2]).map(|value| vec![value]),
            "E" => splint_eq(scalars[3], &y, &d2y, &queries, &mut output)
                .map(|()| output[..queries.len()].to_vec()),
            "1" => dosplineint_1D(&x, &y, &queries, &mut output).map(|()| output),
            "2" => dosplineint_2D(
                &x,
                &y,
                [sizes[0], sizes[1]],
                &queries,
                &mut output,
                [sizes[2], sizes[3]],
            )
            .map(|()| output[..sizes[2] * sizes[3]].to_vec()),
            _ => return Err("unknown spline operation".into()),
        };
        match result {
            Ok(values) => {
                write!(stdout, "OK {}", values.len())?;
                for value in values {
                    write!(stdout, " {:016x}", value.to_bits())?;
                }
                writeln!(stdout)?;
            }
            Err(SplineError::Upf(error)) => writeln!(
                stdout,
                "QE {} {} {}",
                error.routine, error.code, error.message
            )?,
            Err(error @ SplineError::Bounds { .. }) => writeln!(stdout, "BOUNDS {error:?}")?,
            Err(error @ SplineError::UndefinedReferenceDomain { .. }) => {
                writeln!(stdout, "DOMAIN {error:?}")?
            }
        }
    }
    stdout.flush()?;
    Ok(())
}
