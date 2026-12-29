//! Separate-process validation probe for real BLAS vector routines.

use qe_rs::blas::{DASUM, DAXPY, DCOPY, DDOT, DSCAL, DSWAP, IDAMAX};
use std::io::{self, BufRead, Write};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut lines = io::stdin().lock().lines();
    let mut output = io::BufWriter::new(io::stdout().lock());
    while let Some(line) = lines.next() {
        let line = line?;
        let header: Vec<_> = line.split_whitespace().collect();
        if header.len() != 7 {
            return Err(invalid("expected mode n incx incy nx ny alpha_bits").into());
        }
        let mode: i32 = header[0].parse()?;
        let n: i32 = header[1].parse()?;
        let incx: i32 = header[2].parse()?;
        let incy: i32 = header[3].parse()?;
        let nx: usize = header[4].parse()?;
        let ny: usize = header[5].parse()?;
        let a = f64::from_bits(u64::from_str_radix(header[6], 16)?);
        let mut read_array = |size| -> Result<Vec<f64>, Box<dyn std::error::Error>> {
            let words = lines.next().ok_or_else(|| invalid("missing vector"))??;
            let array: Vec<_> = words
                .split_whitespace()
                .map(|s| u64::from_str_radix(s, 16).map(f64::from_bits))
                .collect::<Result<_, _>>()?;
            if array.len() != size {
                return Err(invalid("vector length mismatch").into());
            }
            Ok(array)
        };
        let mut x = read_array(nx)?;
        let mut y = read_array(ny)?;
        let mut real = 0.0;
        let mut integer = 0;
        let result = match mode {
            0 => DASUM(n, &x, incx).map(|value| real = value),
            1 => DAXPY(n, a, &x, incx, &mut y, incy),
            2 => DCOPY(n, &x, incx, &mut y, incy),
            3 => DDOT(n, &x, incx, &y, incy).map(|value| real = value),
            4 => DSCAL(n, a, &mut x, incx),
            5 => DSWAP(n, &mut x, incx, &mut y, incy),
            6 => IDAMAX(n, &x, incx).map(|value| integer = value),
            _ => return Err(invalid("unknown mode").into()),
        };
        match result {
            Ok(()) => write!(output, "ok {:016x} {integer}", real.to_bits())?,
            Err(error) => {
                writeln!(output, "bounds {error}")?;
                continue;
            }
        }
        for value in x.iter().chain(&y) {
            write!(output, " {:016x}", value.to_bits())?;
        }
        writeln!(output)?;
    }
    output.flush()?;
    Ok(())
}
