//! Separate-process validation probe for real BLAS vector routines.

pub mod probe_values;
use probe_values::{fields, invalid, pair, parse_word, read_record};
use qe_rs::blas::{DASUM, DAXPY, DCOPY, DDOT, DSCAL, DSWAP, IDAMAX};
use std::io::Write;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, lines, output| {
        let header = fields::<7>(line)
            .ok_or_else(|| invalid("expected mode n incx incy nx ny alpha_bits"))?;
        let (mode, n) = pair::<i32>(header[0], header[1])?;
        let (incx, incy, nx, ny) = probe_values::controls_and_sizes(&header[2..6])?;
        let a = parse_word(header[6])?;
        let mut read_array = |size| {
            read_record(
                lines,
                size,
                || invalid("missing vector").into(),
                || invalid("vector length mismatch").into(),
            )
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
                return Ok(());
            }
        }
        probe_values::write_line(output, x.into_iter().chain(y))?;
        Ok(())
    })
}
