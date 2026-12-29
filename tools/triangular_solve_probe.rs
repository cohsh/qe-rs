//! Separate-process validation caller for original-name Rust triangular solves.
//! All3816 integer/raw frames are checked before input floating conversion.
//! The solver supplies every result; no numerical answer or branch model exists.

pub mod blas_probe;
pub mod probe_values;
use blas_probe::emit;
use qe_rs::blas::{DTBSV, DTPSV, DTRSV};
use std::io::{self, Write};

const CASES: usize = 3816;
const MAX_INPUT: u64 = 2 * 1024 * 1024;

fn main() -> io::Result<()> {
    let cases = blas_probe::read_triangular("TRIANGULAR_SOLVE", CASES, MAX_INPUT, 1, 1)?;
    let mut output = io::BufWriter::new(io::stdout().lock());
    writeln!(output, "TRIANGULAR_SOLVE_RESULTS_V1 {CASES}")?;
    writeln!(
        output,
        "KIND {} {}",
        i32::BITS,
        std::mem::size_of::<f64>() * 8
    )?;
    eprintln!("PROFILE TRIANGULAR_SOLVE_V1 language=Rust FP_CONTROLS=unobserved_fresh_default");
    for case in cases {
        let [id, routine, up, trans, diag, n, k, lda, incx, _, _] = case.controls;
        let a: Vec<_> = case.a.into_iter().map(f64::from_bits).collect();
        let mut x: Vec<_> = case.x.into_iter().map(f64::from_bits).collect();
        let result = match routine {
            1 => DTRSV(
                up as u8,
                trans as u8,
                diag as u8,
                n,
                &a[2..],
                lda,
                &mut x[2..],
                incx,
            ),
            2 => DTPSV(
                up as u8,
                trans as u8,
                diag as u8,
                n,
                &a[2..],
                &mut x[2..],
                incx,
            ),
            3 => DTBSV(
                up as u8,
                trans as u8,
                diag as u8,
                n,
                k,
                &a[2..],
                lda,
                &mut x[2..],
                incx,
            ),
            _ => unreachable!("integer frame checked before input floating conversion"),
        };
        result.map_err(io::Error::other)?;
        write!(output, "CASE")?;
        for control in case.controls {
            write!(output, " {control}")?;
        }
        writeln!(output)?;
        emit(&mut output, "A", &a)?;
        emit(&mut output, "X", &x)?;
        writeln!(output, "END_CASE {id}")?;
    }
    writeln!(output, "END_RESULTS {CASES}")?;
    output.flush()
}
