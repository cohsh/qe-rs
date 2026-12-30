//! QE 7.6 GWW/util/memory_pw4gww.f90.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use crate::fortran::stream::{self, Result};
use std::io::{BufRead, Write};

/// Memory estimate for PW4GWW. Preserve the separate integer division in
/// the fifth contribution, and the final division in double precision.
pub fn memory_pw4gww(input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    let mut ask = |message: &[u8]| -> Result<i32> {
        stream::prompt(output, message)?;
        let [value] = stream::integers(input)?;
        Ok(value)
    };
    let numpw = ask(b" NUMPW:\n")?;
    let numt = ask(b" NUMT:\n")?;
    let nsetpola = ask(b" N_SET_POLA:\n")? as f32;
    let nsteps = ask(b" NSTEPS_LANCZOS_POLA:\n")? as f32;
    let nproc = ask(b" N MPI TASKS:\n")?;
    let term = 8_i32
        .checked_mul(numpw)
        .and_then(|n| n.checked_mul(numt))
        .and_then(|n| n.checked_div(nproc))
        .ok_or("invalid integer memory contribution")?;
    let (numpw, numt, nproc) = (numpw as f32, numt as f32, nproc as f32);
    let mut mem = 4. * numpw * numt * nsetpola;
    mem = mem + 8. * numpw * numt + 8. * numpw * nsteps * nsetpola * numt / nproc;
    mem += 8. * numpw * numpw;
    mem += 4. * numt * numt / nproc;
    mem += term as f32;
    mem += 8. * 2. * numpw * numpw;
    mem = (f64::from(mem) / 1024_f64.powi(2)) as f32;
    write!(output, " Required memory(MB): ")?;
    stream::list_real(output, f64::from(mem), true)?;
    writeln!(output)?;
    Ok(())
}
