//! Separate-process oracle interface for the CPU spherical-harmonics routine.
//!
//! Four lines per case: `lmax2 ng vectors_len norms_len out_len`, vector-major
//! hexadecimal f64 words, norm words, and initial column-major output words.

pub mod probe_values;
use probe_values::{fields, invalid, read_values};
use qe_rs::upf::spherical::{YlmError, ylmr2};
use std::io::Write;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|header, lines, stdout| {
        let words = fields::<5>(header)
            .ok_or_else(|| invalid("expected lmax2 ng vectors_len norms_len out_len"))?;
        let (lmax2, ng) = probe_values::pair::<i32>(words[0], words[1])?;
        let (nv, nn) = probe_values::pair::<usize>(words[2], words[3])?;
        let no: usize = words[4].parse()?;
        let flat = read_values(
            lines,
            nv.checked_mul(3)
                .ok_or_else(|| invalid("vector count overflow"))?,
        )?;
        let g: Vec<_> = flat.chunks_exact(3).map(|v| [v[0], v[1], v[2]]).collect();
        let gg = read_values(lines, nn)?;
        let mut out = read_values(lines, no)?;
        match ylmr2(lmax2, ng, &g, &gg, &mut out) {
            Ok(()) => write!(stdout, "ok")?,
            Err(YlmError::Upf(error)) => return probe_values::fatal(stdout, error),
            Err(YlmError::Bounds(_)) => write!(stdout, "bounds")?,
        }
        probe_values::write_line(stdout, out)?;
        Ok(())
    })
}
