//! Separate-process CPU oracle interface, never used by calculations.
//! Each case has a mode/n/l/q_bits/length header followed by r, jl and output
//! bit-word lines. Modes 0/1/2 select sph_bes/sph_dbes/semifact.

pub mod probe_values;
use probe_values::{fields, invalid, parse_word, read_record};
use qe_rs::upf::spherical_bessel::{BesselError, semifact, sph_bes, sph_dbes};
use std::io::Write;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|header, lines, stdout| {
        let words =
            fields::<5>(header).ok_or_else(|| invalid("expected mode n l q_bits length"))?;
        let mode: u8 = words[0].parse()?;
        let (n, l) = probe_values::pair::<i32>(words[1], words[2])?;
        let q = parse_word(words[3])?;
        let count: usize = words[4].parse()?;
        let mut read_array = || {
            read_record(
                lines,
                count,
                || invalid("missing array record").into(),
                || invalid("array count mismatch").into(),
            )
        };
        let r = read_array()?;
        let jl = read_array()?;
        let mut out = read_array()?;
        if mode == 2 {
            writeln!(stdout, "integer {}", semifact(n))?;
            return Ok(());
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
                return Ok(());
            }
            Err(BesselError::Upf(error)) => return probe_values::fatal(stdout, error),
            Err(BesselError::Bounds { .. }) => {
                writeln!(stdout, "bounds")?;
                return Ok(());
            }
        }
        probe_values::write_values(stdout, out)?;
        write!(stdout, " |")?;
        for radius in r.iter().take(usize::try_from(n).unwrap_or(0)) {
            let x = q * radius;
            probe_values::write_values(
                stdout,
                [
                    x.sin(),
                    x.cos(),
                    x.powi(2),
                    x.powi(3),
                    x.powi(4),
                    x.powi(5),
                    x.powi(6),
                ],
            )?;
        }
        writeln!(stdout)?;
        Ok(())
    })
}
