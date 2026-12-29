//! Standalone validation protocol, never used by production calculations.

#[path = "../../tools/probe_values.rs"]
pub mod probe_values;
use probe_values::read_record;
use qe_rs::upf::splinelib::{
    SplineError, dosplineint_1D, dosplineint_2D, spline, splint, splint_deriv, splint_eq,
};
use std::io::Write;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|header, lines, stdout| {
        let words = probe_values::fields::<10>(header).ok_or("expected OP and nine dimensions")?;
        let sizes: Result<Vec<usize>, _> = words[1..].iter().map(|word| word.parse()).collect();
        let sizes = sizes?;
        let mut values = |n| {
            read_record(
                lines,
                n,
                || "missing value record".into(),
                || "incorrect value count".into(),
            )
        };
        let scalars = values(4)?;
        let x = values(sizes[4])?;
        let y = values(sizes[5])?;
        let mut d2y = values(sizes[6])?;
        let queries = values(sizes[7])?;
        let mut output = values(sizes[8])?;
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
                probe_values::write_line(stdout, values)?;
            }
            Err(SplineError::Upf(error)) => probe_values::qe_error(stdout, error)?,
            Err(error @ SplineError::Bounds { .. }) => writeln!(stdout, "BOUNDS {error:?}")?,
            Err(error @ SplineError::UndefinedReferenceDomain { .. }) => {
                writeln!(stdout, "DOMAIN {error:?}")?
            }
        }
        Ok(())
    })
}
