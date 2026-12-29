//! Independent-process quadrature interface; never a production calculation path.

pub mod probe_values;
use probe_values::{fields, invalid, read_record};
use qe_rs::upf::quadrature::{QuadratureError, herman_skillman_int, simpson, simpson_cp90};
use std::io::Write;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|header, lines, output| {
        let [op, mesh, n] = fields(header).ok_or_else(|| invalid("expected OP MESH N"))?;
        let mesh: i32 = mesh.parse()?;
        let n: usize = n.parse()?;
        let mut read_vector = |missing: &'static str| {
            read_record(
                lines,
                n,
                || missing.into(),
                || invalid("incorrect vector length").into(),
            )
        };
        let mut func = read_vector("missing func")?;
        let rab = read_vector("missing rab")?;
        let result = match op {
            "S" => simpson(mesh, &func, &rab),
            "C" => simpson_cp90(mesh, &func, &rab),
            "H" => herman_skillman_int(mesh, &mut func, &rab),
            _ => {
                return Err(invalid("unknown operation").into());
            }
        };
        match result {
            Ok(asum) => {
                write!(output, "OK {:016x} {n}", asum.to_bits())?;
                probe_values::write_line(output, func)?;
            }
            Err(QuadratureError::Qe(error)) => probe_values::qe_error(output, error)?,
            Err(error) => writeln!(output, "BOUNDS {error:?}")?,
        }
        Ok(())
    })
}
