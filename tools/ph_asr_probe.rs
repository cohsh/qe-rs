//! Compare matdyn force constants, charges and ordered nearest images.
pub mod probe_values;

use probe_values::{fields, integer_fields, parse_values, vectors, word_record};
use qe_rs::fortran::{FArray, FChar};
use qe_rs::ph::ifconstants::{IfConstants, ws_all};

fn load<const D: usize>(
    field: &mut Option<FArray<f64, D>>,
    values: &[f64],
) -> probe_values::ProbeResult {
    let array = field.as_mut().ok_or("missing cell field")?;
    if array.len() != values.len() {
        return Err("invalid cell extent".into());
    }
    for (index, &value) in values.iter().enumerate() {
        array.set_linear(index, value)?;
    }
    Ok(())
}

fn main() -> probe_values::ProbeResult {
    let choices = ["simple", "crystal", "one-dim", "zero-dim", "all"];
    probe_values::records(|line, _, output| {
        let words = fields::<256>(line).ok_or("expected a 256-word phonon cell")?;
        let v = parse_values(words)?;
        let [rule, direction, ibrav, huang] = integer_fields(&v[..4])?;
        let asr = FChar::from(*choices.get(rule as usize).ok_or("invalid sum rule")?);
        let mut mesh = [1; 3];
        *mesh
            .get_mut(direction as usize)
            .ok_or("invalid periodic direction")? = 3;
        let [nr1, nr2, nr3] = mesh;
        let r_ws = v[4..7].try_into()?;
        let at_blk = vectors(&v, 7);
        let mut cell = IfConstants::default();
        cell.allocate_cell(nr1, nr2, nr3, 2, 1)?;
        load(&mut cell.tau_blk, &v[16..22])?;
        load(&mut cell.zeu, &v[22..40])?;
        load(&mut cell.frc, &v[40..148])?;
        load(&mut cell.frc_lr, &v[148..])?;
        let report = cell.enforce(&asr, ibrav, &at_blk, huang != 0)?;
        if report.axis != (rule == 2).then_some(direction + 1)
            || report.huang_residuals.len() != if rule == 4 && huang != 0 { 15 } else { 0 }
        {
            return Err("unexpected constraint branch".into());
        }
        let mut tau = FArray::uninitialized([3, 48], [1; 2])?;
        let mut neq = 0;
        ws_all(&mut tau, &mut neq, nr1, nr2, nr3, &r_ws, &at_blk)?;
        let mut out = Vec::with_capacity(379);
        out.extend_from_slice(cell.frc.unwrap().as_defined_slice()?);
        out.extend_from_slice(cell.frc_lr.unwrap().as_defined_slice()?);
        out.extend_from_slice(cell.zeu.unwrap().as_defined_slice()?);
        out.push(f64::from(neq));
        for (i, &defined) in tau.defined().iter().enumerate() {
            let active = i < 3 * neq as usize;
            if active && !defined {
                return Err("undefined nearest image".into());
            }
            out.push(if active { tau.data()[i] } else { 0.0 });
        }
        word_record(output, out)?;
        Ok(())
    })
}
