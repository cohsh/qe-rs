//! Native QR-family operations crossing the 128-reflector threshold.
pub mod paired_probe;
pub mod probe_values;
pub mod reflector_case;
mod unitary_case;

fn main() -> probe_values::ProbeResult {
    paired_probe::variable::<6>(|[form, nq, k, side, trans, width], v, result| {
        if nq != 129
            || k != nq
            || width != 3
            || ![i32::from(b'L'), i32::from(b'R')].contains(&side)
            || !matches!(trans, 0 | 1)
        {
            return Err("invalid block crossover controls".into());
        }
        let dims = reflector_case::Shape::with_width(form, nq, k, side, width, nq)?;
        unitary_case::observe(dims, [nq, k, trans, width], v, result, true)
    })
}
