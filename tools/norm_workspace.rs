//! Observe the scalar and all four initialized workspace entries together.
use crate::probe_values::ProbeReal;
use qe_rs::lapack::LapackError;

pub fn matrix<R: ProbeReal>(
    output: &mut Vec<f64>,
    invoke: impl FnOnce(&mut [R]) -> Result<R, LapackError>,
) -> Result<(), LapackError> {
    let mut work = [-1.0, -2.0, -3.0, -4.0].map(R::from_input);
    output.push(invoke(&mut work)?.into());
    output.extend(work.map(Into::<f64>::into));
    Ok(())
}
