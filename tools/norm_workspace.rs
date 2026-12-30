//! Observe the scalar and all initialized workspace entries together.
use crate::probe_values::ProbeReal;
use qe_rs::lapack::LapackError;

pub fn matrix<R: ProbeReal>(
    output: &mut Vec<f64>,
    invoke: impl FnOnce(&mut [R]) -> Result<R, LapackError>,
) -> Result<(), LapackError> {
    with_workspace::<4, R>(output, invoke)
}

pub fn with_workspace<const N: usize, R: ProbeReal>(
    output: &mut Vec<f64>,
    invoke: impl FnOnce(&mut [R]) -> Result<R, LapackError>,
) -> Result<(), LapackError> {
    let mut work: [R; N] = std::array::from_fn(|i| R::from_input(-((i + 1) as f64)));
    output.push(invoke(&mut work)?.into());
    output.extend(work.map(Into::<f64>::into));
    Ok(())
}
