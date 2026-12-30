//! Trial bands and phase-independent comparison inputs shared by PW probes.
use crate::probe_values::{self, complex_pairs, complex_words, parse_values, word_record};
use qe_rs::fortran::Complex64;
use qe_rs::pw::electrons::{CubicCell, ElectronicState, Result, StationaryIons};
use std::path::Path;

pub fn run(
    mut solve: impl FnMut(
        &StationaryIons,
        Vec<Complex64>,
        f64,
        &mut Vec<f64>,
    ) -> Result<ElectronicState>,
) -> probe_values::ProbeResult {
    let input = std::env::var_os("QE_RS_PROJECTOR_INPUT").ok_or("missing projector input")?;
    probe_values::records(|line, _, out| {
        let v = parse_values(line.split_whitespace())?;
        let (head, bands) = v.split_at_checked(7).ok_or("missing electronic controls")?;
        let ions = CubicCell {
            xk: head[..3].try_into()?,
            tau: head[3..6].try_into()?,
            ..CubicCell::diagnostic()
        }
        .prepare(Path::new(&input))?;
        let n = ions.basis.npwx() as usize;
        if bands.len() != 2 * n * 4 {
            return Err("wrong number of starting vectors".into());
        }
        let psi = complex_pairs::<f64>(bands);
        let mut words = Vec::new();
        let state = solve(&ions, psi, head[6], &mut words)?;
        if state.spsi != state.evc {
            return Err("NC overlap changed a column".into());
        }
        words.extend(&state.solver.e);
        words.extend(&state.wg);
        words.extend([state.ef, state.eband, state.charge]);
        words.extend(&state.rho.of_r);
        words.extend(complex_words(&state.rho.of_g));
        words.extend(complex_words(&state.evc));
        words.extend(complex_words(&state.hpsi));
        word_record(out, words)?;
        Ok(())
    })
}
