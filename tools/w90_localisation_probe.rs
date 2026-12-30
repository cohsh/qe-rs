//! Two-band localisation from independent nearest-neighbour overlaps.
pub mod probe_values;
mod wannier_input;
use probe_values::{complex_words, word_record};

fn main() -> probe_values::ProbeResult {
    wannier_input::run(|_, result, out| {
        let last = result.history.last().ok_or("missing moments")?;
        let spread = &last.wann_spread;
        let mut words = vec![
            (result.history.len() - 1) as f64,
            f64::from(u8::from(result.converged)),
            spread.om_tot,
            spread.om_i,
            spread.om_d + spread.om_od,
        ];
        words.extend(last.wannier_centres.iter().flatten().copied());
        words.extend(&last.wannier_spreads);
        for m in result.gauge.u_matrix.iter().chain(&result.gauge.m_matrix) {
            words.extend(complex_words(m.as_defined_slice()?));
        }
        word_record(out, words)?;
        Ok(())
    })
}
