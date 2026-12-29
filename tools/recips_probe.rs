//! Separate-process validation interface. Never used by production calculations.

pub mod probe_values;
use probe_values::{fields, invalid, parse_values};
use qe_rs::lattice::recips;

fn main() -> probe_values::ProbeResult {
    let mut line_number = 0usize;
    probe_values::records(|line, _, stdout| {
        line_number += 1;
        let words = fields::<9>(line).ok_or_else(|| {
            invalid(&format!(
                "line {line_number}: expected nine hexadecimal f64 words"
            ))
        })?;
        let [a1, a2, a3] = probe_values::vectors(&parse_values(words)?, 0);
        let b = recips(a1, a2, a3);
        probe_values::word_record(stdout, b.into_iter().flatten())?;
        Ok(())
    })
}
