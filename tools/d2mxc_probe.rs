//! Read one positive density per record and return the PHonon response.
pub mod probe_values;

use probe_values::{parse_word, word_record};
use qe_rs::ph::d2mxc;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        word_record(output, [d2mxc(parse_word(line)?)])?;
        Ok(())
    })
}
