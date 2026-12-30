//! Exercise both integer-occupation driver entries with the same initial energies.
pub mod probe_values;

use probe_values::{fields, pair, read_values, word_record};
use qe_rs::fortran::FArray;
use qe_rs::pw::{BandGrid, IntegerWeights};

fn main() -> probe_values::ProbeResult {
    let isk = FArray::from_vec([4], [1], vec![1, 2, 1, 2])?;
    probe_values::records(|header, lines, out| {
        let [nc, split] = fields::<2>(header).ok_or("expected two integer occupation switches")?;
        let (nc, split) = pair::<i32>(nc, split)?;
        if !matches!(nc, 0 | 1) || !matches!(split, 0 | 1) {
            return Err("invalid occupation switches".into());
        }
        let values = read_values(lines, 23)?;
        let wk = FArray::from_vec([4], [0], values[3..7].to_vec())?;
        let et = FArray::from_vec([3, 4], [-2, 3], values[7..19].to_vec())?;
        let bands = BandGrid {
            et: &et,
            nbnd: 3,
            nks: 4,
            wk: &wk,
            is: 0,
            isk: &isk,
        };
        let initial = IntegerWeights {
            noncolin: nc == 1,
            nelec: values[0],
            two_fermi_energies: (split == 1).then_some((values[1], values[2])),
            ef: values[19],
            ef_up: values[20],
            ef_dw: values[21],
            demet: values[22],
        };
        let mut result = Vec::with_capacity(32);
        for update in [IntegerWeights::weights, IntegerWeights::weights_only] {
            let mut state = initial;
            let mut wg = FArray::uninitialized([3, 4], [1, -1])?;
            update(&mut state, &bands, &mut wg)?;
            result.extend([state.ef, state.ef_up, state.ef_dw, state.demet]);
            result.extend_from_slice(wg.as_defined_slice()?);
        }
        word_record(out, result)?;
        Ok(())
    })
}
