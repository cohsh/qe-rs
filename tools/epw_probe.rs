//! Independent-process caller for serial EPW mixing and analytic continuation.
pub mod probe_values;

use probe_values::{complex_pairs, complex_words, fields, pair, read_values, word_record};
use qe_rs::epw::utilities::{mix_linear, mix_wrap, pade_coeff, pade_eval};
use qe_rs::fortran::FArray;
use std::io::Write;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|header, lines, output| {
        let [order, step] = fields::<2>(header).ok_or("expected order and iteration")?;
        let (n, iter) = pair::<i32>(order, step)?;
        let length = usize::try_from(n)?;
        let width = length
            .checked_mul(6)
            .and_then(|width| width.checked_add(4))
            .ok_or("invalid input width")?;
        let v = read_values(lines, width)?;
        let alphamix = v[0];
        let icoulomb = v[1] as i32;
        let w = complex_pairs(&v[2..4])[0];
        let array =
            |offset: usize| FArray::from_vec([length], [1], v[offset..offset + length].to_vec());
        let samples = |offset: usize| {
            FArray::from_vec(
                [length],
                [1],
                complex_pairs(&v[offset..offset + 2 * length]),
            )
        };
        let deltaout = array(4)?;
        let mut deltain = array(4 + length)?;
        let mut linear = deltain.clone();
        let z = samples(4 + 2 * length)?;
        let u = samples(4 + 4 * length)?;
        let mut a = FArray::uninitialized([length], [1])?;
        mix_linear(n, &deltaout, &mut linear, -alphamix)?;
        mix_wrap(n, &deltaout, &mut deltain, alphamix, iter, icoulomb)?;
        for warning in pade_coeff(n, &z, &u, &mut a)? {
            writeln!(output, "{}", warning.message)?;
        }
        let padapp = pade_eval(n, &z, &a, w)?;
        word_record(
            output,
            linear
                .as_defined_slice()?
                .iter()
                .chain(deltain.as_defined_slice()?)
                .copied()
                .chain(complex_words(a.as_defined_slice()?))
                .chain(complex_words(&[padapp])),
        )?;
        Ok(())
    })
}
