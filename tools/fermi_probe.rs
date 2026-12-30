//! Compare the three PW occupation sums and both Fermi-energy weight paths.
pub mod probe_values;

use probe_values::{fields, pair, read_values, word_record};
use qe_rs::fortran::FArray;
use qe_rs::pw::{BandGrid, FermiWarning, gweights, gweights_mix, sumkg, sumkg1, sumkg2};
use std::io::Write;

fn main() -> probe_values::ProbeResult {
    let isk = FArray::from_vec([2], [1], vec![1, 2])?;
    probe_values::records(|header, lines, out| {
        let [order, spin] = fields::<2>(header).ok_or("expected smearing order and spin")?;
        let (n, is) = pair::<i32>(order, spin)?;
        let values = read_values(lines, 19)?;
        let [nelec, degauss, e, beta, ef_initial]: [f64; 5] = values[..5].try_into()?;
        let wk = FArray::from_vec([2], [1], values[5..7].to_vec())?;
        let et = FArray::from_vec([3, 2], [1, 1], values[7..13].to_vec())?;
        let mut wg = FArray::from_vec([3, 2], [1, 1], values[13..].to_vec())?;
        let bands = BandGrid {
            et: &et,
            nbnd: 3,
            nks: 2,
            wk: &wk,
            is,
            isk: &isk,
        };
        let mut result = Vec::with_capacity(19);
        for sum in [sumkg, sumkg1, sumkg2] {
            result.push(sum(&bands, degauss, n, e)?);
        }

        // Each call starts from the same bits, including the unselected spin.
        let mut wg_mix = wg.clone();
        let (mut ef, mut ef_mix) = (ef_initial, ef_initial);
        let (mut demet, mut demet_mix) = (f64::NAN, f64::NAN);
        let warnings = gweights(&bands, nelec, degauss, n, &mut ef, &mut demet, &mut wg)?;
        let mixed_warnings = gweights_mix(
            &bands,
            nelec,
            degauss,
            n,
            &mut ef_mix,
            &mut demet_mix,
            &mut wg_mix,
            beta,
        )?;
        for (call, events) in [warnings, mixed_warnings].into_iter().enumerate() {
            if call == 1 {
                writeln!(out, "mix")?;
            }
            for warning in events {
                let (is, kind) = match warning {
                    FermiWarning::BisectionLimit { is, .. } => (is, 1),
                    FermiWarning::NewtonLimit { is, .. } => (is, 2),
                    FermiWarning::RevertedToBisection { is } => (is, 3),
                };
                writeln!(out, "warning {is} {kind}")?;
            }
        }
        for (energy, correction, weights) in [(ef, demet, wg), (ef_mix, demet_mix, wg_mix)] {
            result.extend([energy, correction]);
            result.extend_from_slice(weights.as_defined_slice()?);
        }
        word_record(out, result)?;
        Ok(())
    })
}
