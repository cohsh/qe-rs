//! Separate-process probe of QE occupations and PW, EPW and PHonon observables.
pub mod probe_values;

use probe_values::read_values;
use qe_rs::epw::utilities::{dos_ef_seq, fermi_dirac};
use qe_rs::fortran::FArray;
use qe_rs::ph;
use qe_rs::pw::gweights_only;
use qe_rs::smearing::{w0gauss, w1gauss, w2gauss, wgauss};

fn main() -> probe_values::ProbeResult {
    let isk = FArray::from_vec([2], [1], vec![1, 2])?;
    probe_values::records(|header, lines, out| {
        let (n, is) = header.split_once(' ').ok_or("missing spin label")?;
        let n = n.parse()?;
        let values = read_values(lines, 13)?;
        let x = values[0];
        let wk = FArray::from_vec([2], [1], values[3..5].to_vec())?;
        let et = FArray::from_vec([2, 2], [1, 1], values[5..9].to_vec())?;
        let mut wg = FArray::from_vec([2, 2], [1, 1], values[9..].to_vec())?;
        let mut demet = f64::NAN;
        gweights_only(
            2,
            &wk,
            is.parse()?,
            &isk,
            2,
            1.0,
            values[2],
            n,
            &et,
            values[1],
            &mut demet,
            &mut wg,
        )?;
        let scalars = [
            wgauss(x, n),
            w0gauss(x, n).map_err(|e| e.message)?,
            w1gauss(x, n),
            w2gauss(x, n).map_err(|e| e.message)?,
            demet,
        ];
        let epw_and_ph = [
            fermi_dirac(x, values[2]),
            fermi_dirac(x, 0.0),
            dos_ef_seq(n, values[2], values[1], &et, &wk, 2, 2)?,
            fermi_dirac(x, 1.0),
            ph::dos_ef(n, values[2], values[1], &et, &wk, 2, 2)?,
        ];
        probe_values::word_record(
            out,
            scalars
                .into_iter()
                .chain(wg.as_defined_slice()?.iter().copied())
                .chain(epw_and_ph),
        )?;
        Ok(())
    })
}
