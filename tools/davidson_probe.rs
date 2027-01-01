//! Independent CPU Davidson driver with a supplied dense Hermitian operator.
pub mod probe_values;

use probe_values::{
    complex_pairs, complex_words, fields, integer_fields, parse_values, word_record,
};
use qe_rs::blas::ZGEMM;
use qe_rs::fortran::Complex64;
use qe_rs::pw::{
    PwKernelError,
    davidson::{cegterg, g_psi},
};

const NPW: usize = 12;
const NPWX: usize = 14;
const NVEC: usize = 2;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let values = parse_values(fields::<360>(line).ok_or("invalid Davidson case")?)?;
        let [nvecx, lrot, second] = integer_fields(&values[..3])?;
        let ethr = values[3];
        let h_diag = &values[4..16];
        let h = complex_pairs(&values[16..304]);
        let mut evc = complex_pairs(&values[304..]);
        let mut preconditioned = evc.clone();
        let s_diag = [1.; NPW];
        g_psi(
            NPWX,
            NPW,
            NVEC,
            &mut preconditioned,
            &[-0.25, 1.],
            h_diag,
            &s_diag,
        )?;
        let action = |lda: usize, m: usize, psi: &[Complex64], hpsi: &mut [Complex64]| {
            hpsi.fill(Complex64::default());
            let n = NPW as i32;
            ZGEMM(
                b'N',
                b'N',
                n,
                m as i32,
                n,
                Complex64::from_real(1.),
                &h,
                n,
                psi,
                lda as i32,
                Complex64::default(),
                hpsi,
                lda as i32,
            )
            .map_err(|_| PwKernelError::UnsupportedWaveGrid)
        };
        let result = cegterg(
            |lda, m, psi, hpsi, _| action(lda, m, psi, hpsi),
            false,
            NPW,
            NPWX,
            NVEC,
            nvecx.try_into()?,
            &mut evc,
            ethr,
            &[1, second],
            lrot != 0,
            h_diag,
            &s_diag,
        )?;
        let mut acted = vec![Complex64::default(); evc.len()];
        action(NPWX, NVEC, &evc, &mut acted)?;
        let counts = [result.dav_iter, result.nhpsi, result.notcnv].map(|n| n as f64);
        word_record(
            output,
            counts
                .into_iter()
                .chain(result.e)
                .chain(complex_words(&evc))
                .chain(complex_words(&acted))
                .chain(complex_words(&preconditioned)),
        )?;
        Ok(())
    })
}
