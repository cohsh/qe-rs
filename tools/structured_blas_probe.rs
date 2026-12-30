//! Independent-process caller for double complex matrix and rank updates.
pub mod probe_values;

use probe_values::{
    complex_pairs, complex_words, fields, integer_fields, parse_values, word_record,
};
use qe_rs::blas::{ZGEMM, ZHEMM, ZHER, ZHER2, ZHER2K, ZHERK, ZHPR, ZHPR2, ZSYMM, ZSYR2K, ZSYRK};
use qe_rs::fortran::Complex64;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let v = parse_values(fields::<111>(line).ok_or("expected a 111-word update record")?)?;
        let [m, n, k, side, uplo, ta, tb, th, ts, incx, incy] = integer_fields(&v[..11])?;
        let [side, uplo, ta, tb, th, ts] = [side, uplo, ta, tb, th, ts].map(|flag| flag as u8);
        let values = complex_pairs::<f64>(&v[11..]);
        let (alpha, beta) = (values[0], values[1]);
        let (a, b) = (&values[2..14], &values[14..26]);
        let c: [Complex64; 12] = values[26..38].try_into()?;
        let (x, y) = (&values[38..44], &values[44..50]);
        let mut full = [c; 9];
        let mut packed: [[Complex64; 7]; 2] = [c[..7].try_into()?; 2];

        ZGEMM(ta, tb, m, n, k, alpha, a, 4, b, 4, beta, &mut full[0], 4)?;
        for (matrix, update) in full[1..3].iter_mut().zip([ZHEMM, ZSYMM]) {
            update(side, uplo, m, n, alpha, a, 4, b, 4, beta, matrix, 4)?;
        }
        ZHER(uplo, n, alpha.re, x, incx, &mut full[3], 4)?;
        ZHER2(uplo, n, alpha, x, incx, y, incy, &mut full[4], 4)?;
        ZHERK(uplo, th, n, k, alpha.re, a, 4, beta.re, &mut full[5], 4)?;
        ZHER2K(uplo, th, n, k, alpha, a, 4, b, 4, beta.re, &mut full[6], 4)?;
        ZSYRK(uplo, ts, n, k, alpha, a, 4, beta, &mut full[7], 4)?;
        ZSYR2K(uplo, ts, n, k, alpha, a, 4, b, 4, beta, &mut full[8], 4)?;
        ZHPR(uplo, n, alpha.re, x, incx, &mut packed[0])?;
        ZHPR2(uplo, n, alpha, x, incx, y, incy, &mut packed[1])?;

        word_record(
            output,
            complex_words(full.as_flattened()).chain(complex_words(packed.as_flattened())),
        )?;
        Ok(())
    })
}
