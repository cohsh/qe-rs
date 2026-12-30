//! One binary64 record covers the full, packed and band storage paths.
pub mod probe_values;

use probe_values::{fields, integer_fields, parse_values, word_record};
use qe_rs::blas::matrix::{DGEMM, DGEMV, DGER};
use qe_rs::blas::triangular::{DTRMM, DTRMV, DTRSM};
use qe_rs::blas::{
    DSBMV, DSPMV, DSPR, DSPR2, DSYMM, DSYMV, DSYR, DSYR2, DSYR2K, DSYRK, DTBMV, DTBSV, DTPMV,
    DTPSV, DTRSV,
};

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let words = fields::<60>(line).ok_or("expected a 60-word matrix record")?;
        let values = parse_values(words)?;
        let (controls, data) = values.split_at(10);
        let [m, n, k, side, uplo, ta, tb, diag, incx, incy] = integer_fields(controls)?;
        let [side, uplo, ta, tb, diag] = [side, uplo, ta, tb, diag].map(|flag| flag as u8);
        let (alpha, beta) = (data[0], data[1]);
        let (a, b) = (&data[2..14], &data[14..26]);
        let c: [f64; 12] = data[26..38].try_into()?;
        let x: [f64; 6] = data[38..44].try_into()?;
        let y: [f64; 6] = data[44..50].try_into()?;
        let mut full = [c; 9];
        let mut packed: [[f64; 7]; 2] = [c[..7].try_into()?; 2];
        let mut vectors = [x; 10];
        vectors[..4].fill(y);

        DGEMM(ta, tb, m, n, k, alpha, a, 4, b, 4, beta, &mut full[0], 4)?;
        DGER(m, n, alpha, &x, incx, &y, incy, &mut full[1], 4)?;
        DSYMM(side, uplo, m, n, alpha, a, 4, b, 4, beta, &mut full[2], 4)?;
        DSYRK(uplo, ta, n, k, alpha, a, 4, beta, &mut full[3], 4)?;
        DSYR2K(uplo, ta, n, k, alpha, a, 4, b, 4, beta, &mut full[4], 4)?;
        DSYR(uplo, n, alpha, &x, incx, &mut full[5], 4)?;
        DSYR2(uplo, n, alpha, &x, incx, &y, incy, &mut full[6], 4)?;
        for (matrix, operation) in full[7..].iter_mut().zip([DTRMM, DTRSM]) {
            operation(side, uplo, ta, diag, m, n, alpha, a, 4, matrix, 4)?;
        }
        DSPR(uplo, n, alpha, &x, incx, &mut packed[0])?;
        DSPR2(uplo, n, alpha, &x, incx, &y, incy, &mut packed[1])?;
        DGEMV(ta, m, n, alpha, a, 4, &x, incx, beta, &mut vectors[0], incy)?;
        DSYMV(uplo, n, alpha, a, 4, &x, incx, beta, &mut vectors[1], incy)?;
        DSPMV(uplo, n, alpha, a, &x, incx, beta, &mut vectors[2], incy)?;
        DSBMV(
            uplo,
            n,
            k,
            alpha,
            a,
            4,
            &x,
            incx,
            beta,
            &mut vectors[3],
            incy,
        )?;
        for i in 0..2 {
            [DTRMV, DTRSV][i](uplo, ta, diag, n, a, 4, &mut vectors[4 + i], incx)?;
            [DTPMV, DTPSV][i](uplo, ta, diag, n, a, &mut vectors[6 + i], incx)?;
            [DTBMV, DTBSV][i](uplo, ta, diag, n, k, a, 4, &mut vectors[8 + i], incx)?;
        }

        let matrices = full
            .into_iter()
            .flatten()
            .chain(packed.into_iter().flatten());
        word_record(output, matrices.chain(vectors.into_iter().flatten()))?;
        Ok(())
    })
}
