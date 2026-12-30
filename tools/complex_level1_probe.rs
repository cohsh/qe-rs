//! All eleven complex Level 1 operations on one pair of padded input vectors.
pub mod probe_values;

use probe_values::{
    complex_pairs, complex_words, fields, integer_fields, parse_values, word_record,
};
use qe_rs::blas::{
    DCABS1, DZASUM, DZNRM2, IZAMAX, ZAXPY, ZCOPY, ZDOTC, ZDOTU, ZDSCAL, ZSCAL, ZSWAP,
};
use qe_rs::fortran::Complex64;
use std::cell::Cell;

type Storage = [Complex64; 12];

// The two end cells surround the ten possible active elements.
fn cells(values: &mut Storage) -> &[Cell<Complex64>] {
    Cell::from_mut(&mut values[1..11]).as_slice_of_cells()
}

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, out| {
        let v = parse_values(fields::<54>(line).ok_or("expected a 54-word vector input")?)?;
        let [n, incx, incy] = integer_fields(&v[..3])?;
        let da = Cell::new(v[3]);
        let z = complex_pairs::<f64>(&v[4..]);
        let za = Cell::new(z[0]);
        let mut x: Storage = z[1..13].try_into()?;
        let y: Storage = z[13..].try_into()?;

        let (zx, zy) = (&x[1..11], &y[1..11]);
        let reductions = [
            DCABS1(&zx[0]),
            DZASUM(n, zx, incx)?,
            f64::from(IZAMAX(n, zx, incx)?),
            DZNRM2(n, zx, incx)?,
        ];
        let dots = [ZDOTC(n, zx, incx, zy, incy)?, ZDOTU(n, zx, incx, zy, incy)?];
        let (mut copied, mut swap_x, mut swap_y) = (y, x, y);
        let (mut axpy, mut scaled, mut real_scaled) = (y, x, x);
        ZCOPY(n, cells(&mut x), incx, cells(&mut copied), incy)?;
        ZSWAP(n, cells(&mut swap_x), incx, cells(&mut swap_y), incy)?;
        ZAXPY(n, &za, cells(&mut x), incx, cells(&mut axpy), incy)?;
        ZSCAL(n, &za, cells(&mut scaled), incx)?;
        ZDSCAL(n, &da, cells(&mut real_scaled), incx)?;

        let buffers = [x, y, copied, swap_x, swap_y, axpy, scaled, real_scaled];
        word_record(
            out,
            reductions
                .into_iter()
                .chain(complex_words(&dots))
                .chain([da.get(), za.get().re, za.get().im])
                .chain(complex_words(buffers.as_flattened())),
        )?;
        Ok(())
    })
}
