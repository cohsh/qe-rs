//! All complex Level 1 operations on padded input vectors in both precisions.
pub mod probe_values;
use probe_values::{
    complex_pairs, complex_words, fields, integer_fields, parse_values, word_record,
};
use qe_rs::blas::*;
use qe_rs::fortran::Complex;
use std::cell::Cell;

fn cells<T>(values: &mut [Complex<T>; 12]) -> &[Cell<Complex<T>>] {
    Cell::from_mut(&mut values[1..11]).as_slice_of_cells()
}

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, out| {
        let values =
            parse_values(fields::<108>(line).ok_or("expected two 54-word vector inputs")?)?;
        let mut result = Vec::with_capacity(406);
        macro_rules! precision {
            ($r:ty,$v:expr,$abs1:ident,$asum:ident,$iamax:ident,$nrm2:ident,$dotc:ident,
             $dotu:ident,$copy:ident,$swap:ident,$axpy:ident,$scal:ident,$real_scale:ident) => {{
                let v = $v;
                let [n, incx, incy] = integer_fields(&v[..3])?;
                let da = Cell::new(v[3] as $r);
                let z = complex_pairs::<$r>(&v[4..]);
                let za = Cell::new(z[0]);
                let mut x: [Complex<$r>; 12] = z[1..13].try_into()?;
                let y: [Complex<$r>; 12] = z[13..].try_into()?;
                let (zx, zy) = (&x[1..11], &y[1..11]);
                result.extend([
                    f64::from($abs1(&zx[0])),
                    f64::from($asum(n, zx, incx)?),
                    f64::from($iamax(n, zx, incx)?),
                    f64::from($nrm2(n, zx, incx)?),
                ]);
                let dots = [$dotc(n, zx, incx, zy, incy)?, $dotu(n, zx, incx, zy, incy)?];
                result.extend(complex_words(&dots));
                let (mut copied, mut swap_x, mut swap_y) = (y, x, y);
                let (mut axpy, mut scaled, mut real_scaled) = (y, x, x);
                $copy(n, cells(&mut x), incx, cells(&mut copied), incy)?;
                $swap(n, cells(&mut swap_x), incx, cells(&mut swap_y), incy)?;
                $axpy(n, &za, cells(&mut x), incx, cells(&mut axpy), incy)?;
                $scal(n, &za, cells(&mut scaled), incx)?;
                $real_scale(n, &da, cells(&mut real_scaled), incx)?;
                let buffers = [x, y, copied, swap_x, swap_y, axpy, scaled, real_scaled];
                result.extend([da.get(), za.get().re, za.get().im].map(f64::from));
                result.extend(complex_words(buffers.as_flattened()));
            }};
        }
        precision!(
            f32,
            &values[..54],
            SCABS1,
            SCASUM,
            ICAMAX,
            SCNRM2,
            CDOTC,
            CDOTU,
            CCOPY,
            CSWAP,
            CAXPY,
            CSCAL,
            CSSCAL
        );
        precision!(
            f64,
            &values[54..],
            DCABS1,
            DZASUM,
            IZAMAX,
            DZNRM2,
            ZDOTC,
            ZDOTU,
            ZCOPY,
            ZSWAP,
            ZAXPY,
            ZSCAL,
            ZDSCAL
        );
        word_record(out, result)?;
        Ok(())
    })
}
