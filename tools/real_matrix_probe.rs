//! Observe real single and double precision BLAS on one padded record.
mod matrix_batch;
pub mod probe_values;

use matrix_batch::{Matrices, common_products};
use qe_rs::blas::*;

fn main() -> probe_values::ProbeResult {
    matrix_batch::compare(|controls, values, results| {
        let [m, n, k] = controls.dimensions;
        let [side, uplo, ta, _, _, _, _] = controls.flags;
        let [incx, incy] = controls.strides;
        macro_rules! precision {
            ($r:ty,[$ger:ident,$symm:ident],[$syrk:ident,$syr2k:ident],
             [$syr:ident,$syr2:ident,$spr:ident,$spr2:ident], $family:tt $(,)?) => {{
                let real: Vec<_> = values.iter().step_by(2).map(|&x| x as $r).collect();
                let mut data = Matrices::<$r, 9>::new(&real)?;
                let (alpha, beta, a, b, x, y, full) = common_products!(controls, data, $family);
                $ger(m, n, alpha, x, incx, y, incy, &mut full[1], 4)?;
                $symm(side, uplo, m, n, alpha, a, 4, b, 4, beta, &mut full[2], 4)?;
                $syrk(uplo, ta, n, k, alpha, a, 4, beta, &mut full[3], 4)?;
                $syr2k(uplo, ta, n, k, alpha, a, 4, b, 4, beta, &mut full[4], 4)?;
                $syr(uplo, n, alpha, x, incx, &mut full[5], 4)?;
                $syr2(uplo, n, alpha, x, incx, y, incy, &mut full[6], 4)?;
                $spr(uplo, n, alpha, x, incx, &mut data.packed[0])?;
                $spr2(uplo, n, alpha, x, incx, y, incy, &mut data.packed[1])?;
                results.extend(
                    data.destinations()
                        .into_iter()
                        .flatten()
                        .copied()
                        .map(f64::from),
                );
            }};
        }
        precision!(
            f32,
            [SGER, SSYMM],
            [SSYRK, SSYR2K],
            [SSYR, SSYR2, SSPR, SSPR2],
            'S'
        );
        precision!(
            f64,
            [DGER, DSYMM],
            [DSYRK, DSYR2K],
            [DSYR, DSYR2, DSPR, DSPR2],
            'D'
        );
        Ok(())
    })
}
