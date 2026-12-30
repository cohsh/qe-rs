//! Observe complex single and double precision matrix updates and solves.
mod matrix_batch;
pub mod probe_values;

use matrix_batch::{Matrices, common_products};
use probe_values::{complex_pairs, complex_words};
use qe_rs::blas::*;
use qe_rs::fortran::Complex;

fn main() -> probe_values::ProbeResult {
    matrix_batch::compare(|controls, values, results| {
        let matrix_batch::Controls {
            dimensions: [m, n, k],
            flags: [side, uplo, _, _, _, th, ts],
            strides: [incx, incy],
        } = controls;
        macro_rules! precision {
            ($r:ty,[$hemm:ident,$symm:ident],[$her:ident,$her2:ident,$herk:ident,$her2k:ident],
             [$syrk:ident,$syr2k:ident],[$hpr:ident,$hpr2:ident],[$geru:ident,$gerc:ident],
              $family:tt $(,)?) => {{
                let mut data = Matrices::<Complex<$r>, 13>::new(&complex_pairs::<$r>(values))?;
                let (alpha, beta, a, b, x, y, full) = common_products!(controls, data, $family);
                for (matrix, update) in full[1..3].iter_mut().zip([$hemm, $symm]) {
                    update(side, uplo, m, n, alpha, a, 4, b, 4, beta, matrix, 4)?;
                }
                $her(uplo, n, alpha.re, x, incx, &mut full[3], 4)?;
                $her2(uplo, n, alpha, x, incx, y, incy, &mut full[4], 4)?;
                $herk(uplo, th, n, k, alpha.re, a, 4, beta.re, &mut full[5], 4)?;
                $her2k(uplo, th, n, k, alpha, a, 4, b, 4, beta.re, &mut full[6], 4)?;
                $syrk(uplo, ts, n, k, alpha, a, 4, beta, &mut full[7], 4)?;
                $syr2k(uplo, ts, n, k, alpha, a, 4, b, 4, beta, &mut full[8], 4)?;
                $hpr(uplo, n, alpha.re, x, incx, &mut data.packed[0])?;
                $hpr2(uplo, n, alpha, x, incx, y, incy, &mut data.packed[1])?;
                for (matrix, update) in full[9..11].iter_mut().zip([$geru, $gerc]) {
                    update(m, n, alpha, x, incx, y, incy, matrix, 4)?;
                }
                for storage in data.destinations() {
                    results.extend(complex_words(storage));
                }
            }};
        }
        precision!(
            f32,
            [CHEMM, CSYMM],
            [CHER, CHER2, CHERK, CHER2K],
            [CSYRK, CSYR2K],
            [CHPR, CHPR2],
            [CGERU, CGERC],
            'C'
        );
        precision!(
            f64,
            [ZHEMM, ZSYMM],
            [ZHER, ZHER2, ZHERK, ZHER2K],
            [ZSYRK, ZSYR2K],
            [ZHPR, ZHPR2],
            [ZGERU, ZGERC],
            'Z'
        );
        Ok(())
    })
}
