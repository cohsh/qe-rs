//! Compare all seven right-hand-side panels and both packed factorizations.
pub mod paired_probe;
pub mod probe_values;

use paired_probe::{Native, compare};
use qe_rs::fortran::Complex;
use qe_rs::lapack::triangle_solve::*;

fn main() -> probe_values::ProbeResult {
    compare::<101, 7>(|[n, nrhs, kd, uplo, trans, diag, mode], v, result| {
        let [uplo, trans, diag] = [uplo, trans, diag].map(|c| c as u8);
        macro_rules! run {
            ($t:ty,[$tr:ident,$tp:ident,$tb:ident],[$po:ident,$pp:ident,$pb:ident],[$factor:ident,$solve:ident]) => {{
                let a = <$t>::read::<20>(&v[0..]);
                let ap = <$t>::read::<12>(&v[40..]);
                let mut rhs = [<$t>::read::<15>(&v[64..]); 7];
                let mut factors = [ap; 2];
                let mut tri = a;
                let mut packed = ap;
                if mode == 1 {
                    tri.fill(<$t>::default());
                    packed.fill(<$t>::default());
                } else if mode == 2 {
                    for column in &mut factors {
                        column[2] = <$t>::read::<1>(&[-1., 0.])[0];
                    }
                }
                let info = [
                    $tr(uplo, trans, diag, n, nrhs, &tri, 5, &mut rhs[0], 5)?,
                    $tp(uplo, trans, diag, n, nrhs, &packed, &mut rhs[1], 5)?,
                    $tb(uplo, trans, diag, n, kd, nrhs, &tri, 5, &mut rhs[2], 5)?,
                    $po(uplo, n, nrhs, &a, 5, &mut rhs[3], 5)?,
                    $pp(uplo, n, nrhs, &ap, &mut rhs[4], 5)?,
                    $pb(uplo, n, kd, nrhs, &a, 5, &mut rhs[5], 5)?,
                    $factor(uplo, n, &mut factors[0])?,
                    $solve(uplo, n, nrhs, &mut factors[1], &mut rhs[6], 5)?,
                ];
                result.extend(info.map(f64::from));
                <$t>::append(result, rhs.as_flattened());
                <$t>::append(result, factors.as_flattened());
            }};
        }
        run!(
            f32,
            [STRTRS, STPTRS, STBTRS],
            [SPOTRS, SPPTRS, SPBTRS],
            [SPPTRF, SPPSV]
        );
        run!(
            Complex<f32>,
            [CTRTRS, CTPTRS, CTBTRS],
            [CPOTRS, CPPTRS, CPBTRS],
            [CPPTRF, CPPSV]
        );
        run!(
            f64,
            [DTRTRS, DTPTRS, DTBTRS],
            [DPOTRS, DPPTRS, DPBTRS],
            [DPPTRF, DPPSV]
        );
        run!(
            Complex<f64>,
            [ZTRTRS, ZTPTRS, ZTBTRS],
            [ZPOTRS, ZPPTRS, ZPBTRS],
            [ZPPTRF, ZPPSV]
        );
        Ok(())
    })
}
