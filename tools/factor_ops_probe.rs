//! Observe the two packed inverses, condition workspace and LU solution.
pub mod paired_probe;
pub mod probe_values;

use paired_probe::{Native, compare};
use probe_values::{ProbeReal, integer_fields};
use qe_rs::fortran::Complex;
use qe_rs::lapack::factor_ops::*;

fn main() -> probe_values::ProbeResult {
    compare::<126, 5>(|[n, nrhs, uplo, diag, trans], v, result| {
        let [uplo, diag, trans] = [uplo, diag, trans].map(|flag| flag as u8);
        let ipiv = integer_fields::<6>(&v[..6])?;
        macro_rules! observe {
            ($t:ty,$r:ty,$tp:ident,$pp:ident,$pt:ident,$get:ident) => {{
                let anorm = <$r>::from_input(v[6]);
                let d: [_; 6] = std::array::from_fn(|i| <$r>::from_input(v[7 + i]));
                let a = <$t>::read::<30>(&v[13..]);
                let mut tri: [_; 17] = a[..17].try_into()?;
                if d[0] == 0. {
                    tri[0] = <$t>::default();
                }
                let mut inv = tri;
                let e = <$t>::read::<6>(&v[73..]);
                let mut b = <$t>::read::<18>(&v[85..]);
                let (mut rcond, mut work) = (-19., [-17.; 6]);
                let info = [
                    $tp(uplo, diag, n, &mut tri)?,
                    $pp(uplo, n, &mut inv)?,
                    $pt(n, &d, &e, anorm, &mut rcond, &mut work)?,
                    $get(trans, n, nrhs, &a, 6, &ipiv, &mut b, 6)?,
                ];
                result.extend(info.map(f64::from));
                result.extend(std::iter::once(rcond).chain(work).map(f64::from));
                for storage in [&tri[..], &inv, &b] {
                    <$t>::append(result, storage);
                }
            }};
        }
        observe!(f32, f32, STPTRI, SPPTRI, SPTCON, SGETRS);
        observe!(Complex<f32>, f32, CTPTRI, CPPTRI, CPTCON, CGETRS);
        observe!(f64, f64, DTPTRI, DPPTRI, DPTCON, DGETRS);
        observe!(Complex<f64>, f64, ZTPTRI, ZPPTRI, ZPTCON, ZGETRS);
        Ok(())
    })
}
