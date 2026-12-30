//! Check the recorded-factor and direct tridiagonal paths independently.
pub mod paired_probe;
pub mod probe_values;

use paired_probe::{Native, compare};
use probe_values::ProbeReal;
use qe_rs::fortran::Complex;
use qe_rs::lapack::tridiagonal::*;

fn main() -> probe_values::ProbeResult {
    compare::<113, 3>(|[n, nrhs, itrans], v, result| {
        let trans = b"NTC"[itrans as usize];
        macro_rules! observe {
            ($t:ty,$r:ty,$product:ident,$factor:ident,$solve:ident,$unblocked:ident,$direct:ident) => {{
                let alpha = <$r>::from_input(v[0]);
                let beta = <$r>::from_input(v[1]);
                let mut dl = <$t>::read::<6>(&v[2..]);
                let mut d = <$t>::read::<6>(&v[14..]);
                let mut du = <$t>::read::<6>(&v[26..]);
                let mut du2 = [<$t>::read::<1>(&[-14., 0.])[0]; 6];
                let (mut l0, mut d0, mut u0) = (dl, d, du);
                let mut ipiv = [-15; 6];
                let x = <$t>::read::<18>(&v[38..]);
                let mut b = [<$t>::read::<18>(&v[74..]); 4];
                $product(
                    trans, n, nrhs, alpha, &dl, &d, &du, &x, 6, beta, &mut b[0], 6,
                )?;
                let mut info = [-16; 3];
                info[0] = $factor(n, &mut dl, &mut d, &mut du, &mut du2, &mut ipiv)?;
                if info[0] == 0 {
                    info[1] = $solve(trans, n, nrhs, &dl, &d, &du, &du2, &ipiv, &mut b[1], 6)?;
                    $unblocked(itrans, n, nrhs, &dl, &d, &du, &du2, &ipiv, &mut b[2], 6)?;
                }
                info[2] = $direct(n, nrhs, &mut l0, &mut d0, &mut u0, &mut b[3], 6)?;
                result.extend(info.into_iter().chain(ipiv).map(f64::from));
                for values in [&dl, &d, &du, &du2, &l0, &d0, &u0] {
                    <$t>::append(result, values);
                }
                <$t>::append(result, b.as_flattened());
            }};
        }
        observe!(f32, f32, SLAGTM, SGTTRF, SGTTRS, SGTTS2, SGTSV);
        observe!(Complex<f32>, f32, CLAGTM, CGTTRF, CGTTRS, CGTTS2, CGTSV);
        observe!(f64, f64, DLAGTM, DGTTRF, DGTTRS, DGTTS2, DGTSV);
        observe!(Complex<f64>, f64, ZLAGTM, ZGTTRF, ZGTTRS, ZGTTS2, ZGTSV);
        Ok(())
    })
}
