//! Compare refined columns and the stored estimates of all five layouts.
pub mod paired_probe;
pub mod probe_values;
use paired_probe::{Native, append_estimates, compare};
use qe_rs::fortran::Complex;
use qe_rs::lapack::general_refine::*;

fn main() -> probe_values::ProbeResult {
    compare::<308, 8>(|[n, nrhs, kl, ku, kd, u, t, d], v, result| {
        let [u, t, d] = [u, t, d].map(|c| c as u8);
        let ipiv = [1, 2, 3, 4];
        macro_rules! run {
            ($t:ty,$r:ty,$size:literal,$guard:expr,[$ge:ident,$gb:ident],[$tr:ident,$tp:ident,$tb:ident]) => {{
                let values = <$t>::read::<150>(v);
                let (a, af, ab, afb) = (
                    &values[..20],
                    &values[20..40],
                    &values[40..60],
                    &values[60..88],
                );
                let (ap, atb, b) = (&values[88..100], &values[100..120], &values[120..135]);
                let mut x: [[_; 15]; 3] = [values[135..].try_into()?; 3];
                let mut w = [[<$t>::read::<1>(&[-14., 0.])[0]; $size]; 5];
                let mut aux = [[$guard; 5]; 5];
                let (mut f, mut e) = ([[-11.; 4]; 5], [[-12.; 4]; 5]);
                let info = [
                    $ge(
                        t,
                        n,
                        nrhs,
                        a,
                        5,
                        af,
                        5,
                        &ipiv,
                        b,
                        5,
                        &mut x[0],
                        5,
                        &mut f[0],
                        &mut e[0],
                        &mut w[0],
                        &mut aux[0],
                    )?,
                    $gb(
                        t,
                        n,
                        kl,
                        ku,
                        nrhs,
                        ab,
                        5,
                        afb,
                        7,
                        &ipiv,
                        b,
                        5,
                        &mut x[1],
                        5,
                        &mut f[1],
                        &mut e[1],
                        &mut w[1],
                        &mut aux[1],
                    )?,
                    $tr(
                        u,
                        t,
                        d,
                        n,
                        nrhs,
                        a,
                        5,
                        b,
                        5,
                        &x[2],
                        5,
                        &mut f[2],
                        &mut e[2],
                        &mut w[2],
                        &mut aux[2],
                    )?,
                    $tp(
                        u,
                        t,
                        d,
                        n,
                        nrhs,
                        ap,
                        b,
                        5,
                        &x[2],
                        5,
                        &mut f[3],
                        &mut e[3],
                        &mut w[3],
                        &mut aux[3],
                    )?,
                    $tb(
                        u,
                        t,
                        d,
                        n,
                        kd,
                        nrhs,
                        atb,
                        5,
                        b,
                        5,
                        &x[2],
                        5,
                        &mut f[4],
                        &mut e[4],
                        &mut w[4],
                        &mut aux[4],
                    )?,
                ];
                result.extend(info.map(f64::from));
                append_estimates::<$r, _>(
                    result,
                    &[],
                    f.as_flattened(),
                    e.as_flattened(),
                    aux.as_flattened(),
                );
                <$t>::append(result, x.as_flattened());
                <$t>::append(result, w.as_flattened());
            }};
        }
        run!(
            f32,
            f32,
            13,
            -13,
            [SGERFS, SGBRFS],
            [STRRFS, STPRFS, STBRFS]
        );
        run!(
            Complex<f32>,
            f32,
            9,
            -13.,
            [CGERFS, CGBRFS],
            [CTRRFS, CTPRFS, CTBRFS]
        );
        run!(
            f64,
            f64,
            13,
            -13,
            [DGERFS, DGBRFS],
            [DTRRFS, DTPRFS, DTBRFS]
        );
        run!(
            Complex<f64>,
            f64,
            9,
            -13.,
            [ZGERFS, ZGBRFS],
            [ZTRRFS, ZTPRFS, ZTBRFS]
        );
        Ok(())
    })
}
