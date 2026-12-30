//! Observe workspace queries and all arrays of each generalized least-squares path.
pub mod paired_probe;
pub mod probe_values;

use paired_probe::{Native, compare};
use qe_rs::fortran::{Complex32, Complex64};
use qe_rs::lapack::generalized_qr::*;

fn main() -> probe_values::ProbeResult {
    compare::<155, 5>(|[n, m, p, s, r], v, result| {
        macro_rules! observe {
            ($t:ty,$qr:ident,$rq:ident,$glm:ident,$lse:ident) => {{
                let mut a = [<$t>::read::<30>(v); 4];
                let mut b = [<$t>::read::<30>(&v[60..]); 4];
                let mut d = [<$t>::read::<5>(&v[120..]), <$t>::read::<5>(&v[130..])];
                let mut c = <$t>::read::<5>(&v[140..]);
                let mark = |x| <$t>::read::<1>(&[x, 0.])[0];
                let (mut ta, mut tb) = ([[mark(-31.); 5]; 2], [[mark(-32.); 5]; 2]);
                let (mut x, mut y) = ([[mark(-33.); 5]; 2], [mark(-34.); 5]);
                let (mut work, mut query) = ([[mark(-35.); 20]; 4], [mark(-36.); 4]);
                let mut info = [0; 8];
                for step in 0..2 {
                    let length = if step == 0 { -1 } else { 20 };
                    let mut next: Vec<_> = if step == 0 {
                        query.chunks_mut(1).collect()
                    } else {
                        work.iter_mut().map(|v| &mut v[..]).collect()
                    };
                    let base = 4 * step;
                    info[base] = $qr(
                        n, m, p, &mut a[0], 6, &mut ta[0], &mut b[0], 6, &mut tb[0], next[0],
                        length,
                    )?;
                    info[base + 1] = $rq(
                        r, s, n, &mut a[1], 6, &mut ta[1], &mut b[1], 6, &mut tb[1], next[1],
                        length,
                    )?;
                    info[base + 2] = $glm(
                        n, m, p, &mut a[2], 6, &mut b[2], 6, &mut d[0], &mut x[0], &mut y, next[2],
                        length,
                    )?;
                    info[base + 3] = $lse(
                        s, n, r, &mut a[3], 6, &mut b[3], 6, &mut c, &mut d[1], &mut x[1], next[3],
                        length,
                    )?;
                }
                result.extend(info.map(f64::from));
                for array in [
                    a.as_flattened(),
                    b.as_flattened(),
                    ta.as_flattened(),
                    tb.as_flattened(),
                    d.as_flattened(),
                    x.as_flattened(),
                    &c,
                    &y,
                    work.as_flattened(),
                    &query,
                ] {
                    <$t>::append(result, array);
                }
            }};
        }
        observe!(f32, SGGQRF, SGGRQF, SGGGLM, SGGLSE);
        observe!(Complex32, CGGQRF, CGGRQF, CGGGLM, CGGLSE);
        observe!(f64, DGGQRF, DGGRQF, DGGGLM, DGGLSE);
        observe!(Complex64, ZGGQRF, ZGGRQF, ZGGGLM, ZGGLSE);
        Ok(())
    })
}
