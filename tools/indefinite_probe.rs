//! Observe full and packed symmetric and Hermitian systems in both precisions.
pub mod paired_probe;
pub mod probe_values;
use paired_probe::{Native, compare};
use qe_rs::lapack::indefinite::*;

fn main() -> probe_values::ProbeResult {
    compare::<133, 3>(|[n, nrhs, part], v, out| {
        let u = part as u8;
        macro_rules! run {
            ($t:ty,[$tf2:ident,$trf:ident,$tri:ident,$trs:ident],[$pf:ident,$pi:ident,$ps:ident,$sv:ident]) => {{
                let mut a = [<$t>::read::<30>(v); 3];
                let mut ap = [<$t>::read::<17>(&v[60..]); 3];
                let mut b = [<$t>::read::<18>(&v[94..]); 3];
                let mut work = [[<$t>::read::<1>(&[-11., 0.])[0]; 6]; 4];
                let mut ipiv = [[-13; 6]; 4];
                let mut info = [-12; 9];
                info[0] = $trf(u, n, &mut a[1], 6, &mut ipiv[1], &mut work[0], -1)?;
                info[1] = $tf2(u, n, &mut a[0], 6, &mut ipiv[0])?;
                info[2] = $trf(u, n, &mut a[1], 6, &mut ipiv[1], &mut work[1], 1)?;
                a[2] = a[1];
                info[3] = $tri(u, n, &mut a[2], 6, &ipiv[1], &mut work[2])?;
                if info[2] == 0 {
                    info[4] = $trs(u, n, nrhs, &a[1], 6, &ipiv[1], &mut b[0], 6)?;
                }
                info[5] = $pf(u, n, &mut ap[0], &mut ipiv[2])?;
                ap[1] = ap[0];
                info[6] = $pi(u, n, &mut ap[1], &ipiv[2], &mut work[3])?;
                if info[5] == 0 {
                    info[7] = $ps(u, n, nrhs, &ap[0], &ipiv[2], &mut b[1], 6)?;
                }
                info[8] = $sv(u, n, nrhs, &mut ap[2], &mut ipiv[3], &mut b[2], 6)?;
                out.extend(
                    info.into_iter()
                        .chain(ipiv.into_iter().flatten())
                        .map(f64::from),
                );
                for values in [
                    a.as_flattened(),
                    ap.as_flattened(),
                    b.as_flattened(),
                    work.as_flattened(),
                ] {
                    <$t>::append(out, values);
                }
            }};
        }

        factor_families!(
            run,
            'S' => ([SSYTF2, SSYTRF, SSYTRI, SSYTRS],
                [SSPTRF, SSPTRI, SSPTRS, SSPSV]
            ),
            'C' => ([CHETF2, CHETRF, CHETRI, CHETRS],
                [CHPTRF, CHPTRI, CHPTRS, CHPSV]
            ),
            'D' => ([DSYTF2, DSYTRF, DSYTRI, DSYTRS],
                [DSPTRF, DSPTRI, DSPTRS, DSPSV]
            ),
            'Z' => ([ZHETF2, ZHETRF, ZHETRI, ZHETRS],
                [ZHPTRF, ZHPTRI, ZHPTRS, ZHPSV]
            )
        );
        Ok(())
    })
}
