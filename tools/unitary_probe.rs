//! LAPACK workspace queries, block factors and both multiplication sides.
mod paired_probe;
pub mod probe_values;
mod reflector_case;
use paired_probe::Native;
use qe_rs::fortran::{Complex32, Complex64};
use qe_rs::lapack::{block_reflector::*, unitary::*};
use reflector_case::{Buffers, Shape};

fn main() -> probe_values::ProbeResult {
    reflector_case::run(|dims, [nq, k, trans, _], v, result| {
        let direct = if dims.which % 2 == 0 { b'F' } else { b'B' };
        let storev = if dims.which < 2 { b'C' } else { b'R' };
        let Shape {
            side,
            m,
            n,
            mc,
            nc,
            which,
        } = dims;
        macro_rules! observe {
            ($t:ty,$adj:literal,$larft:ident,$larfb:ident,$factor:expr,$generate:expr,$apply:expr) => {{
                let tr = if trans == 0 { b'n' } else { $adj };
                let Buffers {
                    mut a,
                    mut c,
                    mut tau,
                    mut w,
                } = Buffers::<$t, 3>::read(v);
                let mut trial = c;
                let mut t = [<$t>::read::<1>(&[-31., 0.])[0]; 30];
                let mut blockwork = [<$t>::read::<1>(&[-29., 0.])[0]; 30];
                let (factor, generate, apply) =
                    (($factor)[which], ($generate)[which], ($apply)[which]);
                let mut query = [<$t>::default(); 3];
                let mut info = [0; 6];
                info[0] = factor(m, n, &mut a, 6, &mut tau, &mut query, -1)?;
                info[1] = generate(m, n, k, &mut a, 6, &tau, &mut query[1..], -1)?;
                info[2] = apply(
                    side,
                    tr,
                    mc,
                    nc,
                    k,
                    &a,
                    6,
                    &tau,
                    &mut c,
                    6,
                    &mut query[2..],
                    -1,
                )?;
                info[3] = factor(m, n, &mut a, 6, &mut tau, &mut w[0], 6)?;
                let mut q = a;
                info[4] = generate(m, n, k, &mut q, 6, &tau, &mut w[1], 6)?;
                info[5] = apply(side, tr, mc, nc, k, &a, 6, &tau, &mut c, 6, &mut w[2], 6)?;
                $larft(direct, storev, nq, k, &a, 6, &tau, &mut t, 6)?;
                $larfb(
                    side,
                    tr,
                    direct,
                    storev,
                    mc,
                    nc,
                    k,
                    &a,
                    6,
                    &t,
                    6,
                    &mut trial,
                    6,
                    &mut blockwork,
                    6,
                )?;
                result.extend(info.map(f64::from));
                for values in [
                    &a[..],
                    &q,
                    &c,
                    &trial,
                    &t,
                    &blockwork,
                    &tau,
                    w.as_flattened(),
                    &query,
                ] {
                    <$t>::append(result, values);
                }
            }};
        }
        // One table binds every operation to its four native precisions.
        macro_rules! families {
            ($([$($s:ident $c:ident $d:ident $z:ident),+]),+) => {{
                observe!(f32,b'T',SLARFT,SLARFB,$([$($s),+]),+);
                observe!(Complex32,b'C',CLARFT,CLARFB,$([$($c),+]),+);
                observe!(f64,b'T',DLARFT,DLARFB,$([$($d),+]),+);
                observe!(Complex64,b'C',ZLARFT,ZLARFB,$([$($z),+]),+);
            }};
        }
        families!(
            [SGEQRF CGEQRF DGEQRF ZGEQRF, SGEQLF CGEQLF DGEQLF ZGEQLF,
             SGELQF CGELQF DGELQF ZGELQF, SGERQF CGERQF DGERQF ZGERQF],
            [SORGQR CUNGQR DORGQR ZUNGQR, SORGQL CUNGQL DORGQL ZUNGQL,
             SORGLQ CUNGLQ DORGLQ ZUNGLQ, SORGRQ CUNGRQ DORGRQ ZUNGRQ],
            [SORMQR CUNMQR DORMQR ZUNMQR, SORMQL CUNMQL DORMQL ZUNMQL,
             SORMLQ CUNMLQ DORMLQ ZUNMLQ, SORMRQ CUNMRQ DORMRQ ZUNMRQ]
        );
        Ok(())
    })
}
