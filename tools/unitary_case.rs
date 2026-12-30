//! One call sequence for both sides of the LAPACK panel crossover.
use crate::paired_probe::Native;
use crate::probe_values::ProbeResult;
use crate::reflector_case::{Buffers, Shape};
use qe_rs::fortran::{Complex32, Complex64};
use qe_rs::lapack::{block_reflector::*, unitary::*};

pub fn observe(
    dims: Shape,
    [nq, k, trans, width]: [i32; 4],
    v: &[f64],
    result: &mut Vec<f64>,
    panels: bool,
) -> ProbeResult {
    let Shape {
        side,
        m,
        n,
        mc,
        nc,
        which,
    } = dims;
    let (lda, ldc, lwork) = if panels {
        (nq + 1, mc, width * 32 + 65 * 64)
    } else {
        (6, 6, 6)
    };
    let direct = if which % 2 == 0 { b'F' } else { b'B' };
    let storev = if which < 2 { b'C' } else { b'R' };
    macro_rules! observe {
        ($t:ty,$adj:literal,$larft:ident,$larfb:ident,$factor:expr,$generate:expr,$apply:expr) => {{
            let tr = if trans == 0 { b'n' } else { $adj };
            let (mut a, mut c, mut tau, mut w) = if panels {
                let split = (lda * n) as usize * 2;
                if v.len() != split + (mc * nc) as usize * 2 {
                    return Err("invalid panel data".into());
                }
                (
                    <$t>::unpack(&v[..split]),
                    <$t>::unpack(&v[split..]),
                    vec![<$t>::read::<1>(&[-17., 0.])[0]; k as usize],
                    std::array::from_fn::<_, 3, _>(|_| {
                        vec![<$t>::read::<1>(&[-19., 0.])[0]; lwork as usize]
                    }),
                )
            } else {
                let Buffers { a, c, tau, w } = Buffers::<$t, 3>::read(v);
                (a.to_vec(), c.to_vec(), tau.to_vec(), w.map(Vec::from))
            };
            let (factor, generate, apply) = (($factor)[which], ($generate)[which], ($apply)[which]);
            let trial = (!panels).then(|| c.clone());
            let mut query = [<$t>::default(); 3];
            let mut info = [0; 6];
            info[0] = factor(m, n, &mut a, lda, &mut tau, &mut query, -1)?;
            info[1] = generate(m, n, k, &mut a, lda, &tau, &mut query[1..], -1)?;
            info[2] = apply(
                side,
                tr,
                mc,
                nc,
                k,
                &a,
                lda,
                &tau,
                &mut c,
                ldc,
                &mut query[2..],
                -1,
            )?;
            info[3] = factor(m, n, &mut a, lda, &mut tau, &mut w[0], lwork)?;
            let mut q = a.clone();
            info[4] = generate(m, n, k, &mut q, lda, &tau, &mut w[1], lwork)?;
            info[5] = apply(
                side, tr, mc, nc, k, &a, lda, &tau, &mut c, ldc, &mut w[2], lwork,
            )?;
            result.extend(info.map(f64::from));
            for values in [&a, &q, &c] {
                <$t>::append(result, values);
            }
            if let Some(mut trial) = trial {
                let mut t = [<$t>::read::<1>(&[-31., 0.])[0]; 30];
                let mut blockwork = [<$t>::read::<1>(&[-29., 0.])[0]; 30];
                $larft(direct, storev, nq, k, &a, lda, &tau, &mut t, 6)?;
                $larfb(
                    side,
                    tr,
                    direct,
                    storev,
                    mc,
                    nc,
                    k,
                    &a,
                    lda,
                    &t,
                    6,
                    &mut trial,
                    ldc,
                    &mut blockwork,
                    6,
                )?;
                for values in [&trial[..], &t, &blockwork] {
                    <$t>::append(result, values);
                }
            }
            <$t>::append(result, &tau);
            for work in w {
                <$t>::append(result, &work);
            }
            <$t>::append(result, &query);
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
}
