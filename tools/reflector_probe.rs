//! Four native precisions with independent factorization and reduction buffers.
pub mod paired_probe;
pub mod probe_values;
mod reflector_case;
use paired_probe::Native;
use qe_rs::fortran::{Complex32, Complex64};
use qe_rs::lapack::reflector::*;
use reflector_case::{Buffers, Shape};

fn main() -> probe_values::ProbeResult {
    reflector_case::run(|dims, [nq, k, trans, incv], v, result| {
        let Shape {
            side,
            m,
            n,
            mc,
            nc,
            which,
        } = dims;
        macro_rules! observe {
            ($t:ty,$r:ty,$adj:literal,[$lc:ident,$lr:ident,$larf:ident,$hd:ident,$bd:ident],
             $factor:expr,$generate:expr,$apply:expr) => {{
                let input = <$t>::read::<10>(&v[120..]);
                let Buffers {
                    mut a,
                    mut c,
                    mut tau,
                    mut w,
                } = Buffers::<$t, 6>::read(v);
                let (mut h, mut b, mut trial) = (a, a, c);
                let (mut th, mut tq, mut tp) = (tau, tau, tau);
                let (mut d, mut e) = ([-13. as $r; 5], [-14. as $r; 5]);
                let tr = if trans == 0 { b'n' } else { $adj };
                let last = [$lc(nq, nq, &a, 6)?, $lr(nq, nq, &a, 6)?];
                let info1 = ($factor)[which](m, n, &mut a, 6, &mut tau, &mut w[0])?;
                let mut q = a;
                let info2 = ($generate)[which](m, n, k, &mut q, 6, &tau, &mut w[1])?;
                let info3 =
                    ($apply)[which](side, tr, mc, nc, k, &a, 6, &tau, &mut c, 6, &mut w[2])?;
                $larf(
                    side,
                    nq,
                    nq,
                    &input[..9],
                    incv,
                    input[9],
                    &mut trial,
                    6,
                    &mut w[3],
                )?;
                let info4 = $hd(nq, 1, nq, &mut h, 6, &mut th, &mut w[4])?;
                let info5 = $bd(m, n, &mut b, 6, &mut d, &mut e, &mut tq, &mut tp, &mut w[5])?;
                result.extend(
                    last.into_iter()
                        .chain([info1, info2, info3, info4, info5])
                        .map(f64::from),
                );
                result.extend(d.into_iter().chain(e).map(f64::from));
                for values in [
                    &a[..],
                    &q,
                    &c,
                    &trial,
                    &h,
                    &b,
                    &tau,
                    &th,
                    &tq,
                    &tp,
                    w.as_flattened(),
                ] {
                    <$t>::append(result, values);
                }
            }};
        }
        observe!(
            f32,
            f32,
            b'T',
            [ILASLC, ILASLR, SLARF, SGEHD2, SGEBD2],
            [SGEQR2, SGEQL2, SGELQ2, SGERQ2],
            [SORG2R, SORG2L, SORGL2, SORGR2],
            [SORM2R, SORM2L, SORML2, SORMR2]
        );
        observe!(
            Complex32,
            f32,
            b'C',
            [ILACLC, ILACLR, CLARF, CGEHD2, CGEBD2],
            [CGEQR2, CGEQL2, CGELQ2, CGERQ2],
            [CUNG2R, CUNG2L, CUNGL2, CUNGR2],
            [CUNM2R, CUNM2L, CUNML2, CUNMR2]
        );
        observe!(
            f64,
            f64,
            b'T',
            [ILADLC, ILADLR, DLARF, DGEHD2, DGEBD2],
            [DGEQR2, DGEQL2, DGELQ2, DGERQ2],
            [DORG2R, DORG2L, DORGL2, DORGR2],
            [DORM2R, DORM2L, DORML2, DORMR2]
        );
        observe!(
            Complex64,
            f64,
            b'C',
            [ILAZLC, ILAZLR, ZLARF, ZGEHD2, ZGEBD2],
            [ZGEQR2, ZGEQL2, ZGELQ2, ZGERQ2],
            [ZUNG2R, ZUNG2L, ZUNGL2, ZUNGR2],
            [ZUNM2R, ZUNM2L, ZUNML2, ZUNMR2]
        );
        Ok(())
    })
}
