//! Shared RZ caller across unblocked and blocked regimes.
use crate::{paired_probe::Native, probe_values::ProbeResult};
use qe_rs::{
    fortran::{Complex32, Complex64},
    lapack::rz::*,
};

pub fn observe(
    [k, n, nrhs, s, trans]: [i32; 5],
    v: &[f64],
    result: &mut Vec<f64>,
    panels: bool,
) -> ProbeResult {
    if !(1..=n).contains(&k)
        || !matches!(nrhs, 1..=3)
        || !matches!(s, 76 | 82)
        || !matches!(trans, 0 | 1)
    {
        return Err("invalid RZ parameters".into());
    }
    let side = s as u8;
    let (mc, nc) = if side == b'L' { (n, nrhs) } else { (nrhs, n) };
    let l = n - k;
    let (lda, ldc, na, nt, lw) = if panels {
        if (k, n, nrhs) != (129, 132, 3) || v.len() != 35112 {
            return Err("unexpected blocked RZ extents".into());
        }
        (130, mc, 17160, 129, 4256)
    } else {
        if k > 5 || n > 6 || v.len() != 156 {
            return Err("unexpected small RZ extents".into());
        }
        (6, 7, 36, 5, 6)
    };
    macro_rules! observe {
        ($t:ty,$adj:literal,$factor:ident,$apply:ident,$small:ident,$single:ident,$triangle:ident,$block:ident,$basic:ident) => {{
            let op = if trans == 0 { b'n' } else { $adj };
            let guard = |g| <$t>::read::<1>(&[g, 0.])[0];
            let mut a = <$t>::unpack(&v[..na * 2]);
            let mut c = <$t>::unpack(&v[na * 2..]);
            let mut tau = vec![guard(-17.); nt];
            let mut work = vec![guard(-19.); lw];
            let mut query = [<$t>::default(); 2];
            let info = [
                $factor(k, n, &mut a, lda, &mut tau, &mut query, -1)?,
                $apply(
                    side,
                    op,
                    mc,
                    nc,
                    k,
                    l,
                    &a,
                    lda,
                    &tau,
                    &mut c,
                    ldc,
                    &mut query[1..],
                    -1,
                )?,
                $factor(k, n, &mut a, lda, &mut tau, &mut work, lw as i32)?,
                $apply(
                    side, op, mc, nc, k, l, &a, lda, &tau, &mut c, ldc, &mut work, lw as i32,
                )?,
            ];
            result.extend(info.map(f64::from));
            if panels {
                for values in [&a[..], &c, &tau, &work, &query] {
                    <$t>::append(result, values);
                }
            } else {
                let mut b = <$t>::read::<36>(v);
                let mut d = [<$t>::read::<42>(&v[72..]); 3];
                let mut bt = [guard(-21.); 5];
                let mut w = [[guard(-23.); 6]; 4];
                let mut t = [guard(-25.); 30];
                let mut wb = [guard(-27.); 30];
                let tail = &a[(k * lda) as usize..];
                $small(k, n, l, &mut b, lda, &mut bt, &mut w[0])?;
                $single(
                    side, mc, nc, l, tail, lda, tau[0], &mut d[0], ldc, &mut w[1],
                )?;
                $triangle(b'B', b'R', l, k, tail, lda, &tau, &mut t, 6)?;
                $block(
                    side, op, b'B', b'R', mc, nc, k, l, tail, lda, &t, 6, &mut d[1], ldc, &mut wb,
                    6,
                )?;
                let info5 = $basic(
                    side, op, mc, nc, k, l, &a, lda, &tau, &mut d[2], ldc, &mut w[2],
                )?;
                result.push(f64::from(info5));
                for values in [
                    &a[..],
                    &c,
                    &tau,
                    &work,
                    &query,
                    &b,
                    d.as_flattened(),
                    &bt,
                    w.as_flattened(),
                    &t,
                    &wb,
                ] {
                    <$t>::append(result, values);
                }
            }
        }};
    }
    observe!(
        f32, b'T', STZRZF, SORMRZ, SLATRZ, SLARZ, SLARZT, SLARZB, SORMR3
    );
    observe!(
        Complex32, b'C', CTZRZF, CUNMRZ, CLATRZ, CLARZ, CLARZT, CLARZB, CUNMR3
    );
    observe!(
        f64, b'T', DTZRZF, DORMRZ, DLATRZ, DLARZ, DLARZT, DLARZB, DORMR3
    );
    observe!(
        Complex64, b'C', ZTZRZF, ZUNMRZ, ZLATRZ, ZLARZ, ZLARZT, ZLARZB, ZUNMR3
    );
    Ok(())
}
