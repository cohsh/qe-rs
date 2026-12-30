//! Compare all scalar results, changed storage and unused slots of the LAPACK
//! rotation, reflector, order-two decomposition and mixed-product routines.
pub mod probe_values;

use probe_values::{
    complex_pairs, complex_words, fields, integer_fields, parse_values, word_record,
};
use qe_rs::fortran::Complex;
use qe_rs::lapack::orthogonal::*;

fn halves<T: Copy>(data: [T; 12]) -> ([T; 6], [T; 6]) {
    (
        std::array::from_fn(|i| data[i]),
        std::array::from_fn(|i| data[i + 6]),
    )
}

// Use independent copies of the same six-entry inputs for each operation.
macro_rules! vectors {
    (($n:ident,$ix:ident,$iy:ident,$ic:ident), ($x:ident,$y:ident,$z:ident,$c:ident,$s:ident),
     [$generate:ident,$apply:ident,$both:ident]) => {{
        let (mut x, mut y, mut c) = ($x, $y, $c);
        $generate($n, &mut x, $ix, &mut y, $iy, &mut c, $ic)?;
        let generated = [x, y];
        let (mut x, mut y) = ($x, $y);
        $apply($n, &mut x, $ix, &mut y, $iy, &$c, &$s, $ic)?;
        let applied = [x, y];
        let (mut x, mut y, mut z) = ($x, $y, $z);
        $both($n, &mut x, &mut y, &mut z, $ix, &$c, &$s, $ic)?;
        (generated, c, applied, [x, y, z])
    }};
}

macro_rules! observe {
    ($v:ident, $out:ident, $r:ty, $offset:literal,
     [$lae2:ident,$laev2:ident,$claev2:ident,$las2:ident,$lasv2:ident],
     [$lartg:ident,$lartgp:ident,$lartgs:ident,$clartg:ident],
     [$larfg:ident,$clarfg:ident,$largv:ident,$clargv:ident],
     [$lartv:ident,$clartv:ident,$lar2v:ident,$clar2v:ident],
     [$lasr:ident,$clasr:ident,$lacp2:ident,$lacrm:ident,$larcm:ident]) => {{
        let [m, n, incx, incy, incc] = integer_fields(&$v[..5])?;
        let [side, pivot, direct, uplo] = integer_fields(&$v[5..9])?.map(|x| x as u8);
        let t = complex_pairs::<$r>(&$v[$offset..$offset + 6]);
        let (f, g, h) = (t[0].re, t[1].re, t[2].re);
        let data = complex_pairs::<$r>(&$v[21..]);
        let ca: [Complex<$r>; 12] = data[..12].try_into()?;
        let cb: [Complex<$r>; 12] = data[12..].try_into()?;
        let a = ca.map(|value| value.re);
        let b = cb.map(|value| value.re);
        let (x, y) = halves(a);
        let (cx, cy) = halves(ca);
        let (cs, sn) = halves(b);
        let (cz, csn) = halves(cb);
        let (rt1, rt2) = $lae2(f, g, h);
        let (e1, e2, c, s) = $laev2(f, g, h);
        let (w1, w2, cc, sc) = $claev2(t[0], t[1], t[2]);
        $out.extend([rt1, rt2, e1, e2, c, s, w1, w2, cc, sc.re, sc.im].map(f64::from));
        let (sm, sp) = $las2(f, g, h);
        let (ssmin, ssmax, snr, csr, snl, csl) = $lasv2(f, g, h);
        $out.extend([sm, sp, ssmin, ssmax, snr, csr, snl, csl].map(f64::from));
        for generate in [$lartg, $lartgp] {
            let (c, s, r) = generate(f, g)?;
            $out.extend([c, s, r].map(f64::from));
        }
        let (c, s) = $lartgs(f, g, h.abs())?;
        let (cc, sc, rc) = $clartg(t[0], t[1])?;
        $out.extend([c, s, cc, sc.re, sc.im, rc.re, rc.im].map(f64::from));

        let (mut alpha, mut rx) = (f, x);
        let tau = $larfg(n, &mut alpha, &mut rx, incx)?;
        $out.extend([alpha, tau].into_iter().chain(rx).map(f64::from));
        let (mut alpha, mut zx) = (t[0], cx);
        let tau = $clarfg(n, &mut alpha, &mut zx, incx)?;
        $out.extend(complex_words(&[alpha, tau]));
        $out.extend(complex_words(&zx));

        let (rgen, rc, rapply, rboth) = vectors!(
            (n, incx, incy, incc),
            (x, y, cs, cs, sn),
            [$largv, $lartv, $lar2v]
        );
        let (zgen, zc, zapply, zboth) = vectors!(
            (n, incx, incy, incc),
            (cx, cy, cz, cs, csn),
            [$clargv, $clartv, $clar2v]
        );
        $out.extend(rgen.into_iter().flatten().chain(rc).map(f64::from));
        $out.extend(complex_words(zgen.as_flattened()));
        $out.extend(zc.map(f64::from));
        $out.extend(rapply.into_iter().flatten().map(f64::from));
        $out.extend(complex_words(zapply.as_flattened()));
        $out.extend(rboth.into_iter().flatten().map(f64::from));
        $out.extend(complex_words(zboth.as_flattened()));

        let mut d = a;
        $lasr(side, pivot, direct, m, n, &cs, &sn, &mut d, 4)?;
        $out.extend(d.map(f64::from));
        let mut cc = ca;
        $clasr(side, pivot, direct, m, n, &cs, &sn, &mut cc, 4)?;
        $out.extend(complex_words(&cc));
        cc = cb;
        $lacp2(uplo, m, n, &a, 4, &mut cc, 4)?;
        $out.extend(complex_words(&cc));
        cc = cb;
        let mut work = [-9.0; 18];
        $lacrm(m, n, &ca, 4, &b, 4, &mut cc, 4, &mut work)?;
        $out.extend(complex_words(&cc).chain(work.map(f64::from)));
        cc = ca;
        work.fill(-9.0);
        $larcm(m, n, &a, 4, &cb, 4, &mut cc, 4, &mut work)?;
        $out.extend(complex_words(&cc).chain(work.map(f64::from)));
    }};
}

macro_rules! paired {
    ($v:ident, $out:ident, $([$($single:ident $double:ident),+]),+) => {{
        observe!($v,$out,f32,9,$([$($single),+]),+);
        observe!($v,$out,f64,15,$([$($double),+]),+);
    }}
}

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let v = parse_values(fields::<69>(line).ok_or("expected a 69-word rotation case")?)?;
        let mut out = Vec::with_capacity(676);
        paired!(v,out,
            [SLAE2 DLAE2, SLAEV2 DLAEV2, CLAEV2 ZLAEV2, SLAS2 DLAS2, SLASV2 DLASV2],
            [SLARTG DLARTG, SLARTGP DLARTGP, SLARTGS DLARTGS, CLARTG ZLARTG],
            [SLARFG DLARFG, CLARFG ZLARFG, SLARGV DLARGV, CLARGV ZLARGV],
            [SLARTV DLARTV, CLARTV ZLARTV, SLAR2V DLAR2V, CLAR2V ZLAR2V],
            [SLASR DLASR, CLASR ZLASR, CLACP2 ZLACP2, CLACRM ZLACRM, CLARCM ZLARCM]
        );
        word_record(output, out)?;
        Ok(())
    })
}
