//! Exercise the pinned LAPACK real and complex norm families in both precisions.
mod norm_workspace;
pub mod probe_values;
use norm_workspace::matrix;

use probe_values::{complex_pairs, fields, parse_values, word_record};
use qe_rs::lapack::norms::*;

// A fixed record carries all matrix entries, including padding and the
// unused triangle. Every norm receives a fresh four-element workspace.
macro_rules! observe {
    ($v:ident, $out:ident, $r:ty, [$isnan:ident, $laisnan:ident, $lapy2:ident, $lapy3:ident],
     [$comb:ident, $real_sq:ident, $complex_sq:ident], [$ge:ident, $cge:ident],
     [$sy:ident, $csy:ident, $he:ident], [$gt:ident, $cgt:ident, $st:ident, $ht:ident]) => {{
        let m = $v[0] as i32;
        let n = $v[1] as i32;
        let incx = $v[2] as i32;
        let norm = $v[3] as u8;
        let uplo = $v[4] as u8;
        let x = $v[5] as $r;
        let y = $v[6] as $r;
        let z = $v[7] as $r;
        let initial = [$v[8] as $r, $v[9] as $r];
        let mut pair = initial;
        let c = complex_pairs::<$r>(&$v[12..]);
        let a: [$r; 12] = std::array::from_fn(|i| c[i].re);
        $out.extend([
            f64::from(u8::from($isnan(x))),
            f64::from(u8::from($laisnan(x, y))),
            f64::from($lapy2(x, y)),
            f64::from($lapy3(x, y, z)),
        ]);
        $comb(&mut pair, &[$v[10] as $r, $v[11] as $r]);
        $out.extend(pair.map(f64::from));
        let [mut scale, mut sumsq] = initial;
        $real_sq(n, &a, incx, &mut scale, &mut sumsq)?;
        $out.extend([scale, sumsq].map(f64::from));
        [scale, sumsq] = initial;
        $complex_sq(n, &c, incx, &mut scale, &mut sumsq)?;
        $out.extend([scale, sumsq].map(f64::from));

        matrix(&mut $out, |work| $ge(norm, m, n, &a, 4, work))?;
        matrix(&mut $out, |work| $cge(norm, m, n, &c, 4, work))?;
        matrix(&mut $out, |work| $sy(norm, uplo, n, &a, 4, work))?;
        for kernel in [$csy, $he] {
            matrix(&mut $out, |work| kernel(norm, uplo, n, &c, 4, work))?;
        }
        $out.extend(
            [
                $gt(norm, n, &a[4..], &a, &a[8..])?,
                $cgt(norm, n, &c[4..], &c, &c[8..])?,
                $st(norm, n, &a, &a[4..])?,
                $ht(norm, n, &a, &c[4..])?,
            ]
            .map(f64::from),
        );
    }};
}

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let v = parse_values(fields::<36>(line).ok_or("expected a 36-word norm case")?)?;
        let mut out = Vec::with_capacity(78);
        observe!(
            v,
            out,
            f32,
            [SISNAN, SLAISNAN, SLAPY2, SLAPY3],
            [SCOMBSSQ, SLASSQ, CLASSQ],
            [SLANGE, CLANGE],
            [SLANSY, CLANSY, CLANHE],
            [SLANGT, CLANGT, SLANST, CLANHT]
        );
        observe!(
            v,
            out,
            f64,
            [DISNAN, DLAISNAN, DLAPY2, DLAPY3],
            [DCOMBSSQ, DLASSQ, ZLASSQ],
            [DLANGE, ZLANGE],
            [DLANSY, ZLANSY, ZLANHE],
            [DLANGT, ZLANGT, DLANST, ZLANHT]
        );
        word_record(output, out)?;
        Ok(())
    })
}
