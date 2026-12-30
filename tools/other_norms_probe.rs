//! Compare the stored matrix norm and the complete LAPACK workspace.
pub mod norm_workspace;
pub mod probe_values;

use norm_workspace::with_workspace;
use probe_values::{complex_pairs, fields, integer_fields, parse_values, word_record};
use qe_rs::lapack::other_norms::*;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let words = fields::<150>(line).ok_or("expected 6 controls and 72 complex entries")?;
        let v = parse_values(words)?;
        let [n, k, norm, uplo, tr, tc] = integer_fields(&v[..6])?;
        let [norm, uplo, tr, tc] = [norm, uplo, tr, tc].map(|flag| flag as u8);
        let mut out = Vec::with_capacity(180);
        macro_rules! call {
            ($func:ident, $($arg:expr),+) => {
                with_workspace::<8, _>(&mut out, |work| $func(norm, $($arg,)+ work))?
            };
        }
        macro_rules! precision {
            ($real:ty, $hs:ident, $sb:ident, $sp:ident, $chs:ident, $csb:ident, $csp:ident,
             $hb:ident, $hp:ident, $sf:ident, $hf:ident) => {{
                let b = complex_pairs::<$real>(&v[6..]);
                let a: Vec<_> = b.iter().map(|entry| entry.re).collect();
                call!($hs, n, &a, 9);
                call!($sb, uplo, n, k, &a, 9);
                call!($sp, uplo, n, &a);
                call!($chs, n, &b, 9);
                call!($csb, uplo, n, k, &b, 9);
                call!($csp, uplo, n, &b);
                call!($hb, uplo, n, k, &b, 9);
                call!($hp, uplo, n, &b);
                call!($sf, tr, uplo, n, &a);
                call!($hf, tc, uplo, n, &b);
            }};
        }
        precision!(
            f32, SLANHS, SLANSB, SLANSP, CLANHS, CLANSB, CLANSP, CLANHB, CLANHP, SLANSF, CLANHF
        );
        precision!(
            f64, DLANHS, DLANSB, DLANSP, ZLANHS, ZLANSB, ZLANSP, ZLANHB, ZLANHP, DLANSF, ZLANHF
        );
        word_record(output, out)?;
        Ok(())
    })
}
