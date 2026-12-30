//! Compare LAPACK GB/TR/TB/TP matrix norms and their workspace stores.
mod norm_workspace;
pub mod probe_values;

use norm_workspace::matrix;
use probe_values::{complex_pairs, fields, parse_values, word_record};
use qe_rs::lapack::storage_norms::*;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let v = parse_values(fields::<56>(line).ok_or("expected a 56-word storage case")?)?;
        let [m, n, kl, ku, k] = std::array::from_fn(|i| v[i] as i32);
        let [norm, uplo, diag] = std::array::from_fn(|i| v[5 + i] as u8);
        let mut out = Vec::with_capacity(80);
        macro_rules! run {
            ($f:ident, $($arg:expr),*) => {
                matrix(&mut out, |work| $f(norm, $($arg,)* work))?
            };
        }
        macro_rules! observe {
            ($a:expr, [$gb:ident, $tr:ident, $tb:ident, $tp:ident]) => {{
                run!($gb, n, kl, ku, $a, 6);
                run!($tr, uplo, diag, m, n, $a, 6);
                run!($tb, uplo, diag, n, k, $a, 6);
                run!($tp, uplo, diag, n, $a);
            }};
        }
        macro_rules! precision {
            ($r:ty, $real:tt, $complex:tt) => {{
                let b = complex_pairs::<$r>(&v[8..]);
                let a: [$r; 24] = std::array::from_fn(|i| b[i].re);
                observe!(&a, $real);
                observe!(&b, $complex);
            }};
        }
        precision!(
            f32,
            [SLANGB, SLANTR, SLANTB, SLANTP],
            [CLANGB, CLANTR, CLANTB, CLANTP]
        );
        precision!(
            f64,
            [DLANGB, DLANTR, DLANTB, DLANTP],
            [ZLANGB, ZLANTR, ZLANTB, ZLANTP]
        );
        word_record(output, out)?;
        Ok(())
    })
}
