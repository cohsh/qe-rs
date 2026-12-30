//! Observe the scaled quotient, the changed argument and both scalar helpers.
pub mod probe_values;

use probe_values::{fields, parse_values, word_record};
use qe_rs::fortran::Complex;
use qe_rs::lapack::{CLADIV, DLADIV, DLADIV1, DLADIV2, SLADIV, SLADIV1, SLADIV2, ZLADIV};

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let v = parse_values(fields::<12>(line).ok_or("expected two six-word divisions")?)?;
        let mut result = Vec::with_capacity(16);
        macro_rules! precision {
            ($r:ty,$offset:expr,$div:ident,$one:ident,$two:ident,$complex:ident) => {{
                let [mut a, b, c, d, r, t] = std::array::from_fn(|i| v[$offset + i] as $r);
                let (mut p, mut q) = (0., 0.);
                $div(a, b, c, d, &mut p, &mut q);
                let z = $complex(Complex { re: a, im: b }, Complex { re: c, im: d });
                let s = $two(a, b, c, d, r, t);
                let (mut u, mut w) = (0., 0.);
                $one(&mut a, b, c, d, &mut u, &mut w);
                result.extend([p, q, z.re, z.im, s, a, u, w].map(f64::from));
            }};
        }
        precision!(f32, 0, SLADIV, SLADIV1, SLADIV2, CLADIV);
        precision!(f64, 6, DLADIV, DLADIV1, DLADIV2, ZLADIV);
        word_record(output, result)?;
        Ok(())
    })
}
