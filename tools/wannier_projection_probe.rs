//! Compare the original guiding functions, spinor mapping and PP symmetry stars.
pub mod probe_values;

use probe_values::{complex_pairs, complex_words, fields, parse_values, vectors, word_record};
use qe_rs::epw::pw2wan::{orient_gf_spinor, set_u_matrix, ylm_wannier};
use qe_rs::fortran::FArray;
use qe_rs::fouriermod::{applyOp, sqrt_rho, star_function};

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let v = parse_values(fields::<27>(line).ok_or("expected 27 projection inputs")?)?;
        let [x, z, r] = vectors(&v, 0);
        let [p, vec, axis] = vectors(&v, 9);
        let u = set_u_matrix(x, z).map_err(|e| probe_values::invalid(e.message))?;
        let op = std::array::from_fn(|j| u.map(|row| row[j]));
        let mut out: Vec<f64> = op.into_iter().flatten().collect();
        for l in -5..=3 {
            let count = if l >= 0 { 2 * l + 1 } else { 1 - l };
            for mr in 1..=count {
                out.push(ylm_wannier(l, mr, r).map_err(|e| probe_values::invalid(e.message))?);
            }
        }
        let gf = FArray::from_vec([4, 1], [1, 1], complex_pairs(&v[19..]))?;
        let spinor = orient_gf_spinor(3, &gf, &[axis], &[v[18] as i32])?;
        out.extend(complex_words(spinor.as_defined_slice()?));
        let ops = [op, op.map(|column| column.map(|x| -x)), op];
        out.extend(applyOp(&op, vec).map_err(|e| probe_values::invalid(e.message))?);
        let star = star_function(p, vec, &ops).map_err(|e| probe_values::invalid(e.message))?;
        out.extend([
            star.re,
            star.im,
            sqrt_rho(vec, &[1., 0.5, 0.125]).ok_or("missing coefficients")?,
        ]);
        word_record(output, out)?;
        Ok(())
    })
}
