//! Separate-process caller for the Wannier90 adjugate, comparison and trace utilities.
pub mod probe_values;

use probe_values::{complex_pairs, complex_words, fields, parse_values, vectors, word_record};
use qe_rs::fortran::{Complex64, FArray};
use qe_rs::w90_matrix::*;

fn columns(
    values: &[Complex64],
    count: f64,
) -> Result<FArray<Complex64, 2>, Box<dyn std::error::Error>> {
    let n = count as usize;
    if n > 3 || count != n as f64 {
        return Err("expected a column count between zero and three".into());
    }
    Ok(FArray::from_vec([3, n], [1, 1], values[..3 * n].to_vec())?)
}

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let v = parse_values(fields::<53>(line).ok_or("expected a 53-word matrix case")?)?;
        let a = vectors(&v, 0);
        let mut b = [[0.0; 3]; 3];
        let mut b2 = [[0.0; 2]; 2];
        let (mut det, mut det2) = (0.0, 0.0);
        utility_inv3(&a, &mut b, &mut det);
        utility_inv2(
            &[[a[0][0], a[0][1]], [a[1][0], a[1][1]]],
            &mut b2,
            &mut det2,
        );
        let (mut ifpos, mut ifneg) = (0, 0);
        utility_compar(
            v[9..12].try_into()?,
            v[12..15].try_into()?,
            &mut ifpos,
            &mut ifneg,
        );

        let x = complex_pairs::<f64>(&v[15..33]);
        let y = complex_pairs::<f64>(&v[33..51]);
        let z = utility_zdotu(&x[..3], &y[3..6])?;
        let mat1 = columns(&x, 3.0)?;
        let mat2 = columns(&y, 3.0)?;
        let diag = utility_matmul_diag(&mat1, &mat2, 3)?;
        let comm = utility_commutator_diag(&mat1, &mat2, 3)?;
        let left = columns(&x, v[51])?;
        let right = columns(&y, v[52])?;
        let traces = [
            utility_re_tr(&mat1)?,
            utility_im_tr(&mat1)?,
            utility_re_tr_prod(&left, &right)?,
            utility_im_tr_prod(&left, &right)?,
        ];
        word_record(
            output,
            b.into_iter()
                .flatten()
                .chain([det])
                .chain(b2.into_iter().flatten())
                .chain([det2, f64::from(ifpos), f64::from(ifneg), z.re, z.im])
                .chain(complex_words(&diag))
                .chain(complex_words(&comm))
                .chain(traces),
        )?;
        Ok(())
    })
}
