//! Independent caller for the Wannier90 products, rotations and smearing.
pub mod probe_values;

use probe_values::{complex_pairs, complex_words, fields, parse_values, word_record};
use qe_rs::fortran::FArray;
use qe_rs::w90_operations::*;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let words = fields::<62>(line).ok_or("expected a 62-word operation record")?;
        let v = parse_values(words)?;
        let z = complex_pairs::<f64>(&v[..54]);
        let eigval = &v[54..57];
        let [ta, tb, tc] = std::array::from_fn(|i| v[57 + i] as u8);
        let (x, n) = (v[60], v[61] as i32);
        let matrix = |start: usize, m: usize, count: usize| {
            FArray::from_vec([m, count / m], [1; 2], z[start..start + count].to_vec())
        };
        let a = matrix(0, 3, 9)?;
        let b = matrix(9, 3, 9)?;
        let c = matrix(18, 3, 9)?;
        let mut square = FArray::uninitialized([3; 2], [1; 2])?;
        utility_zgemm(&mut square, &a, ta, &b, tb, 3)?;
        let left = matrix(0, if ta == b'N' { 2 } else { 3 }, 6)?;
        let right = matrix(9, if tb == b'N' { 3 } else { 2 }, 6)?;
        let mut rect = FArray::uninitialized([2; 2], [1; 2])?;
        let explicit = (ta, tb) != (b'N', b'N');
        utility_zgemm_new(
            &left,
            &right,
            &mut rect,
            explicit.then_some(ta),
            explicit.then_some(tb),
        )?;
        let mut prod1 = FArray::uninitialized([3; 2], [1; 2])?;
        let mut prod2 = prod1.clone();
        utility_zgemmm(
            &right,
            tb,
            &left,
            ta,
            &c,
            tc,
            Some(&mut prod1),
            Some(&eigval[..2]),
            Some(&mut prod2),
        )?;
        let rotated = utility_rotate(&a, &b, 3)?;
        let mut direct = a.clone();
        let mut reverse = a.clone();
        utility_rotate_new(&mut direct, &b, 3, None)?;
        utility_rotate_new(&mut reverse, &b, 3, Some(true))?;
        let mut out = Vec::with_capacity(127);
        for value in [square, rect, prod1, prod2, rotated, direct, reverse] {
            out.extend(complex_words(value.as_defined_slice()?));
        }
        out.extend(complex_words(&utility_rotate_diag(&a, &b, 3)?));
        out.extend([utility_wgauss(x, n), utility_w0gauss(x, n)?]);
        out.extend(utility_w0gauss_vec(eigval, 0)?);
        word_record(output, out)?;
        Ok(())
    })
}
