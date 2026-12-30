//! QE 7.6 EPW/ZG/src/local/kpoints_band_str_unfold.f90.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use crate::fortran::{
    format::Format,
    integer_conversion,
    stream::{self, Result},
};
use std::io::{BufRead, Write};

/// Generate explicitly interpolated supercell k points if requested.
pub fn kpoints_unfold(input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    stream::prompt(output, b" Write number of high-symmetry kpts\n")?;
    let [nk] = stream::integers(input)?;
    if nk < 1 {
        return Err("empty path".into());
    }
    stream::prompt(output, b" Write high-symmetry kpts (3 columns per row)\n")?;
    let mut kpts_mat = (0..nk)
        .map(|_| stream::reals::<3>(input))
        .collect::<Result<Vec<_>>>()?;
    stream::prompt(output, b" Write x-positions of high-sym kpts\n")?;
    let v2 = (0..nk)
        .map(|_| stream::reals::<1>(input).map(|a| a[0]))
        .collect::<Result<Vec<_>>>()?;
    let step = (2. / 70_f64) as f32;
    write!(output, " Step is (default):")?;
    stream::list_real(output, f64::from(step), true)?;
    writeln!(output)?;
    let mut v = Vec::new();
    for pair in v2.windows(2) {
        let n = integer_conversion((pair[1] - pair[0]) / f64::from(step), true)
            .ok_or("invalid path length")?;
        v.push(n.checked_abs().ok_or("path length overflow")?);
    }
    v.push(1);
    stream::prompt(output, b" Supercell size (n * m * p) ?\n")?;
    let dims = stream::integers::<3>(input)?;
    writeln!(output, " kpts to use for Supercell calculation:")?;
    let fmt = Format::parse(b"(3F11.6,I4)")?;
    for (k, &n) in kpts_mat.iter_mut().zip(&v) {
        for a in 0..3 {
            k[a] *= f64::from(dims[a]);
        }
        super::point_record(output, &fmt, *k, n)?;
    }
    stream::prompt(output, b" Write every single kpt? (0=no, 1=yes)\n")?;
    let [y_n] = stream::integers(input)?;
    if y_n == 1 {
        for (pair, &n) in kpts_mat.windows(2).zip(&v) {
            for j in 0..n {
                let k = std::array::from_fn(|a| {
                    pair[0][a] + f64::from(j) * (pair[1][a] - pair[0][a]) / f64::from(n)
                });
                super::point_record(output, &fmt, k, 1)?;
            }
        }
    }
    Ok(())
}
