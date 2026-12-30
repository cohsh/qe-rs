//! QE 7.6 EPW/ZG/src/local/rotate.f90.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use crate::fortran::{
    format::Format,
    stream::{self, Result},
};
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
};

/// Rotate the structure-factor samples in the selected angular sector.
#[allow(non_snake_case, reason = "Preserve the original matrix name")]
pub fn rotate(input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    // The unsuffixed Fortran value is first rounded to default REAL.
    let pi = f64::from(3.1415926536_f32);
    let eps = 1e-5;
    stream::prompt(
        output,
        b" Write number of rotations based on symmetry (integer)\n",
    )?;
    let [sym] = stream::integers(input)?;
    stream::prompt(output, b" Write number of entries (integer)\n")?;
    let [nk_tot] = stream::integers(input)?;
    if sym <= 0 || nk_tot <= 0 {
        return Err("positive rotations and entries required".into());
    }
    let theta = 2. * pi / f64::from(sym as f32);
    let mut str_f = BufReader::new(File::open("structure_factor_all-phonon.dat")?);
    let mut str_fp = Vec::new();
    for p in 1..=nk_tot {
        let row: [f64; 4] = stream::reals(&mut str_f)?;
        str_fp.push(if p == 1 || (row[0] / row[1]).atan() < theta - eps {
            row
        } else {
            [0.; 4]
        });
    }
    let mut file = BufWriter::new(File::create("structure_factor_all-phonon_rot.dat")?);
    let fmt = Format::parse(b"(4f26.6)")?;
    for i in 0..sym {
        let angle = f64::from(i) * theta;
        let Rmat = [[angle.cos(), -angle.sin()], [angle.sin(), angle.cos()]];
        for &[x, y, a, b] in &str_fp {
            let [u, v] = Rmat.map(|r| 0. + r[0] * x + r[1] * y);
            stream::record(&mut file, &fmt, &[u, v, a, b])?;
        }
    }
    file.flush()?;
    Ok(())
}
