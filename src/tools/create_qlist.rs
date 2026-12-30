//! QE 7.6 EPW/ZG/src/local/create_qlist.f90.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use crate::epw::{bzgrid::xqf_otf, kfold::grid_size};
use crate::fortran::{
    format::Format,
    formatted_write::write_formatted,
    list_read::ListValue::Integer,
    stream::{self, Result},
};
use std::{
    fs::File,
    io::{BufRead, BufWriter, Write},
};

/// Keep the first point of each q and -q pair, including self-inverse points.
#[allow(non_snake_case, reason = "Preserve the A/B labels of the program")]
pub fn qpoint_gen(input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    let mesh = stream::integers(input)?;
    let nk_tot = grid_size(mesh)?;
    let xkg = (1..=nk_tot)
        .map(|i| xqf_otf(i, mesh))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let eps = f64::from(1.0e-6_f32);
    let pair = |q: [f64; 3], other: [f64; 3]| {
        (0..3).all(|a| {
            let v = (q[a] + other[a]).abs();
            v < eps || (v - 1.).abs() < eps
        })
    };
    let mut xkg_AB = Vec::new();
    let mut ctr = 0;
    for (i, &q) in xkg.iter().enumerate() {
        if pair(q, q) {
            xkg_AB.push(q);
        } else {
            for &q2 in &xkg[i + 1..] {
                if pair(q, q2) {
                    ctr += 1;
                    xkg_AB.push(q);
                }
            }
        }
    }
    let ctrAB = i32::try_from(xkg_AB.len())?;
    writeln!(output, " points in set B and set AB:{ctr:12}{ctrAB:12}")?;
    let mut file = BufWriter::new(File::create("qlist_AB.txt")?);
    file.write_all(&write_formatted(
        &Format::parse(b"(10i10)")?,
        &[Integer(Some(ctrAB))],
    )?)?;
    let fmt = Format::parse(b"(3F10.6,4i2)")?;
    for q in xkg_AB {
        super::point_record(&mut file, &fmt, q, 1)?;
    }
    file.flush()?;
    Ok(())
}
