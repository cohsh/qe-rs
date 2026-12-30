//! QE 7.6 PW/tools/cell2ibrav.f90, Copyright (C) 2017 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::{
    CellOutputEvent, at2ibrav,
    wrappers::{generate_cell, real_field, write_info, write_vectors},
};
use crate::fortran::stream::{Result, prompt, read_reals, reals};
use std::io::{BufRead, Write};

/// Read a primitive basis and an optional scale. Each vector is a column
/// in QE and a contiguous three-component array here.
pub fn cell2ibrav(input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    prompt(output, b"Enter the lattice vectors (one per line)\n")?;
    let a = [reals::<3>(input)?, reals(input)?, reals(input)?];
    prompt(output, b"Enter alat (or 'x' to skip if axis are in bohr)\n")?;
    let (ios, [value]) = read_reals(input, [None])?;
    let alat = if ios != 0 {
        1.
    } else {
        value.ok_or("undefined alat")?
    };
    let ibrav = at2ibrav(a);
    let mut e = [[0.; 3]; 3];
    let mut events = Vec::new();
    let result = generate_cell(ibrav, alat, a, &mut e, &mut events);
    for event in events {
        match event {
            CellOutputEvent::Info(message) => write_info(output, message)?,
            CellOutputEvent::GlobalStdout(line) | CellOutputEvent::DefaultStdout(line) => {
                output.write_all(line.as_bytes())?
            }
        }
    }
    let celldm = result?;
    for (unit, scale) in [("bohr", 1.), ("old alat", alat), ("new alat", celldm[0])] {
        writeln!(output, "New lattice vectors in {unit}:")?;
        write_vectors(output, e, scale, 15, 8)?;
    }
    let mut sum = 0.;
    for (v, w) in a.iter().flatten().zip(e.iter().flatten()) {
        let d = v * alat - w;
        sum += d * d;
    }
    writeln!(
        output,
        "Discrepancy old/new in bohr = {}",
        real_field(sum.sqrt(), 12, 6)
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skip_alat_keeps_the_input_in_bohr() {
        let mut output = Vec::new();
        cell2ibrav(&mut &b"2 0 0\n0 2 0\n0 0 2\nx\n"[..], &mut output).unwrap();
        let text = String::from_utf8(output).unwrap();
        assert!(text.contains("ibrav =      1\n celldm(1) =      2.00000000\n"));
        assert!(text.ends_with("Discrepancy old/new in bohr =     0.000000\n"));
    }
}
