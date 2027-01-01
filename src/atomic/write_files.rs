//! QE 7.6 atomic/src/write_files.f90, Copyright (C) 2009 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Files with wavefunctions and with functions of the energy. The slices
//! give the number of functions and of energies. The Fourier transform of
//! the wavefunctions, write_wfcfile_ft, belongs to the test of
//! pseudopotentials and is not translated yet.

use super::ld1inc::points;
use crate::diagnostics::named_error;
use crate::fortran::format::Format;
use crate::fortran::stream::{self, Result, record};
use crate::fortran::{FChar, trim};
use crate::upf::radial_grids::radial_grid_type;
use std::fs::File;
use std::io::{self, BufWriter, Write};

/// Open a file for writing. After a failure the program stops with the name
/// of the file after `message`, and with the error code of the system.
pub(super) fn open_or_stop(
    routine: &'static str,
    message: &str,
    filename: &[u8],
) -> Result<BufWriter<File>> {
    let filename = trim(filename);
    stream::open(filename).map_err(|error| {
        let code = error
            .downcast_ref::<io::Error>()
            .and_then(io::Error::raw_os_error);
        let message = format!("{message}{}", String::from_utf8_lossy(filename));
        named_error(routine, message, code.unwrap_or(1)).into()
    })
}

/// This subroutine writes a formatted wavefunction file
pub fn write_wfcfile(
    filename: &[u8],
    wfc: &[&[f64]],
    elaux: &[FChar<2>],
    grid: &radial_grid_type,
) -> Result<()> {
    if trim(filename).is_empty() {
        return Ok(());
    }
    let mut file = open_or_stop("write_wfcfile", "opening file ", filename)?;
    file.write_all(b"#            r")?;
    for label in elaux {
        file.write_all(&[b' '; 18])?;
        file.write_all(label.as_bytes())?;
    }
    file.write_all(b"\n")?;
    let format = Format::parse(b"(38f20.12)")?;
    let grid = points(grid)?;
    for n in 0..grid.mesh {
        let mut row = vec![grid.r[n]];
        row.extend(wfc.iter().map(|wfc| wfc[n]));
        record(&mut file, &format, &row)?;
    }
    Ok(file.flush()?)
}

/// This subroutine writes a functions defined on the energy grid
pub fn write_efun(filename: &[u8], fun: &[Vec<f64>], x: &[f64]) -> Result<()> {
    if trim(filename).is_empty() {
        return Ok(());
    }
    let mut file = open_or_stop("write_wfcfile", "opening file ", filename)?;
    let format = Format::parse(b"(38f20.12)")?;
    for (n, &x) in x.iter().enumerate() {
        let mut row = vec![x];
        row.extend(fun.iter().map(|fun| fun[n].clamp(-9.0e4, 9.0e4)));
        record(&mut file, &format, &row)?;
    }
    Ok(file.flush()?)
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::coulomb_grid;
    use super::*;
    use crate::ph::io_dyn_mat::tests::Scratch;
    use std::path::Path;

    fn bytes(path: &Path) -> Vec<u8> {
        path.to_str().unwrap().as_bytes().to_vec()
    }

    #[test]
    fn a_wavefunction_file_has_labels_and_one_line_for_each_point() {
        let scratch = Scratch::new("write-wfcfile");
        let path = scratch.file("a.wfc");
        let grid = coulomb_grid(1.0);
        let mesh = points(&grid).unwrap().mesh;
        let (up, down) = (vec![0.5; mesh], vec![-2.0; mesh]);
        let labels = [FChar::from("2P"), FChar::from("1S")];
        write_wfcfile(&bytes(&path), &[&up, &down], &labels, &grid).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), mesh + 1);
        assert_eq!(
            lines[0],
            "#            r                  2P                  1S"
        );
        // The first point is exp(-7) = 0.000911881965...
        assert_eq!(
            lines[1],
            "      0.000911881966      0.500000000000     -2.000000000000"
        );
        // Nothing is written without a name.
        write_wfcfile(b"   ", &[], &[], &grid).unwrap();
    }

    #[test]
    fn functions_of_the_energy_have_bounds() {
        let scratch = Scratch::new("write-efun");
        let path = scratch.file("a.dlog");
        let fun = [vec![1.5, -1.0e7], vec![2.0e5, 0.25]];
        write_efun(&bytes(&path), &fun, &[-3.0, -2.5]).unwrap();
        let expected = [
            "     -3.000000000000      1.500000000000  90000.000000000000\n",
            "     -2.500000000000 -90000.000000000000      0.250000000000\n",
        ];
        assert_eq!(std::fs::read_to_string(&path).unwrap(), expected.concat());
    }

    #[test]
    fn a_missing_directory_stops_the_program() {
        let scratch = Scratch::new("write-missing");
        let name = bytes(&scratch.file("none/a.dlog"));
        let error = write_efun(&name, &[], &[]).unwrap_err().to_string();
        let name = String::from_utf8(name).unwrap();
        assert!(error.starts_with(&format!("write_wfcfile: opening file {name} (")));
    }
}
