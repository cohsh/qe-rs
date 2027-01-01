//! QE 7.6 upflib/casino2upf.f90, Copyright (C) 2008 Simon Binnie.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Convert a pseudopotential written in CASINO tabulated format to unified
//! pseudopotential format. The components of the data that convert_casino
//! does not set are zero, as in the storage of the original. The original
//! ignores an invalid namelist. Here an invalid namelist is an error.

use super::casino_pp::CasinoPp;
use super::converters::output_upf;
use super::error::upf_error;
use super::pseudo_types::{pseudo_upf, reset_upf};
use super::storage::character;
use crate::fortran::list_read::{ListValue, RecordFile};
use crate::fortran::stream::{Result, integers, read_file, read_list};
use crate::fortran::{extent, trim};
use crate::pw::read_namelists_module::{Section, text};
use std::io::{BufRead, Write};

/// OPEN of an existing file.
fn old_file(name: &[u8]) -> Result<RecordFile> {
    let name = trim(name);
    let file = read_file(name);
    if let Err(error) = &file {
        let error = error.downcast_ref::<std::io::Error>();
        let ios = error.and_then(std::io::Error::raw_os_error).unwrap_or(1);
        let message = [b"cannot read file".as_slice(), name].concat();
        upf_error(b"casino2upf", &message, ios)?;
    }
    file
}

/// The program casino2upf. The namelist, the number of the files with
/// wavefunctions and their names come from `input`.
pub fn casino2upf(
    input: &mut impl BufRead,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<()> {
    let mut casino = CasinoPp::default();
    writeln!(stderr, " CASINO2UPF Converter")?;

    let settings = Section::from_input(input, "inputpp")?;
    let mut settings = settings.ok_or("casino2upf: no namelist inputpp")?;
    let pp_data = text::<256>(&mut settings, "pp_data", "pp.data");
    let upf_file = text::<256>(&mut settings, "upf_file", "out.UPF");
    casino.tn_grid = settings.logical("tn_grid", casino.tn_grid)?;
    casino.tn_prefac = settings.optional_real("tn_prefac", casino.tn_prefac)?;
    casino.xmin = settings.optional_real("xmin", casino.xmin)?;
    casino.dx = settings.optional_real("dx", casino.dx)?;
    settings.end()?;

    // Now read in the awfn file names and open the files
    let [nofiles] = integers(input)?;
    let mut wavefile = vec![character::<256>(None); extent(nofiles)];
    let mut waveunit = Vec::new();
    for i in 0..wavefile.len() {
        // The READ inside the loop assigns the entire array each time.
        read_list(input, &mut wavefile)?;
        match &wavefile[i] {
            ListValue::Character { value: Some(n), .. } => waveunit.push(old_file(n)?),
            _ => return Err("casino2upf: missing name of a file with wavefunctions".into()),
        }
    }
    let mut pp_unit = old_file(pp_data.as_bytes())?;
    casino.read_casino(&mut pp_unit, &mut waveunit, stderr)?;

    // convert variables read from CASINO format into those needed by the upf
    // format - add missing quantities
    let mut upf_out = pseudo_upf::default();
    reset_upf(&mut upf_out);
    casino.convert_casino(&mut upf_out)?;
    output_upf(&upf_file, &upf_out, stdout)
}

#[cfg(test)]
mod tests {
    use super::super::casino_pp::tests::{POTENTIALS, awfn};
    use super::super::{converters::read_pseudo, error::UpfStop, storage::array};
    use super::*;
    use crate::ph::io_dyn_mat::tests::Scratch;

    #[test]
    fn the_files_named_in_the_input_become_a_upf_file() {
        let scratch = Scratch::new("casino2upf");
        let [pp_data, s, upf_file] =
            ["pp.data", "awfn_s", "He.UPF"].map(|n| scratch.file(n).to_str().unwrap().to_owned());
        std::fs::write(&pp_data, POTENTIALS).unwrap();
        std::fs::write(&s, awfn(" 1 1 0\n", &[("1S", 0, " 1.0\n 2.0\n 3.0")])).unwrap();
        let input = format!(
            "&inputpp\n pp_data='{pp_data}'\n upf_file='{upf_file}'\n \
             xmin=-2.0, dx=0.5, tn_prefac=1.0\n/\n1\n'{s}'\n"
        );
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        casino2upf(&mut input.as_bytes(), &mut stdout, &mut stderr).unwrap();
        let expected = format!("Output PP file in UPF format :  {upf_file:256}\n");
        assert_eq!(String::from_utf8(stdout).unwrap(), expected);
        let expected = " CASINO2UPF Converter\nPseudopotential successfully read\n";
        assert_eq!(String::from_utf8(stderr).unwrap(), expected);
        let read = read_pseudo(upf_file.as_bytes(), &mut Vec::new()).unwrap();
        let (_, upf) = read.expect("a complete file");
        assert_eq!([upf.xmin, upf.dx], [-2.0, 0.5].map(Some));
        assert_eq!(upf.beta, array([3, 1], vec![0.0, 2.0, -3.0]).unwrap());
    }

    #[test]
    fn each_open_uses_the_corresponding_entry_of_a_fresh_record() {
        let scratch = Scratch::new("casino-records");
        let path = scratch.file("first");
        std::fs::write(&path, "").unwrap();
        let input = format!(
            "&inputpp /\n2\n'{}' unused\nunused missing\n",
            path.display()
        );
        let error = casino2upf(&mut input.as_bytes(), &mut Vec::new(), &mut Vec::new());
        let error = error.unwrap_err();
        assert_eq!(
            error.downcast_ref::<UpfStop>().unwrap().message,
            b"cannot read filemissing"
        );
    }

    #[test]
    fn a_missing_file_stops_with_the_original_message() {
        let input = "&inputpp\n pp_data='no such file'\n/\n0\n";
        let error = casino2upf(&mut input.as_bytes(), &mut Vec::new(), &mut Vec::new());
        let error = error.unwrap_err();
        let stop = error.downcast_ref::<UpfStop>().unwrap();
        assert_eq!(stop.message, b"cannot read fileno such file");
    }
}
