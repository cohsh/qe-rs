//! QE 7.6 Modules/inpfile.f90.
//! Copyright (C) 2002-2020 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::open_close_input_file::get_file_name;
use crate::fortran::{
    FChar,
    stream::{self, Result},
};
use crate::upf::read_ps::filename_path;
use std::{
    ffi::OsString,
    io::{BufRead, Write},
};

/// Resolve a serial input file option or prompt until an existing file is named.
pub fn get_file(
    args: &[OsString],
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> Result<FChar<256>> {
    let mut input_file = get_file_name(args);
    if !input_file.trimmed_bytes().is_empty() {
        return Ok(input_file);
    }
    loop {
        stream::prompt(output, b"     Input file > ")?;
        input_file = stream::filename_record(input)?;
        let name = input_file.trimmed_bytes();
        if name.is_empty() {
            continue;
        }
        if filename_path(name)?.exists() {
            return Ok(input_file);
        }
        output.write_all(name)?;
        writeln!(output, ": file not found")?;
    }
}
