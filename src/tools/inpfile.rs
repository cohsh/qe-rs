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
    io::{BufRead, Cursor, Write, empty},
};

/// Read from the file that the arguments name instead of the standard
/// input. Nothing can be read if the file is missing.
pub fn input_from_file<'a>(
    args: &[OsString],
    input: &'a mut impl BufRead,
    output: &mut impl Write,
) -> Result<Box<dyn BufRead + 'a>> {
    let input_file = get_file_name(args);
    let name = input_file.trimmed_bytes();
    if name.is_empty() {
        return Ok(Box::new(input));
    }
    if let Ok(bytes) = std::fs::read(filename_path(name)?) {
        return Ok(Box::new(Cursor::new(bytes)));
    }
    output.write_all(b" *** Fatal error: input file ")?;
    output.write_all(name)?;
    output.write_all(b" not found ***\n")?;
    Ok(Box::new(empty()))
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn a_missing_file_leaves_nothing_to_read() {
        let args = ["-i", "absent file"].map(OsString::from);
        for (args, expected, message) in [
            (
                &args[..],
                "",
                " *** Fatal error: input file absent file not found ***\n",
            ),
            (&[], "standard input", ""),
        ] {
            let mut input = "standard input".as_bytes();
            let (mut output, mut text) = (Vec::new(), String::new());
            let mut unit = input_from_file(args, &mut input, &mut output).unwrap();
            unit.read_to_string(&mut text).unwrap();
            drop(unit);
            assert_eq!(
                (text.as_str(), output.as_slice()),
                (expected, message.as_bytes())
            );
        }
    }
}
