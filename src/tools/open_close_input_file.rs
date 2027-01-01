//! QE 7.6 Modules/open_close_input_file.f90.
//! Copyright (C) 2011-2020 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use crate::fortran::{FChar, list_read::RecordFile, stream, trim};
use std::ffi::{OsStr, OsString};
use std::io::{BufRead, Write};

/// All four command-line spellings accepted in the original.
pub fn input_option(option: &OsStr) -> bool {
    matches!(
        trim(option.as_encoded_bytes()),
        b"-i" | b"-in" | b"-inp" | b"-input"
    )
}

/// An absent or trailing option returns a blank filename.
pub fn get_file_name(args: &[OsString]) -> FChar<256> {
    args.windows(2)
        .find(|pair| input_option(&pair[0]))
        .map(|pair| FChar::from_bytes(pair[1].as_encoded_bytes()))
        .unwrap_or_default()
}

/// Serial non-XML branch without input_file_. Keep the records of stdin
/// in memory in place of the temporary file that close_input_file removes.
pub fn open_input_file(
    args: &[OsString],
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> stream::Result<Option<Vec<u8>>> {
    let input_file = get_file_name(args);
    let name = input_file.trimmed_bytes();
    if name.is_empty() {
        stream::prompt(output, b"     Waiting for input...\n")?;
        let mut bytes = Vec::new();
        if input.read_to_end(&mut bytes).is_err() {
            writeln!(output, "open_input_file: fatal error opening input_tmp.in")?;
            return Ok(None);
        }
        let mut records = RecordFile::from_bytes(&bytes);
        bytes.clear();
        while let Some(line) = records.read_record() {
            let dummy = FChar::<512>::from_bytes(&line);
            bytes.extend_from_slice(dummy.trimmed_bytes());
            bytes.push(b'\n');
        }
        writeln!(output, "     Reading input from standard input")?;
        return Ok(Some(bytes));
    }
    output.write_all(b"     Reading input from ")?;
    output.write_all(name)?;
    writeln!(output)?;
    match stream::read_bytes(name) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(_) => {
            output.write_all(b"open_input_file: fatal error opening ")?;
            output.write_all(name)?;
            writeln!(output)?;
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_input_is_copied_as_trimmed_a512_records() {
        let mut input = b"  a  \r\n\n".to_vec();
        input.extend([b'x'; 513]);
        let bytes = open_input_file(&[], &mut input.as_slice(), &mut Vec::new())
            .unwrap()
            .unwrap();
        assert_eq!(bytes, [b"  a\n\n".as_slice(), &[b'x'; 512], b"\n"].concat());
    }
}
