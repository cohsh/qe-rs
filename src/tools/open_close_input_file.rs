//! QE 7.6 Modules/open_close_input_file.f90.
//! Copyright (C) 2011-2020 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use crate::fortran::{FChar, trim};
use std::ffi::{OsStr, OsString};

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
