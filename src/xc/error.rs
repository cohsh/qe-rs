// SPDX-License-Identifier: GPL-2.0-or-later
//! Serial branch of QE 7.6 `XClib/xclib_error.f90`, both procedures.
//!
//! Copyright (C) Quantum ESPRESSO group
//!
//! This file is distributed under the terms of the
//! GNU General Public License. See the file `License'
//! in the root directory of the present distribution,
//! or http://www.gnu.org/copyleft/gpl.txt .
//!
//! `STOP 1` is returned as a structured request so callers can retain the
//! diagnostic and state reached before stopping. This is the no-MPI branch;
//! the original MPI_ABORT branch is not implemented or simulated here.

use std::fmt;

/// Positive source error code, its trimmed arguments and the output preceding
/// the source's `STOP 1`. `code` is the argument, not the STOP exit status.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct XclibStop {
    pub routine: Vec<u8>,
    pub message: Vec<u8>,
    pub code: i32,
    pub stdout: Vec<u8>,
}

impl fmt::Display for XclibStop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "XClib STOP 1: error code {}", self.code)
    }
}

impl std::error::Error for XclibStop {}

/// The serial `xclib_error`: nonpositive codes return without output. A
/// positive code produces the exact formatted records and requests `STOP 1`.
/// Character arguments are raw Fortran character bytes; only trailing spaces
/// are removed. I6 overflow is six asterisks.
pub fn xclib_error(calling_routine: &[u8], message: &[u8], ierr: i32) -> Result<(), XclibStop> {
    if ierr <= 0 {
        return Ok(());
    }

    let (routine, message, stdout) =
        crate::diagnostics::stop_records(calling_routine, message, ierr);
    Err(XclibStop {
        routine,
        message,
        code: ierr,
        stdout,
    })
}

/// `xclib_infomsg` formatted bytes for the source's `stdout` unit (6). The
/// source has no TRIM here: every argument byte, including trailing blanks,
/// is retained. The caller owns routing these bytes to its output stream.
pub fn xclib_infomsg(calling_routine: &[u8], message: &[u8]) -> Vec<u8> {
    [
        b"     Message from routine ".as_slice(),
        calling_routine,
        b":\n     ",
        message,
        b"\n",
    ]
    .concat()
}
