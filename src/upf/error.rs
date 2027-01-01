//! Serial branch of QE 7.6 `upflib/upf_error.f90`.
//! Copyright (C) Quantum ESPRESSO group. GPL-2.0-or-later; see License.
//! The original STOP 1 is represented as an error event, which the entry of
//! a program ends with `library_stop`. MPI_ABORT remains the responsibility
//! of future integration.

//! `UpfStop` is a Rust termination-event record, not an original derived type.

use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UpfStop {
    pub routine: Vec<u8>,
    pub message: Vec<u8>,
    pub code: i32,
    pub stdout: Vec<u8>,
}
impl fmt::Display for UpfStop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UPF STOP 1: code {}", self.code)
    }
}
impl std::error::Error for UpfStop {}

/// Preserve original I6 overflow, character bytes, blank records and STOP
/// request. With ierr=0 the source returns without printing anything.
pub fn upf_error(calling_routine: &[u8], message: &[u8], ierr: i32) -> Result<(), UpfStop> {
    if ierr == 0 {
        return Ok(());
    }
    let (routine, message, stdout) =
        crate::diagnostics::stop_records(calling_routine, message, ierr);
    Err(UpfStop {
        routine,
        message,
        code: ierr,
        stdout,
    })
}
