// Derived from QE 7.6 UtilXlib/clib_wrappers.f90, commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2004-2013 Quantum ESPRESSO group. GNU GPL; see License.

//! Partial port of the original `clib_wrappers` module.
//! `end` is an added Rust indexing helper; `cfile`, `cmd5` and `fmd5` retain
//! original variable names. The returned `fmd5` replaces the Fortran OUT dummy.

use crate::fortran::FChar;
use crate::md5::{Md5FileError, get_md5};

/// Intended byte behavior of the Fortran CHARACTER wrapper. Only trailing
/// spaces are trimmed, an embedded NUL terminates the C filename, and exactly
/// 32 bytes are copied back. This safe adapter does not claim ABI equivalence
/// for the original missing-VALUE call or its undersized error buffer.
#[allow(
    non_upper_case_globals,
    reason = "Retain the original local parameter name"
)]
pub fn md5_from_file(ffile: &[u8]) -> Result<FChar<32>, Md5FileError> {
    const md5_length: usize = 32;
    let end = ffile.iter().rposition(|b| *b != b' ').map_or(0, |i| i + 1);
    let cfile = [&ffile[..end], b"\0"].concat();
    let cmd5 = get_md5(Some(&cfile), 0)?.fixed_output();
    let fmd5: FChar<md5_length> = cmd5;
    Ok(fmd5)
}
