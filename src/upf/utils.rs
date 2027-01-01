//! Byte-preserving port of QE 7.6 `upflib/upf_utils.f90`.
//! Copyright (C) 2020-2026 Quantum ESPRESSO Foundation; GPL-2.0-or-later.

//! `ParsedVersion` and `VersionError` are Rust result/safety records, not QE
//! derived types; runtime record helpers have no original declaration counterpart.

use crate::fortran::list_read::{ListValue, RecordFile};
use crate::fortran::{FChar, find};

/// Convert the 26 ASCII lowercase letters, retaining every other byte.
pub fn capital(string: &[u8]) -> Vec<u8> {
    string.iter().map(u8::to_ascii_uppercase).collect()
}

pub fn lowercase(in_char: u8) -> u8 {
    in_char.to_ascii_lowercase()
}

pub fn isnumeric(in_char: u8) -> bool {
    in_char.is_ascii_digit()
}

/// Fortran INDEX(string2, string1), including trailing spaces and empty needles.
pub fn matches(string1: &[u8], string2: &[u8]) -> bool {
    find(string2, string1).is_some()
}

pub fn imatches(string1: &[u8], string2: &[u8]) -> bool {
    matches(&capital(string1), &capital(string2))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedVersion {
    pub major: Option<i32>,
    pub minor: Option<i32>,
    pub patch: Option<i32>,
    pub ierr: i32,
}

/// The original private helper. GNU integer READ status is retained by list_read.
pub fn version_parse(str: &[u8]) -> ParsedVersion {
    let mut result = ParsedVersion {
        major: Some(0),
        minor: Some(0),
        patch: Some(0),
        ierr: 0,
    };
    if str.iter().all(|&byte| byte == b' ') {
        result.ierr = -1;
        return result;
    }
    let i1 = str.iter().position(|&byte| byte == b'.');
    let i2 = str.iter().rposition(|&byte| byte == b'.');
    let (Some(i1), Some(i2)) = (i1, i2) else {
        result.ierr = 1;
        return result;
    };
    if i1 == i2 {
        result.ierr = 1;
        return result;
    }
    let parts = [&str[..i1], &str[i1 + 1..i2], &str[i2 + 1..]];
    for (part, output) in
        parts
            .into_iter()
            .zip([&mut result.major, &mut result.minor, &mut result.patch])
    {
        let num = FChar::<10>::from_bytes(part);
        // An internal CHARACTER record has an end-of-record even when its
        // final byte is a slash; it is not an unterminated external file.
        let mut record = num.as_bytes().to_vec();
        record.push(b'\n');
        let mut file = RecordFile::from_bytes(&record);
        let mut values = [ListValue::Integer(*output)];
        let status = file.read_values(&mut values);
        if let ListValue::Integer(value) = values[0] {
            *output = value;
        }
        result.ierr = status.iostat;
        if result.ierr != 0 {
            break;
        }
    }
    result
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VersionError {
    /// Fortran default-INTEGER overflow has no defined portable result.
    IntegerOverflow,
}
impl std::fmt::Display for VersionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "UPF version: {self:?}")
    }
}
impl std::error::Error for VersionError {}

/// Preserve the original basis-1000 packing, rather than lexicographic comparison.
/// A default-INTEGER overflow is outside the original's defined domain.
pub fn version_compare(str1: &[u8], str2: &[u8]) -> Result<FChar<10>, VersionError> {
    let version1 = version_parse(str1);
    if version1.ierr != 0 {
        return Ok(FChar::blank());
    }
    let version2 = version_parse(str2);
    if version2.ierr != 0 {
        return Ok(FChar::blank());
    }
    fn pack(version: ParsedVersion) -> Result<i32, VersionError> {
        version
            .major
            .unwrap()
            .checked_mul(1_000_000)
            .and_then(|major| {
                version
                    .minor
                    .unwrap()
                    .checked_mul(1_000)
                    .and_then(|minor| major.checked_add(minor))
            })
            .and_then(|sum| sum.checked_add(version.patch.unwrap()))
            .ok_or(VersionError::IntegerOverflow)
    }
    let icheck1 = pack(version1)?;
    let icheck2 = pack(version2)?;
    Ok(FChar::from_bytes(if icheck1 > icheck2 {
        b"newer"
    } else if icheck1 == icheck2 {
        b"equal"
    } else {
        b"older"
    }))
}

pub fn spdf_to_l(spdf: u8) -> i32 {
    match spdf {
        b's' | b'S' => 0,
        b'p' | b'P' => 1,
        b'd' | b'D' => 2,
        b'f' | b'F' => 3,
        _ => -1,
    }
}

pub fn l_to_spdf(l: i32, flag: Option<bool>) -> u8 {
    if !(0..=3).contains(&l) {
        return b'?';
    }
    if flag.unwrap_or(true) {
        b"SPDF"[l as usize]
    } else {
        b"spdf"[l as usize]
    }
}
