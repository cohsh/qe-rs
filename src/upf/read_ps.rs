//! Direct port of QE 7.6 `upflib/read_ps.f90`, procedure `read_ps_new`.
//! Copyright (C) 2008-2023 Quantum ESPRESSO group; GPL-2.0-or-later.
//! Reference: `9f93ddec427d2b9a45bb72d828c6d324f62fcabd`.
//!
//! The dispatcher preserves partial reader output and does not reinterpret an
//! undefined v1 IERR as a positive format-detection result. Original returned
//! statuses, diagnostics, reader STOP requests and safe Rust errors remain
//! distinct. This is the single-processor dispatcher, not `readpp` integration.
//! Original external procedure: `read_ps_new`; no source module is invented.
//! `ReadPs`, format dispatch and byte/path contexts are additional Rust API.
//! Original procedure/dummy names and existing return adaptation are retained.

use super::pseudo_types::{pseudo_upf, reset_upf};
use super::read_ncpp::{NcppError, ReadNcpp};
use super::read_psml_module::{PsmlError, ReadPsml};
use super::read_upf_new_module::{ReadUpfNew, UpfReadError};
use super::read_upf_v1_module::{ReadUpfV1, V1Error};
use super::read_uspp_module::{ReadUspp, UsppError};
use crate::fortran::FChar;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub enum ReadPsError {
    New(UpfReadError),
    V1(V1Error),
    Psml(PsmlError),
    Uspp(UsppError),
    Ncpp(NcppError),
    /// The original v1 INTENT(OUT) argument was not assigned. Testing it in
    /// the Fortran dispatcher is undefined; no legacy success is invented.
    UndefinedV1Status,
    /// An I/O failure without an available positive operating-system status
    /// cannot be mapped to the original OPEN IOSTAT without inventing one.
    OpenStatusUnavailable(std::io::Error),
    /// Reading a connected host file failed. A byte-backed reader cannot
    /// reproduce an arbitrary host I/O failure at an unknown record boundary.
    FileRead(std::io::Error),
    /// Non-Unix platforms require a representable native filename. Unix paths
    /// preserve every raw filename byte, including invalid UTF-8.
    FilenameEncoding,
}

impl fmt::Display for ReadPsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PP dispatcher: {self:?}")
    }
}
impl std::error::Error for ReadPsError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadPsStage {
    New,
    V1,
    Psml,
    Van,
    Rrkj,
    Ncpp,
    Gth,
}

pub enum LegacyReader {
    Uspp(ReadUspp),
    Ncpp(ReadNcpp),
}

/// State of the dispatcher and the modules it calls. Diagnostics and attempts
/// accumulate in call order, as writes to the original shared stdout do.
/// `ierr` describes the most recent call; `None` is never a success status.
pub struct ReadPs {
    pub ierr: Option<i32>,
    pub stdout: Vec<u8>,
    pub attempts: Vec<ReadPsStage>,
    pub new_reader: ReadUpfNew,
    pub v1_reader: Option<ReadUpfV1>,
    pub psml_reader: ReadPsml,
    pub legacy_reader: Option<LegacyReader>,
    v1_connection: Option<File>,
    fallback_connection: Option<File>,
}

impl Default for ReadPs {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) fn filename_path(filename: &[u8]) -> Result<PathBuf, ReadPsError> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        Ok(std::ffi::OsString::from_vec(filename.to_vec()).into())
    }
    #[cfg(not(unix))]
    {
        std::str::from_utf8(filename)
            .map(PathBuf::from)
            .map_err(|_| ReadPsError::FilenameEncoding)
    }
}

/// With ACTION omitted, GNU OPEN tries READWRITE, READ, then WRITE. None of
/// these STATUS='old' attempts creates a missing file.
fn open_old(path: &Path) -> std::io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .or_else(|_| File::open(path))
        .or_else(|_| OpenOptions::new().write(true).open(path))
}

fn positive_open_status(error: std::io::Error) -> Result<i32, ReadPsError> {
    match error.raw_os_error() {
        Some(status) if status > 0 => Ok(status),
        _ => Err(ReadPsError::OpenStatusUnavailable(error)),
    }
}

impl ReadPs {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ierr: None,
            stdout: Vec::new(),
            attempts: Vec::new(),
            new_reader: ReadUpfNew::default(),
            v1_reader: None,
            psml_reader: ReadPsml::default(),
            legacy_reader: None,
            v1_connection: None,
            fallback_connection: None,
        }
    }

    /// A safe error or reader STOP request does not execute the dispatcher's
    /// following CLOSE. The connection remains owned until this state drops.
    #[must_use]
    pub fn fallback_connected(&self) -> bool {
        self.fallback_connection.is_some()
    }

    #[must_use]
    pub fn v1_connected(&self) -> bool {
        self.v1_connection.is_some()
    }

    fn records(&mut self, records: &[Vec<u8>]) {
        for record in records {
            self.stdout.extend_from_slice(record);
            self.stdout.push(b'\n');
        }
    }

    fn file_diagnostic(&mut self, prefix: &[u8], filename: &[u8], suffix: &[u8]) {
        self.stdout.extend_from_slice(prefix);
        self.stdout.extend_from_slice(filename);
        self.stdout.extend_from_slice(suffix);
        self.stdout.push(b'\n');
    }

    /// Translate the fixed CHARACTER(256) dummy, preserving right-blank
    /// trimming, case-sensitive suffixes and the original strict >0 tests.
    ///
    /// The underlying XML opener uses STATUS='unknown': a missing writable
    /// file can be created before format detection. The original v1 missing
    /// header path has undefined IERR, so that path returns a safe error here.
    pub fn read_ps_new(
        &mut self,
        psfile: &[u8],
        upf: &mut pseudo_upf,
        printout: bool,
    ) -> Result<i32, ReadPsError> {
        // INTENT(OUT) deallocates all allocatable components recursively,
        // reinstates declaration initializers, and undefines other scalars.
        // deallocate_pseudo_upf would incorrectly define PAW scalars as zero.
        *upf = pseudo_upf::default();
        reset_upf(upf);
        self.ierr = None;
        let filename = FChar::<256>::from_bytes(psfile);
        let filename = filename.trimmed_bytes();
        let path = filename_path(filename)?;

        self.attempts.push(ReadPsStage::New);
        let first_record = self.new_reader.message_bytes.len();
        let result = self.new_reader.read_upf_new(&path, upf);
        let records = self.new_reader.message_bytes[first_record..].to_vec();
        self.records(&records);
        let mut ierr = result.map_err(ReadPsError::New)?;
        self.ierr = Some(ierr);
        if ierr == 81 {
            self.file_diagnostic(b"read_ps_new: file ", filename, b" could not be opened");
            return Ok(ierr);
        } else if ierr > 0 {
            self.attempts.push(ReadPsStage::V1);
            self.ierr = None;
            // The called routine resets its INOUT structure before OPEN.
            // It does not repeat the dispatcher's INTENT(OUT) initialization.
            reset_upf(upf);
            self.v1_connection =
                Some(open_old(&path).map_err(|e| ReadPsError::V1(V1Error::Io(e)))?);
            let mut input = Vec::new();
            self.v1_connection
                .as_mut()
                .expect("connection was just assigned")
                .read_to_end(&mut input)
                .map_err(ReadPsError::FileRead)?;
            self.v1_reader = Some(ReadUpfV1::from_bytes(&input));
            let reader = self.v1_reader.as_mut().expect("reader was just assigned");
            let result = reader.read_upf_v1(upf);
            let records = reader.messages.clone();
            self.records(&records);
            let status = result.map_err(ReadPsError::V1)?;
            // The normal v1 routine ends at CLOSE even for positive IERR.
            self.v1_connection = None;
            ierr = status.ok_or(ReadPsError::UndefinedV1Status)?;
            if ierr == 0 {
                ierr = -1;
            }
            self.ierr = Some(ierr);
        }

        if ierr > 0 {
            match open_old(&path) {
                Ok(file) => self.fallback_connection = Some(file),
                Err(error) => {
                    ierr = positive_open_status(error)?;
                    self.ierr = Some(ierr);
                    self.file_diagnostic(b"readpp: file ", filename, b" could not be read");
                    return Ok(ierr);
                }
            }
            // The successful OPEN sets IOSTAT=0 before a reader receives the
            // same variable as its output argument.
            self.ierr = Some(0);
            ierr = self.read_legacy(filename, &path, upf)?;
            self.fallback_connection = None;
            self.ierr = Some(ierr);
            if ierr > 0 {
                self.file_diagnostic(b"readpp: file ", filename, b" could not be read");
                return Ok(ierr);
            }
        }

        if printout {
            let format = match ierr {
                0 => b"file format is UPF xml (experimental)".as_slice(),
                -1 => b"file format is UPF v.1",
                -2 => b"file format is UPF v.2",
                -3 => b"file format is PSML (experimental)",
                -4 => b"file format is Vanderbilt US PP",
                -5 => b"file format is RRKJ3",
                -6 => b"file format is old PWscf NC format",
                -7 => b"file format is GTH (Goedecker-Teter-Hutter)",
                _ => b"file format could not be determined",
            };
            self.stdout.extend_from_slice(format);
            self.stdout.push(b'\n');
        }
        Ok(ierr)
    }

    fn read_legacy(
        &mut self,
        filename: &[u8],
        path: &Path,
        upf: &mut pseudo_upf,
    ) -> Result<i32, ReadPsError> {
        if filename.ends_with(b".psml") {
            self.attempts.push(ReadPsStage::Psml);
            self.ierr = Some(0);
            // Both original readers USE the same xmltools module. Keep a
            // single XML state even when PSML stops with an open XML unit.
            std::mem::swap(&mut self.new_reader.xml, &mut self.psml_reader.xml);
            let first_record = self.psml_reader.messages.len();
            let result = self.psml_reader.read_psml(path, upf);
            std::mem::swap(&mut self.new_reader.xml, &mut self.psml_reader.xml);
            let records = self.psml_reader.messages[first_record..].to_vec();
            self.records(&records);
            if let Err(PsmlError::OriginalStop { ierr, .. }) = &result {
                self.ierr = Some(*ierr);
            }
            let ierr = result.map_err(ReadPsError::Psml)?;
            return Ok(if ierr == 0 { -3 } else { ierr });
        }
        if filename.ends_with(b".gth") || filename.ends_with(b".GTH") {
            self.attempts.push(ReadPsStage::Gth);
            // readgth is deliberately deferred to the caller, as in QE.
            return Ok(-7);
        }

        let mut input = Vec::new();
        self.fallback_connection
            .as_mut()
            .expect("legacy dispatch follows a successful OPEN")
            .read_to_end(&mut input)
            .map_err(ReadPsError::FileRead)?;
        if filename.ends_with(b".vdb") || filename.ends_with(b".van") {
            self.attempts.push(ReadPsStage::Van);
            self.read_uspp(&input, upf, false)
        } else if filename.ends_with(b".RRKJ3") {
            self.attempts.push(ReadPsStage::Rrkj);
            self.read_uspp(&input, upf, true)
        } else {
            self.attempts.push(ReadPsStage::Ncpp);
            // The original reader defines IERR=1 at entry.
            self.ierr = Some(1);
            let mut reader = ReadNcpp::from_bytes(&input);
            let result = reader.read_ncpp(upf);
            self.records(&reader.messages);
            self.legacy_reader = Some(LegacyReader::Ncpp(reader));
            let ierr = result.map_err(ReadPsError::Ncpp)?;
            Ok(if ierr == 0 { -6 } else { ierr })
        }
    }

    fn read_uspp(
        &mut self,
        input: &[u8],
        upf: &mut pseudo_upf,
        rrkj: bool,
    ) -> Result<i32, ReadPsError> {
        let mut reader = ReadUspp::from_bytes(input);
        let result = if rrkj {
            reader.readrrkj(upf)
        } else {
            reader.readvan(upf)
        };
        self.stdout.extend_from_slice(&reader.stdout);
        self.ierr = reader.ierr;
        self.legacy_reader = Some(LegacyReader::Uspp(reader));
        let ierr = result.map_err(ReadPsError::Uspp)?;
        Ok(if ierr == 0 {
            if rrkj { -5 } else { -4 }
        } else {
            ierr
        })
    }
}
