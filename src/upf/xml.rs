// Direct port of QE 7.6 upflib/xmltools.f90.
// Copyright (C) 2020-2021 Quantum ESPRESSO group. GPL-2.0-or-later; see License.
// Reference commit: 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.

//! Stateful record-oriented XML tools with the original scanning semantics.

//! `XmlTools` owns original module SAVE state; `XmlFile`, errors, presence flags
//! and record/definedness helpers are Rust additions, not original derived types.

#![allow(
    non_snake_case,
    non_upper_case_globals,
    non_camel_case_types,
    reason = "Preserve exact QE declaration spelling"
)]

use crate::fortran::formatted_write::{exponent_parts, scientific_field};
use crate::fortran::list_read::{ListValue, RecordFile};
use crate::fortran::{Complex64, FArray, FChar, find, trim};
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const maxline: usize = 1024;
const maxdim: usize = 1040;
const maxlength: usize = 80;
const maxlevel: i32 = 9;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum XmlError {
    Io(String),
    ReadRuntime(i32),
    UndefinedReferenceDomain(String),
}

impl fmt::Display for XmlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl Error for XmlError {}
impl From<std::io::Error> for XmlError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

fn adjusted(bytes: &[u8]) -> &[u8] {
    let bytes = trim(bytes);
    let first = bytes.iter().position(|&x| x != b' ').unwrap_or(bytes.len());
    &bytes[first..]
}
fn domain(message: &str) -> XmlError {
    XmlError::UndefinedReferenceDomain(message.into())
}

/// The original deliberately uses lossy XML escaping.
#[must_use]
pub fn xml_protect(data_in: &[u8]) -> Vec<u8> {
    adjusted(data_in)
        .iter()
        .map(|&c| match c {
            b'&' => b'@',
            b'<' | b'>' => b'*',
            b'"' => b'\'',
            _ => c,
        })
        .collect()
}
#[must_use]
pub fn i2c(i: i32) -> Vec<u8> {
    i.to_string().into_bytes()
}
#[must_use]
pub fn l2c(l: bool) -> Vec<u8> {
    if l {
        b"true".to_vec()
    } else {
        b"false".to_vec()
    }
}
/// GNU binary64 list-directed character conversion used by the oracle build.
/// Byte compatibility is processor dependent and is validated separately.
#[must_use]
pub fn r2c(f: f64) -> Vec<u8> {
    if f.is_nan() {
        return b"NaN".to_vec();
    }
    if f.is_infinite() {
        return if f.is_sign_negative() {
            b"-Infinity".to_vec()
        } else {
            b"Infinity".to_vec()
        };
    }
    let (mantissa, exp) = exponent_parts(f, 16);
    if f == 0.0 || (-1..=16).contains(&exp) {
        let precision = if f == 0.0 { 16 } else { (16 - exp) as usize };
        let mut text = format!("{f:.precision$}");
        if precision == 0 {
            text.push('.');
        }
        text.into_bytes()
    } else {
        format!("{mantissa}E{exp:+04}").into_bytes()
    }
}
fn es24(value: f64) -> Vec<u8> {
    scientific_field(value, 24, 15, None, true).expect("fixed ES24.15 width")
}
pub(crate) fn list_field(value: f64) -> Vec<u8> {
    let text = r2c(value);
    if value.is_finite() && !text.contains(&b'E') {
        [vec![b' '; 21 - text.len()], text, vec![b' '; 5]].concat()
    } else {
        [vec![b' '; 26 - text.len()], text].concat()
    }
}

/// The status of a routine that writes a tag. The original prints a message
/// and continues after a failed write.
pub(crate) fn written(status: Result<i32, XmlError>) -> crate::fortran::stream::Result<()> {
    let status = status?;
    if status > 0 {
        return Err(format!("cannot write a tag of the XML file ({status})").into());
    }
    Ok(())
}

/// The end of a file since the first of its WRITE statements.
struct XmlOutput {
    handle: std::fs::File,
    /// Complete records of the file.
    position: usize,
    /// The last record awaits its end after ADVANCE='no'.
    pending: bool,
}

impl XmlOutput {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.handle.write_all(bytes)?;
        self.position += bytes.iter().filter(|&&x| x == b'\n').count();
        self.pending = bytes.last().map_or(self.pending, |&x| x != b'\n');
        Ok(())
    }
    fn finish(&mut self) -> std::io::Result<()> {
        if self.pending {
            self.write(b"\n")?;
        }
        Ok(())
    }
}

impl Drop for XmlOutput {
    fn drop(&mut self) {
        // Formatted nonadvancing output receives its final record terminator
        // when the Fortran runtime closes connected units at program exit.
        let _ = self.finish();
    }
}

struct XmlFile {
    path: PathBuf,
    /// The file as of its last READ, REWIND or BACKSPACE.
    records: RecordFile,
    /// Present from a WRITE statement to the next statement of another kind.
    output: Option<XmlOutput>,
    readable: bool,
    writable: bool,
}

impl XmlFile {
    fn position(&self) -> usize {
        self.output
            .as_ref()
            .map_or(self.records.position(), |output| output.position)
    }
    /// The records for a statement that reads or moves within the file.
    fn input(&mut self) -> Result<&mut RecordFile, XmlError> {
        if let Some(mut output) = self.output.take() {
            output.finish()?;
            self.records = RecordFile::from_bytes(&std::fs::read(&self.path)?);
            self.records
                .set_position(output.position)
                .map_err(|e| domain(&e.to_string()))?;
        }
        Ok(&mut self.records)
    }
    fn write(&mut self, bytes: &[u8]) -> Result<(), XmlError> {
        if !self.writable {
            return Err(XmlError::Io("write to an ACTION=READ connection".into()));
        }
        let output = match self.output.take() {
            Some(output) => output,
            None => self.start_output()?,
        };
        Ok(self.output.insert(output).write(bytes)?)
    }
    /// A sequential WRITE makes its record the last one of the file.
    fn start_output(&self) -> std::io::Result<XmlOutput> {
        let position = self.records.position();
        let bytes = if position == 0 {
            Vec::new()
        } else {
            std::fs::read(&self.path)?
        };
        let kept: Vec<_> = bytes
            .split_inclusive(|&x| x == b'\n')
            .take(position)
            .collect();
        let offset = kept.iter().map(|record| record.len()).sum::<usize>();
        let mut handle = std::fs::OpenOptions::new().write(true).open(&self.path)?;
        handle.set_len(offset as u64)?;
        handle.seek(SeekFrom::End(0))?;
        if kept.last().is_some_and(|record| !record.ends_with(b"\n")) {
            handle.write_all(b"\n")?;
        }
        Ok(XmlOutput {
            handle,
            position,
            pending: false,
        })
    }
}

/// One instance represents the complete original Fortran module state.
pub struct XmlTools {
    files: BTreeMap<i32, XmlFile>,
    xmlunit: i32,
    xmlsave: i32,
    nopen: i32,
    nlevel: i32,
    level0: i32,
    open_tags: Vec<Vec<u8>>,
    line: Vec<u8>,
    eot: i32,
    nattr: usize,
    attrlist: Option<Vec<u8>>,
    messages: Vec<Vec<u8>>,
    complex_component_defined: Vec<[bool; 2]>,
}

impl Default for XmlTools {
    fn default() -> Self {
        Self::new()
    }
}

impl XmlTools {
    #[must_use]
    pub fn new() -> Self {
        Self {
            files: BTreeMap::new(),
            xmlunit: -1,
            xmlsave: -1,
            nopen: 0,
            nlevel: -1,
            level0: 0,
            open_tags: vec![Vec::new(); 10],
            line: vec![b' '; maxdim],
            eot: 0,
            nattr: 0,
            attrlist: None,
            messages: Vec::new(),
            complex_component_defined: Vec::new(),
        }
    }
    pub fn take_messages(&mut self) -> Vec<String> {
        std::mem::take(&mut self.messages)
            .into_iter()
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
            .collect()
    }
    /// Drain byte-exact Fortran diagnostics. The String convenience API is lossy.
    pub fn take_message_bytes(&mut self) -> Vec<Vec<u8>> {
        std::mem::take(&mut self.messages)
    }
    fn message(&mut self, value: impl AsRef<[u8]>) {
        self.messages.push(value.as_ref().to_vec());
    }
    /// Definedness of real/imaginary components in the most recent complex READ.
    /// FArray's whole-element mask is true only when both components are defined.
    #[must_use]
    pub fn complex_component_defined(&self) -> &[[bool; 2]] {
        &self.complex_component_defined
    }
    #[must_use]
    pub fn active_unit(&self) -> i32 {
        self.xmlunit
    }
    #[must_use]
    pub fn level(&self) -> i32 {
        self.nlevel
    }
    fn current(&mut self) -> Result<&mut XmlFile, XmlError> {
        self.files
            .get_mut(&self.xmlunit)
            .ok_or_else(|| domain("XML operation on an unopened unit"))
    }
    pub fn position(&mut self) -> Result<usize, XmlError> {
        Ok(self.current()?.position())
    }
    pub fn rewind(&mut self) -> Result<(), XmlError> {
        self.current()?.input()?.rewind();
        Ok(())
    }
    pub fn backspace(&mut self) -> Result<(), XmlError> {
        self.current()?.input()?.backspace();
        Ok(())
    }
    fn read_line(&mut self) -> Result<bool, XmlError> {
        if !self.current()?.readable {
            return Err(XmlError::ReadRuntime(5007));
        }
        let (iostat, record) = self.current()?.input()?.read_raw_result();
        if iostat > 0 {
            return Err(XmlError::ReadRuntime(iostat));
        }
        if let Some(record) = record {
            self.line.fill(b' ');
            let n = record.len().min(maxdim);
            self.line[..n].copy_from_slice(&record[..n]);
            Ok(true)
        } else {
            Ok(false)
        }
    }
    fn c(&self, index: usize) -> u8 {
        self.line.get(index).copied().unwrap_or(b' ')
    }
    fn tag_at_level(&self) -> Result<&[u8], XmlError> {
        usize::try_from(self.nlevel)
            .ok()
            .and_then(|i| self.open_tags.get(i))
            .map(Vec::as_slice)
            .ok_or_else(|| domain("open_tags index outside 0:9"))
    }

    /// STATUS='unknown': an absent file is created, matching the original.
    pub fn xml_open_file(&mut self, filexml: &Path) -> i32 {
        if self.nopen > 1 {
            self.message(
                [
                    b"cannot open file ".as_slice(),
                    filexml.as_os_str().as_encoded_bytes(),
                    b": two xml files already opened",
                ]
                .concat(),
            );
            return -1;
        }
        let opened = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(filexml);
        // With omitted ACTION, GNU OPEN first attempts READWRITE, then READ,
        // then WRITE. In particular, a read-only UPF remains readable.
        let connection = if opened.is_ok() {
            std::fs::read(filexml).ok().map(|bytes| (bytes, true, true))
        } else if let Ok(bytes) = std::fs::read(filexml) {
            Some((bytes, true, false))
        } else if std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(filexml)
            .is_ok()
        {
            Some((Vec::new(), false, true))
        } else {
            None
        };
        let Some((bytes, readable, writable)) = connection else {
            self.xmlunit = -1;
            self.attrlist = None;
            return -1;
        };
        let mut iun = -10;
        while self.files.contains_key(&iun) {
            iun -= 1;
        }
        self.files.insert(
            iun,
            XmlFile {
                path: filexml.into(),
                records: RecordFile::from_bytes(&bytes),
                output: None,
                readable,
                writable,
            },
        );
        self.nopen += 1;
        if self.nopen > 1 {
            self.xmlsave = self.xmlunit;
            self.level0 = self.nlevel;
        } else {
            self.nlevel = 0;
            self.open_tags[0] = b"root".to_vec();
        }
        self.xmlunit = iun;
        self.attrlist = None;
        iun
    }
    pub fn xml_closefile(&mut self) -> Result<(), XmlError> {
        if self.xmlunit == -1 {
            return Ok(());
        }
        if let Some(output) = &mut self.current()?.output {
            output.finish()?;
        }
        self.files.remove(&self.xmlunit);
        self.xmlunit = self.xmlsave;
        self.nopen -= 1;
        self.xmlsave = -1;
        if self.nlevel > self.level0 {
            let tag = self.tag_at_level()?.to_vec();
            self.message(
                [
                    format!("warning: file closed at level {} with tag ", self.nlevel).as_bytes(),
                    &tag,
                    b" open",
                ]
                .concat(),
            );
        }
        if self.nopen == 1 {
            self.nlevel = self.level0;
        } else {
            self.level0 = 0;
        }
        Ok(())
    }

    pub fn xmlr_opentag(&mut self, tag: &[u8], with_ierr: bool) -> Result<i32, XmlError> {
        self.nattr = 0;
        self.attrlist = None;
        let tag = trim(tag);
        let needle = [b"<".as_slice(), tag].concat();
        for ntry in 1..=2 {
            let mut stat = 0;
            self.eot = -1;
            let mut parsing_error = false;
            while self.read_line()? {
                let ll = trim(&self.line).len();
                if ll > maxline {
                    self.message(" xmlr_opentag: severe error, line too long");
                    return Ok(3);
                }
                let mut j = 0;
                let mut j0 = 0;
                while j < ll {
                    if stat == 0 {
                        if let Some(i) = find(&self.line[j..], &needle) {
                            j += i + tag.len() + 1;
                            if j >= ll {
                                stat = 1;
                                break;
                            }
                            if self.c(j) == b' '
                                || self.c(j) == b'>'
                                || (self.c(j) == b'/' && self.c(j + 1) == b'>')
                            {
                                stat = 1;
                            }
                        } else {
                            break;
                        }
                    } else if self.c(j) == b' ' {
                        j += 1;
                        j0 = j;
                    } else if self.c(j) == b'/' && self.c(j + 1) == b'>' {
                        self.eot = 0;
                        return Ok(if ntry == 1 { -1 } else { -11 });
                    } else if self.c(j) == b'>' {
                        self.eot = (j + 2) as i32;
                        self.nlevel += 1;
                        let status = if ntry == 1 { 0 } else { -10 };
                        if self.nlevel > maxlevel {
                            self.message(" xmlr_opentag: severe error, too many levels");
                            return Ok(4);
                        }
                        let mut stored = tag[..tag.len().min(maxlength)].to_vec();
                        stored.truncate(maxlength);
                        self.open_tags[self.nlevel as usize] = stored;
                        return Ok(status);
                    } else if self.c(j) == b'=' {
                        self.nattr += 1;
                        let piece = self.line[j0..=j].to_vec();
                        if self.nattr == 1 {
                            self.attrlist = Some(piece);
                        } else {
                            let list = self.attrlist.get_or_insert_default();
                            list.push(b' ');
                            list.extend(piece);
                        }
                        j += 1;
                    } else if self.c(j) == b'\'' || self.c(j) == b'"' {
                        let quote = self.c(j);
                        if let Some(i) = self.line[j + 1..].iter().position(|&c| c == quote) {
                            let piece = self.line[j..=j + i + 1].to_vec();
                            self.attrlist
                                .as_mut()
                                .ok_or_else(|| domain("quote before attribute allocation"))?
                                .extend(piece);
                            j += i + 2;
                        } else {
                            parsing_error = true;
                            break;
                        }
                    } else {
                        j += 1;
                    }
                }
                if parsing_error {
                    break;
                }
            }
            if stat == 0 {
                if with_ierr {
                    self.rewind()?;
                    if ntry == 1 {
                        continue;
                    }
                } else {
                    self.message(
                        [b" end of file reached, tag ".as_slice(), tag, b" not found"].concat(),
                    );
                }
                return Ok(1);
            }
            self.message(" xmlr_opentag: severe parsing error");
            return Ok(2);
        }
        unreachable!("at most two attempts")
    }

    pub fn xmlr_closetag(&mut self, tag: Option<&[u8]>, _with_ierr: bool) -> Result<i32, XmlError> {
        if self.nlevel < 0 {
            self.message("xmlr_closetag: severe error, closing tag that was never opened");
        }
        let tag = match tag {
            Some(tag) => trim(tag).to_vec(),
            None => self.tag_at_level()?.to_vec(),
        };
        let needle = [b"</".as_slice(), tag.as_slice()].concat();
        let mut stat = 0;
        while self.read_line()? {
            let ll = trim(&self.line).len();
            if ll > maxline {
                self.message(" Fatal error: line too long");
                return Ok(2);
            }
            let mut j = 0;
            while j < ll {
                if stat == 0 {
                    if let Some(i) = find(&self.line[j..], &needle) {
                        j += i + tag.len() + 2;
                        if j >= ll {
                            stat = 1;
                            break;
                        }
                        if self.c(j) == b' ' || self.c(j) == b'>' {
                            stat = 1;
                        }
                    } else {
                        break;
                    }
                } else if self.c(j) == b' ' {
                    j += 1;
                } else if self.c(j) == b'>' {
                    self.nlevel -= 1;
                    return Ok(0);
                } else {
                    return Err(domain(
                        "xmlr_closetag would make no progress on malformed closing tag",
                    ));
                }
            }
        }
        self.message(" end of file reached, closing tag not found");
        Ok(1)
    }

    pub fn get_c_attr<const N: usize>(&mut self, attrname: &[u8]) -> FChar<N> {
        let Some(attrlist) = &self.attrlist else {
            return FChar::blank();
        };
        let length = trim(attrlist).len();
        let mut j0 = 0;
        while j0 < length.saturating_sub(1) {
            let Some(j1) = find(&attrlist[j0..], b"=") else {
                return FChar::blank();
            };
            let quote_position = j0 + j1 + 1;
            let Some(&quote) = attrlist.get(quote_position) else {
                return FChar::blank();
            };
            if quote != b'\'' && quote != b'"' {
                return FChar::blank();
            }
            let found = trim(attrname) == adjusted(&attrlist[j0..j0 + j1]);
            j0 = quote_position + 1;
            let Some(j1) = attrlist[j0..].iter().position(|&c| c == quote) else {
                return FChar::blank();
            };
            if found {
                return FChar::from_bytes(adjusted(&attrlist[j0..j0 + j1]));
            }
            j0 += j1 + 1;
        }
        FChar::blank()
    }

    fn attr_value(
        &mut self,
        name: &[u8],
        value: ListValue,
        expected: &str,
    ) -> Result<ListValue, XmlError> {
        let text = self.get_c_attr::<80>(name);
        if text.trimmed_bytes().is_empty() {
            return Ok(value);
        }
        let mut file = RecordFile::from_internal_bytes(text.as_bytes());
        let initial = match value {
            ListValue::Integer(_) => ListValue::Integer(None),
            ListValue::Real(_) => ListValue::Real(None),
            ListValue::Logical(_) => ListValue::Logical(None),
            _ => unreachable!(),
        };
        let mut values = [initial];
        let result = file.read_values(&mut values);
        if result.iostat < 0 {
            // The original internal READ has ERR= but neither END= nor
            // IOSTAT=. Endfile is a runtime failure, not the ERR default path.
            return Err(XmlError::ReadRuntime(result.iostat));
        }
        if result.iostat > 0 {
            self.message(
                [
                    b"Error reading attribute ".as_slice(),
                    trim(name),
                    b": expected ",
                    expected.as_bytes(),
                    b", found ",
                    text.trimmed_bytes(),
                ]
                .concat(),
            );
            Ok(value)
        } else {
            Ok(values[0].clone())
        }
    }
    pub fn get_i_attr_option(&mut self, attrname: &[u8]) -> Result<Option<i32>, XmlError> {
        match self.attr_value(attrname, ListValue::Integer(Some(0)), "integer")? {
            ListValue::Integer(value) => Ok(value),
            _ => unreachable!(),
        }
    }
    pub fn get_r_attr_option(&mut self, attrname: &[u8]) -> Result<Option<f64>, XmlError> {
        match self.attr_value(attrname, ListValue::Real(Some(0.0)), "real")? {
            ListValue::Real(value) => Ok(value),
            _ => unreachable!(),
        }
    }
    pub fn get_l_attr_option(&mut self, attrname: &[u8]) -> Result<Option<bool>, XmlError> {
        match self.attr_value(attrname, ListValue::Logical(Some(false)), "logical")? {
            ListValue::Logical(value) => Ok(value),
            _ => unreachable!(),
        }
    }
    pub fn get_i_attr(&mut self, attrname: &[u8]) -> Result<i32, XmlError> {
        self.get_i_attr_option(attrname)?
            .ok_or_else(|| domain("undefined integer attribute"))
    }
    pub fn get_r_attr(&mut self, attrname: &[u8]) -> Result<f64, XmlError> {
        self.get_r_attr_option(attrname)?
            .ok_or_else(|| domain("undefined real attribute"))
    }
    pub fn get_l_attr(&mut self, attrname: &[u8]) -> Result<bool, XmlError> {
        self.get_l_attr_option(attrname)?
            .ok_or_else(|| domain("undefined logical attribute"))
    }

    pub fn readtag_c<const N: usize>(
        &mut self,
        tag: &[u8],
        cval: &mut FChar<N>,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        let mut ierr = self.xmlr_opentag(tag, with_ierr)?;
        *cval = FChar::blank();
        if self.eot < 0 {
            if !with_ierr {
                self.message(" end of file reached, tag not found");
            }
            return Ok(1);
        }
        if self.eot == 0 {
            return Ok(ierr);
        }
        loop {
            let j = if self.eot as usize > trim(&self.line).len() {
                if !self.read_line()? {
                    if !with_ierr {
                        self.message(
                            [
                                b" end of file reached, tag </".as_slice(),
                                trim(tag),
                                b"> not found",
                            ]
                            .concat(),
                        );
                    }
                    return Ok(1);
                }
                0
            } else {
                (self.eot - 1) as usize
            };
            let needle = [b"</".as_slice(), trim(tag)].concat();
            if let Some(i) = find(&self.line[j..], &needle) {
                let end = j + i + trim(tag).len() + 2;
                if adjusted(&self.line[end..]).first().copied() != Some(b'>') {
                    if with_ierr {
                        ierr = 2;
                    } else {
                        self.message(
                            [b" tag ".as_slice(), trim(tag), b" not correctly closed"].concat(),
                        );
                    }
                } else if i > 0 {
                    let joined = [cval.trimmed_bytes(), adjusted(&self.line[j..j + i])].concat();
                    *cval = FChar::from_bytes(&joined);
                }
                self.nlevel -= 1;
                return Ok(ierr);
            }
            let joined = [cval.trimmed_bytes(), adjusted(&self.line[j..])].concat();
            *cval = FChar::from_bytes(&joined);
            self.eot = (maxline + 1) as i32;
            if trim(&self.line).len() > maxline {
                return Err(domain(
                    "readtag_c would repeatedly scan the same oversized value record",
                ));
            }
        }
    }

    fn scalar(
        &mut self,
        tag: &[u8],
        with_ierr: bool,
        mut value: ListValue,
    ) -> Result<(i32, ListValue), XmlError> {
        let mut text = FChar::<80>::blank();
        let status = self.readtag_c(tag, &mut text, with_ierr)?;
        if text.trimmed_bytes().is_empty() {
            value = match value {
                ListValue::Integer(_) => ListValue::Integer(Some(0)),
                ListValue::Real(_) => ListValue::Real(Some(0.0)),
                ListValue::Logical(_) => ListValue::Logical(Some(false)),
                _ => unreachable!(),
            };
            return Ok((status, value));
        }
        let mut records = RecordFile::from_internal_bytes(text.as_bytes());
        let mut values = [value];
        let result = records.read_values(&mut values);
        if result.iostat != 0 {
            return Err(XmlError::ReadRuntime(result.iostat));
        }
        Ok((status, values[0].clone()))
    }
    pub fn readtag_i_option(
        &mut self,
        name: &[u8],
        ival: &mut Option<i32>,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        *ival = None;
        let (ierr, returned) = self.scalar(name, with_ierr, ListValue::Integer(None))?;
        if let ListValue::Integer(v) = returned {
            *ival = v;
        }
        Ok(ierr)
    }
    pub fn readtag_r_option(
        &mut self,
        name: &[u8],
        rval: &mut Option<f64>,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        *rval = None;
        let (ierr, returned) = self.scalar(name, with_ierr, ListValue::Real(None))?;
        if let ListValue::Real(v) = returned {
            *rval = v;
        }
        Ok(ierr)
    }
    pub fn readtag_l_option(
        &mut self,
        name: &[u8],
        lval: &mut Option<bool>,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        *lval = None;
        let (ierr, returned) = self.scalar(name, with_ierr, ListValue::Logical(None))?;
        if let ListValue::Logical(v) = returned {
            *lval = v;
        }
        Ok(ierr)
    }
    pub fn readtag_i(
        &mut self,
        name: &[u8],
        ival: &mut i32,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        let mut v = None;
        let ierr = self.readtag_i_option(name, &mut v, with_ierr)?;
        *ival = v.ok_or_else(|| domain("undefined scalar integer READ"))?;
        Ok(ierr)
    }
    pub fn readtag_r(
        &mut self,
        name: &[u8],
        rval: &mut f64,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        let mut v = None;
        let ierr = self.readtag_r_option(name, &mut v, with_ierr)?;
        *rval = v.ok_or_else(|| domain("undefined scalar real READ"))?;
        Ok(ierr)
    }
    pub fn readtag_l(
        &mut self,
        name: &[u8],
        lval: &mut bool,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        let mut v = None;
        let ierr = self.readtag_l_option(name, &mut v, with_ierr)?;
        *lval = v.ok_or_else(|| domain("undefined scalar logical READ"))?;
        Ok(ierr)
    }

    fn copy_real<const R: usize>(
        array: &mut FArray<f64, R>,
        values: &[ListValue],
    ) -> Result<(), XmlError> {
        for (index, value) in values.iter().enumerate() {
            if let ListValue::Real(Some(value)) = value {
                array
                    .set_linear(index, *value)
                    .map_err(|e| domain(&e.to_string()))?;
            } else {
                array
                    .set_linear_undefined(index)
                    .map_err(|e| domain(&e.to_string()))?;
            }
        }
        Ok(())
    }
    /// A direct external list-directed READ, preserving existing null destinations.
    pub fn read_real_record<const R: usize>(
        &mut self,
        array: &mut FArray<f64, R>,
    ) -> Result<(), XmlError> {
        if !self.current()?.readable {
            return Err(XmlError::ReadRuntime(5007));
        }
        let mut values: Vec<_> = array
            .data()
            .iter()
            .zip(array.defined())
            .map(|(&v, &d)| ListValue::Real(d.then_some(v)))
            .collect();
        let result = self.current()?.input()?.read_values(&mut values);
        Self::copy_real(array, &values)?;
        if result.iostat != 0 {
            return Err(XmlError::ReadRuntime(result.iostat));
        }
        Ok(())
    }
    pub fn readtag_iv(
        &mut self,
        name: &[u8],
        ivec: &mut FArray<i32, 1>,
        _with_ierr: bool,
    ) -> Result<i32, XmlError> {
        for index in 0..ivec.data().len() {
            ivec.set_linear_undefined(index)
                .map_err(|e| domain(&e.to_string()))?;
        }
        let ier_ = self.xmlr_opentag(name, true)?;
        if ier_ == 0 || ier_ == -10 {
            let mut values = vec![ListValue::Integer(None); ivec.data().len()];
            let result = self.current()?.input()?.read_values(&mut values);
            for (index, value) in values.iter().enumerate() {
                if let ListValue::Integer(Some(value)) = value {
                    ivec.set_linear(index, *value)
                        .map_err(|e| domain(&e.to_string()))?;
                }
            }
            if result.iostat != 0 {
                return Err(XmlError::ReadRuntime(result.iostat));
            }
            self.xmlr_closetag(None, false)?;
        } else {
            ivec.fill(0);
        }
        Ok(ier_)
    }
    fn readtag_real<const R: usize>(
        &mut self,
        tag: &[u8],
        array: &mut FArray<f64, R>,
        small_vector: bool,
    ) -> Result<i32, XmlError> {
        for index in 0..array.data().len() {
            array
                .set_linear_undefined(index)
                .map_err(|e| domain(&e.to_string()))?;
        }
        let mut values = vec![ListValue::Real(None); array.data().len()];
        if small_vector && array.data().len() <= 3 {
            let mut text = FChar::<90>::blank();
            let status = self.readtag_c(tag, &mut text, true)?;
            if status == 0 && !text.trimmed_bytes().is_empty() {
                let result =
                    RecordFile::from_internal_bytes(text.as_bytes()).read_values(&mut values);
                Self::copy_real(array, &values)?;
                Ok(result.iostat)
            } else {
                array.fill(0.0);
                Ok(status)
            }
        } else {
            let status = self.xmlr_opentag(tag, true)?;
            if status == 0 || status == -10 {
                let result = self.current()?.input()?.read_values(&mut values);
                Self::copy_real(array, &values)?;
                if !small_vector && result.iostat != 0 {
                    return Err(XmlError::ReadRuntime(result.iostat));
                }
                self.xmlr_closetag(None, false)?;
                Ok(if small_vector { result.iostat } else { status })
            } else {
                array.fill(0.0);
                Ok(status)
            }
        }
    }
    pub fn readtag_rv(
        &mut self,
        name: &[u8],
        rvec: &mut FArray<f64, 1>,
        _with_ierr: bool,
    ) -> Result<i32, XmlError> {
        self.readtag_real(name, rvec, true)
    }
    pub fn readtag_rm(
        &mut self,
        name: &[u8],
        rmat: &mut FArray<f64, 2>,
        _with_ierr: bool,
    ) -> Result<i32, XmlError> {
        self.readtag_real(name, rmat, false)
    }
    pub fn readtag_rt(
        &mut self,
        name: &[u8],
        rtens: &mut FArray<f64, 3>,
        _with_ierr: bool,
    ) -> Result<i32, XmlError> {
        self.readtag_real(name, rtens, false)
    }
    fn readtag_complex<const R: usize>(
        &mut self,
        tag: &[u8],
        array: &mut FArray<Complex64, R>,
    ) -> Result<i32, XmlError> {
        self.complex_component_defined = vec![[false; 2]; array.data().len()];
        for index in 0..array.data().len() {
            array
                .set_linear_undefined(index)
                .map_err(|e| domain(&e.to_string()))?;
        }
        let status = self.xmlr_opentag(tag, true)?;
        if status == 0 || status == -10 {
            let mut values = vec![ListValue::Real(None); array.data().len() * 2];
            let result = self.current()?.input()?.read_values(&mut values);
            for (index, pair) in values.chunks_exact(2).enumerate() {
                let mut value = array.data()[index];
                if let ListValue::Real(Some(re)) = pair[0] {
                    value.re = re;
                    self.complex_component_defined[index][0] = true;
                }
                if let ListValue::Real(Some(im)) = pair[1] {
                    value.im = im;
                    self.complex_component_defined[index][1] = true;
                }
                array
                    .set_linear(index, value)
                    .map_err(|e| domain(&e.to_string()))?;
                if self.complex_component_defined[index] != [true; 2] {
                    array
                        .set_linear_undefined(index)
                        .map_err(|e| domain(&e.to_string()))?;
                }
            }
            if result.iostat != 0 {
                return Err(XmlError::ReadRuntime(result.iostat));
            }
            self.xmlr_closetag(None, false)?;
        } else {
            array.fill(Complex64 { re: 0.0, im: 0.0 });
            self.complex_component_defined.fill([true; 2]);
        }
        Ok(status)
    }
    pub fn readtag_zv(
        &mut self,
        name: &[u8],
        zvec: &mut FArray<Complex64, 1>,
        _with_ierr: bool,
    ) -> Result<i32, XmlError> {
        self.readtag_complex(name, zvec)
    }
    pub fn readtag_zm(
        &mut self,
        name: &[u8],
        zmat: &mut FArray<Complex64, 2>,
        _with_ierr: bool,
    ) -> Result<i32, XmlError> {
        self.readtag_complex(name, zmat)
    }
    pub fn readtag_zt(
        &mut self,
        name: &[u8],
        ztens: &mut FArray<Complex64, 3>,
        _with_ierr: bool,
    ) -> Result<i32, XmlError> {
        self.readtag_complex(name, ztens)
    }

    pub fn add_c_attr(&mut self, attrname: &[u8], attrval_c: &[u8]) {
        let attrlist = self.attrlist.get_or_insert_default();
        attrlist.push(b' ');
        attrlist.extend(trim(attrname));
        attrlist.extend(b"=\"");
        attrlist.extend(trim(attrval_c));
        attrlist.push(b'"');
    }
    pub fn add_i_attr(&mut self, attrname: &[u8], attrval_i: i32) {
        self.add_c_attr(attrname, &i2c(attrval_i));
    }
    pub fn add_l_attr(&mut self, attrname: &[u8], attrval_l: bool) {
        self.add_c_attr(attrname, &l2c(attrval_l));
    }
    pub fn add_r_attr(&mut self, attrname: &[u8], attrval_r: f64) {
        self.add_c_attr(attrname, &r2c(attrval_r));
    }
    pub fn add_iv_attr(&mut self, attrname: &[u8], attrval_iv: &[i32]) {
        if attrval_iv.is_empty() {
            return;
        }
        let mut attr_iv = i2c(attrval_iv[0]);
        for &v in &attrval_iv[1..] {
            attr_iv.push(b' ');
            attr_iv.extend(i2c(v));
        }
        self.add_c_attr(attrname, &attr_iv);
    }
    pub fn write_tag_and_attr(&mut self, name: &[u8]) -> Result<i32, XmlError> {
        let name = trim(name);
        if name.len() > maxlength {
            return Ok(2);
        }
        if self.nlevel + 1 > maxlevel {
            return Ok(4);
        }
        self.nlevel += 1;
        let index = usize::try_from(self.nlevel)
            .map_err(|_| domain("negative writer open_tags subscript"))?;
        self.open_tags[index] = name.to_vec();
        for _ in 2..=self.nlevel {
            if self.write_chunk(b"  ", false).is_err() {
                return Ok(1);
            }
        }
        let text = [b"<".as_slice(), name].concat();
        if self.write_chunk(&text, false).is_err() {
            return Ok(1);
        }
        if let Some(attrs) = self.attrlist.clone() {
            if self.write_chunk(&attrs, false).is_err() {
                return Ok(3);
            }
            self.attrlist = None;
        }
        Ok(0)
    }
    pub fn xmlw_opentag(
        &mut self,
        name: &[u8],
        with_ierr: bool,
        noadv: bool,
    ) -> Result<i32, XmlError> {
        let ier_ = self.write_tag_and_attr(name)?.max(0);
        let _ = self.write_chunk(b">", !noadv);
        if !with_ierr && ier_ > 0 {
            self.message(format!("Fatal error {ier_:2} in xmlw_opentag!"));
        }
        Ok(ier_)
    }
    pub fn xmlw_closetag(&mut self, tag: Option<&[u8]>, noind: bool) -> Result<(), XmlError> {
        if self.nlevel < 1 {
            if self.nlevel < 0 {
                self.message("xmlw_closetag: severe error, closing tag that was never opened");
            }
            return Ok(());
        }
        let closing = if let Some(tag) = tag {
            let tag = trim(tag);
            if tag.is_empty() {
                b"/>".to_vec()
            } else if tag == b"?" {
                b"?>".to_vec()
            } else {
                [b"</".as_slice(), tag, b">"].concat()
            }
        } else {
            if !noind {
                for _ in 2..=self.nlevel {
                    self.write_chunk(b"  ", false)?;
                }
            }
            [b"</".as_slice(), self.tag_at_level()?, b">"].concat()
        };
        self.write_chunk(&closing, true)?;
        self.nlevel -= 1;
        Ok(())
    }
    pub fn writetag_c(
        &mut self,
        name: &[u8],
        cval: &[u8],
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        let cval = trim(cval);
        let is_proc = cval == b"?";
        let name_owned = if is_proc {
            [b"?".as_slice(), name].concat()
        } else {
            name.to_vec()
        };
        let ier_ = self.write_tag_and_attr(&name_owned)?;
        if ier_ <= 0 {
            if cval.is_empty() {
                self.xmlw_closetag(Some(b""), false)?;
            } else if is_proc {
                self.xmlw_closetag(Some(b"?"), false)?;
            } else {
                self.write_chunk(&[b">".as_slice(), cval].concat(), false)?;
                self.xmlw_closetag(Some(name), false)?;
            }
        }
        if ier_ != 0 {
            let _ = self.write_chunk(b">", true);
        }
        if !with_ierr && ier_ > 0 {
            self.message(format!("Fatal error {ier_:2} in xmlw_writetag!"));
        }
        Ok(ier_)
    }
    pub fn writetag_i(&mut self, name: &[u8], ival: i32, with_ierr: bool) -> Result<i32, XmlError> {
        self.writetag_c(name, &i2c(ival), with_ierr)
    }
    pub fn writetag_l(
        &mut self,
        name: &[u8],
        lval: bool,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        self.writetag_c(name, &l2c(lval), with_ierr)
    }
    pub fn writetag_r(&mut self, name: &[u8], rval: f64, with_ierr: bool) -> Result<i32, XmlError> {
        self.writetag_c(name, &r2c(rval), with_ierr)
    }
    pub fn writetag_iv(
        &mut self,
        name: &[u8],
        ivec: &FArray<i32, 1>,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        let values = ivec
            .as_defined_slice()
            .map_err(|e| domain(&e.to_string()))?;
        let ierr = self.xmlw_opentag(name, with_ierr, false)?;
        if values.is_empty() {
            self.write_chunk(b"", true)?;
        }
        for row in values.chunks(4) {
            let text = row.iter().map(|v| format!("{v:18}")).collect::<String>();
            self.write_chunk(text.as_bytes(), true)?;
        }
        self.xmlw_closetag(None, false)?;
        Ok(ierr)
    }
    fn writetag_real<const R: usize>(
        &mut self,
        name: &[u8],
        array: &FArray<f64, R>,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        let values = array
            .as_defined_slice()
            .map_err(|e| domain(&e.to_string()))?;
        let status = self.xmlw_opentag(name, with_ierr, false)?;
        if values.is_empty() {
            self.write_chunk(b"", true)?;
        }
        for row in values.chunks(3) {
            let text: Vec<_> = row.iter().flat_map(|&v| es24(v)).collect();
            self.write_chunk(&text, true)?;
        }
        self.xmlw_closetag(None, false)?;
        Ok(status)
    }
    pub fn writetag_rv(
        &mut self,
        name: &[u8],
        rvec: &FArray<f64, 1>,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        self.writetag_real(name, rvec, with_ierr)
    }
    pub fn writetag_rm(
        &mut self,
        name: &[u8],
        rmat: &FArray<f64, 2>,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        self.writetag_real(name, rmat, with_ierr)
    }
    pub fn writetag_rt(
        &mut self,
        name: &[u8],
        rtens: &FArray<f64, 3>,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        self.writetag_real(name, rtens, with_ierr)
    }
    fn writetag_complex<const R: usize>(
        &mut self,
        name: &[u8],
        array: &FArray<Complex64, R>,
        with_ierr: bool,
        list: bool,
    ) -> Result<i32, XmlError> {
        let values = array
            .as_defined_slice()
            .map_err(|e| domain(&e.to_string()))?;
        let status = self.xmlw_opentag(name, with_ierr, false)?;
        if values.is_empty() && !list {
            self.write_chunk(b"", true)?;
        }
        for value in values {
            let text = if list {
                [list_field(value.re), list_field(value.im)].concat()
            } else {
                [es24(value.re), es24(value.im)].concat()
            };
            self.write_chunk(&text, true)?;
        }
        self.xmlw_closetag(None, false)?;
        Ok(status)
    }
    pub fn writetag_zv(
        &mut self,
        name: &[u8],
        zvec: &FArray<Complex64, 1>,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        self.writetag_complex(name, zvec, with_ierr, true)
    }
    pub fn writetag_zm(
        &mut self,
        name: &[u8],
        zmat: &FArray<Complex64, 2>,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        self.writetag_complex(name, zmat, with_ierr, false)
    }
    pub fn writetag_zt(
        &mut self,
        name: &[u8],
        ztens: &FArray<Complex64, 3>,
        with_ierr: bool,
    ) -> Result<i32, XmlError> {
        self.writetag_complex(name, ztens, with_ierr, false)
    }

    fn write_chunk(&mut self, bytes: &[u8], advance: bool) -> Result<(), XmlError> {
        let end: &[u8] = if advance { b"\n" } else { b"" };
        self.write_records(&[bytes, end].concat())
    }
    /// Write records that are not tags to the open file. Each of them ends
    /// with a line feed.
    pub fn write_records(&mut self, records: &[u8]) -> Result<(), XmlError> {
        self.current()?.write(records)
    }
}
