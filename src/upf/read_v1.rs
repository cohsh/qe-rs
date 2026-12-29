//! Direct port of all 17 procedures in QE 7.6 `upflib/read_upf_v1.f90`.
//! Copyright (C) 2002-2008 Quantum ESPRESSO group; GPL-2.0-or-later.
//!
//! Captured IERR values and WRITE records are separate from safe Rust errors.
//! Uninitialized original values are never manufactured: scalars use `Option`
//! and allocated array components retain their element definition masks.
//! Canonical original module: `read_upf_v1_module`. `ReadUpfV1`, compatibility
//! recovery and record-storage helpers are additional Rust context. Original
//! iunps is represented by that context; IERR OUTs retain Rust return values.

use super::pseudo_types::{pseudo_upf, reset_upf};
use super::storage::{
    add, allocate, allocated as array, allocated_mut as array_mut, mul, need, opt, pair_count,
    pair_index, put, read, read_destinations,
};
use super::upf_utils::matches;
use crate::fortran::extent;
use crate::fortran::list_read::{ListValue, RecordFile, parse_f64, parse_i32};
use crate::fortran::trim;
use crate::fortran::{ArrayError, FArray, FChar};
use std::fmt;

#[derive(Debug)]
pub enum V1Error {
    Array(ArrayError),
    UndefinedField(&'static str),
    AlreadyAllocated(&'static str),
    IntegerOverflow,
    InvalidIntegerConversion,
    /// A READ without ERR/END/IOSTAT terminates the original process.
    UntrappedRead {
        routine: &'static str,
        iostat: i32,
    },
    Io(std::io::Error),
    Recovery(V1RecoveryError),
}
impl fmt::Display for V1Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UPF v1: {self:?}")
    }
}
impl std::error::Error for V1Error {}

/// Explicit recovery of missing optional records, never a rule for failed READs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V1Compatibility {
    MissingBetaTailFromPpInfo,
}

#[derive(Clone, Debug, PartialEq)]
pub enum V1RecoveryEvent {
    MissingBetaTail {
        projector: i32,
        closing_record: usize,
    },
    RecoveredFromPpInfo {
        projector: i32,
        record: usize,
        label: FChar<2>,
        rcut: f64,
        rcutus: f64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum V1RecoveryError {
    MixedBetaTails,
    MissingInfoBlock,
    AmbiguousInfoBlock,
    MissingInfoEnd,
    MissingRcutTable,
    AmbiguousRcutTable,
    InvalidInfoRow { projector: i32, record: usize },
}

#[derive(Clone, Debug, PartialEq)]
pub struct V1CompatResult {
    pub read: V1ReadResult,
    pub recovery: Vec<V1RecoveryEvent>,
}

#[derive(Debug)]
pub struct V1CompatFailure {
    pub source: V1Error,
    pub recovery: Vec<V1RecoveryEvent>,
    pub messages: Vec<Vec<u8>>,
    pub position: usize,
}

impl fmt::Display for V1CompatFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UPF v1 compatibility: {}", self.source)
    }
}
impl std::error::Error for V1CompatFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

#[derive(Clone, Debug)]
struct RecoveryState {
    policy: V1Compatibility,
    missing: Vec<i32>,
    present: bool,
    events: Vec<V1RecoveryEvent>,
}

/// State corresponding to the original external formatted file and stdout.
#[derive(Clone, Debug)]
pub struct ReadUpfV1 {
    pub file: RecordFile,
    /// One original stdout WRITE record per entry, without its record newline.
    pub messages: Vec<Vec<u8>>,
    recovery: Option<RecoveryState>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V1ReadResult {
    /// None means the original OUT argument was never defined.
    pub ierr: Option<i32>,
    pub events: Vec<Vec<u8>>,
    pub position: usize,
}
impl ReadUpfV1 {
    pub fn from_bytes(input: &[u8]) -> Self {
        Self {
            file: RecordFile::from_bytes(input),
            messages: vec![],
            recovery: None,
        }
    }

    /// Recover a narrowly identified absent BETA tail from explicit PP_INFO data.
    ///
    /// Events are separate from original stdout, including on failure. The
    /// ordinary reader and its undefined-value rules remain strict.
    pub fn read_upf_v1_compatible(
        &mut self,
        upf: &mut pseudo_upf,
        policy: V1Compatibility,
    ) -> Result<V1CompatResult, V1CompatFailure> {
        self.recovery = Some(RecoveryState {
            policy,
            missing: vec![],
            present: false,
            events: vec![],
        });
        let result = self.read_upf_v1(upf);
        let recovery = self
            .recovery
            .take()
            .expect("installed recovery state")
            .events;
        let position = self.file.position();
        match result {
            Ok(ierr) => Ok(V1CompatResult {
                read: V1ReadResult {
                    ierr,
                    events: self.messages.clone(),
                    position,
                },
                recovery,
            }),
            Err(source) => Err(V1CompatFailure {
                source,
                recovery,
                messages: self.messages.clone(),
                position,
            }),
        }
    }

    fn missing_beta_tail(&mut self, upf: &mut pseudo_upf, nb: i32) -> Result<bool, V1Error> {
        let Some(state) = &mut self.recovery else {
            return Ok(false);
        };
        let V1Compatibility::MissingBetaTailFromPpInfo = state.policy;
        let mut lookahead = self.file.clone();
        let missing = lookahead
            .read_record()
            .is_some_and(|record| trim_record(&record) == b"</PP_BETA>");
        if missing {
            state.events.push(V1RecoveryEvent::MissingBetaTail {
                projector: nb,
                closing_record: self.file.position() + 1,
            });
            if state.present {
                return Err(V1Error::Recovery(V1RecoveryError::MixedBetaTails));
            }
            state.missing.push(nb);
            self.file.read_record();
            store(&mut upf.rcut, [nb], None)?;
            store(&mut upf.rcutus, [nb], None)?;
            store(&mut upf.els_beta, [nb], None)?;
        } else {
            state.present = true;
            if !state.missing.is_empty() {
                return Err(V1Error::Recovery(V1RecoveryError::MixedBetaTails));
            }
        }
        Ok(missing)
    }

    fn recover_ppinfo(&mut self, upf: &mut pseudo_upf) -> Result<(), V1Error> {
        // Parsing is staged: an incomplete table never commits invented radii.
        let mut all = self.file.clone();
        all.rewind();
        let mut openings = vec![];
        while let Some(record) = all.read_record() {
            if trim_record(&record) == b"<PP_INFO>" {
                openings.push(all.position());
            }
        }
        if openings.len() != 1 {
            return Err(V1Error::Recovery(if openings.is_empty() {
                V1RecoveryError::MissingInfoBlock
            } else {
                V1RecoveryError::AmbiguousInfoBlock
            }));
        }
        // The original scan is looser than our exact record grammar. An extra
        // opening it would recognize must make recovery ambiguous, even when
        // that record is not an exact block accepted by this policy.
        all.rewind();
        let mut recognized = vec![];
        loop {
            let mut token: Option<FChar<80>> = None;
            if read_destinations(&mut all, &mut [&mut token]) != 0 {
                break;
            }
            if token.is_some_and(|v| matches(b"<PP_INFO>", v.as_bytes())) {
                recognized.push(all.position());
            }
        }
        if recognized != openings {
            return Err(V1Error::Recovery(V1RecoveryError::AmbiguousInfoBlock));
        }
        self.file
            .set_position(openings[0])
            .expect("existing record");
        let mut probe = self.file.clone();
        let mut records = vec![];
        let mut closed = false;
        while let Some(record) = probe.read_record() {
            let number = probe.position();
            if trim_record(&record) == b"</PP_INFO>" {
                closed = true;
                break;
            }
            records.push((number, record));
        }
        if !closed {
            return Err(V1Error::Recovery(V1RecoveryError::MissingInfoEnd));
        }
        let tables: Vec<_> = records
            .iter()
            .enumerate()
            .filter(|(_, (_, record))| matches(b"Rcut", FChar::<80>::from_bytes(record).as_bytes()))
            .map(|(index, _)| index)
            .collect();
        if tables.len() != 1 {
            return Err(V1Error::Recovery(if tables.is_empty() {
                V1RecoveryError::MissingRcutTable
            } else {
                V1RecoveryError::AmbiguousRcutTable
            }));
        }
        let nbeta = need(upf.nbeta, "nbeta")?;
        let mut rows = vec![];
        for nb in 1..=nbeta {
            let index = tables[0] + nb as usize;
            let number = records.get(index).map_or(probe.position(), |r| r.0);
            let row = records
                .get(index)
                .and_then(|(_, record)| ppinfo_row(record))
                .ok_or(V1Error::Recovery(V1RecoveryError::InvalidInfoRow {
                    projector: nb,
                    record: number,
                }))?;
            rows.push((nb, number, row));
        }
        for (nb, number, (label, rcut, rcutus)) in rows {
            store(&mut upf.els_beta, [nb], Some(label))?;
            store(&mut upf.rcut, [nb], Some(rcut))?;
            store(&mut upf.rcutus, [nb], Some(rcutus))?;
            self.recovery
                .as_mut()
                .expect("compatibility recovery only")
                .events
                .push(V1RecoveryEvent::RecoveredFromPpInfo {
                    projector: nb,
                    record: number,
                    label,
                    rcut,
                    rcutus,
                });
            self.file.set_position(number).expect("existing record");
        }
        Ok(())
    }
    fn message(&mut self, text: &str) {
        self.messages.push(text.as_bytes().to_vec());
    }
    fn trapped(&mut self, status: i32, message: &str) -> bool {
        if status != 0 {
            self.message(message);
            true
        } else {
            false
        }
    }
    fn untrapped(status: i32, routine: &'static str) -> Result<(), V1Error> {
        if status == 0 {
            Ok(())
        } else {
            Err(V1Error::UntrappedRead {
                routine,
                iostat: status,
            })
        }
    }
    fn formatted<const N: usize>(&mut self, destination: &mut Option<FChar<N>>) -> i32 {
        if let Some(record) = self.file.read_record() {
            *destination = Some(FChar::from_bytes(&record));
            0
        } else {
            *destination = None;
            -1
        }
    }
    fn read_real_offsets<const R: usize>(
        &mut self,
        values: &mut FArray<f64, R>,
        offsets: &[usize],
    ) -> Result<i32, V1Error> {
        let mut destinations = Vec::with_capacity(offsets.len());
        for &offset in offsets {
            let flag = *values
                .defined()
                .get(offset)
                .ok_or(V1Error::UndefinedField("array index outside allocation"))?;
            destinations.push(ListValue::Real(if flag {
                Some(values.data()[offset])
            } else {
                None
            }));
        }
        let result = self.file.read_values(&mut destinations);
        for (&offset, value) in offsets.iter().zip(destinations) {
            if let ListValue::Real(Some(value)) = value {
                values.set_linear(offset, value)?;
            } else {
                values.set_linear_undefined(offset)?;
            }
        }
        Ok(result.iostat)
    }
    fn read_real_all<const R: usize>(
        &mut self,
        values: &mut FArray<f64, R>,
    ) -> Result<i32, V1Error> {
        let offsets: Vec<_> = (0..values.len()).collect();
        self.read_real_offsets(values, &offsets)
    }
    fn read_real_column(
        &mut self,
        values: &mut FArray<f64, 2>,
        column: i32,
        count: usize,
    ) -> Result<i32, V1Error> {
        let lo = values.lower_bounds()[0];
        let mut offsets = Vec::with_capacity(count);
        for i in 0..count {
            let ir = add(lo, i32::try_from(i).map_err(|_| V1Error::IntegerOverflow)?)?;
            offsets.push(values.offset([ir, column])?);
        }
        self.read_real_offsets(values, &offsets)
    }

    /// Preserve EOF's undefined optional OUT argument; only conversion errors log.
    pub fn scan_begin(&mut self, string: &[u8], rew: bool) -> Option<i32> {
        if rew {
            self.file.rewind();
        }
        let mut target = b"<PP_".to_vec();
        target.extend_from_slice(string);
        target.push(b'>');
        let mut rstring: Option<FChar<75>> = None;
        loop {
            let ios = read!(self;rstring);
            if ios > 0 {
                let mut message = b"scan_begin: No ".to_vec();
                message.extend_from_slice(trim(string));
                message.extend_from_slice(b" block");
                self.messages.push(message);
                return Some(1);
            }
            if rstring.is_some_and(|s| matches(&target, s.as_bytes())) {
                return Some(ios);
            }
            if ios != 0 {
                return None;
            }
        }
    }
    /// As in the original, a present but incorrect closing tag is accepted.
    pub fn scan_end(&mut self, string: &[u8]) -> i32 {
        if self.file.read_record().is_some() {
            return 0;
        }
        let mut message = b"scan_end: No ".to_vec();
        message.extend_from_slice(trim(string));
        message.extend_from_slice(b" end statement, corrupted file?");
        self.messages.push(message);
        1
    }

    pub fn read_pseudo_header(&mut self, upf: &mut pseudo_upf) -> Result<i32, V1Error> {
        upf.is_gth = Some(false);
        upf.is_multiproj = Some(true);
        let mut dummy: Option<FChar<80>> = None;
        let message = "read_pseudo_header: error reading pseudo file";
        let status = read!(self;upf.nv,dummy);
        if self.trapped(status, message) {
            return Ok(1);
        }
        let status = read!(self;upf.psd,dummy);
        if self.trapped(status, message) {
            return Ok(1);
        }
        let status = self.formatted(&mut dummy);
        if self.trapped(status, message) {
            return Ok(1);
        }
        let value = need(dummy, "dummy")?;
        let start = value
            .as_bytes()
            .iter()
            .position(|&b| b != b' ')
            .unwrap_or(80);
        upf.typ = Some(FChar::from_bytes(trim(&value.as_bytes()[start..])));
        let typ = upf.typ.unwrap();
        if matches(b"US", typ.as_bytes()) {
            upf.tvanp = Some(true);
            upf.tpawp = Some(false);
            upf.tcoulombp = Some(false);
        } else if matches(b"PAW", typ.as_bytes()) {
            upf.tvanp = Some(true);
            upf.tpawp = Some(true);
            upf.tcoulombp = Some(false);
        } else if matches(b"NC", typ.as_bytes()) {
            upf.tvanp = Some(false);
            upf.tpawp = Some(false);
            upf.tcoulombp = Some(false);
        } else if matches(b"1/r", typ.as_bytes()) {
            upf.tvanp = Some(false);
            upf.tpawp = Some(false);
            upf.tcoulombp = Some(true);
        } else {
            self.message("read_pseudo_header: unknown pseudo type");
            return Ok(1);
        }
        let status = read!(self;upf.nlcc,dummy);
        if self.trapped(status, message) {
            return Ok(1);
        }
        if let Some(record) = self.file.read_record() {
            let line = FChar::<103>::from_bytes(&record);
            upf.dft = Some(FChar::from_bytes(&line.as_bytes()[..20]));
            dummy = Some(FChar::from_bytes(&line.as_bytes()[23..]));
        } else {
            upf.dft = None;
            self.message(message);
            return Ok(1);
        }
        Self::untrapped(read!(self;upf.zp,dummy), "read_pseudo_header")?;
        Self::untrapped(read!(self;upf.etotps,dummy), "read_pseudo_header")?;
        Self::untrapped(read!(self;upf.ecutwfc,upf.ecutrho), "read_pseudo_header")?;
        Self::untrapped(read!(self;upf.lmax,dummy), "read_pseudo_header")?;
        let status = read!(self;upf.mesh,dummy);
        if self.trapped(status, message) {
            return Ok(1);
        }
        let status = read!(self;upf.nwfc,upf.nbeta,dummy);
        if self.trapped(status, message) {
            return Ok(1);
        }
        let status = self.formatted(&mut dummy);
        if self.trapped(status, message) {
            return Ok(1);
        }
        let nwfc = need(upf.nwfc, "nwfc")?;
        let n = extent(nwfc);
        allocate(&mut upf.els, [n], [1], "els")?;
        allocate(&mut upf.lchi, [n], [1], "lchi")?;
        allocate(&mut upf.oc, [n], [1], "oc")?;
        allocate(&mut upf.nchi, [n], [1], "nchi")?;
        for nw in 1..=nwfc {
            let mut els = None;
            let mut lchi = None;
            let mut oc = None;
            let status = read!(self;els,lchi,oc);
            if let Some(value) = els {
                array_mut(&mut upf.els)?.set([nw], value)?;
            }
            if let Some(value) = lchi {
                array_mut(&mut upf.lchi)?.set([nw], value)?;
            }
            if let Some(value) = oc {
                array_mut(&mut upf.oc)?.set([nw], value)?;
            }
            Self::untrapped(status, "read_pseudo_header")?;
            let lchi = *array(&upf.lchi)?.get([nw])?;
            array_mut(&mut upf.nchi)?.set([nw], add(lchi, 1)?)?;
        }
        allocate(&mut upf.rcut_chi, [n], [1], "rcut_chi")?;
        allocate(&mut upf.rcutus_chi, [n], [1], "rcutus_chi")?;
        allocate(&mut upf.epseu, [n], [1], "epseu")?;
        array_mut(&mut upf.rcut_chi)?.fill(0.0);
        array_mut(&mut upf.rcutus_chi)?.fill(0.0);
        array_mut(&mut upf.epseu)?.fill(0.0);
        Ok(0)
    }

    pub fn read_pseudo_mesh(&mut self, upf: &mut pseudo_upf) -> Result<i32, V1Error> {
        let n = extent(need(upf.mesh, "mesh")?);
        allocate(&mut upf.r, [n], [1], "r")?;
        allocate(&mut upf.rab, [n], [1], "rab")?;
        array_mut(&mut upf.r)?.fill(0.0);
        array_mut(&mut upf.rab)?.fill(0.0);
        self.scan_begin(b"R", false);
        let status = self.read_real_all(array_mut(&mut upf.r)?)?;
        if status != 0 {
            let mut message = b"read_pseudo_mesh: error reading file (R) for ".to_vec();
            message.extend_from_slice(need(upf.psd, "psd")?.as_bytes());
            self.messages.push(message);
            return Ok(1);
        }
        self.scan_end(b"R");
        self.scan_begin(b"RAB", false);
        let status = self.read_real_all(array_mut(&mut upf.rab)?)?;
        if status != 0 {
            let mut message = b"read_pseudo_mesh: error reading file (RAB) for ".to_vec();
            message.extend_from_slice(need(upf.psd, "psd")?.as_bytes());
            self.messages.push(message);
            return Ok(1);
        }
        self.scan_end(b"RAB");
        Ok(0)
    }
    pub fn read_pseudo_nlcc(&mut self, upf: &mut pseudo_upf) -> Result<i32, V1Error> {
        let n = extent(need(upf.mesh, "mesh")?);
        allocate(&mut upf.rho_atc, [n], [1], "rho_atc")?;
        array_mut(&mut upf.rho_atc)?.fill(0.0);
        let status = self.read_real_all(array_mut(&mut upf.rho_atc)?)?;
        if self.trapped(status, "read_pseudo_nlcc: error reading pseudo file") {
            Ok(1)
        } else {
            Ok(0)
        }
    }
    pub fn read_pseudo_local(&mut self, upf: &mut pseudo_upf) -> Result<i32, V1Error> {
        let n = extent(need(upf.mesh, "mesh")?);
        allocate(&mut upf.vloc, [n], [1], "vloc")?;
        array_mut(&mut upf.vloc)?.fill(0.0);
        let status = self.read_real_all(array_mut(&mut upf.vloc)?)?;
        if self.trapped(status, "read_pseudo_local: error reading pseudo file") {
            Ok(1)
        } else {
            Ok(0)
        }
    }
    pub fn read_pseudo_nl(&mut self, upf: &mut pseudo_upf) -> Result<i32, V1Error> {
        upf.qqq_eps = Some(-1.0);
        let nbeta = need(upf.nbeta, "nbeta")?;
        let mesh = extent(need(upf.mesh, "mesh")?);
        let n = extent(nbeta);
        if nbeta == 0 {
            self.set_coulomb_nonlocal(upf)?;
            return Ok(0);
        }
        allocate(&mut upf.kbeta, [n], [1], "kbeta")?;
        allocate(&mut upf.lll, [n], [1], "lll")?;
        allocate(&mut upf.beta, [mesh, n], [1, 1], "beta")?;
        allocate(&mut upf.dion, [n, n], [1, 1], "dion")?;
        allocate(&mut upf.rcut, [n], [1], "rcut")?;
        allocate(&mut upf.rcutus, [n], [1], "rcutus")?;
        allocate(&mut upf.els_beta, [n], [1], "els_beta")?;
        upf.kkbeta = Some(0);
        array_mut(&mut upf.lll)?.fill(0);
        array_mut(&mut upf.beta)?.fill(0.0);
        array_mut(&mut upf.dion)?.fill(0.0);
        array_mut(&mut upf.rcut)?.fill(0.0);
        array_mut(&mut upf.rcutus)?.fill(0.0);
        array_mut(&mut upf.els_beta)?.fill(FChar::blank());
        let mut idum: Option<i32> = None;
        let mut dummy: Option<FChar<75>> = None;
        let mut ikk: Option<i32> = None;
        for nb in 1..=nbeta {
            self.scan_begin(b"BETA", false);
            let mut lll = Some(*array(&upf.lll)?.get([nb])?);
            let status = read!(self;idum,lll,dummy);
            store(&mut upf.lll, [nb], lll)?;
            if self.trapped(status, "read_pseudo_nl: error reading pseudo file (BETA)") {
                return Ok(1);
            }
            let status = read!(self;ikk);
            if self.trapped(status, "read_pseudo_nl: error reading pseudo file (BETA)") {
                return Ok(1);
            }
            let k = need(ikk, "ikk")?;
            array_mut(&mut upf.kbeta)?.set([nb], k)?;
            upf.kkbeta = Some(need(upf.kkbeta, "kkbeta")?.max(k));
            let status = self.read_real_column(array_mut(&mut upf.beta)?, nb, extent(k))?;
            if self.trapped(status, "read_pseudo_nl: error reading pseudo file (BETA)") {
                return Ok(1);
            }
            if self.missing_beta_tail(upf, nb)? {
                continue;
            }
            let mut rcut = Some(*array(&upf.rcut)?.get([nb])?);
            let mut rcutus = Some(*array(&upf.rcutus)?.get([nb])?);
            let status = read!(self;rcut,rcutus);
            store(&mut upf.rcut, [nb], rcut)?;
            store(&mut upf.rcutus, [nb], rcutus)?;
            if status > 0 {
                continue;
            }
            let mut els = Some(*array(&upf.els_beta)?.get([nb])?);
            let status = read!(self;els);
            store(&mut upf.els_beta, [nb], els)?;
            if status > 0 {
                continue;
            }
            self.scan_end(b"BETA");
        }
        self.scan_begin(b"DIJ", false);
        let mut nd: Option<i32> = None;
        let status = read!(self;nd,dummy);
        if self.trapped(status, "read_pseudo_nl: error reading pseudo file (DIJ) ") {
            return Ok(1);
        }
        let mut nb = Some(add(nbeta, 1)?);
        let mut mb: Option<i32> = None;
        for _ in 1..=need(nd, "nd")? {
            let mut value: Option<f64> = None;
            let status = read!(self;nb,mb,value);
            if let Some(value) = value {
                array_mut(&mut upf.dion)?.set([need(nb, "nb")?, need(mb, "mb")?], value)?;
            }
            if self.trapped(status, "read_pseudo_nl: error reading pseudo file (DIJ) ") {
                // The failed READ also undefines nb/mb, so its dynamic array
                // target cannot be identified from defined outputs. Retain
                // allocation but conservatively discard element-definition
                // knowledge; untouched elements are not claimed to be undefined
                // by Fortran, and exact error partial state remains unvalidated.
                let dion = array_mut(&mut upf.dion)?;
                for offset in 0..dion.len() {
                    dion.set_linear_undefined(offset)?;
                }
                return Ok(1);
            }
            let ni = need(nb, "nb")?;
            let mi = need(mb, "mb")?;
            let value = *array(&upf.dion)?.get([ni, mi])?;
            array_mut(&mut upf.dion)?.set([mi, ni], value)?;
        }
        self.scan_end(b"DIJ");
        let ultrasoft = need(upf.tvanp, "tvanp")? | need(upf.tpawp, "tpawp")?;
        if ultrasoft {
            self.scan_begin(b"QIJ", false);
            let status = read!(self;upf.nqf);
            if self.trapped(status, "read_pseudo_nl: error reading pseudo file (QIJ) ") {
                return Ok(1);
            }
        } else {
            upf.nqf = Some(1);
        }
        // Both source branches allocate these arrays before choosing the
        // angular or radial Q representation. A failed READ exits above.
        let lmax = need(upf.lmax, "lmax")?;
        let nqlc = add(mul(2, lmax)?, 1)?;
        upf.nqlc = Some(nqlc);
        let angular = extent(nqlc);
        let pairs = extent(pair_count(nbeta)?);
        allocate(&mut upf.rinner, [angular], [1], "rinner")?;
        allocate(&mut upf.qqq, [n, n], [1, 1], "qqq")?;
        if ultrasoft {
            let with_l = need(upf.q_with_l, "q_with_l")? | need(upf.tpawp, "tpawp")?;
            if with_l {
                allocate(&mut upf.qfuncl, [mesh, pairs, angular], [1, 1, 0], "qfuncl")?;
                array_mut(&mut upf.qfuncl)?.fill(0.0);
            } else {
                allocate(&mut upf.qfunc, [mesh, pairs], [1, 1], "qfunc")?;
                array_mut(&mut upf.qfunc)?.fill(0.0);
            }
            let nqf = need(upf.nqf, "nqf")?;
            if nqf > 0 {
                allocate(
                    &mut upf.qfcoef,
                    [extent(nqf), angular, n, n],
                    [1, 1, 1, 1],
                    "qfcoef",
                )?;
            } else {
                allocate(&mut upf.qfcoef, [1, 1, 1, 1], [1, 1, 1, 1], "qfcoef")?;
            }
            array_mut(&mut upf.rinner)?.fill(0.0);
            array_mut(&mut upf.qqq)?.fill(0.0);
            array_mut(&mut upf.qfcoef)?.fill(0.0);
            if nqf > 0 {
                self.scan_begin(b"RINNER", false);
                let mut values = Vec::new();
                for i in 1..=nqlc {
                    values.push(ListValue::Integer(None));
                    values.push(ListValue::Real(Some(*array(&upf.rinner)?.get([i])?)));
                }
                let status = self.file.read_values(&mut values).iostat;
                for (i, pair) in values.chunks(2).enumerate() {
                    if let ListValue::Real(value) = pair[1] {
                        store(
                            &mut upf.rinner,
                            [i32::try_from(i).map_err(|_| V1Error::IntegerOverflow)? + 1],
                            value,
                        )?;
                    }
                }
                if self.trapped(status, "read_pseudo_nl: error reading pseudo file (RINNER)") {
                    return Ok(1);
                }
                self.scan_end(b"RINNER");
            }
            let mut ldum: Option<i32> = None;
            for nb in 1..=nbeta {
                for mb in nb..=nbeta {
                    // Both integer entries in the original READ target the same idum.
                    let mut first: Option<i32> = None;
                    let mut second: Option<i32> = None;
                    let status = read!(self;first,second,ldum,dummy);
                    // Both source assignments only update the unused local idum.
                    if self.trapped(status, "read_pseudo_nl: error reading pseudo file (QIJ) ") {
                        return Ok(1);
                    }
                    if need(ldum, "ldum")? != *array(&upf.lll)?.get([mb])? {
                        self.message("read_pseudo_nl: error reading pseudo file (QIJ) ");
                        return Ok(1);
                    }
                    let mut q = Some(*array(&upf.qqq)?.get([nb, mb])?);
                    let status = read!(self;q,dummy);
                    store(&mut upf.qqq, [nb, mb], q)?;
                    if self.trapped(status, "read_pseudo_nl: error reading pseudo file (qqq)") {
                        return Ok(1);
                    }
                    let value = *array(&upf.qqq)?.get([nb, mb])?;
                    array_mut(&mut upf.qqq)?.set([mb, nb], value)?;
                    let ijv = pair_index(nb, mb)?;
                    if with_l {
                        let l1 = *array(&upf.lll)?.get([nb])?;
                        let l2 = *array(&upf.lll)?.get([mb])?;
                        let difference = l1
                            .checked_sub(l2)
                            .ok_or(V1Error::IntegerOverflow)?
                            .checked_abs()
                            .ok_or(V1Error::IntegerOverflow)?;
                        for l in difference..=add(l1, l2)? {
                            let mut offsets = Vec::with_capacity(mesh);
                            for ir in 1..=mesh {
                                offsets.push(array(&upf.qfuncl)?.offset([
                                    i32::try_from(ir).map_err(|_| V1Error::IntegerOverflow)?,
                                    ijv,
                                    l,
                                ])?);
                            }
                            let status =
                                self.read_real_offsets(array_mut(&mut upf.qfuncl)?, &offsets)?;
                            if self.trapped(
                                status,
                                "read_pseudo_nl: error reading pseudo file (qfunc)",
                            ) {
                                return Ok(1);
                            }
                        }
                    } else {
                        let status =
                            self.read_real_column(array_mut(&mut upf.qfunc)?, ijv, mesh)?;
                        if self.trapped(status, "read_pseudo_nl: error reading pseudo file (qfunc)")
                        {
                            return Ok(1);
                        }
                    }
                    if nqf > 0 {
                        self.scan_begin(b"QFCOEF", false);
                        let mut offsets = Vec::new();
                        for lp in 1..=nqlc {
                            for i in 1..=nqf {
                                offsets.push(array(&upf.qfcoef)?.offset([i, lp, nb, mb])?);
                            }
                        }
                        let status =
                            self.read_real_offsets(array_mut(&mut upf.qfcoef)?, &offsets)?;
                        if self
                            .trapped(status, "read_pseudo_nl: error reading pseudo file (qfcoef)")
                        {
                            return Ok(1);
                        }
                        for i in 1..=nqf {
                            for lp in 1..=nqlc {
                                let value = *array(&upf.qfcoef)?.get([i, lp, nb, mb])?;
                                array_mut(&mut upf.qfcoef)?.set([i, lp, mb, nb], value)?;
                            }
                        }
                        self.scan_end(b"QFCOEF");
                    }
                }
            }
            self.scan_end(b"QIJ");
        } else {
            allocate(&mut upf.qfunc, [mesh, pairs], [1, 1], "qfunc")?;
            allocate(&mut upf.qfcoef, [1, angular, n, n], [1, 1, 1, 1], "qfcoef")?;
            array_mut(&mut upf.rinner)?.fill(0.0);
            array_mut(&mut upf.qqq)?.fill(0.0);
            array_mut(&mut upf.qfunc)?.fill(0.0);
            array_mut(&mut upf.qfcoef)?.fill(0.0);
        }
        Ok(0)
    }
    pub fn read_pseudo_pswfc(&mut self, upf: &mut pseudo_upf) -> Result<i32, V1Error> {
        let mesh = extent(need(upf.mesh, "mesh")?);
        let nwfc = need(upf.nwfc, "nwfc")?;
        allocate(&mut upf.chi, [mesh, extent(nwfc)], [1, 1], "chi")?;
        array_mut(&mut upf.chi)?.fill(0.0);
        let mut dummy: Option<FChar<75>> = None;
        for nb in 1..=nwfc {
            let status = read!(self;dummy);
            if self.trapped(status, "read_pseudo_pswfc: error reading pseudo file") {
                return Ok(1);
            }
            let status = self.read_real_column(array_mut(&mut upf.chi)?, nb, mesh)?;
            if self.trapped(status, "read_pseudo_pswfc: error reading pseudo file") {
                return Ok(1);
            }
        }
        Ok(0)
    }
    pub fn read_pseudo_rhoatom(&mut self, upf: &mut pseudo_upf) -> Result<i32, V1Error> {
        let mesh = extent(need(upf.mesh, "mesh")?);
        allocate(&mut upf.rho_at, [mesh], [1], "rho_at")?;
        array_mut(&mut upf.rho_at)?.fill(0.0);
        let status = self.read_real_all(array_mut(&mut upf.rho_at)?)?;
        if self.trapped(status, "read_pseudo_rhoatom: error reading pseudo file") {
            Ok(1)
        } else {
            Ok(0)
        }
    }
    pub fn read_pseudo_addinfo(&mut self, upf: &mut pseudo_upf) -> Result<i32, V1Error> {
        let nwfc = need(upf.nwfc, "nwfc")?;
        let nbeta = need(upf.nbeta, "nbeta")?;
        allocate(&mut upf.jchi, [extent(nwfc)], [1], "jchi")?;
        allocate(&mut upf.jjj, [extent(nbeta)], [1], "jjj")?;
        array_mut(&mut upf.jchi)?.fill(0.0);
        for nb in 1..=nwfc {
            let mut els = element(&upf.els, [nb])?;
            let mut nchi = element(&upf.nchi, [nb])?;
            let mut lchi = element(&upf.lchi, [nb])?;
            let mut jchi = element(&upf.jchi, [nb])?;
            let mut oc = element(&upf.oc, [nb])?;
            let status = read!(self;els,nchi,lchi,jchi,oc);
            store(&mut upf.els, [nb], els)?;
            store(&mut upf.nchi, [nb], nchi)?;
            store(&mut upf.lchi, [nb], lchi)?;
            store(&mut upf.jchi, [nb], jchi)?;
            store(&mut upf.oc, [nb], oc)?;
            if self.trapped(status, "read_pseudo_addinfo: error reading pseudo file") {
                return Ok(1);
            }
            let j = need(jchi, "jchi element")?;
            let l = f64::from(need(lchi, "lchi element")?);
            if (j - l - 0.5).abs() > 1.0e-7 && (j - l + 0.5).abs() > 1.0e-7 {
                self.message("     read_pseudo_upf: obsolete ADDINFO section ignored");
                upf.has_so = Some(false);
                return Ok(1);
            }
        }
        array_mut(&mut upf.jjj)?.fill(0.0);
        for nb in 1..=nbeta {
            let mut lll = element(&upf.lll, [nb])?;
            let mut jjj = element(&upf.jjj, [nb])?;
            let status = read!(self;lll,jjj);
            store(&mut upf.lll, [nb], lll)?;
            store(&mut upf.jjj, [nb], jjj)?;
            if self.trapped(status, "read_pseudo_addinfo: error reading pseudo file") {
                return Ok(1);
            }
            let l = f64::from(need(lll, "lll element")?);
            let j = need(jjj, "jjj element")?;
            if (l - j - 0.5).abs() > 1.0e-7 && (l - j + 0.5).abs() > 1.0e-7 {
                self.message("     read_pseudo_upf: obsolete ADDINFO section ignored");
                upf.has_so = Some(false);
                return Ok(1);
            }
        }
        Self::untrapped(
            read!(self;upf.xmin,upf.rmax,upf.zmesh,upf.dx),
            "read_pseudo_addinfo",
        )?;
        Ok(0)
    }
    pub fn read_pseudo_gipaw(&mut self, upf: &mut pseudo_upf) -> Result<i32, V1Error> {
        self.scan_begin(b"GIPAW_FORMAT_VERSION", false);
        let mut version: Option<f64> = None;
        let status = read!(self;version);
        if self.trapped(status, "read_pseudo_gipaw: error  reading pseudo file") {
            return Ok(1);
        }
        let value = crate::fortran::integer_conversion(need(version, "GIPAW version")?, false)
            .ok_or(V1Error::InvalidIntegerConversion)?;
        upf.gipaw_data_format = Some(value);
        self.scan_end(b"GIPAW_FORMAT_VERSION");
        if matches!(upf.gipaw_data_format, Some(0 | 1)) {
            // The original does not test the three returned IERR values.
            self.read_pseudo_gipaw_core_orbitals(upf)?;
            self.read_pseudo_gipaw_local(upf)?;
            self.read_pseudo_gipaw_orbitals(upf)?;
        } else {
            self.message("read_pseudo_gipaw: UPF/GIPAW in unknown format");
            return Ok(1);
        }
        Ok(0)
    }
    pub fn read_pseudo_gipaw_core_orbitals(
        &mut self,
        upf: &mut pseudo_upf,
    ) -> Result<i32, V1Error> {
        self.scan_begin(b"GIPAW_CORE_ORBITALS", false);
        let message = "read_pseudo_gipaw_core_orbital: error reading file";
        let status = read!(self;upf.gipaw_ncore_orbitals);
        if self.trapped(status, message) {
            return Ok(1);
        }
        let count = need(upf.gipaw_ncore_orbitals, "gipaw_ncore_orbitals")?;
        let n = extent(count);
        let mesh = extent(need(upf.mesh, "mesh")?);
        allocate(
            &mut upf.gipaw_core_orbital_n,
            [n],
            [1],
            "gipaw_core_orbital_n",
        )?;
        allocate(
            &mut upf.gipaw_core_orbital_l,
            [n],
            [1],
            "gipaw_core_orbital_l",
        )?;
        allocate(
            &mut upf.gipaw_core_orbital_el,
            [n],
            [1],
            "gipaw_core_orbital_el",
        )?;
        allocate(
            &mut upf.gipaw_core_orbital,
            [mesh, n],
            [1, 1],
            "gipaw_core_orbital",
        )?;
        array_mut(&mut upf.gipaw_core_orbital)?.fill(0.0);
        let mut dummy1: Option<FChar<75>> = None;
        let mut dummy2: Option<FChar<75>> = None;
        for nb in 1..=count {
            self.scan_begin(b"GIPAW_CORE_ORBITAL", false);
            let mut nn = element(&upf.gipaw_core_orbital_n, [nb])?;
            let mut ll = element(&upf.gipaw_core_orbital_l, [nb])?;
            let mut el = element(&upf.gipaw_core_orbital_el, [nb])?;
            let status = read!(self;nn,ll,dummy1,dummy2,el);
            store(&mut upf.gipaw_core_orbital_n, [nb], nn)?;
            store(&mut upf.gipaw_core_orbital_l, [nb], ll)?;
            store(&mut upf.gipaw_core_orbital_el, [nb], el)?;
            if self.trapped(status, message) {
                return Ok(1);
            }
            let status =
                self.read_real_column(array_mut(&mut upf.gipaw_core_orbital)?, nb, mesh)?;
            if self.trapped(status, message) {
                return Ok(1);
            }
            self.scan_end(b"GIPAW_CORE_ORBITAL");
        }
        self.scan_end(b"GIPAW_CORE_ORBITALS");
        Ok(0)
    }
    pub fn read_pseudo_gipaw_local(&mut self, upf: &mut pseudo_upf) -> Result<i32, V1Error> {
        self.scan_begin(b"GIPAW_LOCAL_DATA", false);
        let mesh = extent(need(upf.mesh, "mesh")?);
        allocate(&mut upf.gipaw_vlocal_ae, [mesh], [1], "gipaw_vlocal_ae")?;
        allocate(&mut upf.gipaw_vlocal_ps, [mesh], [1], "gipaw_vlocal_ps")?;
        self.scan_begin(b"GIPAW_VLOCAL_AE", false);
        let status = self.read_real_all(array_mut(&mut upf.gipaw_vlocal_ae)?)?;
        if self.trapped(status, "read_pseudo_gipaw_local: error reading pseudo file") {
            return Ok(1);
        }
        self.scan_end(b"GIPAW_VLOCAL_AE");
        self.scan_begin(b"GIPAW_VLOCAL_PS", false);
        let status = self.read_real_all(array_mut(&mut upf.gipaw_vlocal_ps)?)?;
        if self.trapped(status, "read_pseudo_gipaw_local: error reading pseudo file") {
            return Ok(1);
        }
        self.scan_end(b"GIPAW_VLOCAL_PS");
        self.scan_end(b"GIPAW_LOCAL_DATA");
        Ok(0)
    }
    pub fn read_pseudo_gipaw_orbitals(&mut self, upf: &mut pseudo_upf) -> Result<i32, V1Error> {
        self.scan_begin(b"GIPAW_ORBITALS", false);
        let message = "read_pseudo_gipaw_orbitals: error reading pseudo file";
        let status = read!(self;upf.gipaw_wfs_nchannels);
        if self.trapped(status, message) {
            return Ok(1);
        }
        let count = need(upf.gipaw_wfs_nchannels, "gipaw_wfs_nchannels")?;
        let n = extent(count);
        let mesh = extent(need(upf.mesh, "mesh")?);
        allocate(&mut upf.gipaw_wfs_el, [n], [1], "gipaw_wfs_el")?;
        allocate(&mut upf.gipaw_wfs_ll, [n], [1], "gipaw_wfs_ll")?;
        allocate(&mut upf.gipaw_wfs_rcut, [n], [1], "gipaw_wfs_rcut")?;
        allocate(&mut upf.gipaw_wfs_rcutus, [n], [1], "gipaw_wfs_rcutus")?;
        allocate(&mut upf.gipaw_wfs_ae, [mesh, n], [1, 1], "gipaw_wfs_ae")?;
        allocate(&mut upf.gipaw_wfs_ps, [mesh, n], [1, 1], "gipaw_wfs_ps")?;
        for nb in 1..=count {
            self.scan_begin(b"GIPAW_AE_ORBITAL", false);
            let mut el = element(&upf.gipaw_wfs_el, [nb])?;
            let mut ll = element(&upf.gipaw_wfs_ll, [nb])?;
            let status = read!(self;el,ll);
            store(&mut upf.gipaw_wfs_el, [nb], el)?;
            store(&mut upf.gipaw_wfs_ll, [nb], ll)?;
            if self.trapped(status, message) {
                return Ok(1);
            }
            let status = self.read_real_column(array_mut(&mut upf.gipaw_wfs_ae)?, nb, mesh)?;
            if self.trapped(status, message) {
                return Ok(1);
            }
            self.scan_end(b"GIPAW_AE_ORBITAL");
            self.scan_begin(b"GIPAW_PS_ORBITAL", false);
            let mut rcut = element(&upf.gipaw_wfs_rcut, [nb])?;
            let mut rcutus = element(&upf.gipaw_wfs_rcutus, [nb])?;
            let status = read!(self;rcut,rcutus);
            store(&mut upf.gipaw_wfs_rcut, [nb], rcut)?;
            store(&mut upf.gipaw_wfs_rcutus, [nb], rcutus)?;
            if self.trapped(status, message) {
                return Ok(1);
            }

            let status = self.read_real_column(array_mut(&mut upf.gipaw_wfs_ps)?, nb, mesh)?;
            if self.trapped(status, message) {
                return Ok(1);
            }
            self.scan_end(b"GIPAW_PS_ORBITAL");
        }
        self.scan_end(b"GIPAW_ORBITALS");
        Ok(0)
    }
    pub fn read_pseudo_ppinfo(&mut self, upf: &mut pseudo_upf) -> Result<i32, V1Error> {
        let nbeta = need(upf.nbeta, "nbeta")?;
        let mut nb = 1;
        while let Some(record) = self.file.read_record() {
            let dummy = FChar::<80>::from_bytes(&record);
            if !matches(b"Rcut", dummy.as_bytes()) {
                nb = 1;
                continue;
            }
            for index in 1..=nbeta {
                nb = index;
                let parsed = self
                    .file
                    .read_record()
                    .and_then(|record| ppinfo_row(&record));
                if let Some((el, rcut, rcutus)) = parsed {
                    store(&mut upf.els_beta, [nb], Some(el))?;
                    store(&mut upf.rcut, [nb], Some(rcut))?;
                    store(&mut upf.rcutus, [nb], Some(rcutus))?;
                } else {
                    // All three observable targets of this formatted READ are
                    // undefined after its error, even if bytes were consumed.
                    store(&mut upf.els_beta, [nb], None)?;
                    store(&mut upf.rcut, [nb], None)?;
                    store(&mut upf.rcutus, [nb], None)?;
                    break;
                }
                nb = add(index, 1)?;
            }
            break;
        }
        if nb <= nbeta
            && need(element(&upf.els_beta, [nb])?, "els_beta element")?.as_bytes() == b"</"
        {
            for index in nb..=nbeta {
                store(&mut upf.els_beta, [index], Some(FChar::from_bytes(b"__")))?;
                store(&mut upf.rcut, [index], Some(-1.0))?;
                store(&mut upf.rcutus, [index], Some(-1.0))?;
            }
        }
        Ok(0)
    }
    pub fn set_coulomb_nonlocal(&mut self, upf: &mut pseudo_upf) -> Result<(), V1Error> {
        upf.nqf = Some(0);
        upf.nqlc = Some(0);
        upf.qqq_eps = Some(-1.0);
        upf.kkbeta = Some(0);
        let mesh = extent(need(upf.mesh, "mesh")?);
        allocate(&mut upf.kbeta, [1], [1], "kbeta")?;
        allocate(&mut upf.lll, [1], [1], "lll")?;
        allocate(&mut upf.beta, [mesh, 1], [1, 1], "beta")?;
        allocate(&mut upf.dion, [1, 1], [1, 1], "dion")?;
        allocate(&mut upf.rinner, [1], [1], "rinner")?;
        allocate(&mut upf.qqq, [1, 1], [1, 1], "qqq")?;
        allocate(&mut upf.qfunc, [mesh, 1], [1, 1], "qfunc")?;
        allocate(&mut upf.qfcoef, [1, 1, 1, 1], [1, 1, 1, 1], "qfcoef")?;
        allocate(&mut upf.rcut, [1], [1], "rcut")?;
        allocate(&mut upf.rcutus, [1], [1], "rcutus")?;
        allocate(&mut upf.els_beta, [1], [1], "els_beta")?;
        Ok(())
    }

    /// Original top-level order, including rescans, the PP_INFO fallback and
    /// original error overwriting. A missing header yields undefined IERR.
    pub fn read_upf_v1(&mut self, upf: &mut pseudo_upf) -> Result<Option<i32>, V1Error> {
        reset_upf(upf);
        let mut dummy: Option<FChar<80>> = None;
        loop {
            let ios = read!(self;dummy);
            if ios > 0 {
                return Ok(None);
            }
            if let Some(value) = dummy {
                if matches(b"<PP_ADDINFO>", value.as_bytes()) {
                    upf.has_so = Some(true);
                }
                if matches(b"<PP_GIPAW_RECONSTRUCTION_DATA>", value.as_bytes()) {
                    upf.has_gipaw = Some(true);
                }
                if matches(b"<PP_QIJ_WITH_L>", value.as_bytes()) {
                    upf.q_with_l = Some(true);
                }
            }
            if ios != 0 {
                break;
            }
        }
        self.file.rewind();
        loop {
            let ios = read!(self;dummy);
            if ios > 0 {
                return Ok(None);
            }
            if dummy.is_some_and(|value| matches(b"<PP_HEADER>", value.as_bytes())) {
                break;
            }
            if ios != 0 {
                return Ok(None);
            }
        }
        let ierr = self.read_pseudo_header(upf)?;
        if ierr > 0 {
            return Ok(Some(ierr));
        }
        upf.generated = Some(FChar::from_bytes(
            b"Generated by new atomic code, or converted to UPF format",
        ));
        let ierr = self.scan_end(b"HEADER");
        if ierr > 0 {
            return Ok(Some(ierr));
        }
        macro_rules! begin {
            ($tag:literal,$rew:expr) => {
                match self.scan_begin($tag, $rew) {
                    Some(ierr) if ierr > 0 => return Ok(Some(ierr)),
                    None => return Ok(None),
                    _ => {}
                }
            };
        }
        macro_rules! call {
            ($routine:ident) => {
                let ierr = self.$routine(upf)?;
                if ierr > 0 {
                    return Ok(Some(ierr));
                }
            };
        }
        macro_rules! end {
            ($tag:literal) => {
                let ierr = self.scan_end($tag);
                if ierr > 0 {
                    return Ok(Some(ierr));
                }
            };
        }
        begin!(b"MESH", true);
        call!(read_pseudo_mesh);
        end!(b"MESH");
        if need(upf.nlcc, "nlcc")? {
            begin!(b"NLCC", true);
            call!(read_pseudo_nlcc);
            end!(b"NLCC");
        } else {
            let mesh = extent(need(upf.mesh, "mesh")?);
            allocate(&mut upf.rho_atc, [mesh], [1], "rho_atc")?;
            array_mut(&mut upf.rho_atc)?.fill(0.0);
        }
        if !matches(b"1/r", need(upf.typ, "typ")?.as_bytes()) {
            begin!(b"LOCAL", true);
            call!(read_pseudo_local);
            end!(b"LOCAL");
            begin!(b"NONLOCAL", true);
            call!(read_pseudo_nl);
            end!(b"NONLOCAL");
        } else {
            self.set_coulomb_nonlocal(upf)?;
        }
        begin!(b"PSWFC", true);
        call!(read_pseudo_pswfc);
        end!(b"PSWFC");
        begin!(b"RHOATOM", true);
        call!(read_pseudo_rhoatom);
        end!(b"RHOATOM");
        if need(upf.has_so, "has_so")? {
            begin!(b"ADDINFO", true);
            call!(read_pseudo_addinfo);
            end!(b"ADDINFO");
        }
        if need(upf.has_gipaw, "has_gipaw")? {
            begin!(b"GIPAW_RECONSTRUCTION_DATA", false);
            call!(read_pseudo_gipaw);
            end!(b"GIPAW_RECONSTRUCTION_DATA");
        }
        if self
            .recovery
            .as_ref()
            .is_some_and(|state| !state.missing.is_empty())
        {
            self.recover_ppinfo(upf)?;
            self.scan_end(b"INFO");
        } else if need(upf.nbeta, "nbeta")? > 0 && *array(&upf.rcutus)?.get([1])? < 1.0e-9 {
            begin!(b"INFO", true);
            call!(read_pseudo_ppinfo);
            // A missing INFO closing record is explicitly treated as success.
            self.scan_end(b"INFO");
        }
        Ok(Some(0))
    }
}
fn trim_record(bytes: &[u8]) -> &[u8] {
    let start = bytes
        .iter()
        .position(|b| !matches!(b, b' ' | b'\t'))
        .unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|b| !matches!(b, b' ' | b'\t'))
        .map_or(start, |i| i + 1);
    &bytes[start..end]
}

fn ppinfo_row(record: &[u8]) -> Option<(FChar<2>, f64, f64)> {
    let line = FChar::<71>::from_bytes(record);
    let bytes = line.as_bytes();
    fixed_integer(&bytes[2..5]).ok()?;
    fixed_integer(&bytes[5..8]).ok()?;
    fixed_real(&bytes[8..14], 2).ok()?;
    let rcut = fixed_real(&bytes[14..33], 11).ok()?;
    let rcutus = fixed_real(&bytes[33..52], 11).ok()?;
    fixed_real(&bytes[52..71], 11).ok()?;
    Some((FChar::from_bytes(&bytes[..2]), rcut, rcutus))
}

fn element<T: Copy, const R: usize>(
    slot: &Option<FArray<T, R>>,
    index: [i32; R],
) -> Result<Option<T>, V1Error> {
    opt(array(slot)?, index).map_err(Into::into)
}
fn store<T, const R: usize>(
    slot: &mut Option<FArray<T, R>>,
    index: [i32; R],
    value: Option<T>,
) -> Result<(), V1Error> {
    put(array_mut(slot)?, index, value).map_err(Into::into)
}
fn fixed_integer(bytes: &[u8]) -> Result<i32, ()> {
    let compact: Vec<_> = bytes.iter().copied().filter(|&b| b != b' ').collect();
    if compact.is_empty() {
        Ok(0)
    } else {
        parse_i32(&compact).map_err(|_| ())
    }
}
fn fixed_real(bytes: &[u8], decimals: usize) -> Result<f64, ()> {
    let compact: Vec<_> = bytes.iter().copied().filter(|&b| b != b' ').collect();
    if compact.is_empty() {
        return Ok(0.0);
    }
    if compact.contains(&b'.')
        || compact
            .iter()
            .any(|b| matches!(b, b'i' | b'I' | b'n' | b'N'))
    {
        return parse_f64(&compact).map_err(|_| ());
    }
    // An absent decimal point in an Fw.d field implies d decimal places.
    // Insert it in the input token, preserving the original single conversion.
    let start = usize::from(matches!(compact[0], b'+' | b'-'));
    let end = compact
        .iter()
        .enumerate()
        .skip(start)
        .find(|(_, b)| matches!(b, b'e' | b'E' | b'd' | b'D' | b'q' | b'Q' | b'+' | b'-'))
        .map_or(compact.len(), |(i, _)| i);
    let digits = &compact[start..end];
    let mut token = compact[..start].to_vec();
    if digits.len() > decimals {
        let split = digits.len() - decimals;
        token.extend_from_slice(&digits[..split]);
        token.push(b'.');
        token.extend_from_slice(&digits[split..]);
    } else {
        token.extend_from_slice(b"0.");
        token.resize(token.len() + decimals - digits.len(), b'0');
        token.extend_from_slice(digits);
    }
    token.extend_from_slice(&compact[end..]);
    parse_f64(&token).map_err(|_| ())
}

pub fn read_upf_v1_bytes(input: &[u8], upf: &mut pseudo_upf) -> Result<V1ReadResult, V1Error> {
    let mut reader = ReadUpfV1::from_bytes(input);
    let ierr = reader.read_upf_v1(upf)?;
    Ok(V1ReadResult {
        ierr,
        events: reader.messages,
        position: reader.file.position(),
    })
}

pub fn read_upf_v1_compatible_bytes(
    input: &[u8],
    upf: &mut pseudo_upf,
    policy: V1Compatibility,
) -> Result<V1CompatResult, V1CompatFailure> {
    ReadUpfV1::from_bytes(input).read_upf_v1_compatible(upf, policy)
}
pub fn read_upf_v1(
    file_pseudo: impl AsRef<std::path::Path>,
    upf: &mut pseudo_upf,
) -> Result<V1ReadResult, V1Error> {
    // The Fortran routine resets before OPEN, including its failed OPEN path.
    reset_upf(upf);
    let input = std::fs::read(file_pseudo).map_err(V1Error::Io)?;
    read_upf_v1_bytes(&input, upf)
}
