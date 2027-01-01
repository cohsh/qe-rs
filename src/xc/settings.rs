// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2020 Quantum ESPRESSO group. See License.
//! All 34 bodies retained by QE 7.6 `dft_setting_routines.f90` without Libxc.
//! Serial state and diagnostics only. Libxc branches, the Libxc-only private
//! version routine, MPI and XC numerical APIs are not implemented here.

#![allow(
    non_snake_case,
    unused_variables,
    reason = "Preserve exact QE declaration spelling, including unused source constants"
)]

use super::dft_setting_params::{DftSettingParams, notset};
use super::error::{XclibStop, xclib_error, xclib_infomsg};
use super::qe_dft_list::DftList;
use super::xclib_utils_and_para::XclibUtils;
use crate::fortran::format::{Format, FormatError};
use crate::fortran::formatted_write::{write_formatted, write_internal};
use crate::fortran::list_read::{ListValue, RecordFile};
use crate::fortran::{FChar, find, trim};
use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum XcSettingsError {
    Stop(XclibStop),
    Undefined(&'static str),
    Bounds {
        argument: &'static str,
        index: i64,
        extent: usize,
    },
    IntegerOverflow(&'static str),
    OriginalIo {
        record: Vec<u8>,
        iostat: i32,
    },
    Format(FormatError),
}

impl fmt::Display for XcSettingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "XC settings: {self:?}")
    }
}
impl std::error::Error for XcSettingsError {}
impl From<FormatError> for XcSettingsError {
    fn from(value: FormatError) -> Self {
        Self::Format(value)
    }
}

/// Rust-owned context, not an original derived type.
/// Owns the original modules' public SAVE storage and serial output stream.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct XcSettings {
    pub params: DftSettingParams,
    pub tables: DftList,
    pub utils: XclibUtils,
    pub stdout: Vec<u8>,
}

/// Public CHARACTER(1) routine: ASCII mapping, preserving all other bytes.
pub fn capital(in_char: u8) -> u8 {
    in_char.to_ascii_uppercase()
}

fn matches(string1: &[u8], string2: &[u8]) -> bool {
    find(trim(string2), trim(string1)).is_some()
}

fn uppercase_prefix(value: &[u8], width: usize) -> Result<Vec<u8>, XcSettingsError> {
    let value = trim(value);
    if value.len() > width {
        return Err(XcSettingsError::Bounds {
            argument: "uppercase destination",
            index: value.len() as i64,
            extent: width,
        });
    }
    Ok(value.iter().copied().map(capital).collect())
}

fn kind_prefix(value: &[u8]) -> Result<[u8; 4], XcSettingsError> {
    let first = value.get(..4).ok_or(XcSettingsError::Bounds {
        argument: "kindf substring",
        index: 4,
        extent: value.len(),
    })?;
    Ok(std::array::from_fn(|i| capital(first[i])))
}

fn table_at<const N: usize>(table: &[FChar<N>], index: i32) -> Result<&FChar<N>, XcSettingsError> {
    usize::try_from(index)
        .ok()
        .and_then(|i| table.get(i))
        .ok_or(XcSettingsError::Bounds {
            argument: "DFT table subscript",
            index: i64::from(index),
            extent: table.len(),
        })
}

impl XcSettings {
    pub fn new() -> Self {
        Self::default()
    }

    fn stop(&mut self, routine: &[u8], message: &[u8], code: i32) -> Result<(), XcSettingsError> {
        match xclib_error(routine, message, code) {
            Ok(()) => Ok(()),
            Err(stop) => {
                self.stdout.extend_from_slice(&stop.stdout);
                Err(XcSettingsError::Stop(stop))
            }
        }
    }

    fn info(&mut self, routine: &[u8], message: &[u8]) {
        self.stdout.extend(xclib_infomsg(routine, message));
    }

    fn emit(&mut self, format: &[u8], values: &[ListValue]) -> Result<(), XcSettingsError> {
        self.stdout
            .extend(write_formatted(&Format::parse(format)?, values)?);
        Ok(())
    }

    pub(super) fn ids(&self) -> [i32; 6] {
        let p = &self.params;
        [p.iexch, p.icorr, p.igcx, p.igcc, p.imeta, p.imetac]
    }

    pub fn xclib_set_dft_IDs(
        &mut self,
        [iexch_, icorr_, igcx_, igcc_, imeta_, imetac_]: [i32; 6],
    ) -> bool {
        [
            self.params.iexch,
            self.params.icorr,
            self.params.igcx,
            self.params.igcc,
            self.params.imeta,
            self.params.imetac,
        ] = [iexch_, icorr_, igcx_, igcc_, imeta_, imetac_];
        true
    }

    fn matching(&mut self, dft_: &[u8], name: &[FChar<4>]) -> Result<i32, XcSettingsError> {
        let mut matching = notset;
        for i in (0..name.len()).rev() {
            if matches(name[i].as_bytes(), dft_) {
                if matching == notset || name[i].trimmed_bytes() == b"REVX" {
                    matching = i as i32;
                } else if name[i].trimmed_bytes() != b"B88" && name[i].trimmed_bytes() != b"CX0" {
                    self.emit(
                        b"(2(2x,i2,2x,a))",
                        &[
                            ListValue::Integer(Some(i as i32)),
                            character(name[i].trimmed_bytes()),
                            ListValue::Integer(Some(matching)),
                            character(name[matching as usize].trimmed_bytes()),
                        ],
                    )?;
                    self.stop(b"set_dft", b"two conflicting matching values", 1)?;
                }
            }
        }
        Ok(if matching == notset { 0 } else { matching })
    }

    fn matching_shortIDs(&mut self, dft_: &[u8]) -> Result<(), XcSettingsError> {
        if [b"_X_".as_slice(), b"_C_", b"_K_", b"_XC_"]
            .iter()
            .any(|name| matches(name, dft_))
        {
            self.stop(b"matching_shortIDs", b"It looks like one or more Libxc names have been put as input, but since v7.0 the index notation only is allowed. Check the QE user guide or the comments in this routine.", 1)?;
        }
        if dft_.get(..3) != Some(b"XC-") {
            return Ok(());
        }
        let ln = trim(dft_).len();
        let mut prev_len = 3;
        let mut ID_v = [0; 6];
        for (i, id) in ID_v.iter_mut().enumerate() {
            if ln >= prev_len + 4 {
                let record = &dft_[prev_len..prev_len + 3];
                let mut value = [ListValue::Integer(Some(0))];
                let result = RecordFile::from_internal_bytes(record).read_values(&mut value);
                if result.iostat != 0 {
                    return Err(XcSettingsError::OriginalIo {
                        record: record.to_vec(),
                        iostat: result.iostat,
                    });
                }
                *id = match value[0] {
                    ListValue::Integer(Some(v)) => v,
                    _ => return Err(XcSettingsError::Undefined("XC-ID internal READ")),
                };
                let marker = dft_[prev_len + 3];
                prev_len += 5;
                if marker == b'L' {
                    self.params.is_libxc[i] = true;
                }
                if marker == b'I' {
                    self.params.is_libxc[i] = false;
                }
            } else {
                self.params.is_libxc[i] = false;
            }
            if *id == 0 {
                self.params.is_libxc[i] = false;
            }
        }
        self.xclib_set_dft_IDs(ID_v);
        if self.params.is_libxc.iter().any(|&value| value) {
            self.stop(
                b"matching_shortIDs",
                b"libxc needed for this functional, but it is not linked",
                1,
            )?;
        }
        if self.params.imeta != 0 && !self.params.is_libxc[4] && self.params.imetac != 0 {
            self.stop(
                b"matching_shortIDs",
                b"Two conflicting metaGGA functionals have been found.",
                3,
            )?;
        }
        Ok(())
    }

    pub fn xclib_set_dft_from_name(&mut self, dft_: &[u8]) -> Result<(), XcSettingsError> {
        if self.params.discard_input_dft {
            return Ok(());
        }
        self.params.is_libxc.fill(false);
        let old = self.ids();
        let uppercase = uppercase_prefix(dft_, 150)?;
        let dftout = FChar::<150>::from_bytes(&uppercase);
        let mut ID_vec = [notset; 6];
        self.tables
            .get_IDs_from_shortname(dftout.as_bytes(), &mut ID_vec);
        if ID_vec.iter().all(|&id| id != notset) {
            self.xclib_set_dft_IDs(ID_vec);
        } else {
            let x = self.tables.dft_LDAx_name;
            let c = self.tables.dft_LDAc_name;
            let gx = self.tables.dft_GGAx_name;
            let gc = self.tables.dft_GGAc_name;
            let meta = self.tables.dft_MGGA_name;
            self.params.iexch = self.matching(dftout.as_bytes(), &x)?;
            self.params.icorr = self.matching(dftout.as_bytes(), &c)?;
            self.params.igcx = self.matching(dftout.as_bytes(), &gx)?;
            self.params.igcc = self.matching(dftout.as_bytes(), &gc)?;
            self.params.imeta = self.matching(dftout.as_bytes(), &meta)?;
            self.params.imetac = 0;
            self.matching_shortIDs(dftout.as_bytes())?;
        }
        if self.params.igcx == 14 {
            self.params.igcx = 3;
        }
        if self.params.igcc == 9 {
            self.params.igcc = 4;
        }
        if self.params.igcx == 6 && !self.utils.nowarning {
            self.info(b"set_dft_from_name", b"OPTX untested! please test");
        }
        let p = &self.params;
        let ordinary = p
            .iexch
            .checked_add(p.icorr)
            .and_then(|v| v.checked_add(p.igcx))
            .and_then(|v| v.checked_add(p.igcc))
            .ok_or(XcSettingsError::IntegerOverflow("MGGA conflict sum"))?;
        if p.imeta != 0 && !p.is_libxc[4] && ordinary > 0 {
            self.emit(
                b"(/5x,a,i4,a,/5x,a,/5x,a,/5x,a)",
                &[
                    character(b"WARNING: the MGGA functional with ID "),
                    ListValue::Integer(Some(self.params.imeta)),
                    character(b" has been "),
                    character(b"read together with other dft terms, but it should "),
                    character(b"stand alone in order to work properly. The other "),
                    character(b"terms will be ignored."),
                ],
            )?;
            self.params.iexch = 0;
            self.params.igcx = 0;
            self.params.icorr = 0;
            self.params.igcc = 0;
        }
        if [3, 5, 6, 7, 8].contains(&self.params.imeta) || self.params.igcc == 15 {
            self.stop(b"set_dft_from_name", b"libxc needed for this functional", 2)?;
        }
        let p = &self.params;
        let exchange = p
            .iexch
            .checked_add(p.igcx)
            .ok_or(XcSettingsError::IntegerOverflow("exchange sum"))?;
        let correlation = p
            .icorr
            .checked_add(p.igcc)
            .ok_or(XcSettingsError::IntegerOverflow("correlation sum"))?;
        if (p.imeta == 0 && exchange != 0 && p.imetac != 0 && correlation == 0)
            || (p.imeta != 0 && exchange == 0 && p.imetac == 0 && correlation != 0)
        {
            self.info(b"matching_shortIDs", b"WARNING: an MGGA functional of one kind has been read together with a non-MGGA one of the other kind. This is not a standard choice and has not been tested outside PW.");
        }
        self.params.dft.assign(dftout.as_bytes());
        self.xclib_set_dft_IDs([
            self.params.iexch,
            self.params.icorr,
            self.params.igcx,
            self.params.igcc,
            self.params.imeta,
            0,
        ]);
        for (i, (saved, current)) in old.into_iter().zip(self.ids()).enumerate() {
            if saved != notset && saved != current {
                self.emit(
                    b"(2(1x,i11))",
                    &[
                        ListValue::Integer(Some(current)),
                        ListValue::Integer(Some(saved)),
                    ],
                )?;
                let messages: [&[u8]; 6] = [
                    b" conflicting values for iexch",
                    b" conflicting values for icorr",
                    b" conflicting values for igcx",
                    b" conflicting values for igcc",
                    b" conflicting values for imeta",
                    b" conflicting values for imetac",
                ];
                self.stop(b"set_dft_from_name", messages[i], i as i32 + 2)?;
            }
        }
        Ok(())
    }

    pub fn xclib_set_auxiliary_flags(&mut self, isnonlocc: bool) -> Result<(), XcSettingsError> {
        let p = &mut self.params;
        p.ismeta = p
            .imeta
            .checked_add(p.imetac)
            .ok_or(XcSettingsError::IntegerOverflow("imeta + imetac"))?
            > 0;
        p.isgradient = p.igcx > 0 || p.igcc > 0 || p.ismeta || isnonlocc;
        p.islda = p.iexch > 0 && p.icorr > 0 && !p.isgradient;
        let is_libxc13 = p.is_libxc[0] || p.is_libxc[2];
        if p.iexch == 6 && !p.is_libxc[0] {
            p.exx_fraction = 0.25;
        }
        if p.igcx == 8 && !p.is_libxc[2] {
            p.exx_fraction = 0.25;
        }
        if p.iexch == 6 && p.igcx == 31 && !is_libxc13 {
            p.exx_fraction = 0.20;
        }
        if p.iexch == 6 && p.igcx == 41 && !is_libxc13 {
            p.exx_fraction = 0.25;
        }
        if p.iexch == 6 && p.igcx == 42 && !is_libxc13 {
            p.exx_fraction = 0.50;
        }
        if p.igcx == 12 && !p.is_libxc[2] {
            p.exx_fraction = 0.25;
            p.screening_parameter = Some(0.106);
        }
        if [32, 33].contains(&p.igcx) && !p.is_libxc[2] {
            p.exx_fraction = 0.20;
            p.screening_parameter = Some(0.106);
        }
        if p.igcx == 47 && !p.is_libxc[2] {
            p.exx_fraction = 0.25;
            p.screening_parameter = Some(0.106);
        }
        if [34, 35].contains(&p.igcx) && !p.is_libxc[2] {
            p.exx_fraction = 0.20;
            p.screening_parameter = Some(0.106);
        }
        if p.igcx == 20 && !p.is_libxc[2] {
            p.exx_fraction = 0.24;
            p.gau_parameter = Some(0.150);
        }
        if p.iexch == 4 && !p.is_libxc[0] {
            p.exx_fraction = 1.0;
        }
        if p.iexch == 5 && !p.is_libxc[0] {
            p.exx_fraction = 1.0;
        }
        if p.iexch == 7 && !p.is_libxc[2] {
            p.exx_fraction = 0.2;
        }
        if p.iexch == 9 && !p.is_libxc[2] {
            p.exx_fraction = 0.218;
        }
        p.ishybrid = p.exx_fraction != 0.0;
        p.has_finite_size_correction =
            (p.iexch == 8 && !p.is_libxc[0]) || (p.icorr == 10 && !p.is_libxc[1]);
        Ok(())
    }

    pub fn start_exx(&mut self) -> Result<(), XcSettingsError> {
        if !self.params.ishybrid {
            self.stop(b"start_exx", b"dft is not hybrid, wrong call", 1)?;
        }
        self.params.exx_started = true;
        Ok(())
    }
    pub fn stop_exx(&mut self) -> Result<(), XcSettingsError> {
        if !self.params.ishybrid {
            self.stop(b"stop_exx", b"dft is not hybrid, wrong call", 1)?;
        }
        self.params.exx_started = false;
        Ok(())
    }
    pub fn xclib_set_exx_fraction(&mut self, exx_fraction_: f64) -> Result<(), XcSettingsError> {
        self.params.exx_fraction = exx_fraction_;
        self.emit(
            b"(5x,a,f6.2)",
            &[
                character(b"EXX fraction changed: "),
                ListValue::Real(Some(exx_fraction_)),
            ],
        )
    }
    pub fn dft_force_hybrid(&mut self, request: Option<&mut bool>) {
        if let Some(request) = request {
            std::mem::swap(&mut self.params.ishybrid, request);
        } else {
            self.params.ishybrid = true;
        }
    }
    pub fn exx_is_active(&self) -> bool {
        self.params.exx_started
    }
    pub fn xclib_get_exx_fraction(&self) -> f64 {
        self.params.exx_fraction
    }

    pub fn set_screening_parameter(&mut self, scrparm_: f64) -> Result<(), XcSettingsError> {
        let p = &self.params;
        let inconsistent = scrparm_.abs() > 0.0
            && p.igcx != 0
            && p.igcx != 12
            && !(32..=35).contains(&p.igcx)
            && p.igcx != 47
            && !p.is_libxc[2];
        if inconsistent {
            self.info(b"set_screening_parameter", b"WARNING: the screening parameter seems inconsistent with the chosen input dft and will be set to zero.");
            self.params.screening_parameter = Some(0.0);
        } else {
            self.params.screening_parameter = Some(scrparm_);
        }
        self.emit(
            b"(5x,a,f12.7)",
            &[
                character(b"EXX Screening parameter changed: "),
                ListValue::Real(self.params.screening_parameter),
            ],
        )
    }
    pub fn get_screening_parameter(&self) -> Option<f64> {
        self.params.screening_parameter
    }
    pub fn set_gau_parameter(&mut self, gauparm_: f64) -> Result<(), XcSettingsError> {
        self.params.gau_parameter = Some(gauparm_);
        if gauparm_.abs() > 0.0 && self.params.igcx != 20 && !self.params.is_libxc[2] {
            self.info(b"set_gau_parameter", b"WARNING: the gaussian parameter seems inconsistent with the chosen input dft (e.g. different from zero).");
        }
        self.emit(
            b"(5x,a,f12.7)",
            &[
                character(b"EXX Gau parameter changed: "),
                ListValue::Real(Some(gauparm_)),
            ],
        )
    }
    pub fn get_gau_parameter(&self) -> Option<f64> {
        self.params.gau_parameter
    }

    pub fn xclib_get_ID(
        &mut self,
        family: &[u8],
        kindf: &[u8],
    ) -> Result<Option<i32>, XcSettingsError> {
        let cfamily = uppercase_prefix(family, 4)?;
        let ckindf = kind_prefix(kindf)?;
        let pair = match cfamily.as_slice() {
            b"LDA" => [self.params.iexch, self.params.icorr],
            b"GGA" => [self.params.igcx, self.params.igcc],
            b"MGGA" => [self.params.imeta, self.params.imetac],
            _ => {
                self.stop(b"xclib_get_id", b"input not recognized", 1)?;
                unreachable!()
            }
        };
        Ok(match &ckindf {
            b"EXCH" => Some(pair[0]),
            b"CORR" => Some(pair[1]),
            _ => None,
        })
    }
    pub fn xclib_get_name(
        &mut self,
        family: &[u8],
        kindf: &[u8],
        name: &mut [u8],
    ) -> Result<(), XcSettingsError> {
        let cfamily = uppercase_prefix(family, 4)?;
        let ckindf = kind_prefix(kindf)?;
        let selected = match (cfamily.as_slice(), &ckindf) {
            (b"LDA", b"EXCH") => Some(table_at(&self.tables.dft_LDAx_name, self.params.iexch)?),
            (b"LDA", b"CORR") => Some(table_at(&self.tables.dft_LDAc_name, self.params.icorr)?),
            (b"GGA", b"EXCH") => Some(table_at(&self.tables.dft_GGAx_name, self.params.igcx)?),
            (b"GGA", b"CORR") => Some(table_at(&self.tables.dft_GGAc_name, self.params.igcc)?),
            (b"MGGA", b"EXCH") => Some(table_at(&self.tables.dft_MGGA_name, self.params.imeta)?),
            (b"LDA" | b"GGA" | b"MGGA", _) => None,
            _ => {
                self.stop(b"get_name", b"input not recognized", 1)?;
                unreachable!()
            }
        };
        let length = name.len();
        let target = name.get_mut(..4).ok_or(XcSettingsError::Bounds {
            argument: "name actual CHARACTER",
            index: 4,
            extent: length,
        })?;
        if let Some(selected) = selected {
            target.copy_from_slice(selected.as_bytes());
        }
        Ok(())
    }
    pub fn xclib_dft_is_libxc(
        &mut self,
        family: &[u8],
        kindf: Option<&[u8]>,
    ) -> Result<bool, XcSettingsError> {
        let cfamily = uppercase_prefix(family, 4)?;
        let Some(kindf) = kindf else {
            return Ok(trim(family) == b"ANY" && self.params.is_libxc.iter().any(|&v| v));
        };
        let ckindf = kind_prefix(kindf)?;
        let pair = match cfamily.as_slice() {
            b"LDA" => [self.params.is_libxc[0], self.params.is_libxc[1]],
            b"GGA" => [self.params.is_libxc[2], self.params.is_libxc[3]],
            b"MGGA" => [self.params.is_libxc[4], self.params.is_libxc[5]],
            _ => {
                self.stop(b"xclib_dft_is_libxc", b"input not recognized", 1)?;
                unreachable!()
            }
        };
        Ok(match &ckindf {
            b"EXCH" => pair[0],
            b"CORR" => pair[1],
            _ => false,
        })
    }

    pub fn xclib_reset_dft(&mut self) {
        let p = &mut self.params;
        p.dft.assign(b"not set");
        p.iexch = notset;
        p.icorr = notset;
        p.igcx = notset;
        p.igcc = notset;
        p.imeta = notset;
        p.imetac = notset;
        p.exx_fraction = 0.0;
        p.is_libxc.fill(false);
        p.exx_started = false;
        p.exx_fraction = 0.0;
        p.finite_size_cell_volume = -1.0;
        p.rho_threshold_lda = 1e-10;
        p.rho_threshold_gga = 1e-6;
        p.grho_threshold_gga = 1e-10;
        p.rho_threshold_mgga = 1e-12;
        p.grho2_threshold_mgga = 1e-24;
        p.tau_threshold_mgga = 1e-12;
        p.islda = false;
        p.isgradient = false;
        p.has_finite_size_correction = false;
        p.finite_size_cell_volume_set = false;
        p.ismeta = false;
        p.ishybrid = false;
        p.beeftype = -1;
        p.beefvdw = 0;
    }
    // The original private body has no caller. Its Rust behavior has a unit
    // test; unmodified public Fortran oracle cannot directly reach it.
    #[allow(dead_code)]
    fn get_dft_name(&self) -> FChar<32> {
        self.params.dft
    }
    pub fn xclib_dft_is(&mut self, what: &[u8]) -> Result<bool, XcSettingsError> {
        match uppercase_prefix(what, 15)?.as_slice() {
            b"GRADIENT" => Ok(self.params.isgradient),
            b"META" => Ok(self.params.ismeta),
            b"HYBRID" => Ok(self.params.ishybrid),
            _ => {
                self.stop(b"xclib_dft_is", b"wrong input", 1)?;
                unreachable!()
            }
        }
    }
    pub fn igcc_is_lyp(&self) -> bool {
        [3, 7, 13].contains(&self.params.igcc)
    }
    pub fn dft_has_finite_size_correction(&self) -> bool {
        self.params.has_finite_size_correction
    }
    pub fn xclib_set_finite_size_volume(&mut self, volume: f32) -> Result<(), XcSettingsError> {
        if !self.params.has_finite_size_correction {
            self.stop(
                b"set_finite_size_volume",
                b"dft w/o finite_size_correction, wrong call",
                1,
            )?;
        }
        if volume <= 0.0 {
            self.stop(
                b"set_finite_size_volume",
                b"volume is not positive, check omega and/or nk1,nk2,nk3",
                1,
            )?;
        }
        self.params.finite_size_cell_volume = f64::from(volume);
        self.params.finite_size_cell_volume_set = true;
        Ok(())
    }
    pub fn xclib_get_finite_size_cell_volume(&self) -> (bool, f64) {
        let p = &self.params;
        (
            p.finite_size_cell_volume_set,
            if p.finite_size_cell_volume_set {
                p.finite_size_cell_volume
            } else {
                -1.0
            },
        )
    }
    /// No-Libxc CPP body is an actual no-op, including initialized flags.
    pub fn xclib_init_libxc(&mut self, xclib_nspin: i32, domag: bool) {}
    /// No-Libxc CPP body is an actual no-op, not a simulated finalizer.
    pub fn xclib_finalize_libxc(&mut self) {}
    pub fn set_libxc_ext_param(&mut self, sid: i32, i_param: i32, param: f64) {
        self.info(
            b"set_libxc_ext_param",
            b"WARNING: an external parameterwas enforced into Libxc, but Libxc is not active",
        );
    }
    pub fn get_libxc_ext_param(&mut self, sid: i32, i_param: i32) -> f64 {
        self.info(
            b"get_libxc_ext_param",
            b"WARNING: an external parameterwas sought in Libxc, but Libxc is not linked",
        );
        0.0
    }

    pub fn xclib_get_dft_short(&self) -> Result<FChar<32>, XcSettingsError> {
        let p = &self.params;
        let mut shortname = FChar::<32>::from("no shortname");
        let mut bytes = *shortname.as_bytes();
        self.tables
            .get_shortname_from_IDs(&self.ids(), &mut bytes, None);
        shortname.assign(&bytes);
        if shortname.trimmed_bytes() != b"no shortname"
            && p.iexch == 1
            && p.igcx == 0
            && p.igcc == 0
        {
            shortname.assign(table_at(&self.tables.dft_LDAc_name, p.icorr)?.trimmed_bytes());
        }
        if p.is_libxc[3] && p.igcc == 286 {
            shortname.assign(b"BEEF_LXC");
        }
        if p.is_libxc[4] || p.is_libxc[5] {
            match (p.imeta, p.imetac) {
                (263, 267) => shortname.assign(b"SCAN"),
                (264, 267) => shortname.assign(b"SCAN0"),
                (493, 494) => shortname.assign(b"RSCAN"),
                (497, 498) => shortname.assign(b"R2SCAN"),
                (208, 231) => shortname.assign(b"TB09"),
                _ => {}
            }
        }
        if shortname.trimmed_bytes() == b"no shortname" {
            let mut bytes = *FChar::<32>::from("XC-000I-000I-000I-000I-000I-000I").as_bytes();
            for (i, id) in self.ids().into_iter().enumerate() {
                let field = write_internal(
                    &Format::parse(b"(i3.3)")?,
                    &[ListValue::Integer(Some(id))],
                    3,
                )?;
                let at = 3 + 5 * i;
                bytes[at..at + 3].copy_from_slice(&field);
                if p.is_libxc[i] {
                    bytes[at + 3] = b'L';
                }
            }
            shortname.assign(&bytes);
        }
        Ok(shortname)
    }
    pub fn xclib_get_dft_long(&self) -> Result<FChar<25>, XcSettingsError> {
        let p = &self.params;
        let values = [
            character(table_at(&self.tables.dft_LDAx_name, p.iexch)?.as_bytes()),
            character(table_at(&self.tables.dft_LDAc_name, p.icorr)?.as_bytes()),
            character(table_at(&self.tables.dft_GGAx_name, p.igcx)?.as_bytes()),
            character(table_at(&self.tables.dft_GGAc_name, p.igcc)?.as_bytes()),
        ];
        let mut longname = write_internal(&Format::parse(b"(4a5)")?, &values, 25)?;
        if p.imeta > 0 {
            let meta = table_at(&self.tables.dft_MGGA_name, p.imeta)?.trimmed_bytes();
            longname.truncate(20);
            longname.extend_from_slice(meta);
        }
        Ok(FChar::from_bytes(&longname))
    }
    pub fn xclib_set_threshold(
        &mut self,
        family: &[u8],
        rho_threshold_: f64,
        grho_threshold_: Option<f64>,
        tau_threshold_: Option<f64>,
    ) -> Result<(), XcSettingsError> {
        let cfamily = uppercase_prefix(family, 4)?;
        let p = &mut self.params;
        match cfamily.as_slice() {
            b"LDA" => p.rho_threshold_lda = rho_threshold_,
            b"GGA" => {
                p.rho_threshold_gga = rho_threshold_;
                if let Some(v) = grho_threshold_ {
                    p.grho_threshold_gga = v;
                }
            }
            b"MGGA" => {
                p.rho_threshold_mgga = rho_threshold_;
                if let Some(v) = grho_threshold_ {
                    p.grho2_threshold_mgga = v;
                }
                if let Some(v) = tau_threshold_ {
                    p.tau_threshold_mgga = v;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn character(bytes: &[u8]) -> ListValue {
    ListValue::Character {
        width: bytes.len(),
        value: Some(bytes.to_vec()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_trims_only_trailing_blanks() {
        assert!(matches(b"PBE ", b"PBE"));
        assert!(matches(b"   ", b""));
        assert!(!matches(b" PBE", b"PBE "));
        assert!(!matches(b"PBE\t", b"PBE "));
    }

    #[test]
    fn private_get_dft_name_copies_all_32_bytes_rust_only() {
        let mut settings = XcSettings::new();
        let bytes: Vec<_> = (128..160).collect();
        settings.params.dft.assign(&bytes);
        assert_eq!(settings.get_dft_name().as_bytes().as_slice(), bytes);
    }
}
