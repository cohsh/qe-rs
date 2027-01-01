//! QE 7.6 Modules/funct.f90, Copyright (C) 2004-2016 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2027-01-01.
//!
//! Serial name selection and reporting for ld1. XClib owns the local
//! functional IDs and flags. The 37-byte label and nonlocal index belong
//! to funct. Recognizing a nonlocal term lets ld1_setup reject it before
//! the atomic calculation. No nonlocal kernel or Libxc provider is included.

use super::{
    dft_setting_params::notset,
    dft_setting_routines::{XcSettings, XcSettingsError},
    qe_dft_list::{ncc, ngcc, ngcx, nmeta, nxc},
};
use crate::{
    cell::write_info,
    diagnostics::{InfoMessage, QeError, named_error},
    fortran::{
        FChar,
        format::Format,
        formatted_write::{formatted, list_integer},
        list_read::{ListValue::Integer, RecordFile},
        stream::{Result, fields},
        trim,
    },
    upf::upf_utils::{capital, matches},
};
use std::io::Write;

const ncnl: usize = 26;
const nonlocc: [[u8; 4]; ncnl + 1] = {
    let mut name = [*b"NONE"; ncnl + 1];
    name[1] = *b"VDW1";
    name[2] = *b"VDW2";
    name[3] = *b"W31C";
    name[4] = *b"W32C";
    name[5] = *b"WC6 ";
    name[6] = *b"W3MC";
    name[26] = *b"VV10";
    name
};

/// SAVE storage for one program invocation.
pub struct Funct {
    pub xc_lib: XcSettings,
    dft: FChar<37>,
    inlc: i32,
    isnonlocc: bool,
}

impl Default for Funct {
    fn default() -> Self {
        Self {
            xc_lib: XcSettings::new(),
            dft: FChar::from("not set"),
            inlc: notset,
            isnonlocc: false,
        }
    }
}

impl Funct {
    /// Select the local terms first, then set the flags and check the saved
    /// nonlocal index. ld1 never calls enforce_input_dft.
    pub fn set_dft_from_name(&mut self, dft_: &[u8], output: &mut impl Write) -> Result<()> {
        let failure = |message| QeError {
            routine: "set_dft_from_name",
            message,
            code: 1,
        };
        let save_inlc = self.inlc;
        let mut dftout = FChar::<150>::from_bytes(&capital(trim(dft_)));
        let label = dftout.trimmed_bytes();
        // Special short names select the six XClib IDs and the separate inlc.
        let selection = match label {
            b"BEEF" | b"BEEF-VDW" => {
                return Err("set_dft_from_name: native BEEF is unavailable in ld1".into());
            }
            b"VDW-DF" => Some(([1, 4, 4, 0, 0, 0], 1)),
            b"VDW-DF2" => Some(([1, 4, 13, 0, 0, 0], 2)),
            b"VDW-DF3-OPT1" => Some(([1, 4, 45, 0, 0, 0], 3)),
            b"VDW-DF3-OPT2" => Some(([1, 4, 46, 0, 0, 0], 4)),
            b"VDW-DF-C6" => Some(([1, 4, 26, 0, 0, 0], 5)),
            b"VDW-DF3-MC" => Some(([1, 4, 51, 0, 0, 0], 6)),
            b"VDW-DF-C09" => Some(([1, 4, 16, 0, 0, 0], 1)),
            b"VDW-DF2-C09" => Some(([1, 4, 16, 0, 0, 0], 2)),
            b"VDW-DF-OBK8" => Some(([1, 4, 23, 0, 0, 0], 1)),
            b"VDW-DF-OB86" => Some(([1, 4, 24, 0, 0, 0], 1)),
            b"VDW-DF2-B86R" => Some(([1, 4, 26, 0, 0, 0], 2)),
            b"VDW-DF-CX" => Some(([1, 4, 27, 0, 0, 0], 1)),
            b"VDW-DF-CX0" => Some(([6, 4, 29, 0, 0, 0], 1)),
            b"VDW-DF-CX0P" => Some(([6, 4, 31, 0, 0, 0], 1)),
            b"VDW-DF-AHCX" => Some(([1, 4, 32, 0, 0, 0], 1)),
            b"VDW-DF2-0" => Some(([6, 4, 30, 0, 0, 0], 2)),
            b"VDW-DF2-AH" => Some(([1, 4, 33, 0, 0, 0], 2)),
            b"VDW-DF2-BR0" => Some(([6, 4, 38, 0, 0, 0], 2)),
            b"VDW-DF2-AHBR" => Some(([1, 4, 47, 0, 0, 0], 2)),
            b"VDW-DF-C090" => Some(([6, 4, 40, 0, 0, 0], 1)),
            b"RVV10" => Some(([1, 4, 13, 4, 0, 0], 26)),
            b"RVV10-SCAN" => Some(([0, 0, 0, 0, 5, 0], 26)),
            b"REV-VDW-DF2" => return Err(failure("obsolete XC label, use VDW-DF2-B86R").into()),
            b"VDW-DF3" => return Err(failure("obsolete XC label, use VDW-DF-OBK8").into()),
            b"VDW-DF4" | b"OPTB86B-VDW" => {
                return Err(failure("obsolete XC label, use VDW-DF-OB86").into());
            }
            b"VDW-DF-X" | b"VDW-DF-Y" | b"VDW-DF-Z" => {
                return Err(failure("functional not yet implemented").into());
            }
            _ => None,
        };
        if let Some((ids, inlc)) = selection {
            self.xc_lib.xclib_set_dft_IDs(ids);
            self.inlc = inlc;
        } else if label.starts_with(b"INDEX:") {
            self.read_indices(&mut dftout)?;
        } else {
            let dftout_loc = if label == b"BEEF_LXC" {
                label
            } else {
                self.inlc = matching(label, ncnl, &nonlocc, output)?;
                if self.inlc != 0 && label.starts_with(b"XC-") {
                    let lnt = label.len();
                    let ln_nlc = trim(&nonlocc[self.inlc as usize]).len();
                    trim(&label[..lnt - ln_nlc])
                } else {
                    label
                }
            };
            // XClib retains its own stream, including records before STOP.
            let first = self.xc_lib.stdout.len();
            let result = self.xc_lib.xclib_set_dft_from_name(dftout_loc);
            let messages = &self.xc_lib.stdout[first..];
            // The program entry emits the terminal record once, after any
            // preceding information messages.
            output.write_all(match &result {
                Err(XcSettingsError::Stop(stop)) => messages
                    .strip_suffix(stop.stdout.as_slice())
                    .ok_or("missing XClib stop record")?,
                _ => messages,
            })?;
            result?;
            if label == b"BEEF_LXC" {
                self.inlc = 2;
            }
        }

        let ids = self.xc_lib.ids();
        let [_, _, igcx, ..] = ids;
        if igcx == 6 && !self.xc_lib.xclib_dft_is_libxc(b"GGA", Some(b"EXCH"))? {
            write_info(
                output,
                InfoMessage {
                    routine: "set_dft_from_name",
                    message: "OPTX untested! please test",
                },
            )?;
        }
        if ids.iter().all(|&id| id <= 0) {
            let (reason, code) = if self.inlc <= 0 && dftout.trimmed_bytes() != b"NOX-NOC" {
                ("unrecognized dft", 1)
            } else {
                ("strange dft, please check", self.inlc)
            };
            // errore returns without a diagnostic for NOX-NOC with inlc=0.
            if code > 0 {
                let message = format!("{dftout}: {reason}");
                return Err(named_error("set_dft_from_name", message, code).into());
            }
        }
        // Never let an out-of-range native ID fall through to a zero term.
        let limits = [nxc, ncc, ngcx, ngcc, nmeta, nmeta];
        if ids
            .into_iter()
            .zip(limits)
            .any(|(id, limit)| id as usize > limit)
        {
            return Err(failure("unsupported native functional index").into());
        }
        self.dft.assign(dftout.as_bytes());
        self.isnonlocc = self.inlc > 0;
        self.xc_lib.xclib_set_auxiliary_flags(self.isnonlocc)?;
        if save_inlc != notset && save_inlc != self.inlc {
            let values = [self.inlc, save_inlc].map(|id| list_integer(id as usize));
            writeln!(output, "{}", values.concat())?;
            return Err(failure(" conflicting values for inlc").into());
        }
        Ok(())
    }

    /// Old RRKJ records place inlc before imeta and contain no imetac.
    fn read_indices(&mut self, dftout: &mut FChar<150>) -> Result<()> {
        let mut record = RecordFile::from_internal_bytes(&dftout.as_bytes()[6..18]);
        let format = Format::parse(b"(6i2)")?;
        let values = fields(&mut record, Some(&format), [None; 6].map(Integer))?;
        let [
            Integer(Some(iexch)),
            Integer(Some(icorr)),
            Integer(Some(igcx)),
            Integer(Some(igcc)),
            Integer(Some(inlc)),
            Integer(Some(imeta)),
        ] = values
        else {
            return Err("set_dft_from_name: incomplete INDEX record".into());
        };
        self.inlc = inlc;
        self.xc_lib
            .xclib_set_dft_IDs([iexch, icorr, igcx, igcc, imeta, 0]);
        let mut name = |family: &[u8], kindf: &[u8]| -> Result<[u8; 4]> {
            let mut name = [b' '; 4];
            self.xc_lib.xclib_get_name(family, kindf, &mut name)?;
            Ok(name)
        };
        let lda_exch = name(b"LDA", b"EXCH")?;
        let lda_corr = name(b"LDA", b"CORR")?;
        let gga_exch = name(b"GGA", b"EXCH")?;
        let gga_corr = name(b"GGA", b"CORR")?;
        let term = nonlocc.get(inlc as usize).ok_or("invalid nonlocal index")?;
        let terms = [
            trim(&lda_exch),
            trim(&lda_corr),
            trim(&gga_exch),
            trim(&gga_corr),
            term.as_slice(),
        ];
        dftout.assign(&terms.join(&b'-'));
        Ok(())
    }

    pub fn dft_is_nonlocc(&self) -> bool {
        self.isnonlocc
    }

    pub fn get_dft_name(&self) -> FChar<37> {
        self.dft
    }

    /// Shared by the ld1 callers that check both the LDA ID and its provider.
    pub fn native_exchange(&mut self) -> Result<Option<i32>> {
        let iexch = self.xc_lib.xclib_get_ID(b"LDA", b"EXCH")?;
        if self.xc_lib.xclib_dft_is_libxc(b"LDA", Some(b"EXCH"))? {
            return Ok(None);
        }
        Ok(iexch)
    }

    pub fn write_dft_name(&self, output: &mut impl Write) -> Result<()> {
        output.write_all(b"     Exchange-correlation= ")?;
        output.write_all(self.dft.trimmed_bytes())?;
        output.write_all(b"\n")?;
        let [iexch, icorr, igcx, igcc, imeta, imetac] = self.xc_lib.ids();
        let ids = [iexch, icorr, igcx, igcc, self.inlc, imeta, imetac];
        output.write_all(formatted("(27x,'(',i4,3i4,3i4,')')", &ids, &[]).as_bytes())?;
        let fraction = self.xc_lib.xclib_get_exx_fraction();
        if fraction > 0.0 {
            let format = "(5x,'EXX-fraction              =',f12.2)";
            output.write_all(formatted(format, &[], &[fraction]).as_bytes())?;
        }
        Ok(())
    }
}

/// Unlike XClib's local matcher, funct uses the full four bytes of each
/// UPF keyword and reports every second match as a conflict.
fn matching(dft: &[u8], n: usize, name: &[[u8; 4]], output: &mut impl Write) -> Result<i32> {
    let dft = trim(dft);
    let mut hits = (0..=n).rev().filter(|&i| matches(&name[i], dft));
    let Some(matching) = hits.next() else {
        return Ok(0);
    };
    if let Some(i) = hits.next() {
        let label = |index: usize| FChar::<4>::from_bytes(&name[index]);
        writeln!(
            output,
            "  {i:2}  {}  {matching:2}  {}",
            label(i),
            label(matching)
        )?;
        return Err(QeError {
            routine: "set_dft",
            message: "two conflicting matching values",
            code: 1,
        }
        .into());
    }
    Ok(matching as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_libxc_reports_one_stop_with_the_settings_diagnostic() {
        let mut funct = Funct::default();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let error = funct.set_dft_from_name(b"SCAN", &mut out).unwrap_err();
        let status = crate::diagnostics::library_stop(error.as_ref(), &mut out, &mut err);
        assert_eq!(status.unwrap().unwrap(), 1);
        assert_eq!(err, b"STOP 1\n");
        assert_eq!(out, funct.xc_lib.stdout);
        assert_eq!(
            String::from_utf8(out)
                .unwrap()
                .matches("stopping ...")
                .count(),
            1
        );
    }
}
