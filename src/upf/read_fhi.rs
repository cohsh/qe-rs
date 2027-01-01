//! QE 7.6 upflib/read_fhi.f90, Copyright (C) 2001-2020 Quantum ESPRESSO
//! Foundation. The original was adapted from the converter written by
//! Andrea Ferretti. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Utilities for converting a norm-conserving pseudopotential file in either
//! ".cpi" (fhi88pp) or ".fhi" (abinit) numerical formats to unified
//! pseudopotential format (v.2). The input answers the questions about the
//! atom, the functional, the channels and the wavefunctions. No program of
//! QE 7.6 calls this module, and neither does read_ps_new. A ".cpi" file has
//! no nuclear charge: Zatom is zero then, as in the storage of the original,
//! and xmin is minus infinity. Statements that end the original with a
//! runtime error or leave its arrays are errors. The numbers of the header
//! of abinit that the original reads but never uses are absent.

use super::{
    atomic_number::atom_name,
    converters::{
        ask, atomic_charge, channel, core_charge, local_channel, logarithmic_grid, next_line,
        numbers, semilocal_potentials, separable_projectors, valence_orbitals,
    },
    pseudo_types::{pseudo_upf, reset_upf},
    storage::need,
    upf_const::{e2, fpi},
};
use crate::fortran::formatted_write::formatted;
use crate::fortran::list_read::RecordFile;
use crate::fortran::stream::{
    Result, filename_record, integers_or, prompt, record_reals, skip_records, vector_status,
};
use crate::fortran::{FChar, integer_conversion};
use std::io::{BufRead, Write};

/// The numerical data of one angular momentum, which is the index in comp.
struct angular_comp {
    pot: Vec<f64>,
    wfc: Vec<f64>,
    grid: Vec<f64>,
    amesh: f64,
    nmesh: i32,
}

/// All variables read from FHI file format. A ".cpi" file leaves the last
/// four numbers at their first values.
pub struct Fhi {
    /// valence charge
    Zval: f64,
    /// max l-component used
    lmax: i32,
    nlcc_: bool,
    /// core charge
    rho_atc: Vec<f64>,
    /// PP numerical info (wfc, grid, potentials...)
    comp: Vec<angular_comp>,
    info: FChar<256>,
    // variables for the abinit header
    Zatom: f64,
    pspxc: i32,
    lloc: i32,
    mmax: i32,
}

impl Default for Fhi {
    fn default() -> Self {
        Self {
            Zval: 0.0,
            lmax: 0,
            nlcc_: false,
            rho_atc: Vec::new(),
            comp: Vec::new(),
            info: FChar::blank(),
            Zatom: 0.0,
            pspxc: 0,
            lloc: -1,
            mmax: 0,
        }
    }
}

/// A message of read_fhi before the program stops with exit status zero.
fn stopping(stdout: &mut impl Write, message: &str) -> Result<bool> {
    writeln!(stdout, "read_fhi: {message}stopping")?;
    Ok(false)
}

impl Fhi {
    /// The answer is false where the original stops with exit status zero.
    pub fn readfhi(
        &mut self,
        iunps: &mut RecordFile,
        upf: &mut pseudo_upf,
        input: &mut impl BufRead,
        stdout: &mut impl Write,
    ) -> Result<bool> {
        if !self.read_fhi(iunps, stdout)? {
            return Ok(false);
        }
        self.convert_fhi(upf, input, stdout)?;
        Ok(true)
    }

    fn read_fhi(&mut self, iunps: &mut RecordFile, stdout: &mut impl Write) -> Result<bool> {
        const Nl: i32 = 7; // max number of l-components
        *self = Self::default();
        self.info = next_line(iunps)?;
        let mut first = RecordFile::from_internal_bytes(self.info.as_bytes());
        match numbers::<f64, 1, i32, 1>(&mut first) {
            Ok(([Zval], [l])) if Zval > 0.0 && Zval <= 100.0 => {
                self.Zval = Zval;
                self.lmax = l - 1;
                self.info = FChar::blank();
            }
            _ => {
                if !self.abinit_header(iunps, stdout)? {
                    return Ok(false);
                }
            }
        }
        if self.lmax + 1 > Nl {
            return stopping(stdout, "too many l-components...");
        }
        skip_records(iunps, 10)?;

        for _ in 0..=self.lmax {
            let ([nmesh], [amesh]) = numbers::<i32, 1, f64, 1>(iunps)?;
            if self.mmax > 0 && self.mmax != nmesh {
                return stopping(stdout, "mismatched number of grid points...");
            }
            let other = |comp: &angular_comp| nmesh != comp.nmesh || amesh != comp.amesh;
            if self.comp.first().is_some_and(other) {
                return stopping(stdout, "different radial grids not allowed...");
            }
            let (mut grid, mut wfc, mut pot) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..nmesh {
                let (_, [r, chi, v]) = numbers::<i32, 1, f64, 3>(iunps)?;
                grid.push(r);
                wfc.push(chi);
                pot.push(v);
            }
            self.comp.push(angular_comp {
                pot,
                wfc,
                grid,
                amesh,
                nmesh,
            });
        }

        let comp = self.comp.first().ok_or("read_fhi: no l-components")?;
        for grid in &comp.grid {
            let (status, row) = vector_status(iunps, 4)?;
            if status > 0 {
                let message = "error reading core charge, assuming no core charge";
                writeln!(stdout, "read_fhi: {message}")?;
                let message = "this error may be due to the presence of additional";
                writeln!(stdout, "{message} lines at the end of file")?;
            }
            if status != 0 {
                writeln!(stdout, "Pseudopotential without NLCC successfully read")?;
                return Ok(true);
            }
            if (row[0] - grid).abs() > 1.0E-6 {
                return stopping(stdout, "radial grid for core charge? ");
            }
            self.rho_atc.push(row[1]);
        }
        self.nlcc_ = true;
        writeln!(stdout, "Pseudopotential with NLCC successfully read")?;
        Ok(true)
    }

    /// The other lines of the header of abinit, whose first line is in info.
    fn abinit_header(&mut self, iunps: &mut RecordFile, stdout: &mut impl Write) -> Result<bool> {
        writeln!(stdout, "Assuming abinit format. First line:")?;
        stdout.write_all(self.info.trimmed_bytes())?;
        writeln!(stdout)?;
        let ([Zatom, Zion], _) = numbers::<f64, 2, i32, 1>(iunps)?;
        let ([pspcod, pspxc, lmax, lloc, mmax], _) = numbers::<i32, 5, f64, 1>(iunps)?;
        if pspcod != 6 {
            let kind = formatted("('unknown PP type ',i1,'...')", &[pspcod], &[]);
            return stopping(stdout, kind.trim_end());
        }
        record_reals::<3>(iunps)?;
        skip_records(iunps, 3)?;
        let ([Zval], [l]) = numbers::<f64, 1, i32, 1>(iunps)?;
        if (Zion - Zval).abs() > 1.0E-8 {
            return stopping(stdout, "Zval/Zion mismatch...");
        }
        if l - 1 != lmax {
            return stopping(stdout, "lmax mismatch...");
        }
        (self.Zval, self.lmax) = (Zval, lmax);
        (self.Zatom, self.pspxc, self.lloc, self.mmax) = (Zatom, pspxc, lloc, mmax);
        Ok(true)
    }

    fn convert_fhi(
        &mut self,
        upf: &mut pseudo_upf,
        input: &mut impl BufRead,
        stdout: &mut impl Write,
    ) -> Result<()> {
        reset_upf(upf);

        upf.nv = Some("2.0.1".into());
        upf.generated = Some("Generated using FHI98PP, converted with fhi2upf.x v.5.0.2".into());
        upf.author = Some("unknown".into());
        upf.date = Some("unknown".into());
        let info = self.info.trimmed_bytes();
        upf.comment = Some(if info.is_empty() {
            "Info: automatically converted from FHI format".into()
        } else {
            FChar::from_bytes(info)
        });
        let number = integer_conversion(self.Zatom, true).ok_or("convert_fhi: invalid Zatom")?;
        // just guessing
        let light = number > 0 && number < 18;
        upf.rel = Some(if light { "no" } else { "scalar" }.into());
        upf.psd = Some(if number > 0 {
            let (psd, warning) = atom_name(number);
            stdout.write_all(&warning)?;
            psd
        } else {
            prompt(stdout, b"Atom name > ")?;
            filename_record(input)?
        });
        upf.typ = Some("SL".into());
        upf.nlcc = Some(self.nlcc_);
        upf.dft = Some(match self.pspxc {
            7 => "SLA-PW".into(),
            11 => "PBE".into(),
            pspxc => {
                if pspxc > 0 {
                    let message = "('DFT read from abinit file: ',i1)";
                    stdout.write_all(formatted(message, &[pspxc], &[]).as_bytes())?;
                }
                prompt(stdout, b"DFT > ")?;
                filename_record(input)?
            }
        });
        upf.zp = Some(self.Zval);

        // Use lloc (from fhi module) here, otherwise the user input has no
        // effect on the vloc assignment below. A .cpi file does not include
        // information about lloc.
        let question = "('Confirm or modify l max, l loc (read:',2i3,') > ')";
        ask(stdout, question, &[self.lmax, self.lloc])?;
        let [lmax, lloc] = integers_or(input, [self.lmax, self.lloc].map(Some))?;
        (self.lmax, self.lloc) = (lmax, lloc);
        local_channel(upf, lmax, lloc)?;
        upf.lmax_rho = Some(0);
        upf.nwfc = Some(lmax + 1);

        for line in [
            "PPs in FHI format do not contain information on atomic valence (pseudo-)wavefunctions",
            "Provide the label and the occupancy for each atomic wavefunction used in the PP generation",
            "If unknown: list valence wfcts and occupancies for the atomic ground state \
             in increasing l order: s,p,d,f",
        ] {
            writeln!(stdout, "{line}")?;
        }
        valence_orbitals(upf, input, stdout)?;

        let first = self.comp.first_mut().ok_or("convert_fhi: no data")?;
        let r = std::mem::take(&mut first.grid);
        logarithmic_grid(upf, r, first.amesh.ln(), self.Zatom)?;
        let rho_atc = self.rho_atc.iter().map(|rho_atc| rho_atc / fpi);
        core_charge(upf, self.nlcc_.then(|| rho_atc.collect()))?;

        let comp = std::mem::take(&mut self.comp).into_iter();
        let (pot, wfc): (Vec<_>, Vec<_>) = comp.map(|comp| (comp.pot, comp.wfc)).unzip();
        semilocal_potentials(upf, &pot)?;
        upf.rcloc = Some(0.0);

        // calculate number of nonlocal projectors
        let lmax = need(upf.lmax, "lmax")?;
        let nbeta = if lloc >= 0 && lloc <= lmax {
            lmax
        } else {
            lmax + 1
        };
        upf.nbeta = Some(nbeta);
        if nbeta > 0 {
            separable_projectors(upf, &pot, &wfc, e2)?;
        }

        let chi: Result<Vec<_>> = (0..=self.lmax).map(|l| channel(&wfc, l)).collect();
        atomic_charge(upf, chi?.concat())?;
        writeln!(stdout, "Pseudopotential successfully converted")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::converters::tests::{CHANNELS, check_channels, convert, table};
    use super::super::storage::column;
    use super::*;

    const HEADER: &str = "Hydrogen, made of formulas\n 1.0 1.0 20260101\n 6 7 1 1 5 0.0\n \
                          0.0 0.0 0.0\nskipped\nskipped\nskipped\n 1.0 2\n";
    const QUESTIONS: &str = "PPs in FHI format do not contain information on atomic valence \
                             (pseudo-)wavefunctions\nProvide the label and the occupancy for each \
                             atomic wavefunction used in the PP generation\nIf unknown: list \
                             valence wfcts and occupancies for the atomic ground state in \
                             increasing l order: s,p,d,f\nWavefunction # 1: label (e.g. 4s), \
                             occupancy > Wavefunction # 2: label (e.g. 4s), occupancy > \
                             Pseudopotential successfully converted\n";

    /// The lines after the header: ten without a use, and two channels.
    fn channels() -> String {
        let mut text = "0.0 0.0 0.0 0.0\n".repeat(10);
        for potential in CHANNELS {
            text += " 5 2.0\n";
            for row in table(&[[1.0; 5], potential]).lines() {
                text += &format!(" 1{row}\n");
            }
        }
        text
    }

    fn core(charge: f64) -> String {
        table(&[[charge; 5], [0.0; 5], [0.0; 5]])
    }

    /// Read a file and check the message about the core charge, the
    /// questions and the channels.
    fn check(file: &str, input: &'static str, start: &str) -> pseudo_upf {
        let (read, upf, text) = convert(Fhi::readfhi, file, input).unwrap();
        assert!(read);
        assert_eq!(text, start.to_owned() + QUESTIONS);
        check_channels(&upf);
        upf
    }

    #[test]
    fn a_second_file_starts_without_the_previous_header_channels_or_core() {
        let mut reader = Fhi::default();
        for header in [HEADER, " 1.0 2\n"] {
            let mut file = header.to_owned() + &channels();
            if header == HEADER {
                file += &core(1.0);
            }
            let mut records = RecordFile::from_bytes(file.as_bytes());
            assert!(reader.read_fhi(&mut records, &mut Vec::new()).unwrap());
            assert_eq!(reader.comp.len(), 2);
            assert_eq!(reader.nlcc_, header == HEADER);
        }
        assert!(reader.rho_atc.is_empty());
        assert_eq!(
            (reader.Zatom, reader.pspxc, reader.lloc, reader.mmax),
            (0., 0, -1, 0)
        );
    }

    #[test]
    fn a_file_of_fhi98pp_needs_answers_about_the_atom_and_the_local_channel() {
        let upf = check(
            &(" 1.0 2\n".to_owned() + &channels()),
            "H\nPBE\n1 1\n1s 1.0\n2p 0\n",
            "Pseudopotential without NLCC successfully read\nAtom name > DFT > Confirm or \
             modify l max, l loc (read:  1 -1) > ",
        );
        let comment = "Info: automatically converted from FHI format";
        assert_eq!(upf.comment, Some(comment.into()));
        assert_eq!((upf.psd, upf.dft), (Some("H".into()), Some("PBE".into())));
        assert_eq!((upf.rel, upf.nlcc), (Some("scalar".into()), Some(false)));
        let expected = [2.0_f64.ln(), 0.0, f64::NEG_INFINITY, 1.0].map(Some);
        assert_eq!([upf.dx, upf.zmesh, upf.xmin, upf.zp], expected);
    }

    #[test]
    fn a_header_of_abinit_answers_questions_and_a_core_charge_may_follow() {
        let first = "Assuming abinit format. First line:\nHydrogen, made of formulas\n";
        let error = "read_fhi: error reading core charge, assuming no core charge\nthis error \
                     may be due to the presence of additional lines at the end of file\n";
        let last = "NLCC successfully read\nConfirm or modify l max, l loc (read:  1  1) > ";
        for (lines, message, answer, nlcc) in [
            (core(1.0), "", "Pseudopotential with ", true),
            ("end\n".into(), error, "Pseudopotential without ", false),
        ] {
            let file = HEADER.to_owned() + &channels() + &lines;
            let message = [first, message, answer, last].concat();
            let upf = check(&file, "/\n1s 1.0\n2p 0\n", &message);
            assert_eq!(upf.nlcc, Some(nlcc));
            let rho_atc = column(&upf.rho_atc, 5, [1]).ok().map(<[f64]>::to_vec);
            assert_eq!(rho_atc, nlcc.then(|| vec![1.0 / fpi; 5]));
            assert_eq!(upf.comment, Some("Hydrogen, made of formulas".into()));
            let names = (upf.psd, upf.dft, upf.rel);
            let expected = (Some(" H".into()), Some("SLA-PW".into()), Some("no".into()));
            assert_eq!(names, expected);
            assert_eq!([upf.zmesh, upf.xmin], [1.0, 0.0].map(Some));
        }
    }

    #[test]
    fn inconsistent_files_stop_the_program_with_a_message() {
        let file = HEADER.to_owned() + &channels() + &core(1.0);
        for (old, new, message) in [
            (" 6 7", " 1 7", "unknown PP type 1..."),
            (" 1.0 2\n", " 1.5 2\n", "Zval/Zion mismatch..."),
            (" 1.0 2\n", " 1.0 3\n", "lmax mismatch..."),
            (HEADER, " 1.0 8\n", "too many l-components..."),
            (" 5 0.0", " 4 0.0", "mismatched number of grid points..."),
            (
                "1.0 0.0\n 5 2.0",
                "1.0 0.0\n 5 2.5",
                "different radial grids not allowed...",
            ),
            (
                " 4.0 1.0 0.0 0.0",
                " 5.0 1.0 0.0 0.0",
                "radial grid for core charge? ",
            ),
        ] {
            assert_eq!(file.matches(old).count(), 1, "{old}");
            let file = file.replace(old, new);
            let (read, _, text) = convert(Fhi::readfhi, &file, "").unwrap();
            assert!(!read);
            let message = format!("read_fhi: {message}stopping\n");
            assert!(text.ends_with(&message), "{text}");
        }
    }
}
