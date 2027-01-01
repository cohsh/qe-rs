//! QE 7.6 PHonon/PH/matdyn.f90, Copyright (C) 2001-2012 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The files of interatomic force constants that q2r.x writes, as text or
//! XML, and its files with the matrices of the phonon linewidths. Only
//! readfc, writefc, readfg and the XML branch of the main program. The
//! projections of the acoustic sum rules are in `ph::ifconstants`.

use super::{
    do_q2r::{generate_lattice, measure_lattice, write_text},
    dynamical::correct_charges,
    dynamics::{ForceConstants, grid_shape},
    geometry::block,
    ifconstants::{AsrError, AsrInput, set_asr},
    io_dyn_mat::{DynMatFile, DynMatHeader, DynMatWriter},
    io_dyn_mat_old::{TextFile, read_crystal, read_tensor},
};
use crate::constants::AMU_RY;
use crate::diagnostics::{QeError, named_error};
use crate::fortran::formatted_write::{formatted, list_integer};
use crate::fortran::list_read::{ListValue, RecordFile};
use crate::fortran::stream::{Result, fields, read_file, record_integers, skip_record};
use crate::fortran::{Complex64 as Z, FArray, FChar};
use std::io::Write;
use std::path::Path;

/// The force constants of a crystal and its macroscopic properties.
#[derive(Clone)]
pub struct InteratomicForces {
    /// The original cell with the masses in atomic mass units. lrigid tells
    /// whether the file has a dielectric tensor and effective charges, which
    /// are zero otherwise.
    pub header: DynMatHeader,
    /// The grid of cells nr1, nr2, nr3.
    pub nr: [i32; 3],
    /// The Ewald parameter in units of (2 pi / alat)^2.
    pub alph: f64,
    /// frc(nr1,nr2,nr3,3,3,nat,nat) in Ry/bohr^2 and its long-range part,
    /// which is zero unless it was read.
    pub frc: ForceConstants,
    pub frc_lr: ForceConstants,
}

impl InteratomicForces {
    fn new(
        header: DynMatHeader,
        nr: [i32; 3],
        alph: f64,
        frc: Vec<f64>,
        frc_lr: Option<Vec<f64>>,
    ) -> Result<Self> {
        let frc_lr = frc_lr.unwrap_or_else(|| vec![0.0; frc.len()]);
        Ok(Self {
            nr,
            alph,
            frc: force_constants(nr, header.nat, frc)?,
            frc_lr: force_constants(nr, header.nat, frc_lr)?,
            header,
        })
    }

    /// Impose the acoustic sum rule `asr` on the force constants and on the
    /// effective charges, and write how much they change.
    pub fn enforce(&mut self, asr: &FChar<10>, huang: bool, output: &mut impl Write) -> Result<()> {
        let Self {
            header,
            nr,
            frc,
            frc_lr,
            ..
        } = self;
        let [nr1, nr2, nr3] = *nr;
        let nat = i32::try_from(header.nat)?;
        let tau_blk = header.tau.as_flattened().to_vec();
        let tau_blk = FArray::from_vec([3, header.nat], [1; 2], tau_blk)?;
        let (ibrav, at_blk) = (header.ibrav, header.at);
        let report = correct_charges(&mut header.zstareu, |zeu| {
            set_asr(
                asr, nr1, nr2, nr3, frc, frc_lr, zeu, nat, ibrav, &tau_blk, &at_blk, huang,
            )
            .map_err(|error| match error {
                AsrError::Input(AsrInput::InvalidRule(_)) => {
                    let message = format!("invalid Acoustic Sum Rule:{asr}");
                    named_error("set_asr", message, 1).into()
                }
                error => error.into(),
            })
        })?;
        let mut text = String::new();
        if report.axis_warning {
            text.push_str(" asr: rotational axis may be wrong\n");
        }
        if let Some(axis) = report.axis {
            let format = "('asr rotation axis in 1D system= ',i4)";
            text.push_str(&formatted(format, &[axis], &[]));
        }
        if let Some(norm) = report.zeu_norm {
            let title = "' Norm of the difference between old and new effective charges: '";
            text.push_str(&formatted(&format!("({title},f25.20/)"), &[], &[norm]));
        }
        for (components, scal) in &report.huang_residuals {
            let format = "(' Huang before: ',4i4,',   residual stress: ',f20.16)";
            text.push_str(&formatted(format, components, &[*scal]));
        }
        if !report.huang_residuals.is_empty() {
            text.push('\n');
        }
        if let Some(norm) = report.frc_norm {
            let title = "' Norm of the difference between old and new force-constants:'";
            text.push_str(&formatted(&format!("({title},f25.20/)"), &[], &[norm]));
        }
        Ok(output.write_all(text.as_bytes())?)
    }
}

fn force_constants(nr: [i32; 3], nat: usize, frc: Vec<f64>) -> Result<ForceConstants> {
    let [nr1, nr2, nr3] = nr;
    let shape = grid_shape(nr1, nr2, nr3, i32::try_from(nat)?);
    Ok(FArray::from_vec(shape, [1; 7], frc)?)
}

fn cells(nr: [i32; 3]) -> Result<usize> {
    if nr.iter().any(|&nr| nr < 1) {
        return Err("wrong grid in a file of force constants".into());
    }
    Ok(nr.iter().map(|&nr| nr as usize).product())
}

/// Read the elements (i,j) of N matrices for each pair of atoms. Every
/// block starts with its labels i, j, na, nb. One list then runs over the
/// cells, each with its three indices. `mismatch` reports the expected and
/// the found labels if they differ.
fn read_cells<const N: usize>(
    file: &mut RecordFile,
    nr: [i32; 3],
    nat: usize,
    mut mismatch: impl FnMut([i32; 4], [i32; 4]) -> Result<()>,
) -> Result<[Vec<f64>; N]> {
    let cells = cells(nr)?;
    let mut matrices: [Vec<f64>; N] = std::array::from_fn(|_| vec![0.0; 9 * cells * nat * nat]);
    for i in 0..3 {
        for j in 0..3 {
            for na in 0..nat {
                for nb in 0..nat {
                    let expected = [i, j, na, nb].map(|n| n as i32 + 1);
                    let labels = record_integers(file)?;
                    if labels != expected {
                        mismatch(expected, labels)?;
                    }
                    let mut values = Vec::with_capacity(cells * (3 + N));
                    for _ in 0..cells {
                        values.extend((0..3).map(|_| ListValue::Integer(None)));
                        values.extend((0..N).map(|_| ListValue::Real(None)));
                    }
                    if file.read_values(&mut values).iostat != 0 {
                        return Err("invalid record in a file of force constants".into());
                    }
                    let first = cells * (block(nat, na, nb) + i + 3 * j);
                    for (nn, cell) in values.chunks_exact(3 + N).enumerate() {
                        for (matrix, value) in matrices.iter_mut().zip(&cell[3..]) {
                            let ListValue::Real(Some(value)) = value else {
                                return Err("missing force constant".into());
                            };
                            matrix[first + nn] = *value;
                        }
                    }
                }
            }
        }
    }
    Ok(matrices)
}

/// Whether macroscopic fields follow and the Ewald parameter, which is
/// absent in files of older versions.
fn read_macroscopic(line: &[u8]) -> Result<(bool, f64)> {
    let unit = || RecordFile::from_internal_bytes(line);
    let has_zstar = || ListValue::Logical(None);
    let alph = ListValue::Real(Some(1.0));
    if let Ok(
        [
            ListValue::Logical(Some(has_zstar)),
            ListValue::Real(Some(alph)),
        ],
    ) = fields(&mut unit(), None, [has_zstar(), alph])
    {
        return Ok((has_zstar, alph));
    }
    let [ListValue::Logical(Some(has_zstar))] = fields(&mut unit(), None, [has_zstar()])? else {
        return Err("missing flag of the macroscopic fields".into());
    };
    Ok((has_zstar, 1.0))
}

/// Read a text file of force constants. With read_lr every cell has a
/// second number, the long-range part.
pub fn readfc(flfrc: &str, read_lr: bool, output: &mut impl Write) -> Result<InteratomicForces> {
    let mut file = read_file(flfrc.as_bytes())?;
    let mut header = read_crystal(&mut file, TextFile::ForceConstants, None)?;
    generate_lattice(&mut header, output)?;
    measure_lattice(&mut header, output)?;
    for amass in &mut header.amass {
        *amass /= AMU_RY;
    }
    let line = file.read_record().ok_or("missing macroscopic fields")?;
    let (has_zstar, alph) = read_macroscopic(FChar::<80>::from_bytes(&line).as_bytes())?;
    header.lrigid = has_zstar;
    header.zstareu = vec![[[0.0; 3]; 3]; header.nat];
    if has_zstar {
        header.epsil = read_tensor(&mut file)?;
        for zeu in &mut header.zstareu {
            skip_record(&mut file)?;
            *zeu = read_tensor(&mut file)?;
        }
    }
    let nr = record_integers(&mut file)?;
    let mismatch = |_, _| -> Result<()> {
        Err(QeError {
            routine: "readfc",
            message: "error in reading",
            code: 1,
        }
        .into())
    };
    let nat = header.nat;
    let (frc, frc_lr) = if read_lr {
        let [frc, frc_lr] = read_cells(&mut file, nr, nat, mismatch)?;
        (frc, Some(frc_lr))
    } else {
        let [frc] = read_cells(&mut file, nr, nat, mismatch)?;
        (frc, None)
    };
    InteratomicForces::new(header, nr, alph, frc, frc_lr)
}

/// Read the file `flfrc`.xml.
pub fn read_xml(flfrc: &str, read_lr: bool, output: &mut impl Write) -> Result<InteratomicForces> {
    let mut file = DynMatFile::read_dyn_mat_param(Path::new(flfrc))?;
    let mut header = file.read_dyn_mat_header()?;
    measure_lattice(&mut header, output)?;
    let nr = file.read_ifc_param()?;
    cells(nr)?;
    let (alph, frc, frc_lr) = file.read_ifc(nr, header.nat)?;
    for message in file.take_messages() {
        writeln!(output, "{message}")?;
    }
    if read_lr && frc_lr.is_none() {
        return Err("the file has no long-range part of the force constants".into());
    }
    InteratomicForces::new(header, nr, alph, frc, frc_lr.filter(|_| read_lr))
}

/// Write the force constants in the format they were read from. The name
/// receives the suffix .matdyn, which .xml follows in the XML format.
pub fn writefc(flfrc: &str, xmlifc: bool, constants: &InteratomicForces) -> Result<()> {
    let InteratomicForces {
        header, nr, alph, ..
    } = constants;
    let flfrc2 = format!("{flfrc}.matdyn");
    let frc = constants.frc.as_defined_slice()?;
    let frc2: Vec<_> = frc.iter().map(|&frc| Z::from_real(frc)).collect();
    if !xmlifc {
        return write_text(&flfrc2, header, AMU_RY, *alph, *nr, &frc2, None);
    }
    let mut header = header.clone();
    header.lraman = false;
    if !header.lrigid {
        header.zstareu.clear();
    }
    let file = DynMatWriter::write_dyn_mat_header(Path::new(&flfrc2), &header)?;
    file.write_ifc(*alph, *nr, header.nat, &frc2, None)
}

/// Read the matrices of the phonon linewidths at one broadening. The first
/// record of the file has already been read.
pub fn readfg(
    ifn: &mut RecordFile,
    nr: [i32; 3],
    nat: usize,
    output: &mut impl Write,
) -> Result<ForceConstants> {
    if record_integers(ifn)? != nr {
        return Err(QeError {
            routine: "readfg",
            message: "inconsistent nr1, nr2, nr3 read",
            code: 1,
        }
        .into());
    }
    let [frcg] = read_cells(ifn, nr, nat, |expected, found| {
        let list = |labels: [i32; 4]| labels.map(|n| list_integer(n as usize)).concat();
        writeln!(output, "{}   <>  {}", list(expected), list(found))?;
        Err(QeError {
            routine: "readfG",
            message: "error in reading",
            code: 1,
        }
        .into())
    })?;
    force_constants(nr, nat, frcg)
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::io_dyn_mat::has_xml;
    use super::super::io_dyn_mat::tests::Scratch;
    use super::*;

    /// A chain of atoms along x with the mass 1 in Rydberg atomic units.
    /// Springs of the strength 1/4 connect the neighbors for each direction
    /// of the displacements, so that w2 = (1 - cos 2 pi q) / 2.
    pub(in crate::ph) fn chain() -> InteratomicForces {
        let cubic = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut frc = vec![0.0; 36];
        for i in 0..3 {
            frc[16 * i..][..4].copy_from_slice(&[0.5, -0.25, 0.0, -0.25]);
        }
        InteratomicForces {
            header: DynMatHeader {
                ntyp: 1,
                nat: 1,
                ibrav: 1,
                nspin_mag: 1,
                celldm: [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                at: cubic,
                bg: cubic,
                omega: 125.0,
                atm: vec!["X".into()],
                amass: vec![1.0 / AMU_RY],
                tau: vec![[0.0; 3]],
                ityp: vec![0],
                m_loc: vec![[0.0; 3]],
                zstareu: vec![[[0.0; 3]; 3]],
                nqs: 1,
                ..DynMatHeader::default()
            },
            nr: [4, 1, 1],
            alph: 1.0,
            frc: force_constants([4, 1, 1], 1, frc).unwrap(),
            frc_lr: force_constants([4, 1, 1], 1, vec![0.0; 36]).unwrap(),
        }
    }

    fn name(scratch: &Scratch, file: &str) -> String {
        scratch.file(file).to_str().unwrap().to_owned()
    }

    #[test]
    fn force_constants_return_from_both_formats() {
        let scratch = Scratch::new("readfc");
        for (file, polar) in [
            ("text", false),
            ("text", true),
            ("xml.xml", false),
            ("xml.xml", true),
        ] {
            let mut flfrc = name(&scratch, file);
            let xmlifc = has_xml(&mut flfrc);
            let mut written = chain();
            if polar {
                written.alph = 0.75;
                written.header.lrigid = true;
                written.header.epsil = [[2.0, 0.5, 0.0], [0.25, 3.0, 0.0], [0.0, 0.0, 4.0]];
                written.header.zstareu = vec![[[1.0, 0.5, 0.0], [0.0, -2.0, 0.0], [0.0; 3]]];
            }
            writefc(&flfrc, xmlifc, &written).unwrap();
            let flfrc = format!("{flfrc}.matdyn");
            let mut output = Vec::new();
            type Reader = fn(&str, bool, &mut Vec<u8>) -> Result<InteratomicForces>;
            let read: Reader = if xmlifc { read_xml } else { readfc };
            let found = read(&flfrc, false, &mut output).unwrap();
            assert_eq!((found.nr, found.alph), (written.nr, written.alph));
            assert_eq!(found.frc, written.frc);
            assert_eq!(found.frc_lr, written.frc_lr);
            let (found, written) = (&found.header, &written.header);
            assert_eq!(found.lrigid, polar);
            assert_eq!(found.epsil, written.epsil);
            assert_eq!(found.zstareu, written.zstareu);
            assert_eq!((found.at, found.bg), (written.at, written.bg));
            assert!((found.omega - written.omega).abs() < 1.0e-10);
            assert!((found.amass[0] / written.amass[0] - 1.0).abs() < 1.0e-14);
            // The long-range part has to be in the file.
            assert!(read(&flfrc, true, &mut output).is_err());
        }
    }

    #[test]
    fn the_long_range_part_is_a_second_column() {
        let scratch = Scratch::new("readfc-lr");
        let flfrc = name(&scratch, "chain.fc");
        let InteratomicForces {
            header, nr, alph, ..
        } = chain();
        let value = |n: i32| Z::from_real(f64::from(n) / 8.0);
        let phid: Vec<_> = (0..36).map(value).collect();
        let phid_lr: Vec<_> = (100..136).map(value).collect();
        write_text(&flfrc, &header, AMU_RY, alph, nr, &phid, Some(&phid_lr)).unwrap();
        let found = readfc(&flfrc, true, &mut Vec::new()).unwrap();
        for (found, written) in [(found.frc, phid), (found.frc_lr, phid_lr)] {
            let written: Vec<_> = written.iter().map(|phid| phid.re).collect();
            assert_eq!(found.data(), written);
        }
        // Without read_lr the second number is taken for an index.
        assert!(readfc(&flfrc, false, &mut Vec::new()).is_err());
    }

    #[test]
    fn the_ewald_parameter_is_optional() {
        for (line, expected) in [
            (" T   1.6211389382774044     ", (true, 1.6211389382774044)),
            (" T", (true, 1.0)),
            (" F", (false, 1.0)),
        ] {
            let line = FChar::<80>::from(line);
            assert_eq!(read_macroscopic(line.as_bytes()).unwrap(), expected);
        }
        assert!(read_macroscopic(&[b' '; 80]).is_err());
    }

    #[test]
    fn a_sum_rule_restores_the_translations() {
        // The force on the atom itself is too large by 1/8.
        let mut broken = chain();
        let onsite = broken.frc.rebase([1; 7]).unwrap();
        broken.frc.set(onsite, 0.625).unwrap();
        let enforced = |asr: &str| {
            let mut output = Vec::new();
            let mut constants = chain();
            constants.frc = broken.frc.clone();
            constants
                .enforce(&FChar::from(asr), true, &mut output)
                .unwrap();
            (constants.frc, String::from_utf8(output).unwrap())
        };
        assert_eq!(enforced("simple"), (chain().frc, String::new()));
        let (frc, output) = enforced("one-dim");
        assert!(frc.data()[..4].iter().sum::<f64>().abs() < 1.0e-15);
        assert_eq!(
            output,
            concat!(
                "asr rotation axis in 1D system=    1\n",
                " Norm of the difference between old and new effective charges:    ",
                "0.00000000000000000000\n\n",
                " Norm of the difference between old and new force-constants:   ",
                "0.06250000000000000000\n\n"
            )
        );
        // The original has room for 18 dependent conditions per atom. A chain
        // with the conditions of Huang has more, a simple cubic lattice not.
        let all = FChar::from("all");
        assert!(chain().enforce(&all, true, &mut Vec::new()).is_err());
        assert!(!enforced("crystal").1.contains("Huang"));
        let nr = [2; 3];
        let mut lattice = InteratomicForces {
            nr,
            frc: force_constants(nr, 1, vec![1.0; 72]).unwrap(),
            frc_lr: force_constants(nr, 1, vec![0.0; 72]).unwrap(),
            ..chain()
        };
        let mut output = Vec::new();
        lattice.enforce(&all, true, &mut output).unwrap();
        assert!(lattice.frc.data().iter().all(|frc| frc.abs() < 1.0e-12));
        let output = String::from_utf8(output).unwrap();
        let huang = output
            .lines()
            .filter(|line| line.starts_with(" Huang before: "));
        assert_eq!(huang.count(), 15);

        let error = broken.enforce(&FChar::from("none"), true, &mut Vec::new());
        let error = error.unwrap_err().downcast::<QeError>().unwrap();
        let message = "invalid Acoustic Sum Rule:none";
        assert_eq!((error.routine, error.message), ("set_asr", message));
    }

    #[test]
    fn wrong_labels_of_the_linewidths_are_shown() {
        let failed = |text: &str| {
            let mut output = Vec::new();
            let mut file = RecordFile::from_bytes(text.as_bytes());
            let error = readfg(&mut file, [1; 3], 1, &mut output).unwrap_err();
            let error = error.downcast::<QeError>().unwrap();
            let output = String::from_utf8(output).unwrap();
            (error.routine, error.message, output)
        };
        let grid = failed("  2  1  1\n");
        let message = "inconsistent nr1, nr2, nr3 read";
        assert_eq!(grid, ("readfg", message, String::new()));
        let labels = failed(" 1 1 1\n 1 1 1 1\n 1 1 1 0.5\n 2 1 1 1\n 1 1 1 0.5\n");
        let shown = "           1           2           1           1   <>  \
                     \x20          2           1           1           1\n";
        assert_eq!(labels, ("readfG", "error in reading", shown.to_owned()));
    }
}
