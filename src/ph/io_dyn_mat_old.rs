//! QE 7.6 PHonon/PH/io_dyn_mat_old.f90, Copyright (C) 2001-2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Dynamical matrices as text files. The files of interatomic force
//! constants of q2r.x begin with the same description of the crystal, so
//! its reader and its writer are shared with them. A single process reads
//! and writes, so the broadcasts are absent. The variables of the module
//! dynamicalq are in `ph::dynamicalq`.

use super::dynamicalq::DynamicalQ;
use super::dynmatrix::StarMatrix;
use super::geometry::{Tensor, block};
use super::io_dyn_mat::DynMatHeader;
use crate::constants::{AMU_RY, eps8};
use crate::diagnostics::QeError;
use crate::fortran::formatted_write::{formatted, list_integer, list_number};
use crate::fortran::list_read::{ListValue, RecordFile};
use crate::fortran::stream::{Result, fields, record_integers, record_reals, skip_record};
use crate::fortran::{Complex64 as Z, FChar};
use crate::precision::square;
use std::io::Write;

/// The text files that begin with a description of the crystal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TextFile {
    DynamicalMatrix,
    ForceConstants,
}

impl TextFile {
    fn failure(self, message: &'static str, index: usize) -> QeError {
        QeError {
            routine: match self {
                Self::DynamicalMatrix => "read_dyn_from_file",
                Self::ForceConstants => "readfc",
            },
            message,
            code: index as i32,
        }
    }
}

/// A tensor written with its second index running fastest.
pub(super) fn read_tensor(unit: &mut RecordFile) -> Result<Tensor> {
    let elements: [f64; 9] = record_reals(unit)?;
    Ok(std::array::from_fn(|i| {
        std::array::from_fn(|j| elements[3 * i + j])
    }))
}

/// Write the matrix phi(3,3,nat,nat) at the wave vector xq.
pub fn write_dyn_on_file(xq: [f64; 3], phi: &[Z], nat: usize, iudyn: &mut String) {
    iudyn.push_str(&formatted(
        "(/,5x,'Dynamical  Matrix in cartesian axes',//,5x,'q = ( ',3f14.9,' ) ',/)",
        &[],
        &xq,
    ));
    for na in 0..nat {
        for nb in 0..nat {
            let pair = [na + 1, nb + 1].map(|atom| atom as i32);
            iudyn.push_str(&formatted("(2i5)", &pair, &[]));
            let phi = &phi[block(nat, na, nb)..][..9];
            for icar in 0..3 {
                let row = [0, 1, 2].map(|jcar| phi[icar + 3 * jcar]);
                let row = row.map(|phi| [phi.re, phi.im]);
                iudyn.push_str(&formatted("(3(2(f12.8,1x),2x))", &[], row.as_flattened()));
            }
        }
    }
}

/// Write the first records of a file of dynamical matrices. The masses of
/// the header are in atomic mass units and those of the file in Rydberg
/// atomic units.
pub fn write_old_dyn_mat_head(iudyn: &mut String, title: &str, header: &DynMatHeader) {
    iudyn.push_str("Dynamical matrix file\n");
    // The title has 75 characters.
    iudyn.push_str(&format!("{title:<75.75}\n"));
    write_crystal(iudyn, TextFile::DynamicalMatrix, header, AMU_RY);
}

/// The lattice, the species with the masses of the header times `unit`,
/// and the atoms.
pub(super) fn write_crystal(out: &mut String, file: TextFile, header: &DynMatHeader, unit: f64) {
    let old = file == TextFile::DynamicalMatrix;
    let numbers = [header.ntyp as i32, header.nat as i32, header.ibrav];
    let format = if old {
        "(i3,i5,i4,6f12.7)"
    } else {
        "(i3,i5,i4,6f11.7)"
    };
    out.push_str(&formatted(format, &numbers, &header.celldm));
    if header.ibrav == 0 {
        if old {
            out.push_str("Basis vectors\n");
        }
        out.push_str(&formatted("(2x,3f15.9)", &[], header.at.as_flattened()));
    }
    let quote = if old { " ' " } else { "' " };
    for (nt, (atm, amass)) in header.atm.iter().zip(&header.amass).enumerate() {
        let (nt, mass) = (list_integer(nt + 1), list_number(unit * amass));
        out.push_str(&format!("{nt}  '{atm:<6.6}{quote}{mass}\n"));
    }
    for (na, (&ityp, tau)) in header.ityp.iter().zip(&header.tau).enumerate() {
        let numbers = [na + 1, ityp + 1].map(|n| n as i32);
        out.push_str(&formatted("(2i5,3f18.10)", &numbers, tau));
    }
}

/// Read what write_crystal writes. The masses stay in the unit of the file.
/// Every value of a later file must agree with the previous crystal.
pub(super) fn read_crystal(
    unit: &mut RecordFile,
    file: TextFile,
    previous: Option<&DynMatHeader>,
) -> Result<DynMatHeader> {
    let mut size = [0; 3];
    let mut header = DynMatHeader {
        nspin_mag: 1,
        ..DynMatHeader::default()
    };
    let first: [ListValue; 9] = std::array::from_fn(|n| match n {
        0..=2 => ListValue::Integer(None),
        _ => ListValue::Real(None),
    });
    for (n, value) in fields(unit, None, first)?.into_iter().enumerate() {
        match value {
            ListValue::Integer(Some(value)) => size[n] = value,
            ListValue::Real(Some(value)) => header.celldm[n - 3] = value,
            _ => return Err("incomplete lattice record".into()),
        }
    }
    let differs = |left: f64, right: f64| (left - right).abs() > eps8;
    header.ntyp = usize::try_from(size[0])?;
    header.nat = usize::try_from(size[1])?;
    header.ibrav = size[2];
    if let Some(previous) = previous {
        for (wrong, message) in [
            (header.ntyp != previous.ntyp, "wrong ntyp"),
            (header.nat != previous.nat, "wrong nat"),
            (header.ibrav != previous.ibrav, "wrong ibrav"),
        ] {
            if wrong {
                return Err(file.failure(message, 1).into());
            }
        }
        for (i, (&celldm, &given)) in header.celldm.iter().zip(&previous.celldm).enumerate() {
            if differs(celldm, given) {
                return Err(file.failure("wrong celldm", i + 1).into());
            }
        }
    }
    if header.ibrav == 0 {
        if file == TextFile::DynamicalMatrix {
            // The title of the basis vectors.
            unit.read_record().ok_or("missing basis vectors")?;
        }
        let at: [f64; 9] = record_reals(unit)?;
        header.at = std::array::from_fn(|j| std::array::from_fn(|i| at[i + 3 * j]));
        if let Some(previous) = previous {
            for i in 0..3 {
                for j in 0..3 {
                    if differs(header.at[j][i], previous.at[j][i]) {
                        return Err(file.failure("wrong at(i,j)", i + 1 + 3 * j).into());
                    }
                }
            }
        }
    }
    for nt in 0..header.ntyp {
        let atm = ListValue::Character {
            width: 6,
            value: None,
        };
        let species = fields(
            unit,
            None,
            [ListValue::Integer(None), atm, ListValue::Real(None)],
        )?;
        let [
            ListValue::Integer(Some(i)),
            ListValue::Character {
                value: Some(atm), ..
            },
            ListValue::Real(Some(amass)),
        ] = species
        else {
            return Err("incomplete record of a species".into());
        };
        let atm = FChar::<6>::from_bytes(&atm).to_string();
        if usize::try_from(i) != Ok(nt + 1) {
            return Err(file.failure("wrong data read", nt + 1).into());
        }
        if let Some(previous) = previous {
            if atm != previous.atm[nt] {
                return Err(file.failure("wrong atm", nt + 1).into());
            }
            if differs(amass, previous.amass[nt]) {
                return Err(file.failure("wrong amass", nt + 1).into());
            }
        }
        header.atm.push(atm);
        header.amass.push(amass);
    }
    for na in 0..header.nat {
        let atom = std::array::from_fn(|n| match n {
            0 | 1 => ListValue::Integer(None),
            _ => ListValue::Real(None),
        });
        let [
            ListValue::Integer(Some(i)),
            ListValue::Integer(Some(ityp)),
            ListValue::Real(Some(x)),
            ListValue::Real(Some(y)),
            ListValue::Real(Some(z)),
        ] = fields(unit, None, atom)?
        else {
            return Err("incomplete record of an atom".into());
        };
        if usize::try_from(i) != Ok(na + 1) {
            return Err(file.failure("wrong data read", na + 1).into());
        }
        let ityp = usize::try_from(ityp).unwrap_or(0);
        if !(1..=header.ntyp).contains(&ityp) {
            return Err(format!("atom {} has no species", na + 1).into());
        }
        let tau = [x, y, z];
        if let Some(previous) = previous {
            if ityp - 1 != previous.ityp[na] {
                return Err(file.failure("wrong ityp", na + 1).into());
            }
            if tau
                .iter()
                .zip(&previous.tau[na])
                .any(|(&x, &y)| differs(x, y))
            {
                return Err(file.failure("wrong tau", na + 1).into());
            }
        }
        header.ityp.push(ityp - 1);
        header.tau.push(tau);
    }
    header.m_loc = vec![[0.0; 3]; header.nat];
    Ok(header)
}

/// The blocks of a matrix phi(3,3,nat,nat), each after its pair of atoms.
pub(super) fn read_blocks(
    unit: &mut RecordFile,
    routine: &'static str,
    nat: usize,
) -> Result<Vec<Z>> {
    let mut phi = vec![Z::default(); 9 * nat * nat];
    for na in 0..nat {
        for nb in 0..nat {
            let pair: [i32; 2] = record_integers(unit)?;
            for (found, expected, message) in [
                (pair[0], na + 1, "wrong na read"),
                (pair[1], nb + 1, "wrong nb read"),
            ] {
                let code = expected as i32;
                if found != code {
                    return Err(QeError {
                        routine,
                        message,
                        code,
                    }
                    .into());
                }
            }
            for i in 0..3 {
                let row: [f64; 6] = record_reals(unit)?;
                for j in 0..3 {
                    phi[block(nat, na, nb) + i + 3 * j] = Z {
                        re: row[2 * j],
                        im: row[2 * j + 1],
                    };
                }
            }
        }
    }
    Ok(phi)
}

/// Read the matrices of one file. The crystal is taken from the first file.
/// Later files must repeat it, and leave the dielectric tensor and the
/// effective charges unchanged unless their last q point is zero. The
/// masses stay in Rydberg atomic units, the unit of the file.
pub fn read_dyn_from_file(
    unit: &mut RecordFile,
    previous: Option<DynamicalQ>,
    output: &mut impl Write,
) -> Result<DynamicalQ> {
    let file = TextFile::DynamicalMatrix;
    skip_record(unit)?;
    skip_record(unit)?;
    let found = read_crystal(unit, file, previous.as_ref().map(|first| &first.header))?;
    if previous.is_none() && found.ntyp > found.nat {
        return Err(file.failure("ntyp.gt.nat!!", found.ntyp).into());
    }
    let mut header = previous.map_or(found, |first| first.header);
    let mut phiq: Vec<StarMatrix> = Vec::new();
    let mut line = FChar::<75>::blank();
    loop {
        let more = skip_record(unit).is_ok() && next_line(unit, &mut line);
        if !more || &line.as_bytes()[5..14] != b"Dynamical" {
            break;
        }
        // The original reserves the storage of 48 q points.
        if phiq.len() == 48 {
            return Err("a file of dynamical matrices with more than 48 q points".into());
        }
        skip_record(unit)?;
        if !next_line(unit, &mut line) {
            return Err("missing wave vector of a dynamical matrix".into());
        }
        let xq = record_reals(&mut RecordFile::from_internal_bytes(&line.as_bytes()[10..]))?;
        skip_record(unit)?;
        phiq.push((xq, read_blocks(unit, "read_dyn_from_file", header.nat)?));
    }
    let Some((xq, _)) = phiq.last() else {
        return Err(file.failure(" stop with nqs=0 !!", 1).into());
    };
    let q2 = square(xq[0]) + square(xq[1]) + square(xq[2]);
    header.nqs = phiq.len();
    if q2 != 0.0 {
        return Ok(DynamicalQ { phiq, header });
    }
    // The line that ended the loop is the first one to be tested.
    while &line.as_bytes()[5..15] != b"Dielectric" {
        if !next_line(unit, &mut line) {
            writeln!(output, "  Dielectric Tensor not found")?;
            header.lrigid = false;
            return Ok(DynamicalQ { phiq, header });
        }
    }
    header.lrigid = true;
    header.epsil = read_tensor(unit)?;
    for _ in 0..3 {
        skip_record(unit)?;
    }
    let print = |tensor: &Tensor| formatted("(3f10.5)", &[], tensor.as_flattened());
    write!(output, " macroscopic fields = T\n{}", print(&header.epsil))?;
    header.zstareu.clear();
    for na in 1..=header.nat {
        skip_record(unit)?;
        let zeu = read_tensor(unit)?;
        write!(output, "  na= {}\n{}", list_integer(na), print(&zeu))?;
        header.zstareu.push(zeu);
    }
    Ok(DynamicalQ { phiq, header })
}

/// READ of one line with the format (a). The line stays as it is at the
/// end of the file.
fn next_line(unit: &mut RecordFile, line: &mut FChar<75>) -> bool {
    let record = unit.read_record();
    if let Some(record) = &record {
        line.assign(record);
    }
    record.is_some()
}

#[cfg(test)]
mod tests {
    use super::super::io_dyn_mat::tests::header;
    use super::*;

    /// Values that eight decimals represent.
    fn matrix(first: f64) -> Vec<Z> {
        (0..36)
            .map(|n| Z {
                re: first + f64::from(n) / 8.0,
                im: first - f64::from(n) / 16.0,
            })
            .collect()
    }

    fn crystal(ibrav: i32) -> DynMatHeader {
        DynMatHeader { ibrav, ..header() }
    }

    fn write(header: &DynMatHeader, matrices: &[StarMatrix]) -> String {
        let mut text = String::new();
        write_old_dyn_mat_head(&mut text, "a title", header);
        for (xq, phi) in matrices {
            write_dyn_on_file(*xq, phi, header.nat, &mut text);
        }
        text
    }

    fn read(text: &str, previous: Option<DynamicalQ>) -> Result<(DynamicalQ, String)> {
        let mut output = Vec::new();
        let mut unit = RecordFile::from_bytes(text.as_bytes());
        let found = read_dyn_from_file(&mut unit, previous, &mut output)?;
        Ok((found, String::from_utf8(output)?))
    }

    #[test]
    fn records_have_the_original_layout() {
        let text = write(&crystal(2), &[([0.0, 0.5, -0.25], matrix(-1.0))]);
        let lines: Vec<_> = text.lines().collect();
        let title = format!("a title{}", " ".repeat(68));
        assert_eq!(
            lines[..7],
            [
                "Dynamical matrix file",
                title.as_str(),
                "  2    2   2  10.5000000   0.0000000   0.0000000   0.0000000   0.0000000   0.0000000",
                "           1  'Al     '    24590.765679071552     ",
                "           2  'As     '    68285.402693700540     ",
                "    1    2      0.0000000000      0.0000000000      0.0000000000",
                "    2    1      0.2500000000      0.2500000000     -0.2500000000",
            ]
        );
        assert_eq!(
            lines[7..15],
            [
                "",
                "     Dynamical  Matrix in cartesian axes",
                "",
                "     q = (    0.000000000   0.500000000  -0.250000000 ) ",
                "",
                "    1    1",
                " -1.00000000  -1.00000000    -0.62500000  -1.18750000    -0.25000000  -1.37500000",
                " -0.87500000  -1.06250000    -0.50000000  -1.25000000    -0.12500000  -1.43750000",
            ]
        );
        assert_eq!(lines.len(), 12 + 4 * 4);
    }

    #[test]
    fn matrices_return_from_their_files() {
        for ibrav in [0, 2] {
            let given = crystal(ibrav);
            let matrices = vec![
                ([0.0, 0.5, -0.25], matrix(-1.0)),
                ([0.0, -0.5, 0.25], matrix(2.5)),
            ];
            let text = write(&given, &matrices);
            let (found, output) = read(&text, None).unwrap();
            assert_eq!((&found.phiq, output.as_str()), (&matrices, ""));
            let header = &found.header;
            assert_eq!((header.ntyp, header.nat, header.nqs), (2, 2, 2));
            assert_eq!((header.ibrav, header.celldm), (ibrav, given.celldm));
            assert_eq!(header.at, if ibrav == 0 { given.at } else { [[0.0; 3]; 3] });
            assert_eq!((&header.atm, &header.ityp), (&given.atm, &given.ityp));
            assert_eq!(header.tau, given.tau);
            assert_eq!(header.amass, [26.98, 74.92].map(|amass| AMU_RY * amass));
            assert!(!header.lrigid && header.zstareu.is_empty());
            // A second file of the same crystal replaces only the matrices.
            let next = write(&given, &matrices[1..]);
            let (next, _) = read(&next, Some(found.clone())).unwrap();
            assert_eq!(next.phiq, matrices[1..]);
            assert_eq!(
                next.header,
                DynMatHeader {
                    nqs: 1,
                    ..found.header
                }
            );
        }
    }

    #[test]
    fn the_file_of_the_zone_center_carries_the_macroscopic_fields() {
        let matrices = [([0.0; 3], matrix(0.0))];
        let text = write(&crystal(2), &matrices);
        let (found, output) = read(&text, None).unwrap();
        assert_eq!(output, "  Dielectric Tensor not found\n");
        assert!(!found.header.lrigid);
        let fields = "\n     Dielectric Tensor:\n\n 2.0 0.5 0.0\n 0.25 3.0 0.0\n 0.0 0.0 4.0\n\n\
                      \x20    Effective Charges E-U: Z_{alpha}{s,beta}\n\n     atom #    1\n\
                      1.0 0.5 0.0\n 0.0 1.0 0.0\n 0.0 0.0 1.5\n     atom #    2\n\
                      -1.0 0.0 0.0\n 0.0 -1.0 0.0\n 0.0 0.0 -1.5\n";
        let (found, output) = read(&(text + fields), None).unwrap();
        assert!(found.header.lrigid);
        assert_eq!(found.header.epsil[0], [2.0, 0.5, 0.0]);
        assert_eq!(found.header.epsil[1], [0.25, 3.0, 0.0]);
        assert_eq!(found.header.zstareu[0][0], [1.0, 0.5, 0.0]);
        assert_eq!(found.header.zstareu[1][2], [0.0, 0.0, -1.5]);
        assert_eq!(
            output,
            " macroscopic fields = T\n   2.00000   0.50000   0.00000\n\
             \x20  0.25000   3.00000   0.00000\n   0.00000   0.00000   4.00000\n\
             \x20 na=            1\n   1.00000   0.50000   0.00000\n\
             \x20  0.00000   1.00000   0.00000\n   0.00000   0.00000   1.50000\n\
             \x20 na=            2\n  -1.00000   0.00000   0.00000\n\
             \x20  0.00000  -1.00000   0.00000\n   0.00000   0.00000  -1.50000\n"
        );
    }

    #[test]
    fn changes_of_the_crystal_and_missing_matrices_are_reported() {
        let matrices = [([0.0, 0.5, -0.25], matrix(-1.0))];
        let given = crystal(0);
        let (first, _) = read(&write(&given, &matrices), None).unwrap();
        type Change = fn(&mut DynMatHeader);
        let changes: [(Change, &str, i32); 7] = [
            (|header| header.ibrav = 1, "wrong ibrav", 1),
            (|header| header.celldm[2] = 0.1, "wrong celldm", 3),
            (|header| header.at[2][0] = 0.7, "wrong at(i,j)", 7),
            (|header| header.atm[1] = "Sb".into(), "wrong atm", 2),
            (|header| header.amass[0] = 27.0, "wrong amass", 1),
            (|header| header.ityp[1] = 1, "wrong ityp", 2),
            (|header| header.tau[1][2] = 0.3, "wrong tau", 2),
        ];
        for (change, message, code) in changes {
            let mut other = given.clone();
            change(&mut other);
            let error = read(&write(&other, &matrices), Some(first.clone())).unwrap_err();
            let error = error.downcast::<QeError>().unwrap();
            assert_eq!((error.message, error.code), (message, code));
        }
        let error = read(&write(&given, &[]), None).unwrap_err();
        let error = error.downcast::<QeError>().unwrap();
        assert_eq!(error.message, " stop with nqs=0 !!");
        let text = write(&given, &matrices).replace("    2    1\n ", "    1    1\n ");
        let error = read(&text, None)
            .unwrap_err()
            .downcast::<QeError>()
            .unwrap();
        assert_eq!((error.message, error.code), ("wrong na read", 2));
    }
}
