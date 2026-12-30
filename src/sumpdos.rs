//! QE 7.6 PP/src/sumpdos.f90, Copyright (C) 2005 Andrea Ferretti.
//! Modified 2016 Guido Fratesi and 2024 Paolo Giannozzi.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! The input format, Fermi shift and sums use default REAL (binary32).
//! Preserve file order and the last energy grid. The k-resolved WRITE
//! in QE 7.6 uses the first slice of mysum for every reported k point.
#![allow(non_snake_case, reason = "Preserve the QE names")]

use crate::diagnostics::error_report;
use crate::fortran::{
    FChar,
    format::Format,
    formatted_write::{integer_field, write_formatted},
    list_read::{
        ListValue::{self, Character, Integer, Real},
        RecordFile,
    },
    stream::Result,
    trim,
};
use crate::upf::read_ps::filename_path;
use std::ffi::OsString;
use std::fs;
use std::io::Write;

const HELP:&[u8]=b"\nUSAGE: sumpdos [-h] [-f <filein>] [-Ef <value>] [<file1> ... <fileN>]\n  Sum the pdos from the file specified in input and write the sum \n  to stdout\n     -h           : write this manual\n     -Ef <value>  : Fermi energy value (eV)\n     -f <filein>  : read the list of pdos files from <filein>\n                    (one per line) instead of command line\n     <fileM>      : the M-th pdos file\n\n";

type Name = FChar<256>;

fn character(width: usize) -> ListValue {
    Character { width, value: None }
}

fn text(v: &ListValue) -> &[u8] {
    match v {
        Character { value: Some(b), .. } => trim(b),
        _ => b"",
    }
}

fn errore(diagnostics: &mut impl Write, msg: &[u8], ierr: i32) -> Result<()> {
    error_report(diagnostics, b'*', b"sumpdos", msg, ierr)?;
    Ok(())
}

fn missing(diagnostics: &mut impl Write, name: &[u8], code: i32) -> Result<()> {
    errore(
        diagnostics,
        &[b"file ".as_slice(), name, b" does not exist"].concat(),
        code,
    )
}

fn read_file(name: &[u8]) -> Result<RecordFile> {
    Ok(RecordFile::from_bytes(&fs::read(filename_path(name)?)?))
}

fn dimensions(file: &mut RecordFile, kresolveddos: bool) -> Result<(usize, usize)> {
    let mut ie = 0;
    let mut nk = None;
    if !kresolveddos {
        while file.read_record().is_some() {
            ie += 1;
        }
        return Ok((ie, 1));
    }
    let mut counting = true;
    loop {
        let mut row = [Integer(None)];
        if file.read_values(&mut row).iostat != 0 {
            break;
        }
        let [Integer(Some(k))] = row else {
            return Err("undefined k index".into());
        };
        nk = Some(k);
        if k > 1 {
            counting = false;
        }
        if counting {
            ie += 1;
        }
    }
    let k = nk.ok_or("no k points in file")?;
    if k < 1 {
        return Err("invalid final k point".into());
    }
    Ok((ie, k as usize))
}

/// Read either a file list or positional filenames and emit the legacy
/// projected DOS table. The embedded errore routine uses an unnumbered STOP.
pub fn sumpdos(
    args: impl IntoIterator<Item = OsString>,
    output: &mut impl Write,
    diagnostics: &mut impl Write,
) -> Result<()> {
    let args: Vec<_> = args.into_iter().collect();
    if args.is_empty() {
        diagnostics.write_all(b"No file to sum\n")?;
        return Ok(());
    }
    let mut file = Vec::<Name>::new();
    let mut filein = Name::blank();
    let mut efermi = 0f32;
    let mut iarg = 0;
    let arg = |i: usize| {
        args.get(i)
            .map(|s| s.as_encoded_bytes())
            .unwrap_or_default()
    };
    while iarg < args.len() {
        let str1 = FChar::<10>::from_bytes(arg(iarg));
        iarg += 1;
        match str1.trimmed_bytes() {
            b"-h" => {
                diagnostics.write_all(HELP)?;
                return Ok(());
            }
            b"-f" => {
                filein.assign(arg(iarg));
                iarg += 1;
                if filein.trimmed_bytes().is_empty() {
                    return errore(diagnostics, b"provide filein name", 2);
                }
            }
            b"-EF" | b"-Ef" | b"-ef" => {
                let value = FChar::<10>::from_bytes(arg(iarg));
                iarg += 1;
                let mut fields = [Real(Some(f64::from(efermi)))];
                let mut list =
                    RecordFile::from_bytes(&[value.as_bytes().as_slice(), b"\n"].concat());
                if list.read_single(&mut fields).iostat != 0 {
                    return errore(
                        diagnostics,
                        b"wrong EFermi read from command line",
                        iarg as i32 + 1,
                    );
                }
                let [Real(Some(v))] = fields else {
                    return Err("invalid energy shift".into());
                };
                efermi = v as f32;
            }
            _ => file.push(Name::from_bytes(arg(iarg - 1))),
        }
    }
    let filein = filein.trimmed_bytes();
    if !filein.is_empty() {
        if !file.is_empty() {
            return errore(
                diagnostics,
                &[
                    b"file names found both in command line and in file ".as_slice(),
                    filein,
                ]
                .concat(),
                file.len() as i32,
            );
        }
        if !filename_path(filein)?.exists() {
            return missing(diagnostics, filein, 3);
        }
        let mut list = read_file(filein)?;
        loop {
            let mut fields = [character(256)];
            if list.read_values(&mut fields).iostat != 0 {
                break;
            }
            let name = text(&fields[0]);
            if !trim(&name[..name.len().min(10)]).is_empty() {
                file.push(Name::from_bytes(name));
            }
        }
        if file.is_empty() {
            return errore(
                diagnostics,
                &[b"no file to sum in ".as_slice(), filein].concat(),
                4,
            );
        }
    }
    let name = file
        .first()
        .ok_or("no input files after options")?
        .trimmed_bytes();
    if !filename_path(name)?.exists() {
        return missing(diagnostics, name, 3);
    }
    diagnostics.write_all(b"Reading dimensions from file: ")?;
    diagnostics.write_all(name)?;
    diagnostics.write_all(b"\n")?;
    let mut initial = read_file(name)?;
    let mut header = vec![character(10); 6];
    let first_error = |what: &[u8]| [what, name].concat();
    let invalid = first_error(b"reading first line of ");
    if initial.read_values(&mut header[..2]).iostat != 0 {
        return errore(diagnostics, &invalid, 1);
    }
    let kresolveddos = text(&header[1]) == b"ik";
    if kresolveddos {
        diagnostics.write_all(b"Summing K-resolved DOS files\n")?;
    }
    initial.rewind();
    let offset = usize::from(kresolveddos);
    if initial.read_values(&mut header[..5 + offset]).iostat != 0 {
        return errore(diagnostics, &invalid, 1);
    }
    let nspin = match (text(&header[3 + offset]), text(&header[4 + offset])) {
        (b"ldos(E)", _) => 1,
        (b"ldosup(E)", b"ldosdw(E)") => 2,
        _ => {
            return errore(
                diagnostics,
                &first_error(b"wrong fmf in the first line of "),
                1,
            );
        }
    };
    let (ngrid, nk) = dimensions(&mut initial, kresolveddos)?;
    let mut egrid = vec![0f32; ngrid];
    let mut mysum = vec![
        0f32;
        ngrid
            .checked_mul(nspin)
            .and_then(|n| n.checked_mul(nk))
            .ok_or("DOS extent overflow")?
    ];
    diagnostics.write_all(b"Reading the following ")?;
    diagnostics.write_all(&integer_field(file.len() as i32, 5, None)?)?;
    diagnostics.write_all(b" files: \n")?;
    for (ifile, f) in file.iter().enumerate() {
        let name = f.trimmed_bytes();
        if !filename_path(name)?.exists() {
            return missing(diagnostics, name, ifile as i32 + 1);
        }
        diagnostics.write_all(b"  Reading file: ")?;
        diagnostics.write_all(name)?;
        diagnostics.write_all(b"\n")?;
        let mut iun = read_file(name)?;
        for ik in 0..nk {
            let ios = iun.read_values(&mut []).iostat;
            if ios != 0 {
                return errore(
                    diagnostics,
                    &[b"reading first line in ".as_slice(), name].concat(),
                    ios,
                );
            }
            for (ie, energy) in egrid.iter_mut().enumerate() {
                let mut row = [character(10), Real(None), Real(None), Real(None)];
                let ios = iun.read_single(&mut row[1 - offset..2 + nspin]).iostat;
                if ios != 0 {
                    return errore(
                        diagnostics,
                        &[b"reading ".as_slice(), name].concat(),
                        ie as i32 + 1,
                    );
                }
                let read = |i: usize| match row[i] {
                    Real(Some(v)) => Ok(v as f32),
                    _ => Err("undefined DOS entry"),
                };
                *energy = read(1)?;
                for isp in 0..nspin {
                    mysum[ie + ngrid * (isp + nspin * ik)] += read(2 + isp)?;
                }
            }
        }
    }
    let fmt = Format::parse(if kresolveddos {
        b"(i5,' ',f7.3,2e11.3)"
    } else {
        b"(f7.3,2e11.3)"
    })?;
    for ik in 0..nk {
        if ik == 0 {
            output.write_all(if kresolveddos {
                b"# ik   E (eV)  "
            } else {
                b"# E (eV) "
            })?;
            output.write_all(if nspin == 1 {
                b"pdos(E) \n"
            } else {
                b"pdosup(E)  pdosdw(E) \n"
            })?;
        } else {
            output.write_all(b"\n")?;
        }
        for (ie, &energy) in egrid.iter().enumerate() {
            let mut row = vec![
                Integer(Some(ik as i32 + 1)),
                Real(Some(f64::from(energy - efermi))),
            ];
            for isp in 0..nspin {
                row.push(Real(Some(f64::from(mysum[ie + ngrid * isp]))));
            }
            output.write_all(&write_formatted(&fmt, &row[1 - offset..])?)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_single_precision_conversion_avoids_double_rounding() {
        let mut f = RecordFile::from_bytes(b"1.00000005960464477539062501\n");
        let mut values = [Real(None)];
        assert_eq!(f.read_single(&mut values).iostat, 0);
        assert_eq!(
            values,
            [Real(Some(f64::from(f32::from_bits(1f32.to_bits() + 1))))]
        );
    }

    #[test]
    fn k_resolved_mesh_uses_first_block_and_last_index() {
        let mut f = RecordFile::from_bytes(b"1 0\n1 2\n\n2 0\n2 2\n");
        assert_eq!(dimensions(&mut f, true).unwrap(), (2, 2));
    }
}
