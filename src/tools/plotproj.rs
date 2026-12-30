//! QE 7.6 PP/src/plotproj.f90.
//! Copyright (C) 2006 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::inpfile::get_file;
use crate::fortran::{
    format::Format,
    list_read::{
        ListValue::{Integer, Real},
        RecordFile,
    },
    stream::{self, Result, fields},
};
use crate::upf::read_ps::filename_path;
use crate::w90_ws_distance::squared;
use std::{
    ffi::OsString,
    fs::File,
    io::{BufRead, BufWriter, Write},
};

fn skip(file: &mut RecordFile, n: usize) -> Result<()> {
    for _ in 0..n {
        file.read_record().ok_or("incomplete header")?;
    }
    Ok(())
}

/// Write the selected band energies along a path for a scalar projwfc
/// projection file. Overlapping inclusive orbital ranges count repeatedly.
pub fn plotproj(
    args: &[OsString],
    input: &mut impl BufRead,
    output: &mut impl Write,
    diagnostics: &mut impl Write,
) -> Result<()> {
    let filename = get_file(args, input, output)?;
    let mut bands = stream::read_file(filename.trimmed_bytes())?;
    let [Integer(Some(nbnd)), Integer(Some(nks))] =
        fields(&mut bands, None, [Integer(None), Integer(None)])?
    else {
        return Err("invalid band header".into());
    };
    if nks <= 0 || nbnd <= 0 {
        writeln!(diagnostics, "STOP Error reading file header")?;
        return Ok(());
    }
    writeln!(output, "Reading {nbnd:4} bands at {nks:4} k-points")?;
    let (nbnd, nks) = (nbnd as usize, nks as usize);
    let count = nbnd.checked_mul(nks).ok_or("band grid overflow")?;
    let kformat = Format::parse(b"(13x,3f7.4)")?;
    let eformat = Format::parse(b"(2x,8f9.4)")?;
    let mut e = Vec::new();
    let mut kx = Vec::new();
    let mut last = [0.; 3];
    let mut distance = 0.;
    for _ in 0..nks {
        skip(&mut bands, 1)?;
        let [Real(Some(x)), Real(Some(y)), Real(Some(z))] = fields(
            &mut bands,
            Some(&kformat),
            [Real(None), Real(None), Real(None)],
        )?
        else {
            return Err("missing wave vector".into());
        };
        let k = [x, y, z];
        skip(&mut bands, 1)?;
        let mut row = vec![Real(None); nbnd];
        if bands.read_formatted(&eformat, &mut row)?.iostat != 0 {
            return Err("missing energies".into());
        }
        for energy in row {
            let Real(Some(value)) = energy else {
                return Err("undefined eigenvalue".into());
            };
            e.push(value);
        }
        distance += squared(k, last).sqrt();
        kx.push(distance);
        last = k;
    }
    let filename1 = get_file(args, input, output)?;
    let mut records = stream::read_file(filename1.trimmed_bytes())?;
    skip(&mut records, 1)?;
    let [.., Integer(Some(nat)), Integer(Some(ntyp))] = fields(
        &mut records,
        Some(&Format::parse(b"(8i8)")?),
        std::array::from_fn::<_, 8, _>(|_| Integer(None)),
    )?
    else {
        return Err("invalid atom counts".into());
    };
    skip(
        &mut records,
        2 + usize::try_from(nat)? + usize::try_from(ntyp)?,
    )?;
    let [Integer(Some(natomwfc)), Integer(Some(n)), Integer(Some(m))] = fields(
        &mut records,
        Some(&Format::parse(b"(3i8)")?),
        [Integer(None), Integer(None), Integer(None)],
    )?
    else {
        return Err("invalid projection header".into());
    };
    if usize::try_from(n)? != nks || usize::try_from(m)? != nbnd || natomwfc < 1 {
        return Err("inconsistent projection dimensions".into());
    }
    skip(&mut records, 1)?;
    let fmt = Format::parse(b"(2i8,f20.10)")?;
    let mut proj = Vec::new();
    for _ in 0..natomwfc {
        skip(&mut records, 1)?;
        for _ in 0..count {
            let [_, _, Real(Some(p))] = fields(
                &mut records,
                Some(&fmt),
                [Integer(None), Integer(None), Real(None)],
            )?
            else {
                return Err("undefined projection".into());
            };
            proj.push(p);
        }
    }
    stream::prompt(output, b"output file > ")?;
    if input.fill_buf()?.is_empty() {
        return Ok(());
    }
    let name = stream::filename_record::<256>(input)?;
    if name.trimmed_bytes().is_empty() {
        writeln!(output, "skipping ...")?;
        return Ok(());
    }
    let mut out = BufWriter::new(File::create(filename_path(name.trimmed_bytes())?)?);
    let [threshold] = stream::reals(input)?;
    let [ncri] = stream::integers(input)?;
    if ncri < 1 {
        writeln!(diagnostics, r#"STOP ("no orbital given ...")"#)?;
        return Ok(());
    }
    let mut criteria = Vec::new();
    for icri in 1..=ncri {
        let [first_atomic_wfc, last_atomic_wfc] = stream::integers(input)?;
        if first_atomic_wfc < 1 || last_atomic_wfc > natomwfc || last_atomic_wfc < first_atomic_wfc
        {
            writeln!(output, "Problem with ...{icri:5}")?;
            return Ok(());
        }
        criteria.push((first_atomic_wfc - 1) as usize..last_atomic_wfc as usize);
    }
    let fmt = Format::parse(b"(2f10.4)")?;
    for i in 0..nbnd {
        for (n, &x) in kx.iter().enumerate() {
            let index = n * nbnd + i;
            let mut psum = 0.;
            for range in &criteria {
                for nwfc in range.clone() {
                    psum += proj[nwfc * count + index].abs();
                }
            }
            if psum > threshold {
                stream::record(&mut out, &fmt, &[x, e[index]])?;
            }
        }
    }
    out.flush()?;
    Ok(())
}
