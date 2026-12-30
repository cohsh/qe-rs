//! QE 7.6 EPW/ZG/src/local/JDOS_Gaus.f90.
//! Original program by Marios Zacharias and Feliciano Giustino (April 2018).
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
#![allow(
    non_snake_case,
    non_upper_case_globals,
    reason = "Retain the original constants and identifiers"
)]
use crate::fortran::{
    format::Format,
    formatted_write::write_formatted,
    list_read::ListValue::{Integer, Real},
    stream::{self, Result},
};
use crate::pw::read_namelists_module::{Section, records};
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
};

fn read_eigenvalues(nkpts: i32, vb: i32, cb: i32, prefix: &str) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut file = BufReader::new(File::open(prefix.trim_end())?);
    let (mut vb_ene, mut cb_ene) = (Vec::new(), Vec::new());
    for _ in 0..nkpts {
        for (n, values) in [(vb, &mut vb_ene), (cb, &mut cb_ene)] {
            for _ in 0..n {
                let [energy] = stream::reals(&mut file)?;
                values.push(energy);
            }
        }
    }
    Ok((vb_ene, cb_ene))
}

/// Joint density of states of ZG eigenvalues, including transitions between
/// different k points. The transition cutoff is the upper grid boundary.
pub fn JDOS_gaus(input: &mut impl BufRead) -> Result<()> {
    let mut text = String::new();
    input.read_to_string(&mut text)?;
    let clean = records(&text)?;
    let mut fields = Section::read(&mut clean.as_str(), "LIST_NAME")?;
    let steps = fields.integer("steps")?;
    let wmin = fields.real("wmin")?;
    let wmax = fields.real("wmax")?;
    let prefix = fields.required("prefix")?;
    let vb = fields.integer("vb")?;
    let cb = fields.integer("cb")?;
    let smearing = fields.real("smearing")?;
    let nkpts = fields.integer("nkpts")?;
    let OUTPUT_1 = fields.required("output_1")?;
    fields.end()?;
    if steps <= 0
        || vb < 0
        || cb < 0
        || nkpts <= 0
        || smearing <= 0.
        || prefix.len() > 256
        || OUTPUT_1.len() > 256
    {
        return Err("invalid JDOS input".into());
    }
    // Both parameters have default REAL expressions in the original.
    let PI = f64::from(3.1415927_f32);
    let Ha_to_eV = f64::from(13.60569253_f32 * 2.);
    let (mut vb_ene, mut cb_ene) = read_eigenvalues(nkpts, vb, cb, &prefix)?;
    for value in vb_ene.iter_mut().chain(&mut cb_ene) {
        *value *= Ha_to_eV;
    }
    let mut trans_ene = Vec::new();
    for &c in &cb_ene {
        for &v in &vb_ene {
            if c - v <= wmax {
                trans_ene.push(c - v);
            }
        }
    }
    let jump = (wmax - wmin) / f64::from(steps);
    let mut file = BufWriter::new(File::create(OUTPUT_1.trim_end())?);
    let header = Format::parse(b"('# Transitions within ',F4.2,'-',F4.2,' eV: ',i14)")?;
    file.write_all(&write_formatted(
        &header,
        &[
            Real(Some(wmin)),
            Real(Some(wmax)),
            Integer(Some(i32::try_from(trans_ene.len())?)),
        ],
    )?)?;
    let fmt = Format::parse(b"(2F20.8)")?;
    for i in 0..steps {
        let wgrid_out = wmin + f64::from(i) * jump;
        let mut JDOS_out = 0.;
        for &energy in &trans_ene {
            JDOS_out += (-(energy - wgrid_out).powi(2) / 2. / smearing.powi(2)).exp()
                / smearing
                / (2. * PI).sqrt();
        }
        stream::record(&mut file, &fmt, &[wgrid_out, JDOS_out])?;
    }
    file.flush()?;
    Ok(())
}
