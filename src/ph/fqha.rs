//! QE 7.6 PHonon/PH/fqha.f90. Copyright (C) 2001-2010 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Compute the vibrational free energy in Ry from a phonon DOS in
//! states per inverse centimetre. The literal conversion factors and
//! the last-interval spacing are those of the independent QE program.
#![allow(
    non_snake_case,
    non_upper_case_globals,
    reason = "Preserve the fqha program identifiers"
)]

use crate::blas::DDOT;
use crate::fortran::FChar;
use crate::fortran::format::Format;
use crate::fortran::formatted_write::write_formatted;
use crate::fortran::list_read::{ListValue, RecordFile};
use crate::upf::{read_ps::filename_path, xmltools::list_field};
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Write};

const ndivx: usize = 10000;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// One list-directed statement can span several physical records.
/// Retry an incomplete statement against its original destinations.
fn read_reals<const N: usize>(
    input: &mut impl BufRead,
    previous: [Option<f64>; N],
) -> io::Result<(i32, [Option<f64>; N])> {
    let mut bytes = Vec::new();
    loop {
        if input.read_until(b'\n', &mut bytes)? == 0 {
            return Ok((-1, [None; N]));
        }
        let mut values = previous.map(ListValue::Real);
        let status = RecordFile::from_bytes(&bytes)
            .read_values(&mut values)
            .iostat;
        if status < 0 && bytes.last() == Some(&b'\n') {
            continue;
        }
        return Ok((
            status,
            values.map(|value| match value {
                ListValue::Real(real) => real,
                _ => unreachable!("real input destinations"),
            }),
        ));
    }
}

fn prompt(output: &mut impl Write, message: &[u8]) -> io::Result<()> {
    output.write_all(message)?;
    output.flush()
}

fn filename_record(input: &mut impl BufRead) -> Result<FChar<256>> {
    let mut line = Vec::new();
    input.read_until(b'\n', &mut line)?;
    let bytes = RecordFile::from_bytes(&line)
        .read_record()
        .ok_or("end of input while reading filename")?;
    Ok(FChar::from_bytes(&bytes))
}

struct Spectrum {
    nu: Vec<f64>,
    dos: Vec<f64>,
    de: f64,
    F0: f64,
}

impl Spectrum {
    fn read(
        mut file: impl BufRead,
        output: &mut impl Write,
        diagnostics: &mut impl Write,
    ) -> Result<Option<Self>> {
        let mut nu = Vec::with_capacity(ndivx);
        let mut dos = Vec::with_capacity(ndivx);
        let mut de = 0.0;
        for i in 1..=ndivx {
            let (status, [frequency, density]) = read_reals(&mut file, [None; 2])?;
            if status < 0 {
                break;
            }
            if status > 0 {
                return Ok(None);
            }
            let frequency = frequency.ok_or("undefined nu in DOS input")?;
            if frequency < -1.0 {
                diagnostics.write_all(b"STOP  wrong grid: omega < 0\n")?;
                return Ok(None);
            }
            nu.push(if frequency < 0.0 { 0.0 } else { frequency });
            dos.push(density.ok_or("undefined dos in DOS input")?);
            if i > 1 {
                let interval = || nu[i - 1] - nu[i - 2];
                de = interval();
                // The pinned source recomputes the current interval here.
                // A nonuniform grid therefore retains its final spacing.
                if i > 2 {
                    let de_ = interval();
                    if (de - de_).abs() > 1.0e-4 {
                        diagnostics.write_all(b"STOP  wrong grid: not uniform\n")?;
                        return Ok(None);
                    }
                }
            }
        }
        let ndiv = nu.len();
        if ndiv == 0 {
            return Err("the original ndiv is undefined for an empty DOS".into());
        }
        let count = ListValue::Integer(Some(ndiv as i32));
        if ndiv == ndivx {
            let (status, [_nu_, _dos_]) = read_reals(&mut file, [None; 2])?;
            if status > 0 {
                return Ok(None);
            }
            if status == 0 {
                output.write_all(&write_formatted(
                    &Format::parse(b"('File read only up to line # ',i5)")?,
                    std::slice::from_ref(&count),
                )?)?;
            }
        }
        output.write_all(&write_formatted(
            &Format::parse(b"('Read ',i5,' lines; Delta e (cm^-1) =',f10.6)")?,
            &[count, ListValue::Real(Some(de))],
        )?)?;
        let F0 = 0.5 * de * DDOT(ndiv as i32, &dos, 1, &nu, 1)? / 8065.5 / 13.6058;
        let norm = dos.iter().fold(0.0, |sum, &value| sum + value) * de;
        output.write_all(&write_formatted(
            &Format::parse(b"('Check: 3*Nat = ',f8.4,5x,'zero-point energy (Ry)=',f15.8)")?,
            &[norm, F0].map(|value| ListValue::Real(Some(value))),
        )?)?;
        Ok(Some(Self { nu, dos, de, F0 }))
    }

    fn energy(&self, T: f64) -> f64 {
        let a2 = 8.617e-5 / 13.6058;
        let a3 = 1.0 / 8065.5 / 8.617e-5;
        let mut Ftot = 0.0;
        for (&nu, &dos) in self.nu.iter().zip(&self.dos) {
            if T > 0.0 && nu > 0.0 {
                Ftot += dos * a2 * T * (1.0 - (-a3 * nu / T).exp()).ln();
            }
        }
        self.F0 + Ftot * self.de
    }
}

/// Run the interactive program with the supplied standard streams. Read
/// one DOS filename, one output filename and temperatures until EOF,
/// a list-directed read error or a negative temperature.
pub fn fqha(
    input: &mut impl BufRead,
    output: &mut impl Write,
    diagnostics: &mut impl Write,
) -> Result<()> {
    prompt(output, b"File containing the dos >>> ")?;
    let filename = filename_record(input)?;
    let dos_file = File::open(filename_path(filename.trimmed_bytes())?)?;
    let Some(spectrum) = Spectrum::read(BufReader::new(dos_file), output, diagnostics)? else {
        return Ok(());
    };
    prompt(output, b"Output file for the Free energy >>> ")?;
    let mut filename = filename_record(input)?;
    if filename.trimmed_bytes().is_empty() {
        filename.assign(b"fqha.out");
        output.write_all(b" output to file ")?;
        output.write_all(filename.trimmed_bytes())?;
        output.write_all(b"\n")?;
    }
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(filename_path(filename.trimmed_bytes())?)?;
    let mut file = BufWriter::new(file);
    let format = Format::parse(b"('T=',f8.2,'K,  F(T)= ',f15.8,' Ry')")?;
    let mut temperature = None;
    let mut first = true;
    loop {
        prompt(output, b"Temperature (K) >>> ")?;
        let (status, [next]) = read_reals(input, [temperature])?;
        if status != 0 {
            break;
        }
        temperature = next;
        let T = next.ok_or("undefined first temperature")?;
        if T < 0.0 {
            output.write_all(b"Incorrect T < 0, stopping\n")?;
            break;
        }
        let Ftot = spectrum.energy(T);
        output.write_all(&write_formatted(
            &format,
            &[T, Ftot].map(|value| ListValue::Real(Some(value))),
        )?)?;
        if first {
            file.get_mut().set_len(0)?;
            first = false;
        }
        for value in [T, Ftot] {
            file.write_all(&list_field(value))?;
        }
        file.write_all(b"\n")?;
    }
    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_bins_through_minus_one_are_clipped_and_spacing_is_last_interval() {
        let bytes = b"-1 1\n-0.5 2\n2 3\n7 4\n";
        let mut output = Vec::new();
        let spectrum = Spectrum::read(&bytes[..], &mut output, &mut Vec::new())
            .unwrap()
            .unwrap();
        assert_eq!(spectrum.nu, [0.0, 0.0, 2.0, 7.0]);
        assert_eq!(spectrum.de, 5.0);
        assert_eq!(spectrum.energy(0.0), 85.0 / 8065.5 / 13.6058);
        assert!(spectrum.energy(300.0) < spectrum.F0);
        assert!(output.starts_with(b"Read     4 lines; Delta e (cm^-1) =  5.000000\n"));
    }

    #[test]
    fn incomplete_records_and_null_temperature_use_the_list_reader() {
        let mut lines = &b"1.25\n\n2.50 extra\n/\n"[..];
        assert_eq!(
            read_reals(&mut lines, [None; 2]).unwrap(),
            (0, [Some(1.25), Some(2.5)])
        );
        assert_eq!(
            read_reals(&mut lines, [Some(120.0)]).unwrap(),
            (0, [Some(120.0)])
        );
        assert_eq!(read_reals(&mut lines, [None]).unwrap(), (-1, [None]));
    }

    #[test]
    fn a_bad_grid_stops_before_requesting_an_output_file() {
        let mut diagnostics = Vec::new();
        let mut output = Vec::new();
        let result = Spectrum::read(&b"0 1\n-1.5 2\n"[..], &mut output, &mut diagnostics).unwrap();
        assert!(result.is_none());
        assert!(output.is_empty());
        assert_eq!(diagnostics, b"STOP  wrong grid: omega < 0\n");
        assert!(Spectrum::read(&b""[..], &mut output, &mut diagnostics).is_err());
    }
}
