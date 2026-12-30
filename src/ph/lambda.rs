//! QE 7.6 PHonon/PH/lambda.f90, Copyright (C) 2002-2010 Quantum ESPRESSO
//! group. Original edition by Eyvaz Isaev. GPL-2.0-or-later.
//! Rust translation, 2026-12-30. Input q weights already specify the
//! chosen q star multiplicities. Sum all supplied records in input order.
#![allow(
    non_snake_case,
    non_upper_case_globals,
    reason = "Retain the elph variables and grid bounds"
)]

use crate::diagnostics::QeError;
use crate::fortran::{
    FChar,
    format::Format,
    formatted_write::write_formatted,
    list_read::{
        ListValue::{self, Integer, Real},
        RecordFile,
    },
    stream::{self, Result},
};
use crate::smearing::w0gauss;
use crate::upf::read_ps::filename_path;
use std::fs::{self, File};
use std::io::{BufRead, BufWriter, Write};

const npk: i32 = 200;
const nsigx: i32 = 50;
const nmodex: i32 = 100;
const nex: usize = 2000;

fn remove_comments_from_string(string: &mut FChar<80>) {
    if let Some(len) = string.as_bytes().iter().position(|&c| c == b'!') {
        *string = FChar::from_bytes(&string.as_bytes()[..len]);
    }
}

fn failure(message: &'static str, code: i32) -> QeError {
    QeError {
        routine: "lambda",
        message,
        code,
    }
}

fn fields<const N: usize>(
    file: &mut RecordFile,
    fmt: Option<&Format>,
    mut values: [ListValue; N],
) -> Result<[ListValue; N]> {
    let status = match fmt {
        Some(f) => file.read_formatted(f, &mut values)?,
        None => file.read_values(&mut values),
    };
    if status.iostat != 0 {
        return Err("invalid electron-phonon data record".into());
    }
    Ok(values)
}

fn record(out: &mut impl Write, fmt: &Format, values: &[f64]) -> Result<()> {
    out.write_all(&write_formatted(
        fmt,
        &values.iter().map(|&v| Real(Some(v))).collect::<Vec<_>>(),
    )?)?;
    Ok(())
}

fn spectral_integrals(alpha2F: &[f64], deltae: f64) -> (f64, f64) {
    let (mut lambda2, mut logavg) = (0., 0.);
    for (i, &value) in alpha2F.iter().enumerate().skip(1) {
        let e = i as f64 * deltae;
        lambda2 += value / e;
        logavg += value * e.ln() / e;
    }
    lambda2 = lambda2 * 2. * deltae;
    logavg = logavg * 2. * deltae;
    (lambda2, (logavg / lambda2).exp() * 47.9924)
}

/// The original Tc formula contains default-REAL literals. Round each
/// to binary32 before promotion to the kind of x or omega_log.
fn transition(x: f64, mustar: f64, omegalog: f64) -> f64 {
    omegalog / f64::from(1.2f32)
        * (-f64::from(1.04f32) * (1. + x) / (x - mustar * (1. + f64::from(0.62f32) * x))).exp()
}

/// Integrate the q-resolved coupling over modes and wave vectors and
/// write the two original data files in the working directory.
pub fn elph(input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    let mut controls = [Real(None), Real(None), Integer(None)];
    stream::read_list(input, &mut controls)?;
    let [
        Real(Some(emax)),
        Real(Some(degaussq)),
        Integer(Some(ngaussq)),
    ] = controls
    else {
        return Err("invalid lambda mesh".into());
    };
    let deltae = emax / (nex - 1) as f64;
    let mut points = [Integer(None)];
    stream::read_list(input, &mut points)?;
    let [Integer(Some(nks))] = points else {
        return Err("missing q-point count".into());
    };
    if nks > npk {
        return Err(failure("too many q-points", npk).into());
    }
    if nks < 1 {
        return Err("no q points to integrate".into());
    }
    let mut wk = Vec::new();
    let mut sum = 0.;
    for _ in 0..nks {
        // The q-coordinate check is disabled in the pinned program.
        let [_, _, _, weight] = stream::reals(input)?;
        wk.push(weight);
        sum += weight;
    }
    for w in &mut wk {
        *w /= sum;
    }
    let fmt9000 = Format::parse(b"(26x,f7.3,12x,i4)")?;
    let fmt9005 = Format::parse(b"(10x,f10.6,32x,f10.6)")?;
    let fmt9010 = Format::parse(b"(12x,i5,2x,f8.4,9x,f8.2)")?;
    let (mut degauss, mut ngauss, mut dosef, mut ef) = (Vec::new(), 0, Vec::new(), Vec::new());
    let (mut lambda, mut alpha2F) = (Vec::new(), Vec::<Vec<f64>>::new());
    let mut nsig = 0;
    for (index, weight) in wk.into_iter().enumerate() {
        let ik = index as i32 + 1;
        let mut filelph = stream::filename_record::<80>(input)?;
        remove_comments_from_string(&mut filelph);
        let mut iuelph =
            RecordFile::from_bytes(&fs::read(filename_path(filelph.trimmed_bytes())?)?);
        let [_, _, _, Integer(Some(n)), Integer(Some(nmodes))] = fields(
            &mut iuelph,
            None,
            [
                Real(None),
                Real(None),
                Real(None),
                Integer(None),
                Integer(None),
            ],
        )?
        else {
            return Err("undefined mode or broadening count".into());
        };
        if !(1..=nsigx).contains(&n) {
            return Err(failure("wrong/too many gauss.broad.", nsigx).into());
        }
        if !(1..=nmodex).contains(&nmodes) {
            return Err(failure("wrong # or too many modes", nmodex).into());
        }
        nsig = n as usize;
        if ik == 1 {
            lambda.resize(nsig, 0.);
            alpha2F.resize(nsig, vec![0.; nex]);
        } else if nsig > lambda.len() {
            return Err("uninitialized additional broadening".into());
        }
        let mut w2 = vec![Real(None); nmodes as usize];
        if iuelph.read_values(&mut w2).iostat != 0 {
            return Err("invalid squared frequencies".into());
        }
        for ng in 0..nsig {
            let [Real(Some(degauss1)), Integer(Some(ngauss1))] =
                fields(&mut iuelph, Some(&fmt9000), [Real(None), Integer(None)])?
            else {
                return Err("missing broadening".into());
            };
            if ik == 1 {
                degauss.push(degauss1);
                ngauss = ngauss1;
            } else if degauss[ng] != degauss1 || ngauss != ngauss1 {
                return Err(failure("inconsistent gauss.broad. read", ik).into());
            }
            let [Real(Some(dosef1)), Real(Some(ef1))] =
                fields(&mut iuelph, Some(&fmt9005), [Real(None), Real(None)])?
            else {
                return Err("missing DOS".into());
            };
            if ik == 1 {
                dosef.push(dosef1);
                ef.push(ef1);
            } else if dosef[ng] != dosef1 || ef[ng] != ef1 {
                return Err(failure("inconsistent DOS(Ef) read", ik).into());
            }
            for (m, w) in w2.iter().enumerate() {
                let mu = m as i32 + 1;
                let [Integer(Some(nu)), Real(Some(lambdaq)), _] = fields(
                    &mut iuelph,
                    Some(&fmt9010),
                    [Integer(None), Real(None), Real(None)],
                )?
                else {
                    return Err("missing mode".into());
                };
                if nu != mu {
                    return Err(failure("wrong mode read", mu).into());
                }
                let Real(Some(w)) = w else {
                    return Err("undefined squared frequency".into());
                };
                lambda[ng] += weight * lambdaq;
                // The THz conversion literal has default REAL kind in lambda.f90.
                let omega = w.sqrt() * f64::from(3289.828f32);
                for (i, value) in alpha2F[ng].iter_mut().enumerate() {
                    let e = i as f64 * deltae;
                    *value +=
                        weight * lambdaq * omega * 0.5 * w0gauss((e - omega) / degaussq, ngaussq)?
                            / degaussq;
                }
            }
        }
    }
    let mut data = BufWriter::new(File::create("lambda.dat")?);
    writeln!(data, "# degauss   lambda    int alpha2F  <log w>     N(Ef)")?;
    let fmt9015=Format::parse(b"(5x,'lambda =',f9.6,' ( ',f10.6,' )  <log w>=',f9.3,' K  ','N(Ef)= ',f9.6,' at degauss= ',f5.3)")?;
    let fmt9016 = Format::parse(b"(f7.3,2f12.6,f10.3,2f12.6)")?;
    let mut omegalog = Vec::new();
    for ng in 0..nsig {
        let (lambda2, logavg) = spectral_integrals(&alpha2F[ng], deltae);
        omegalog.push(logavg);
        record(
            output,
            &fmt9015,
            &[lambda[ng], lambda2, logavg, dosef[ng], degauss[ng]],
        )?;
        record(
            &mut data,
            &fmt9016,
            &[degauss[ng], lambda[ng], lambda2, logavg, dosef[ng]],
        )?;
    }
    data.flush()?;
    output.flush()?;
    let [mustar] = stream::reals(input)?;
    writeln!(output, "lambda        omega_log          T_c")?;
    let fmt = Format::parse(b"(f10.5,5x,f9.3,10x,f9.3)")?;
    for i in 0..nsig {
        let Tc = transition(lambda[i], mustar, omegalog[i]);
        record(output, &fmt, &[lambda[i], omegalog[i], Tc])?;
    }
    let mut file = BufWriter::new(File::create("alpha2F.dat")?);
    let fmt9020 = Format::parse(b"('# E(THz)',10(f10.3))")?;
    let fmt9025 = Format::parse(b"(f8.4,10(f10.5))")?;
    record(&mut file, &fmt9020, &degauss[..nsig])?;
    let mut row = vec![0.; 1 + nsig];
    for i in 0..nex {
        row[0] = i as f64 * deltae;
        for ng in 0..nsig {
            row[ng + 1] = alpha2F[ng][i];
        }
        record(&mut file, &fmt9025, &row)?;
    }
    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_zero_frequency_bin_is_excluded_from_the_logarithm() {
        let (integral, avg) = spectral_integrals(&[3., 0.5, 0.], 1.);
        assert_eq!(integral, 1.);
        assert_eq!(avg, 47.9924);
    }

    #[test]
    fn filenames_keep_spaces_and_ignore_the_exclamation_suffix() {
        let mut name = FChar::from("file one ! note");
        remove_comments_from_string(&mut name);
        assert_eq!(name.trimmed_bytes(), b"file one");
    }
}
