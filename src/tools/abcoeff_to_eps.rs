//! QE 7.6 GWW/util/abcoeff_to_eps.f90.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use crate::{
    fortran::{
        Complex64 as Z,
        list_read::ListValue::{Integer, Real},
        stream::{self, Result},
    },
    precision::{complex_difference, complex_quotient},
};
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
};

/// Evaluate the dielectric function from the three Lanczos coefficient
/// pairs, retaining the continued fraction and its terminator.
pub fn series(input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    stream::prompt(output, b" Number of Lanczos steps tot, considered :\n")?;
    let [nstep] = stream::integers(input)?;
    let [nint] = stream::integers(input)?;
    if nint > nstep || nint < 2 {
        return Err("invalid Lanczos length".into());
    }
    let nstep = (nstep - 1) as usize;
    let nint = (nint - 1) as usize;
    stream::prompt(
        output,
        b" Emin Emax Delta(eV) e_steps omega Nk nspin offset\n",
    )?;
    let [emin, emax, delta] = real_records(input)?;
    let [nn] = stream::integers(input)?;
    let [omega] = real_records(input)?;
    let [nk] = stream::integers(input)?;
    let [nspin, offset] = real_records(input)?;
    if omega == 0. || nk == 0 || nn <= 0 {
        return Err("invalid grid or cell".into());
    }
    // This literal is default REAL even though the parameter is REAL(8).
    let ry2ev = f64::from(13.6057_f32);
    let (emin, emax, delta) = (emin / ry2ev, emax / ry2ev, delta / ry2ev);
    let mut coeff = BufReader::new(File::open("ab_coeff.dat")?);
    let norm = stream::reals::<3>(&mut coeff)?;
    let mut a = vec![vec![0.; nstep]; 3];
    let mut b = a.clone();
    for column in a.iter_mut().chain(&mut b) {
        for val in column {
            let mut fields = [Integer(None), Integer(None), Real(None)];
            if stream::read_list(&mut coeff, &mut fields)? != 0 {
                return Err("invalid coefficient record".into());
            }
            let [_, _, Real(Some(x))] = fields else {
                return Err("missing coefficient".into());
            };
            *val = x;
        }
    }
    for (i, axis) in ["x", "y", "z"].iter().enumerate() {
        let open = |part| -> Result<BufWriter<File>> {
            let mut file = BufWriter::new(File::create(format!("lanczos.eps{part}{axis}.dat"))?);
            writeln!(file, " # Energy(eV)   Eps{part} Eps{part}")?;
            Ok(file)
        };
        let mut files = [open(1)?, open(2)?];
        let t = nint - 1;
        for j in 1..=nn {
            let freq = (emax - emin) / f64::from(nn) * f64::from(j) + emin;
            // CMPLX without KIND rounds both components to default REAL.
            let z = Z {
                re: f64::from(freq as f32),
                im: f64::from(delta as f32),
            };
            let term = (0.5 / b[i][t])
                * (freq - a[i][t] - ((a[i][t] - freq).powi(2) + 4. * b[i][t].powi(2)).sqrt());
            let mut f0 = Z::from_real(term);
            for k in (0..t).rev() {
                let f1 = complex_difference(
                    complex_difference(z, Z::from_real(a[i][k])),
                    complex_quotient(Z::from_real(b[i][k].powi(2)), f0),
                );
                f0 = f1;
            }
            let response =
                complex_quotient(Z::from_real(4. * 3.14159264 * 2. * norm[i] * nspin), f0);
            let volume = omega * f64::from(nk);
            let eps = Z {
                re: 1. - response.re / volume,
                im: -(response.im / volume),
            };
            for (file, value) in files.iter_mut().zip([eps.re, eps.im]) {
                for x in [freq * ry2ev + offset, value, value] {
                    stream::list_real(file, x, false)?;
                }
                writeln!(file)?;
            }
        }
        for file in &mut files {
            file.flush()?;
        }
    }
    Ok(())
}

fn real_records<const N: usize>(input: &mut impl BufRead) -> Result<[f64; N]> {
    let mut values = [0.; N];
    for value in &mut values {
        [*value] = stream::reals(input)?;
    }
    Ok(values)
}
