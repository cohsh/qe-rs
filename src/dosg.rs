//! Scalar smeared DOS from QE 7.6 PP/src/dosg.f90 and PP/src/dos.f90.
//! Copyright (C) 2001-2003 PWSCF group and 2001-2016 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

use crate::constants::RYTOEV;
use crate::fortran::{format::Format, integer_conversion, stream::record};
use crate::pw::electrons::{Result, StationaryIons};
use crate::pw::read_namelists_module::{Section, records};
use crate::smearing::w0gauss;
use std::fs::File;
use std::io::{BufWriter, Write};

/// States per Ry in the scalar, single-spin case. Unlike EPW's dos_ef_seq,
/// PP uses E - et and divides only once, after the sum over k and bands.
#[allow(non_snake_case, reason = "Retain the PP argument names")]
pub fn dos_g(
    et: &[f64],
    nbnd: usize,
    wk: &[f64],
    Degauss: f64,
    ngauss: i32,
    E: f64,
) -> Result<f64> {
    if nbnd == 0
        || wk.is_empty()
        || wk.len().checked_mul(nbnd) != Some(et.len())
        || !Degauss.is_finite()
        || Degauss <= 0.
        || !E.is_finite()
    {
        return Err("invalid DOS grid or band dimensions".into());
    }
    let mut dosg = 0.;
    for (&weight, column) in wk.iter().zip(et.chunks_exact(nbnd)) {
        for &energy in column {
            dosg += weight * w0gauss((E - energy) / Degauss, ngauss)?;
        }
    }
    if !(dosg / Degauss).is_finite() {
        return Err("nonfinite DOS".into());
    }
    Ok(dosg / Degauss)
}

/// The explicit Gaussian-grid branch of do_dos, with data supplied directly
/// from the NSCF calculation. No saved PW schema is needed in this mode.
#[allow(non_snake_case, reason = "Preserve the PP namelist names")]
pub fn write_dos(text: &str, ions: &StationaryIons, et: &[f64], ef: f64) -> Result<()> {
    let clean = records(text)?;
    let mut tail = clean.as_str();
    let mut params = Section::read(&mut tail, "dos")?;
    let Emin = params.real("emin")? / RYTOEV;
    let Emax = params.real("emax")? / RYTOEV;
    let DeltaE = params.real("deltae")? / RYTOEV;
    let degauss = params.real("degauss")?;
    let ngauss = params.integer("ngauss")?;
    let fildos = params.required("fildos")?;
    // The in-memory caller already owns the selected spectrum.
    for key in ["prefix", "outdir"] {
        params.0.remove(key);
    }
    params.end()?;
    if !tail.trim().is_empty() || Emax < Emin || DeltaE <= 0. || degauss <= 0. || !ef.is_finite() {
        return Err("invalid DOS namelist".into());
    }
    let ndos =
        integer_conversion((Emax - Emin) / DeltaE + 0.500001, true).ok_or("invalid DOS length")?;
    if ions.nspin != 1 {
        return Err("scalar DOS requires one spin channel".into());
    }
    let list = ions.basis.klist();
    let weights = list.wk.as_ref().ok_or("missing k weights")?;
    let wk = (1..=list.nks)
        .map(|ik| weights.get([ik]).copied())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let fmt = Format::parse(b"(f8.3,2e12.4)")?;
    let mut file = BufWriter::new(File::create_new(fildos.trim_end())?);
    let header = Format::parse(b"('#  E (eV)   dos(E)     Int dos(E) EFermi = ',f8.3,' eV')")?;
    record(&mut file, &header, &[ef * RYTOEV])?;
    let mut DOSint = 0.;
    for n in 1..=ndos {
        let E = Emin + f64::from(n - 1) * DeltaE;
        let DOSofE = dos_g(et, ions.nbnd, &wk, degauss, ngauss, E)?;
        DOSint += DOSofE * DeltaE;
        record(&mut file, &fmt, &[E * RYTOEV, DOSofE / RYTOEV, DOSint])?;
    }
    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn handles_unequal_weights_and_cold_smearing_orientation() -> Result<()> {
        let value = dos_g(&[0., 0.25], 1, &[1.5, 0.5], 0.125, -1, 0.)?;
        assert_eq!(
            value,
            (1.5 * w0gauss(0., -1)? + 0.5 * w0gauss(-2., -1)?) / 0.125
        );
        assert!(dos_g(&[0.], 1, &[1.], 0., 0, 0.).is_err());
        assert!(dos_g(&[0.], 2, &[1.], 1., 0, 0.).is_err());
        Ok(())
    }
}
