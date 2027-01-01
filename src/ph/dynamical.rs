//! QE 7.6 LR_Modules/dynmat_sub.f90, Copyright (C) 2001-2016 Quantum
//! ESPRESSO group, with the acoustic sum rules of Nicolas Mounet, and the
//! program PHonon/PH/dynmat.f90, Copyright (C) 2001-2012 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The dynamical matrix of one wave vector is read from a text or an XML
//! file, corrected by an acoustic sum rule and diagonalized. At the zone
//! center the infrared and Raman activities and the static permittivity
//! follow. The scalar products and the projections of the sum rules are in
//! `ph::dynamics` and `ph::ifconstants`. The messages at the start and at
//! the end of a QE program are not included.

#![allow(
    non_snake_case,
    non_upper_case_globals,
    clippy::needless_range_loop,
    reason = "Keep the original names and the order of the loops"
)]

use super::do_q2r::generate_lattice;
use super::geometry::{Cartesian, Tensor, block};
use super::ifconstants::{simple_charges, single_cell, sum_rules};
use super::io_dyn_mat::{DynMatFile, DynMatHeader, has_xml};
use super::io_dyn_mat_old::{TextFile, read_blocks, read_crystal, read_tensor};
use super::rigid::{dyndiag, nonanal, remove_dyn_interaction};
use super::write_eigenvectors::{
    frequency, open, write_eigenvectors, writemodes, writemolden, writexsf,
};
use crate::cell::{dot, transpose};
use crate::constants::{
    AMU_RY, AMU_SI, BOHR_RADIUS_ANGS, BOHR_RADIUS_SI, ELECTRON_SI, EPSNOUGHT_SI, RY_TO_CMM1,
    RY_TO_THZ, eps8, eps12, eps16, fpi, pi, tpi,
};
use crate::diagnostics::{QeError, named_error};
use crate::fortran::formatted_write::formatted;
use crate::fortran::list_read::RecordFile;
use crate::fortran::stream::{Result, record_reals, skip_record};
use crate::fortran::{Complex64 as Z, FArray, FChar};
use crate::precision::{complex_real_product, real_complex_product, square};
use crate::pw::read_namelists_module::{Section, text};
use crate::tools::inpfile::input_from_file;
use crate::upf::read_ps::filename_path;
use std::{
    ffi::OsString,
    io::{BufRead, Write},
    path::Path,
};

/// Largest number of species in the arrays of the program.
const ntypx: usize = 10;

/// The arrays of the original module and the arguments of readmat2: the
/// crystal with its dielectric properties, the wave vector q in units of
/// 2 pi / alat and the matrix dyn(3,3,nat,nat). The derivatives dchi_dtau
/// of the susceptibility are in `header.ramtns`.
pub struct Dynamical {
    pub header: DynMatHeader,
    pub q: Cartesian,
    pub r#dyn: Vec<Z>,
}

const IDENTITY: Tensor = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn failure(routine: &'static str, message: &'static str) -> QeError {
    let code = 1;
    QeError {
        routine,
        message,
        code,
    }
}

/// The derivatives dchi_dtau(3,3,3,nat) in A^2, or nothing if the file ends
/// before the last of them.
fn raman_tensors(unit: &mut RecordFile, nat: usize) -> Option<Vec<f64>> {
    while !unit.read_record()?.starts_with(b"     Raman") {}
    skip_record(unit).ok()?;
    let mut dchi_dtau = vec![0.0; 27 * nat];
    for polarization in dchi_dtau.chunks_exact_mut(9) {
        skip_record(unit).ok()?;
        let tensor = read_tensor(unit).ok()?;
        polarization.copy_from_slice(transpose(tensor).as_flattened());
    }
    Some(dchi_dtau)
}

/// Read a dynamical matrix in text format and apply the sum rule `asr`. The
/// masses are returned in atomic mass units.
pub fn readmat2(fildyn: &Path, asr: &str, axis: i32, output: &mut impl Write) -> Result<Dynamical> {
    let unit = &mut RecordFile::from_bytes(&std::fs::read(fildyn)?);
    skip_record(unit)?;
    skip_record(unit)?;
    let mut header = read_crystal(unit, TextFile::DynamicalMatrix, None)?;
    generate_lattice(&mut header, output)?;
    for amass in &mut header.amass {
        *amass /= AMU_RY;
    }
    let nat = header.nat;
    header.nqs = 1;
    header.epsil = IDENTITY;
    header.zstareu = vec![[[0.0; 3]; 3]; nat];
    header.ramtns = vec![0.0; 27 * nat];
    for _ in 0..3 {
        skip_record(unit)?;
    }
    let line = unit
        .read_record()
        .ok_or("missing wave vector of a dynamical matrix")?;
    let line = FChar::<80>::from_bytes(&line);
    let q: Cartesian = record_reals(&mut RecordFile::from_internal_bytes(&line.as_bytes()[10..]))?;
    let qfinito = q != [0.0; 3];
    if qfinito && asr != "no" {
        return Err(failure("readmat2", "Acoustic Sum Rule for q != 0 ?").into());
    }
    let r#dyn = read_blocks(unit, "readmat2", nat).map_err(|error| {
        if error.is::<QeError>() {
            failure("readmat2", "mismatch in reading file").into()
        } else {
            error
        }
    })?;
    writeln!(output, "     ...Force constants read")?;
    if !qfinito {
        let title = b"     Dielectric Tensor:";
        header.lrigid = skip_record(unit).is_ok()
            && unit
                .read_record()
                .is_some_and(|line| line.starts_with(title));
        if header.lrigid {
            skip_record(unit)?;
            header.epsil = read_tensor(unit)?;
            for _ in 0..3 {
                skip_record(unit)?;
            }
            for zstar in &mut header.zstareu {
                skip_record(unit)?;
                *zstar = read_tensor(unit)?;
            }
            writeln!(output, "     ...epsilon and Z* read")?;
            if let Some(dchi_dtau) = raman_tensors(unit, nat) {
                writeln!(output, "     ...Raman cross sections read")?;
                header.lraman = true;
                header.ramtns = dchi_dtau;
            }
        } else {
            let absent = "...epsilon and Z* not read (not found on file)";
            writeln!(output, "     {absent}")?;
        }
    }
    let mut data = Dynamical { header, q, r#dyn };
    data.enforce(asr, axis, output)?;
    Ok(data)
}

impl Dynamical {
    /// The branch of the program for an XML file, whose name is given
    /// without its suffix.
    fn read_xml(fildyn: &Path, asr: &str, axis: i32, output: &mut impl Write) -> Result<Self> {
        let mut file = DynMatFile::read_dyn_mat_param(fildyn)?;
        let header = file.read_dyn_mat_header()?;
        if header.nqs != 1 {
            return Err(failure("dynmat", "only q=0 matrix allowed").into());
        }
        let (q, r#dyn) = file.read_dyn_mat(header.nat, 1)?;
        file.read_dyn_mat_tail(header.nat)?;
        let mut data = Self { header, q, r#dyn };
        data.enforce(asr, axis, output)?;
        Ok(data)
    }

    fn enforce(&mut self, asr: &str, axis: i32, output: &mut impl Write) -> Result<()> {
        if asr == "no" {
            return Ok(());
        }
        let Self { header, r#dyn, .. } = self;
        set_asr(asr, axis, &header.tau, r#dyn, &mut header.zstareu, output)
    }
}

/// Apply a sum rule for zeu(3,3,nat) in Fortran order to effective charges
/// whose elements (i,j) are `zeu[na][i][j]`.
pub(super) fn correct_charges<T>(
    zeu: &mut [Tensor],
    rule: impl FnOnce(&mut FArray<f64, 3>) -> Result<T>,
) -> Result<T> {
    let columns: Vec<Tensor> = zeu.iter().map(|&zeu| transpose(zeu)).collect();
    let columns = columns.as_flattened().as_flattened().to_vec();
    let mut columns = FArray::from_vec([3, 3, zeu.len()], [1; 3], columns)?;
    let result = rule(&mut columns)?;
    let new = columns.as_defined_slice()?;
    for (zeu, new) in zeu.iter_mut().zip(new.chunks_exact(9)) {
        *zeu = std::array::from_fn(|i| std::array::from_fn(|j| new[i + 3 * j]));
    }
    Ok(result)
}

/// Impose the acoustic sum rule `asr` on the matrix dyn(3,3,nat,nat) and on
/// the effective charges, whose elements (i,j) are `zeu[na][i][j]`. The
/// rule 'simple' corrects the diagonal blocks. The projections of 'crystal',
/// 'one-dim' with a rotation axis and 'zero-dim' are those for the force
/// constants of a single cell and leave the imaginary part unchanged.
pub fn set_asr(
    asr: &str,
    axis: i32,
    tau: &[Cartesian],
    r#dyn: &mut [Z],
    zeu: &mut [Tensor],
    output: &mut impl Write,
) -> Result<()> {
    let Some(n) = sum_rules(asr.as_bytes()) else {
        let message = format!("invalid Acoustic Sum Rule:{asr}");
        return Err(named_error("set_asr", message, 1).into());
    };
    if n == 4 {
        let format = "('asr rotation axis in 1D system= ',I4)";
        write!(output, "{}", formatted(format, &[axis], &[]))?;
        if !(1..=3).contains(&axis) {
            return Err("set_asr: the rotation axis must be 1, 2 or 3".into());
        }
    }
    let nat = tau.len();
    if r#dyn.len() != 9 * nat * nat || zeu.len() != nat {
        return Err("set_asr: wrong size of the dynamical matrix or the charges".into());
    }
    let nat_ = i32::try_from(nat)?;
    if n == 0 {
        correct_charges(zeu, |zeu| Ok(simple_charges(zeu, nat_)?))?;
        for i in 0..3 {
            for j in 0..3 {
                for na in 0..nat {
                    let mut sum = 0.0;
                    for nb in 0..nat {
                        if na != nb {
                            sum += r#dyn[block(nat, na, nb) + i + 3 * j].re;
                        }
                    }
                    r#dyn[block(nat, na, na) + i + 3 * j] = Z::from_real(-sum);
                }
            }
        }
        return Ok(());
    }
    let dynr = r#dyn.iter().map(|entry| entry.re).collect();
    let mut dynr_new = FArray::from_vec([1, 1, 1, 3, 3, nat, nat], [1; 7], dynr)?;
    let tau = FArray::from_vec([3, nat], [1; 2], tau.as_flattened().to_vec())?;
    let (zeu_norm, dyn_norm) = correct_charges(zeu, |zeu| {
        Ok(single_cell(&mut dynr_new, zeu, &tau, nat_, n, axis, eps16)?)
    })?;
    let format = "(5x,'Acoustic Sum Rule: || Z*(ASR) - Z*(orig)|| = ',ES15.6)";
    write!(output, "{}", formatted(format, &[], &[zeu_norm]))?;
    let format = "(5x,'Acoustic Sum Rule: ||dyn(ASR) - dyn(orig)||= ',ES15.6)";
    write!(output, "{}", formatted(format, &[], &[dyn_norm]))?;
    for (entry, &real) in r#dyn.iter_mut().zip(dynr_new.as_defined_slice()?) {
        entry.re = real;
    }
    Ok(())
}

/// Write the polarizability and the infrared and Raman activities of the
/// zone-center modes. The columns of z are displacements normalized with
/// the masses, the effective charges are in units of e, and the derivatives
/// of the susceptibility are in A^2.
pub fn RamanIR(header: &DynMatHeader, w2: &[f64], z: &[Z], output: &mut impl Write) -> Result<()> {
    let DynMatHeader {
        nat,
        omega,
        epsil: eps0,
        zstareu: zstar,
        ramtns: dchi_dtau,
        ..
    } = header;
    let cm1thz = RY_TO_THZ / RY_TO_CMM1;
    // From Ry atomic units times e^2 to (Debye/A)^2/amu. The Ry mass unit is
    // twice the electron mass, and 1 e = 4.80324 Debye/A.
    let irfac = square(4.80324) / 2.0 * AMU_RY;
    writeln!(output, "\n     Polarizability (A^3 units)")?;
    // The Clausius-Mossotti correction of a molecular polarizability uses
    // the trace of epsilon for an anisotropic system.
    let cmfac = 3.0 / (2.0 + (eps0[0][0] + eps0[1][1] + eps0[2][2]) / 3.0);
    let format = "(5x,'multiply by',f9.6,' for Clausius-Mossotti correction')";
    write!(output, "{}", formatted(format, &[], &[cmfac]))?;
    let bohr3 = square(BOHR_RADIUS_ANGS) * BOHR_RADIUS_ANGS;
    for ipol in 0..3 {
        let mut chi = eps0[ipol];
        chi[ipol] -= 1.0;
        let chi = chi.map(|chi| chi * bohr3 * omega / fpi);
        write!(output, "{}", formatted("(5x,3f12.6)", &[], &chi))?;
    }
    let mut noraman = true;
    let mut infrared = Vec::with_capacity(3 * nat);
    let mut raman = Vec::with_capacity(3 * nat);
    for z in z.chunks_exact(3 * nat) {
        let mut polar = [0.0; 3];
        for (na, zstar) in zstar.iter().enumerate() {
            for ipol in 0..3 {
                for jpol in 0..3 {
                    polar[ipol] += real_complex_product(zstar[ipol][jpol], z[3 * na + jpol]).re;
                }
            }
        }
        infrared.push(2.0 * dot(polar, polar) * irfac);
        // In units of bohr^4 per Ry mass unit.
        let mut tensor = [[0.0_f64; 3]; 3];
        for ipol in 0..3 {
            for jpol in 0..3 {
                for (mode, &z) in z.iter().enumerate() {
                    let derivative = dchi_dtau[ipol + 3 * (jpol + 3 * mode)];
                    tensor[ipol][jpol] += real_complex_product(derivative, z).re;
                }
                noraman = noraman && tensor[ipol][jpol].abs() < 1.0e-12;
            }
        }
        raman.push(tensor);
    }
    writeln!(output, "\n     IR activities are in (D/A)^2/amu units")?;
    if noraman {
        writeln!(output, "\n# mode   [cm-1]    [THz]      IR")?;
    } else {
        writeln!(output, "     Raman activities are in A^4/amu units")?;
        let format = "(5x,'multiply Raman by',f9.6,' for Clausius-Mossotti correction')";
        write!(output, "{}", formatted(format, &[], &[square(cmfac)]))?;
        writeln!(
            output,
            "\n# mode   [cm-1]    [THz]      IR          Raman   depol.fact"
        )?;
    }
    for (nu, (&w2, (&infrared, raman))) in (1..).zip(w2.iter().zip(infrared.iter().zip(&raman))) {
        let freq = frequency(w2) * RY_TO_CMM1;
        if noraman {
            let values = [freq, freq * cm1thz, infrared];
            write!(output, "{}", formatted("(i5,f10.2,2f10.4)", &[nu], &values))?;
            continue;
        }
        // Phys. Rev. B 54, 7830 (1996) and references therein.
        let alpha = (raman[0][0] + raman[1][1] + raman[2][2]) / 3.0;
        let beta2 = (square(raman[0][0] - raman[1][1])
            + square(raman[0][0] - raman[2][2])
            + square(raman[1][1] - raman[2][2])
            + 6.0 * (square(raman[0][1]) + square(raman[0][2]) + square(raman[1][2])))
            / 2.0;
        let values = [
            freq,
            freq * cm1thz,
            infrared,
            (45.0 * square(alpha) + 7.0 * beta2) * AMU_RY,
            3.0 * beta2 / (45.0 * square(alpha) + 4.0 * beta2),
        ];
        let format = "(i5,f10.2,2f10.4,f15.4,f10.4)";
        write!(output, "{}", formatted(format, &[nu], &values))?;
    }
    Ok(())
}

/// Add the contributions of the zone-center polar modes to the electronic
/// permittivity, C. J. Fennie and K. M. Rabe, Phys. Rev. B 68, 184111
/// (2003). lplasma also writes their effective charges and plasma
/// frequencies.
pub fn polar_mode_permittivity(
    header: &DynMatHeader,
    z: &[Z],
    w2: &[f64],
    lplasma: bool,
    output: &mut impl Write,
) -> Result<()> {
    let DynMatHeader {
        nat,
        omega,
        epsil: eps0,
        zstareu: zstar,
        ..
    } = header;
    // From Ry atomic units to SI units.
    let bohr3 = square(BOHR_RADIUS_SI) * BOHR_RADIUS_SI;
    let plasma_frequency_si = ELECTRON_SI / (EPSNOUGHT_SI * bohr3 * AMU_SI).sqrt();
    let permittivity_si = square(plasma_frequency_si) / (fpi * pi);
    if lplasma {
        output.write_all(
            concat!(
                "\n# mode    freq           Z~*_x         Z~*_y         Z~*_z      ",
                "   W_eff         deps\n",
                "#        [cm^-1]                  [e*Bohr/sqrt(2)]              ",
                "  [cm^-1]     [C^2/J*m^2]\n",
            )
            .as_bytes(),
        )?;
    }
    let mut eps_new = *eps0;
    for (imode, (z, &w2)) in (1..).zip(z.chunks_exact(3 * nat).zip(w2)) {
        // Equation (3), in units of e / sqrt(2) times bohr.
        let mut meffc = [0.0; 3];
        for i in 0..3 {
            for (iat, zstar) in zstar.iter().enumerate() {
                for j in 0..3 {
                    let term = real_complex_product(zstar[i][j], z[3 * iat + j]);
                    meffc[i] += complex_real_product(term, AMU_RY.sqrt()).re;
                }
            }
        }
        // Equation (2), only for modes with a finite positive frequency.
        if w2 > eps8 {
            for i in 0..3 {
                for j in 0..3 {
                    let deps = (permittivity_si * square(eps12) / omega) * meffc[i] * meffc[j]
                        / (w2 * square(RY_TO_THZ));
                    eps_new[i][j] += deps;
                }
            }
        }
        if lplasma {
            // In units of e / sqrt(2) / (bohr * sqrt(2 m_e)).
            let weff_tot = (dot(meffc, meffc) / omega).sqrt() / tpi;
            let plasma = weff_tot * plasma_frequency_si * eps12;
            let values = [
                frequency(w2) * RY_TO_CMM1,
                meffc[0],
                meffc[1],
                meffc[2],
                plasma * (RY_TO_CMM1 / RY_TO_THZ),
                square(plasma) / (w2 * square(RY_TO_THZ)),
            ];
            write!(output, "{}", formatted("(i5,6f14.6)", &[imode], &values))?;
        }
    }
    for (title, eps) in [
        (
            "Electronic dielectric permittivity tensor (relative, adimensional)",
            eps0,
        ),
        (" ... with zone-center polar mode contributions", &eps_new),
    ] {
        writeln!(output, "\n{title}")?;
        for eps in eps {
            write!(output, "{}", formatted("(5x,3f12.6)", &[], eps))?;
        }
    }
    writeln!(output)?;
    Ok(())
}

/// The variables of the namelist of dynmat.
struct Control {
    amass: [f64; ntypx],
    asr: String,
    axis: i32,
    fildyn: String,
    filout: String,
    filmol: String,
    filxsf: String,
    fileig: String,
    lperm: bool,
    lplasma: bool,
    q: Cartesian,
    loto_2d: bool,
    remove_interaction_blocks: bool,
}

impl Control {
    fn read(input: &mut impl BufRead) -> Result<Self> {
        let mut settings = Section::from_input(input, "input")?
            .ok_or(failure("dynmat", "reading input namelist"))?;
        let control = Self {
            amass: settings.real_array("amass")?,
            asr: text::<10>(&mut settings, "asr", "no"),
            axis: settings.optional_integer("axis", 3)?,
            fildyn: text::<256>(&mut settings, "fildyn", "matdyn"),
            filout: text::<256>(&mut settings, "filout", "dynmat.out"),
            filmol: text::<256>(&mut settings, "filmol", "dynmat.mold"),
            filxsf: text::<256>(&mut settings, "filxsf", "dynmat.axsf"),
            fileig: text::<256>(&mut settings, "fileig", ""),
            lperm: settings.logical("lperm", false)?,
            lplasma: settings.logical("lplasma", false)?,
            q: settings.real_array("q")?,
            loto_2d: settings.logical("loto_2d", false)?,
            remove_interaction_blocks: settings.logical("remove_interaction_blocks", false)?,
        };
        settings.end()?;
        Ok(control)
    }
}

/// The program dynmat. The namelist comes from the file named on the
/// command line or from the standard input.
pub fn dynmat(args: &[OsString], input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    let mut control = Control::read(&mut input_from_file(args, input, output)?)?;
    let fildyn = &mut control.fildyn;
    if !filename_path(fildyn.as_bytes())?.exists() {
        let message = format!("File {fildyn} not found");
        return Err(named_error("dynmat", message, 1).into());
    }
    writeln!(output, "\n     Reading Dynamical Matrix from file {fildyn}")?;
    let xmldyn = has_xml(fildyn);
    let fildyn = filename_path(fildyn.as_bytes())?;
    let data = if xmldyn {
        Dynamical::read_xml(&fildyn, &control.asr, control.axis, output)?
    } else {
        readmat2(&fildyn, &control.asr, control.axis, output)?
    };
    let Dynamical {
        mut header,
        q: q_,
        mut r#dyn,
    } = data;
    if header.nat == 0 || header.ntyp > ntypx {
        return Err("dynmat: expected at least one atom and at most ten species".into());
    }
    for (amass, &given) in header.amass.iter_mut().zip(&control.amass) {
        if given > 0.0 {
            *amass = given;
        }
    }
    let nat = i32::try_from(header.nat)?;
    if control.remove_interaction_blocks {
        remove_dyn_interaction(&mut r#dyn, nat)?;
    }
    let gamma = dot(q_, q_).abs() < 1.0e-8;
    if gamma && !control.loto_2d {
        let itau: Vec<i32> = (1..=nat).collect();
        let epsil = transpose(header.epsil);
        let zeu: Vec<Tensor> = header.zstareu.iter().map(|&zeu| transpose(zeu)).collect();
        let (q, omega) = (&control.q, header.omega);
        let splitting = nonanal(nat, nat, &itau, &epsil, q, &zeu, omega, &mut r#dyn)?;
        if let Some(warning) = splitting.warning() {
            writeln!(output, "{warning}")?;
        }
    }
    let (w2, z) = dyndiag(header.nat, &header.amass, &header.ityp, &r#dyn, output)?;
    if control.filout.is_empty() {
        writemodes(&q_, &w2, &z, output)?;
    } else {
        let mut iout = open(control.filout.as_bytes())?;
        writemodes(&q_, &w2, &z, &mut iout)?;
        iout.flush()?;
    }
    if !control.fileig.is_empty() {
        let mut iout = open(control.fileig.as_bytes())?;
        write_eigenvectors(&header.amass, &header.ityp, &q_, &w2, &z, &mut iout)?;
        iout.flush()?;
    }
    writemolden(&control.filmol, gamma, &header, &w2, &z)?;
    writexsf(&control.filxsf, gamma, &header, &z)?;
    if gamma {
        RamanIR(&header, &w2, &z, output)?;
        if control.lperm || control.lplasma {
            polar_mode_permittivity(&header, &z, &w2, control.lplasma, output)?;
            if dot(control.q, control.q).abs() > 1.0e-8 {
                writeln!(
                    output,
                    "     BEWARE: phonon contribution to  permittivity computed with \
                     TO-LO splitting"
                )?;
            }
        }
    }
    Ok(output.flush()?)
}

#[cfg(test)]
mod tests {
    use super::super::io_dyn_mat::DynMatWriter;
    use super::super::io_dyn_mat::tests::{Scratch, header};
    use super::super::io_dyn_mat_old::{write_dyn_on_file, write_old_dyn_mat_head};
    use super::*;

    fn lines(output: &[u8]) -> Vec<&str> {
        std::str::from_utf8(output).unwrap().lines().collect()
    }

    /// A matrix that is neither symmetric nor compatible with a sum rule.
    fn irregular(nat: usize) -> Vec<Z> {
        (0..9 * nat * nat)
            .map(|n| Z {
                re: ((7 * n + 3) % 32) as f64 / 64.0 - 0.25,
                im: ((5 * n) % 16) as f64 / 64.0,
            })
            .collect()
    }

    /// The text file of the phonon program, with the second subscript of
    /// each tensor running fastest.
    fn dyn_file(data: &Dynamical) -> String {
        let Dynamical { header, q, r#dyn } = data;
        let mut file = String::new();
        write_old_dyn_mat_head(&mut file, "title", header);
        write_dyn_on_file(*q, r#dyn, header.nat, &mut file);
        file += "\n";
        if !header.lrigid {
            return file;
        }
        let rows = |tensor: &Tensor| -> String {
            let row = |[x, y, z]: &Cartesian| format!(" {x:e} {y:e} {z:e}\n");
            tensor.iter().map(row).collect()
        };
        file += &format!("     Dielectric Tensor:\n\n{}\n", rows(&header.epsil));
        file += "     Effective Charges E-U: Z_{alpha}{s,beta}\n\n";
        for zstar in &header.zstareu {
            file += &format!("     atom #\n{}", rows(zstar));
        }
        if header.lraman {
            file += "\n     Raman tensor (A^2)\n\n";
            for dchi_dtau in header.ramtns.chunks_exact(9) {
                let tensor: Tensor =
                    std::array::from_fn(|k| std::array::from_fn(|j| dchi_dtau[k + 3 * j]));
                file += &format!("     atom # pol.\n{}", rows(&tensor));
            }
        }
        file
    }

    fn read(file: &str, asr: &str) -> (Result<Dynamical>, String) {
        let scratch = Scratch::new("readmat2");
        let path = scratch.file("dyn");
        std::fs::write(&path, file).unwrap();
        let mut output = Vec::new();
        let data = readmat2(&path, asr, 3, &mut output);
        (data, String::from_utf8(output).unwrap())
    }

    #[test]
    fn the_text_and_the_xml_file_give_the_same_matrix() {
        let scratch = Scratch::new("dynmat-xml");
        let path = scratch.file("dyn");
        let given = DynMatHeader {
            nqs: 1,
            nspin_mag: 1,
            m_loc: vec![[0.0; 3]; 2],
            ..header()
        };
        let mut file = DynMatWriter::write_dyn_mat_header(&path, &given).unwrap();
        file.write_dyn_mat(2, 1, &[0.0; 3], &irregular(2)).unwrap();
        let u = vec![Z::default(); 36];
        file.write_dyn_mat_tail(2, &[1.0; 6], &u).unwrap();
        let mut output = Vec::new();
        let xml = Dynamical::read_xml(&path, "no", 3, &mut output).unwrap();
        assert!(output.is_empty());
        assert_eq!(xml.r#dyn, irregular(2));

        let (found, printed) = read(&dyn_file(&xml), "no");
        let Dynamical {
            header: mut found,
            q,
            r#dyn,
        } = found.unwrap();
        assert_eq!((q, r#dyn), (xml.q, xml.r#dyn));
        for (found, expected) in found.amass.iter_mut().zip(&given.amass) {
            assert!((*found - expected).abs() < 1.0e-13 * expected);
            *found = *expected;
        }
        // Only the XML file has the reciprocal lattice.
        found.bg = given.bg;
        assert_eq!(found, xml.header);
        assert_eq!(
            printed,
            "     ...Force constants read\n     ...epsilon and Z* read\n     \
             ...Raman cross sections read\n"
        );
    }

    #[test]
    fn blocks_after_the_matrix_are_optional() {
        let mut data = Dynamical {
            header: DynMatHeader {
                ibrav: 0,
                celldm: [8.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                at: [[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 2.0]],
                lraman: false,
                ..header()
            },
            q: [0.0; 3],
            r#dyn: irregular(2),
        };
        let (found, printed) = read(&dyn_file(&data), "no");
        let found = found.unwrap().header;
        assert_eq!((found.at, found.omega), (data.header.at, 1024.0));
        assert_eq!((found.lrigid, found.lraman), (true, false));
        assert!(found.ramtns.iter().all(|&ramtns| ramtns == 0.0));
        assert_eq!(lines(printed.as_bytes()).len(), 2);

        // A tensor that ends early is not used.
        data.header.lraman = true;
        let complete = dyn_file(&data);
        let (found, _) = read(&complete[..complete.len() - 8], "no");
        assert!(!found.unwrap().header.lraman);

        data.header.lrigid = false;
        let (found, printed) = read(&dyn_file(&data), "no");
        let found = found.unwrap().header;
        assert_eq!((found.epsil, found.lrigid), (IDENTITY, false));
        assert_eq!(found.zstareu, [[[0.0; 3]; 3]; 2]);
        assert_eq!(
            printed,
            "     ...Force constants read\n     \
             ...epsilon and Z* not read (not found on file)\n"
        );
    }

    #[test]
    fn a_general_wave_vector_allows_no_sum_rule() {
        let data = Dynamical {
            header: header(),
            q: [0.5, 0.0, -0.25],
            r#dyn: irregular(2),
        };
        let given = dyn_file(&data);
        let (found, printed) = read(&given, "no");
        let found = found.unwrap();
        assert_eq!((found.q, found.header.lrigid), (data.q, false));
        assert_eq!(printed, "     ...Force constants read\n");
        for (file, asr, message) in [
            (given.clone(), "simple", "Acoustic Sum Rule for q != 0 ?"),
            (
                given.replace("\n    1    2\n", "\n    2    1\n"),
                "no",
                "mismatch in reading file",
            ),
        ] {
            let error = read(&file, asr).0.err().unwrap();
            let error = error.downcast::<QeError>().unwrap();
            assert_eq!((error.routine, error.message), ("readmat2", message));
        }
        let end = given.find("    2    2\n").unwrap();
        assert!(read(&given[..end], "no").0.is_err());
    }

    /// Three atoms at the corners of a triangle.
    const TRIANGLE: [Cartesian; 3] = [[0.0, 0.25, 0.5], [0.75, -0.5, 0.25], [-0.25, 1.0, 0.0]];

    fn corrected(asr: &str, axis: i32) -> (Vec<Z>, [Tensor; 3], Vec<f64>) {
        let given = irregular(3);
        let given_zeu: [Tensor; 3] = std::array::from_fn(|na| {
            std::array::from_fn(|i| std::array::from_fn(|j| (na + 2 * i + 5 * j) as f64 / 8.0))
        });
        let (mut r#dyn, mut zeu) = (given.clone(), given_zeu);
        let mut output = Vec::new();
        set_asr(asr, axis, &TRIANGLE, &mut r#dyn, &mut zeu, &mut output).unwrap();
        // The second correction finds nothing left to remove.
        let (mut again, mut zeu_again) = (r#dyn.clone(), zeu);
        set_asr(
            asr,
            axis,
            &TRIANGLE,
            &mut again,
            &mut zeu_again,
            &mut output,
        )
        .unwrap();
        for (again, once) in again.iter().zip(&r#dyn) {
            assert!((again.re - once.re).abs() < 1.0e-14, "{asr}");
        }
        let norms: Vec<f64> = lines(&output)
            .iter()
            .filter(|line| line.contains("(orig)"))
            .map(|line| line.split_once('=').unwrap().1.trim().parse().unwrap())
            .collect();
        if asr != "simple" {
            let change = |new: &[f64], old: &[f64]| -> f64 {
                let squares = new.iter().zip(old).map(|(new, old)| (new - old).powi(2));
                squares.sum::<f64>().sqrt()
            };
            let real = |r#dyn: &[Z]| r#dyn.iter().map(|entry| entry.re).collect::<Vec<_>>();
            let charges = zeu.as_flattened().as_flattened();
            let zeu_norm = change(charges, given_zeu.as_flattened().as_flattened());
            let dyn_norm = change(&real(&r#dyn), &real(&given));
            assert!((norms[0] - zeu_norm).abs() < 1.0e-5 * zeu_norm, "{asr}");
            assert!((norms[1] - dyn_norm).abs() < 1.0e-5 * dyn_norm, "{asr}");
            assert!(norms[2].max(norms[3]) < 1.0e-13, "{asr}");
            assert!(r#dyn.iter().zip(&given).all(|(new, old)| new.im == old.im));
        }
        (r#dyn, zeu, norms)
    }

    /// The largest force on an atom and the largest charge under the
    /// displacement u(nb) = shift + axis x tau(nb) of every atom.
    fn residual(r#dyn: &[Z], zeu: &[Tensor], shift: Cartesian, axis: Cartesian) -> f64 {
        let mut largest = 0.0_f64;
        let u = TRIANGLE.map(|tau| {
            let turn = crate::cell::cross_row(axis, tau, false);
            std::array::from_fn::<_, 3, _>(|j| shift[j] + turn[j])
        });
        for i in 0..3 {
            let mut charge = 0.0_f64;
            for na in 0..3 {
                let mut force = 0.0_f64;
                for (nb, u) in u.iter().enumerate() {
                    for j in 0..3 {
                        force += r#dyn[block(3, na, nb) + i + 3 * j].re * u[j];
                    }
                }
                largest = largest.max(force.abs());
                charge += dot(zeu[na][i], u[na]);
            }
            largest = largest.max(charge.abs());
        }
        largest
    }

    #[test]
    fn each_sum_rule_removes_the_response_to_its_rigid_motions() {
        let (shift, none) = ([1.0, -0.5, 0.25], [0.0; 3]);
        for (asr, axis, rotation) in [
            ("simple", 3, None),
            ("crystal", 3, None),
            ("one-dim", 2, Some([0.0, 1.0, 0.0])),
            ("zero-dim", 3, Some([0.5, -1.0, 0.75])),
        ] {
            let (r#dyn, zeu, norms) = corrected(asr, axis);
            assert_eq!(norms.len(), if asr == "simple" { 0 } else { 4 });
            assert!(residual(&r#dyn, &zeu, shift, none) < 1.0e-13, "{asr}");
            if let Some(rotation) = rotation {
                assert!(residual(&r#dyn, &zeu, none, rotation) < 1.0e-13, "{asr}");
            }
            // A rotation about another axis is not affected.
            if asr != "zero-dim" {
                assert!(residual(&r#dyn, &zeu, none, [1.0, 0.0, 0.0]) > 0.01);
            }
            if asr != "simple" {
                // The projection also restores the symmetry of the matrix.
                for (na, nb) in [(0, 1), (1, 2), (2, 2)] {
                    let first = r#dyn[block(3, na, nb) + 6].re;
                    let second = r#dyn[block(3, nb, na) + 2].re;
                    assert!((first - second).abs() < 1.0e-14);
                }
            }
        }
        // Off-diagonal blocks and their imaginary parts stay the same.
        let (r#dyn, ..) = corrected("simple", 3);
        assert_eq!(
            r#dyn[block(3, 0, 1)..][..9],
            irregular(3)[block(3, 0, 1)..][..9]
        );
        assert!(
            r#dyn[block(3, 1, 1)..][..9]
                .iter()
                .all(|entry| entry.im == 0.0)
        );
    }

    #[test]
    fn unknown_rules_and_axes_are_refused() {
        for (asr, axis, printed) in [
            ("all", 3, ""),
            ("one-dim", 4, "asr rotation axis in 1D system=    4\n"),
        ] {
            let mut output = Vec::new();
            let mut zeu = [[[1.0; 3]; 3]; 3];
            assert!(
                set_asr(
                    asr,
                    axis,
                    &TRIANGLE,
                    &mut irregular(3),
                    &mut zeu,
                    &mut output
                )
                .is_err()
            );
            assert_eq!(String::from_utf8(output).unwrap(), printed);
        }
    }

    /// One atom of the mass 1 amu whose modes move along x, y and z. Only
    /// the real part of a displacement counts.
    fn one_atom() -> (DynMatHeader, [f64; 3], Vec<Z>) {
        let mut ramtns = vec![0.0; 27];
        for (ipol, jpol, lpol, value) in [
            (0, 0, 0, 2.0),
            (1, 1, 0, 2.0),
            (2, 2, 0, 2.0),
            (0, 1, 1, 1.0),
            (1, 0, 1, 1.0),
            (0, 0, 2, 1.0),
        ] {
            ramtns[ipol + 3 * (jpol + 3 * lpol)] = value;
        }
        let header = DynMatHeader {
            ntyp: 1,
            nat: 1,
            omega: 100.0,
            epsil: [[2.0, 0.5, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
            zstareu: vec![[[1.0, 2.0, 0.0], [0.0; 3], [0.0, 0.0, 3.0]]],
            ramtns,
            ..DynMatHeader::default()
        };
        let part = 1.0 / AMU_RY.sqrt();
        let mut z = vec![Z::default(); 9];
        for mode in 0..3 {
            z[4 * mode] = Z { re: part, im: part };
        }
        let square = |freq: f64| (freq / RY_TO_CMM1).powi(2);
        (header, [-square(200.0), square(100.0), square(1000.0)], z)
    }

    #[test]
    fn activities_follow_the_shape_of_the_susceptibility_change() {
        let (mut header, w2, z) = one_atom();
        let mut output = Vec::new();
        RamanIR(&header, &w2, &z, &mut output).unwrap();
        // An isotropic change is polarized, a shear has the ratio 3/4 and
        // the change of one diagonal element has the ratio 1/3.
        assert_eq!(
            lines(&output),
            [
                "",
                "     Polarizability (A^3 units)",
                "     multiply by 0.600000 for Clausius-Mossotti correction",
                "         1.179216    0.589608    0.000000",
                "         0.000000    2.358433    0.000000",
                "         0.000000    0.000000    3.537649",
                "",
                "     IR activities are in (D/A)^2/amu units",
                "     Raman activities are in A^4/amu units",
                "     multiply Raman by 0.360000 for Clausius-Mossotti correction",
                "",
                "# mode   [cm-1]    [THz]      IR          Raman   depol.fact",
                "    1   -200.00   -5.9958   23.0711       180.0000    0.0000",
                "    2    100.00    2.9979   92.2845        21.0000    0.7500",
                "    3   1000.00   29.9792  207.6400        12.0000    0.3333",
            ]
        );
        header.ramtns.fill(0.0);
        let mut output = Vec::new();
        RamanIR(&header, &w2, &z, &mut output).unwrap();
        let output = lines(&output);
        assert_eq!(
            output[8..],
            [
                "",
                "# mode   [cm-1]    [THz]      IR",
                "    1   -200.00   -5.9958   23.0711",
                "    2    100.00    2.9979   92.2845",
                "    3   1000.00   29.9792  207.6400",
            ]
        );
    }

    #[test]
    fn stable_polar_modes_add_to_the_permittivity() {
        let (header, _, z) = one_atom();
        // 4 pi e^2 / omega times the square of a unit charge over the root
        // of the mass adds 1 for this frequency, with e^2 = 2.
        let unit = 2.0 * fpi / (header.omega * AMU_RY);
        let mut output = Vec::new();
        polar_mode_permittivity(&header, &z, &[unit, -unit, 9.0 * unit], true, &mut output)
            .unwrap();
        let output = lines(&output);
        assert_eq!(
            output[..3],
            [
                "",
                "# mode    freq           Z~*_x         Z~*_y         Z~*_z         W_eff         deps",
                "#        [cm^-1]                  [e*Bohr/sqrt(2)]                [cm^-1]     [C^2/J*m^2]",
            ]
        );
        let row = |line: &str| -> Vec<f64> {
            let fields = line.split_whitespace();
            fields.map(|field| field.parse().unwrap()).collect()
        };
        let freq = unit.sqrt() * RY_TO_CMM1;
        for (line, expected) in output[3..6].iter().zip([
            [1.0, freq, 1.0, 0.0, 0.0, freq, 1.0],
            [2.0, -freq, 2.0, 0.0, 0.0, 2.0 * freq, -4.0],
            [3.0, 3.0 * freq, 0.0, 0.0, 3.0, 3.0 * freq, 1.0],
        ]) {
            for (found, expected) in row(line).iter().zip(expected) {
                assert!((found - expected).abs() < 2.0e-6 * expected.abs().max(1.0));
            }
        }
        assert_eq!(
            output[6..],
            [
                "",
                "Electronic dielectric permittivity tensor (relative, adimensional)",
                "         2.000000    0.500000    0.000000",
                "         0.000000    3.000000    0.000000",
                "         0.000000    0.000000    4.000000",
                "",
                " ... with zone-center polar mode contributions",
                "         3.000000    0.500000    0.000000",
                "         0.000000    3.000000    0.000000",
                "         0.000000    0.000000    5.000000",
                "",
            ]
        );
    }

    /// Two atoms of the masses 1 and 3 amu with an isotropic spring.
    fn diatomic() -> Dynamical {
        let mut r#dyn = vec![Z::default(); 36];
        for (na, nb, sign) in [(0, 0, 1.0), (1, 1, 1.0), (0, 1, -1.0), (1, 0, -1.0)] {
            for i in 0..3 {
                r#dyn[block(2, na, nb) + 4 * i] = Z::from_real(0.25 * sign);
            }
        }
        let charge = |charge: f64| IDENTITY.map(|row| row.map(|entry| entry * charge));
        let header = DynMatHeader {
            ityp: vec![0, 1],
            amass: vec![1.0, 1.0],
            epsil: charge(4.0),
            zstareu: vec![charge(2.0), charge(-2.0)],
            lraman: false,
            ..header()
        };
        let q = [0.0; 3];
        Dynamical { header, q, r#dyn }
    }

    #[test]
    fn the_program_splits_the_optical_modes_along_a_direction() {
        let scratch = Scratch::new("dynmat");
        let path = scratch.file("dyn");
        std::fs::write(&path, dyn_file(&diatomic())).unwrap();
        let (path, fileig) = (path.display(), scratch.file("modes.eig"));
        let run = |settings: &str| {
            let input = format!(
                " &input ! a comment\n fildyn = '{path}', filout = ' ', filmol = ' ',\n \
                 filxsf = ' ', amass(2) = 3.0,\n {settings} /\n"
            );
            let mut output = Vec::new();
            dynmat(&[], &mut input.as_bytes(), &mut output).unwrap();
            String::from_utf8(output).unwrap()
        };
        let frequencies = |printed: &str| -> Vec<f64> {
            let cm1 = |line: &str| {
                line.split_once("[THz] =")?
                    .1
                    .split_once("[cm-1]")?
                    .0
                    .trim()
                    .parse()
                    .ok()
            };
            printed.lines().filter_map(cm1).collect()
        };
        // The reduced mass is 3/4 amu. The macroscopic field adds
        // 4 pi e^2 Z^2 / (epsilon omega) to the spring constant.
        let wave_number = |k: f64| (k / (0.75 * AMU_RY)).sqrt() * RY_TO_CMM1;
        let transverse = wave_number(0.25);
        let longitudinal = wave_number(0.25 + 2.0 * fpi * 4.0 / (4.0 * 289.40625));

        let printed = run(&format!("asr = 'crystal', fileig = '{}'", fileig.display()));
        let start = format!(
            "\n     Reading Dynamical Matrix from file {path}\n     ...Force constants read\n     \
             ...epsilon and Z* read\n     Acoustic Sum Rule: || Z*(ASR) - Z*(orig)|| ="
        );
        assert!(printed.starts_with(&start), "{printed}");
        assert!(printed.contains(
            "\n     A direction for q was not specified:TO-LO splitting will be absent\n     \
             diagonalizing the dynamical matrix ...\n"
        ));
        assert!(!printed.contains("permittivity"));
        let found = frequencies(&printed);
        assert!(found[..3].iter().all(|freq| freq.abs() < 1.0e-3));
        for freq in &found[3..] {
            assert!((freq - transverse).abs() < 1.0e-5);
        }
        let modes = std::fs::read_to_string(fileig).unwrap();
        assert_eq!(frequencies(&modes), found);

        let printed = run("q(1) = 0.0, q(2) = 2.0, lperm = .true.");
        let found = frequencies(&printed);
        assert!((found[4] - transverse).abs() < 1.0e-5);
        assert!((found[5] - longitudinal).abs() < 1.0e-5);
        assert!(printed.ends_with(
            "\n     BEWARE: phonon contribution to  permittivity computed with TO-LO splitting\n"
        ));

        let printed = run("q(1) = 1.0, loto_2d = .true.");
        assert!((frequencies(&printed)[5] - transverse).abs() < 1.0e-5);
    }

    #[test]
    fn settings_and_files_are_checked() {
        let scratch = Scratch::new("dynmat-input");
        let path = scratch.file("dyn");
        let run = |input: String| {
            let error = dynmat(&[], &mut input.as_bytes(), &mut Vec::new()).unwrap_err();
            error
                .downcast::<QeError>()
                .map(|error| error.message.to_string())
        };
        let name = path.display();
        let absent = run(format!("&input fildyn = '{name}' /\n"));
        assert_eq!(absent.unwrap(), format!("File {name} not found"));
        assert_eq!(run(String::new()).unwrap(), "reading input namelist");
        assert!(run(format!("&input fildyn = '{name}', flfrc = 'x' /\n")).is_err());
        // The matrices of two wave vectors are in this file.
        let mut file = DynMatWriter::write_dyn_mat_header(&path, &header()).unwrap();
        for iq in 1..=2 {
            file.write_dyn_mat(2, iq, &[0.0; 3], &irregular(2)).unwrap();
        }
        let u = vec![Z::default(); 36];
        file.write_dyn_mat_tail(2, &[1.0; 6], &u).unwrap();
        let message = run(format!("&input fildyn = '{name}.xml' /\n"));
        assert_eq!(message.unwrap(), "only q=0 matrix allowed");
    }
}
