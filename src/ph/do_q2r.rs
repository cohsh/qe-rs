//! QE 7.6 PHonon/PH/do_q2r.f90, Copyright (C) 2001-2024 Quantum ESPRESSO
//! group, and the program PHonon/PH/q2r.f90, Copyright (C) 2001-2025
//! Quantum ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Interatomic force constants from the dynamical matrices on a grid of q
//! points. The routine trasl is in `ph::dynamics` and the projection of the
//! effective charges in `ph::ifconstants`. The messages at the start and at
//! the end of a QE program are not included. The dimensions of the grid may
//! have the prime factors 2, 3 and 5, those of the transform of this crate.

#![allow(non_snake_case, reason = "Keep the original names")]

use super::{
    dynamical::correct_charges,
    dynamicalq::DynamicalQ,
    dynamics::{grid_shape, trasl},
    dynmatrix::StarMatrix,
    geometry::{Cartesian, Tensor, block},
    ifconstants::{charges, rotation_axis, simple_charges, sum_rules},
    io_dyn_mat::{DynMatFile, DynMatHeader, DynMatWriter, has_xml},
    io_dyn_mat_old::{TextFile, read_blocks, read_dyn_from_file, write_crystal},
    rgd_blk::rgd_blk,
    rigid::remove_dyn_interaction,
    write_eigenvectors::open,
};
use crate::cell::{latgen, transpose, volume, write_info};
use crate::constants::{eps12, tpi};
use crate::diagnostics::QeError;
use crate::fortran::format::Format;
use crate::fortran::formatted_write::{formatted, list_integer, list_number, write_formatted};
use crate::fortran::list_read::{ListValue, RecordFile};
use crate::fortran::stream::{
    self, Result, fields, filename_record, record_integers, record_reals, skip_record,
};
use crate::fortran::{ArrayError, Complex64 as Z, FArray, FChar, integer_conversion};
use crate::lattice::recips;
use crate::precision::{complex_difference, complex_quotient, square};
use crate::pw::fft_scalar_FFTW::WaveFft;
use crate::pw::read_namelists_module::Section;
use crate::tools::inpfile::input_from_file;
use std::ffi::OsString;
use std::io::{BufRead, Write};
use std::path::Path;

/// The settings of the program. The names have no trailing blanks.
pub struct Q2rControl {
    pub fildyn: String,
    pub flfrc: String,
    pub prefix: String,
    /// The acoustic sum rule of the effective charges.
    pub zasr: FChar<10>,
    pub la2F: bool,
    pub loto_2d: bool,
    pub write_lr: bool,
    pub remove_interaction_blocks: bool,
    pub el_ph_nsigma: i32,
}

/// A CHARACTER(N) variable of a namelist without its trailing blanks.
pub(super) fn text<const N: usize>(settings: &mut Section, key: &str, default: &str) -> String {
    let value = settings.0.remove(key);
    FChar::<N>::from(value.as_deref().unwrap_or(default)).to_string()
}

/// An error whose text contains the name of a file. The text is needed
/// until the program stops.
pub(super) fn named_error(routine: &'static str, message: String, code: i32) -> QeError {
    QeError {
        routine,
        message: message.leak(),
        code,
    }
}

/// The program q2r. The namelist, and the cards that replace a missing file
/// with the number zero, come from the file named on the command line or
/// from the standard input.
pub fn q2r(args: &[OsString], input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    let mut input = input_from_file(args, input, output)?;
    let mut settings = Section::from_input(&mut input, "input")?.ok_or(QeError {
        routine: "q2r",
        message: "error reading input namelist",
        code: 1,
    })?;
    let control = Q2rControl {
        fildyn: text::<256>(&mut settings, "fildyn", ""),
        flfrc: text::<256>(&mut settings, "flfrc", ""),
        prefix: text::<256>(&mut settings, "prefix", ""),
        zasr: FChar::from(text::<10>(&mut settings, "zasr", "no").as_str()),
        la2F: settings.logical("la2f", false)?,
        loto_2d: settings.logical("loto_2d", false)?,
        write_lr: settings.logical("write_lr", false)?,
        remove_interaction_blocks: false,
        el_ph_nsigma: settings.optional_integer("el_ph_nsigma", 10)?,
    };
    settings.end()?;
    do_q2r(&control, &mut input, output)
}

/// The grid of q points and those that a file has supplied.
struct QGrid {
    nr: [i32; 3],
    nc: Vec<bool>,
    /// The name in the error messages.
    routine: &'static str,
}

impl QGrid {
    fn new(nr: [i32; 3], routine: &'static str) -> Self {
        let cells = nr.iter().map(|&nr| nr as usize).product();
        Self {
            nr,
            nc: vec![false; cells],
            routine,
        }
    }

    fn failure(&self, message: &'static str) -> QeError {
        QeError {
            routine: self.routine,
            message,
            code: 1,
        }
    }

    /// The one-based grid point of q.
    fn locate(&self, at: &Tensor, q: &Cartesian) -> Result<[i32; 3]> {
        let eps = 1.0e-5;
        let mut lq = true;
        let mut m = [0; 3];
        for ((m, &nr), at) in m.iter_mut().zip(&self.nr).zip(at) {
            let mut xq = 0.0;
            for (at, q) in at.iter().zip(q) {
                xq += at * q * f64::from(nr);
            }
            let iq = integer_conversion(xq, true).ok_or(ArrayError::SizeOverflow)?;
            lq = lq && (f64::from(iq) - xq).abs() < eps;
            *m = iq.rem_euclid(nr) + 1;
        }
        if !lq {
            return Err(self.failure("q not allowed").into());
        }
        Ok(m)
    }

    /// Mark the point m and return whether it was free.
    fn occupy(&mut self, m: [i32; 3]) -> bool {
        let [m1, m2, m3] = m.map(|m| m as usize - 1);
        let [nr1, nr2, _] = self.nr.map(|nr| nr as usize);
        !std::mem::replace(&mut self.nc[m1 + nr1 * (m2 + nr2 * m3)], true)
    }

    /// The number of points of a grid that has all of them.
    fn complete(&self) -> Result<i32> {
        if self.nc.contains(&false) {
            return Err(self.failure(" missing q-point(s)!").into());
        }
        Ok(self.nc.len() as i32)
    }

    /// Transform every element of the matrix from q points to cells.
    fn to_cells(&self, phid: &FArray<Z, 7>) -> Result<Vec<Z>> {
        let [nr1, nr2, nr3] = self.nr;
        let fft = WaveFft::dense(nr1, nr2, nr3)?;
        let cells = Z::from_real(self.nc.len() as f64);
        let mut phid = phid.data().to_vec();
        for phid in phid.chunks_exact_mut(self.nc.len()) {
            fft.cfft3d(phid, 1)?;
            for phid in phid {
                *phid = complex_quotient(*phid, cells);
            }
        }
        Ok(phid)
    }
}

/// Read the grid of q points and the number of files from the file with the
/// number zero, or from the input if there is no such file. The names of
/// the other files then follow in the input as well.
fn grid_info(
    fildyn: &str,
    xmldyn: bool,
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> Result<([i32; 3], i32, bool)> {
    // The first name always carries the four characters of a suffix.
    let post = if xmldyn { ".xml" } else { "    " };
    let names = [format!("{fildyn}0{post}"), format!("{fildyn}0")];
    let names = if xmldyn { &names[..] } else { &names[..1] };
    for (attempt, name) in names.iter().enumerate() {
        if let Ok(bytes) = std::fs::read(name.trim_end_matches(' ')) {
            writeln!(output, "\n  reading grid info from file {name}\n")?;
            let mut file = RecordFile::from_bytes(&bytes);
            let nr = record_integers(&mut file)?;
            let [nfile] = record_integers(&mut file)?;
            return Ok((nr, nfile, false));
        }
        if attempt == 0 {
            writeln!(output)?;
        }
        writeln!(output, "  file {name} not found")?;
    }
    writeln!(output, "  reading grid info from input")?;
    let nr = stream::integers(input)?;
    let [nfile] = stream::integers(input)?;
    Ok((nr, nfile, true))
}

/// Read the matrices of one file. Later files repeat the crystal.
fn read_matrices(
    filin: &str,
    xmldyn: bool,
    previous: Option<DynamicalQ>,
    output: &mut impl Write,
) -> Result<DynamicalQ> {
    writeln!(output, "  reading force constants from file {filin}")?;
    if !xmldyn {
        let missing = |_| named_error("q2r", format!("file {filin} missing!"), 1);
        let bytes = std::fs::read(filin).map_err(missing)?;
        return read_dyn_from_file(&mut RecordFile::from_bytes(&bytes), previous, output);
    }
    let mut file = DynMatFile::read_dyn_mat_param(Path::new(filin))?;
    let mut header = file.read_dyn_mat_header()?;
    if let Some(DynamicalQ { header: first, .. }) = previous {
        // Only the first file supplies the dielectric properties.
        header.lrigid = first.lrigid;
        header.epsil = first.epsil;
        header.zstareu = first.zstareu;
    }
    header.lraman = false;
    let mut phiq = Vec::with_capacity(header.nqs);
    for iq in 1..=header.nqs {
        phiq.push(file.read_dyn_mat(header.nat, iq)?);
    }
    file.read_dyn_mat_tail(header.nat)?;
    for message in file.take_messages() {
        writeln!(output, "{message}")?;
    }
    Ok(DynamicalQ { phiq, header })
}

/// Generate the lattice vectors, in units of celldm(1), with the volume.
pub(super) fn generate_lattice(header: &mut DynMatHeader, output: &mut impl Write) -> Result<()> {
    let lattice = latgen(header.ibrav, &mut header.celldm, &mut header.at)?;
    for message in lattice.messages {
        write_info(output, message)?;
    }
    for at in header.at.as_flattened_mut() {
        *at /= header.celldm[0];
    }
    header.omega = lattice.omega;
    Ok(())
}

/// Calculate the volume and the reciprocal lattice from the vectors at.
pub(super) fn measure_lattice(header: &mut DynMatHeader, output: &mut impl Write) -> Result<()> {
    let cell = volume(header.celldm[0], header.at);
    for message in cell.messages {
        write_info(output, message)?;
    }
    header.omega = cell.omega;
    let [a1, a2, a3] = header.at;
    header.bg = recips(a1, a2, a3);
    Ok(())
}

/// Main driver of the q2r code. The masses pass from the files with the
/// matrices to the file with the force constants in the unit of these files.
pub fn do_q2r(
    control: &Q2rControl,
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> Result<()> {
    let failure = |message, code| QeError {
        routine: "q2r",
        message,
        code,
    };
    if control.flfrc.is_empty() {
        return Err(failure(" bad flfrc", 1).into());
    }
    let mut fildyn = control.fildyn.clone();
    let xmldyn = has_xml(&mut fildyn);
    if !control.prefix.is_empty() {
        fildyn = format!("{}.save/{fildyn}", control.prefix);
    }
    let (nr, nfile, lnogridinfo) = grid_info(&fildyn, xmldyn, input, output)?;
    let [nr1, nr2, nr3] = nr;
    for (wrong, message) in [
        (!(1..=1024).contains(&nr1), " nr1 wrong or missing"),
        (!(1..=1024).contains(&nr2), " nr2 wrong or missing"),
        // The original tests the upper bound of nr2 here once more.
        (nr3 < 1 || nr2 > 1024, " nr3 wrong or missing"),
    ] {
        if wrong {
            return Err(failure(message, 1).into());
        }
    }
    if !(1..=1024).contains(&nfile) {
        return Err(failure("too few or too many file", nfile.max(1)).into());
    }
    let mut filin = |ifile: i32| -> Result<String> {
        if lnogridinfo {
            return Ok(filename_record::<256>(input)?.to_string());
        }
        Ok(format!("{fildyn}{ifile}"))
    };

    // The number of atoms and the lattice come from the first file.
    let mut found = read_matrices(&filin(1)?, xmldyn, None, output)?;
    let nat = i32::try_from(found.header.nat)?;
    let lrigid1 = found.header.lrigid;
    generate_lattice(&mut found.header, output)?;
    measure_lattice(&mut found.header, output)?;
    if lrigid1 && control.zasr.trimmed_bytes() != b"no" {
        set_zasr(&control.zasr, nr, &mut found.header, output)?;
    }
    let mut alph = 0.0;
    let mut grid = QGrid::new(nr, "init");
    let mut phid = FArray::uninitialized(grid_shape(nr1, nr2, nr3, nat), [1; 7])?;
    let mut phid_lr = control.write_lr.then(|| phid.clone());
    for ifile in 1..=nfile {
        if ifile > 1 {
            found = read_matrices(&filin(ifile)?, xmldyn, Some(found), output)?;
        }
        let DynamicalQ { phiq, header } = &mut found;
        if header.lrigid {
            if !lrigid1 {
                let message = "file with dyn.mat. at q=0 should be first of the list";
                return Err(failure(message, ifile).into());
            }
            // The Ewald parameter 1 in units of (2 pi / alat)^2.
            alph = square(header.celldm[0] / tpi);
            writeln!(output, "  alpha Ewald: {}", list_number(alph))?;
        }
        writeln!(output, "  nqs= {}", list_integer(phiq.len()))?;
        let epsil = transpose(header.epsil);
        let zeu: Vec<Tensor> = header.zstareu.iter().map(|&zeu| transpose(zeu)).collect();
        for (q, phiq) in phiq {
            write!(output, "{}", formatted("(' q= ',3f12.8)", &[], q))?;
            if control.remove_interaction_blocks {
                remove_dyn_interaction(phiq, nat)?;
            }
            let m = grid.locate(&header.at, q)?;
            let [m1, m2, m3] = m;
            if !grid.occupy(m) {
                write!(output, "{}", formatted("(3i4)", &m, &[]))?;
                let message = " nc already filled: wrong q grid or wrong nr";
                return Err(grid.failure(message).into());
            }
            if header.lrigid {
                let mut phiq_lr = phiq.clone();
                rgd_blk(
                    nr1,
                    nr2,
                    nr3,
                    nat,
                    phiq,
                    q,
                    &header.tau,
                    &epsil,
                    &zeu,
                    alph,
                    &header.bg,
                    header.omega,
                    header.celldm[0],
                    control.loto_2d,
                    -1.0,
                )?;
                if let Some(phid_lr) = &mut phid_lr {
                    for (phiq_lr, phiq) in phiq_lr.iter_mut().zip(phiq.iter()) {
                        *phiq_lr = complex_difference(*phiq_lr, *phiq);
                    }
                    trasl(phid_lr, &phiq_lr, 1, nr1, nr2, nr3, nat, m1, m2, m3)?;
                }
            }
            trasl(&mut phid, phiq, 1, nr1, nr2, nr3, nat, m1, m2, m3)?;
        }
    }
    let nq_log = grid.complete()?;
    let format = "(/,5x,' q-space grid ok, #points = ',i4)";
    write!(output, "{}", formatted(format, &[nq_log], &[]))?;

    let header = &found.header;
    let phid = grid.to_cells(&phid)?;
    // Without macroscopic fields the long-range part stays zero.
    let phid_lr = phid_lr.map(|phid_lr| grid.to_cells(&phid_lr)).transpose()?;
    if xmldyn {
        let file = DynMatWriter::write_dyn_mat_header(Path::new(&control.flfrc), header)?;
        file.write_ifc(alph, nr, header.nat, &phid, phid_lr.as_deref())?;
    } else {
        write_text(
            &control.flfrc,
            header,
            1.0,
            alph,
            nr,
            &phid,
            phid_lr.as_deref(),
        )?;
    }
    fft_check(&phid, output)?;
    if control.la2F {
        gammaq2r(
            "elph_dir/",
            control.el_ph_nsigma,
            nfile,
            nat,
            nr,
            &header.at,
            output,
        )?;
    }
    Ok(())
}

/// Report the sum of the imaginary parts, which vanishes up to roundoff.
fn fft_check(phid: &[Z], output: &mut impl Write) -> Result<()> {
    let resi = phid.iter().fold(0.0, |resi, phid| resi + phid.im.abs());
    let report = if resi > eps12 {
        let format = "(/,5x,' fft-check warning: sum of imaginary terms = ',es12.6)";
        formatted(format, &[], &[resi])
    } else {
        "\n      fft-check success (sum of imaginary terms < 10^-12)\n".into()
    };
    Ok(output.write_all(report.as_bytes())?)
}

/// Create a file of force constants phid(nr1*nr2*nr3,3,3,nat,nat) in text
/// format. The masses of the header are multiplied by `unit`.
pub(super) fn write_text(
    flfrc: &str,
    header: &DynMatHeader,
    unit: f64,
    alph: f64,
    nr: [i32; 3],
    phid: &[Z],
    phid_lr: Option<&[Z]>,
) -> Result<()> {
    let mut text = String::new();
    write_crystal(&mut text, TextFile::ForceConstants, header, unit);
    let lrigid = if header.lrigid { "T" } else { "F" };
    text.push_str(&format!(" {lrigid}{}\n", list_number(alph)));
    if header.lrigid {
        text.push_str(&formatted("(3f24.12)", &[], header.epsil.as_flattened()));
        for (na, zeu) in (1..).zip(&header.zstareu) {
            text.push_str(&formatted("(i5)", &[na], &[]));
            text.push_str(&formatted("(3f15.7)", &[], zeu.as_flattened()));
        }
    }
    let mut file = open(flfrc.as_bytes())?;
    file.write_all(text.as_bytes())?;
    write_cells(&mut file, nr, header.nat, phid, phid_lr)?;
    Ok(file.flush()?)
}

/// The dimensions of the grid and the real parts of the force constants,
/// one record for each cell.
fn write_cells(
    file: &mut impl Write,
    nr: [i32; 3],
    nat: usize,
    phid: &[Z],
    phid_lr: Option<&[Z]>,
) -> Result<()> {
    let cells = nr.iter().map(|&nr| nr as usize).product::<usize>();
    file.write_all(formatted("(4i4)", &nr, &[]).as_bytes())?;
    let format = Format::parse(match phid_lr {
        None => b"(3i4,2x,es18.11)",
        Some(_) => b"(3i4,2x,es18.11,2x,es18.11)",
    })?;
    for j1 in 0..3 {
        for j2 in 0..3 {
            for na1 in 0..nat {
                for na2 in 0..nat {
                    let labels = [j1 + 1, j2 + 1, na1 + 1, na2 + 1].map(|n| n as i32);
                    file.write_all(formatted("(4i4)", &labels, &[]).as_bytes())?;
                    let mut nn = cells * (block(nat, na1, na2) + j1 + 3 * j2);
                    for m3 in 1..=nr[2] {
                        for m2 in 1..=nr[1] {
                            for m1 in 1..=nr[0] {
                                let mut values =
                                    [m1, m2, m3].map(|m| ListValue::Integer(Some(m))).to_vec();
                                values.push(ListValue::Real(Some(phid[nn].re)));
                                if let Some(phid_lr) = phid_lr {
                                    values.push(ListValue::Real(Some(phid_lr[nn].re)));
                                }
                                file.write_all(&write_formatted(&format, &values)?)?;
                                nn += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Fourier transform the matrices of the phonon linewidths in the files
/// a2Fq2r of every broadening and write the files a2Fmatdyn.
fn gammaq2r(
    elph_dir: &str,
    el_ph_nsigma: i32,
    nqtot: i32,
    nat: i32,
    nr: [i32; 3],
    at: &Tensor,
    output: &mut impl Write,
) -> Result<()> {
    let [nr1, nr2, nr3] = nr;
    let atoms = usize::try_from(nat)?;
    output.write_all(b"\n   Preparing gamma for a2F \n\n")?;
    for isig in 1..=el_ph_nsigma {
        let mut grid = QGrid::new(nr, "gammaq2r");
        let mut gamout = FArray::uninitialized(grid_shape(nr1, nr2, nr3, nat), [1; 7])?;
        // The broadening, the Fermi energy and the density of states.
        let mut head = [0.0; 3];
        for count_q in 1..=nqtot {
            let name = format!("{elph_dir}a2Fq2r.{}.{count_q}", 50 + isig);
            let missing = |_| named_error("gammaq2r", format!("problem opening file{name}"), 1);
            let mut file = RecordFile::from_bytes(&std::fs::read(&name).map_err(missing)?);
            head = record_reals(&mut file)?;
            let [nstar] = record_integers(&mut file)?;
            for (q, gaminp) in read_gamma(nstar, atoms, &mut file)? {
                let m = grid.locate(at, &q)?;
                let [m1, m2, m3] = m;
                if !grid.occupy(m) {
                    let message = " nc already filled: wrong q grid or wrong nr";
                    return Err(grid.failure(message).into());
                }
                trasl(&mut gamout, &gaminp, 1, nr1, nr2, nr3, nat, m1, m2, m3)?;
            }
        }
        let nq_log = grid.complete()?;
        let broadening = formatted("(/,' Broadening = ',f10.3)", &[], &head[..1]);
        let points = formatted("(5x,' q-space grid ok, #points = ',i4)", &[nq_log], &[]);
        write!(output, "{broadening}{points}")?;
        let gamout = grid.to_cells(&gamout)?;
        let name = format!("{elph_dir}a2Fmatdyn.{}", 60 + isig);
        let mut file = open(name.as_bytes())?;
        writeln!(file, "{}", head.map(list_number).concat())?;
        write_cells(&mut file, nr, atoms, &gamout, None)?;
        file.flush()?;
        fft_check(&gamout, output)?;
    }
    Ok(())
}

/// The wave vectors of one star with their matrices.
fn read_gamma(nqs: i32, nat: usize, ifn: &mut RecordFile) -> Result<Vec<StarMatrix>> {
    let format = Format::parse(b"(11x,3f14.9)")?;
    let mut star = Vec::new();
    for _ in 0..nqs {
        for _ in 0..3 {
            skip_record(ifn)?;
        }
        let xq = std::array::from_fn(|_| ListValue::Real(None));
        let [
            ListValue::Real(Some(x)),
            ListValue::Real(Some(y)),
            ListValue::Real(Some(z)),
        ] = fields(ifn, Some(&format), xq)?
        else {
            return Err("incomplete wave vector of the phonon linewidths".into());
        };
        skip_record(ifn)?;
        star.push(([x, y, z], read_blocks(ifn, "read_gamma", nat)?));
    }
    Ok(star)
}

/// Impose the acoustic sum rule on the effective charges. With periodicity
/// along one direction, the direction is the rotation axis.
pub fn set_zasr(
    zasr: &FChar<10>,
    nr: [i32; 3],
    header: &mut DynMatHeader,
    output: &mut impl Write,
) -> Result<()> {
    let Some(n) = sum_rules(zasr.trimmed_bytes()) else {
        let message = format!("invalid Acoustic Sum Rule for Z*:{zasr}");
        return Err(named_error("q2r", message, 1).into());
    };
    let mut axis = 0;
    if n == 4 {
        let [nr1, nr2, nr3] = nr;
        let (found, warning) = rotation_axis(nr1, nr2, nr3, header.ibrav)
            .ok_or("q2r: too many directions of   periodicity in 1D system")?;
        if warning {
            writeln!(output, " zasr: rotational axis may be wrong")?;
        }
        axis = found;
        let format = "('zasr rotation axis in 1D system= ',i4)";
        write!(output, "{}", formatted(format, &[axis], &[]))?;
    }
    let nat = i32::try_from(header.nat)?;
    if n == 0 {
        return correct_charges(&mut header.zstareu, |zeu| Ok(simple_charges(zeu, nat)?));
    }
    let tau = header.tau.as_flattened().to_vec();
    let tau = FArray::from_vec([3, header.nat], [1; 2], tau)?;
    let norm = correct_charges(&mut header.zstareu, |zeu| {
        Ok(charges(zeu, &tau, nat, n, axis)?)
    })?;
    let format = "(2x,'Norm of the difference between old and new effective charges: ',f25.20)";
    write!(output, "{}", formatted(format, &[], &[norm]))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::io_dyn_mat::tests::Scratch;
    use super::super::io_dyn_mat_old::{write_dyn_on_file, write_old_dyn_mat_head};
    use super::*;

    /// A simple cubic lattice of diatomic molecules in atomic units.
    fn crystal() -> DynMatHeader {
        DynMatHeader {
            ntyp: 2,
            nat: 2,
            ibrav: 1,
            nspin_mag: 1,
            celldm: [8.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            at: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            bg: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            omega: 512.0,
            atm: vec!["Mg".into(), "O".into()],
            amass: vec![24.0, 16.0],
            tau: vec![[0.0; 3], [0.5, 0.25, 0.0]],
            ityp: vec![0, 1],
            m_loc: vec![[0.0; 3]; 2],
            nqs: 1,
            ..DynMatHeader::default()
        }
    }

    /// A Hermitian matrix that eight decimals represent.
    fn matrix(scale: f64) -> Vec<Z> {
        let entry = |i: usize, j: usize| {
            let (low, high) = (i.min(j) as f64, i.max(j) as f64);
            scale * (1.0 + low + high * high / 4.0) / 16.0
        };
        let mut phi = vec![Z::default(); 36];
        for na in 0..2 {
            for nb in 0..2 {
                for i in 0..3 {
                    for j in 0..3 {
                        phi[block(2, na, nb) + i + 3 * j] =
                            Z::from_real(entry(i + 3 * na, j + 3 * nb));
                    }
                }
            }
        }
        phi
    }

    /// The matrices at 0 and at the boundary of a grid of two cells.
    fn matrices() -> [StarMatrix; 2] {
        [([0.0; 3], matrix(1.0)), ([-0.5, 0.0, 0.0], matrix(-3.0))]
    }

    fn control(scratch: &Scratch, fildyn: &str) -> Q2rControl {
        let path = |name| scratch.file(name).to_str().unwrap().to_owned();
        Q2rControl {
            fildyn: path(fildyn),
            flfrc: path("crystal.fc"),
            prefix: String::new(),
            zasr: FChar::from("simple"),
            la2F: false,
            loto_2d: false,
            write_lr: false,
            remove_interaction_blocks: false,
            el_ph_nsigma: 10,
        }
    }

    fn write_matrices(scratch: &Scratch, polar: bool) {
        for (ifile, (q, phi)) in (1..).zip(matrices()) {
            let mut text = String::new();
            write_old_dyn_mat_head(&mut text, "", &crystal());
            write_dyn_on_file(q, &phi, 2, &mut text);
            if polar && ifile == 1 {
                text += "\n     Dielectric Tensor:\n\n 3 0 0 0 3 0 0 0 3\n\n Charges\n\n";
                text += " atom 1\n 2 0 0 0 2 0 0 0 2\n atom 2\n -1 0 0 0 -1 0 0 0 -1\n";
            }
            std::fs::write(scratch.file(&format!("dyn{ifile}")), text).unwrap();
        }
    }

    fn run(control: &Q2rControl, input: &str) -> Result<String> {
        let mut output = Vec::new();
        do_q2r(control, &mut input.as_bytes(), &mut output)?;
        Ok(String::from_utf8(output)?)
    }

    /// The numbers of the last columns of the records of the cells.
    fn cells(text: &str, columns: usize) -> Vec<Vec<f64>> {
        text.lines()
            .filter(|line| line.contains('E') && line.len() == 14 + 20 * columns - 2)
            .map(|line| {
                let mut values = line.split_whitespace().skip(3);
                (0..columns)
                    .map(|_| values.next().unwrap().parse().unwrap())
                    .collect()
            })
            .collect()
    }

    #[test]
    fn two_cells_receive_the_sum_and_the_difference() {
        let scratch = Scratch::new("q2r");
        write_matrices(&scratch, false);
        std::fs::write(scratch.file("dyn0"), "   2   1   1\n   2\n").unwrap();
        let control = control(&scratch, "dyn");
        let output = run(&control, "").unwrap();
        let fildyn = &control.fildyn;
        assert_eq!(
            output,
            format!(
                "\n  reading grid info from file {fildyn}0    \n\n\
                 \x20 reading force constants from file {fildyn}1\n\
                 \x20 Dielectric Tensor not found\n  nqs=            1\n\
                 \x20q=   0.00000000  0.00000000  0.00000000\n\
                 \x20 reading force constants from file {fildyn}2\n\
                 \x20 nqs=            1\n q=  -0.50000000  0.00000000  0.00000000\n\n\
                 \x20     q-space grid ok, #points =    2\n\n\
                 \x20     fft-check success (sum of imaginary terms < 10^-12)\n"
            )
        );
        let text = std::fs::read_to_string(&control.flfrc).unwrap();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(
            lines[..9],
            [
                "  2    2   1  8.0000000  0.0000000  0.0000000  0.0000000  0.0000000  0.0000000",
                "           1  'Mg    '    21874.661834607756     ",
                "           2  'O     '    14583.107889738503     ",
                "    1    1      0.0000000000      0.0000000000      0.0000000000",
                "    2    2      0.5000000000      0.2500000000      0.0000000000",
                " F   0.0000000000000000     ",
                "   2   1   1",
                "   1   1   1   1",
                "   1   1   1  -6.25000000000E-02",
            ]
        );
        // The matrices times 1 and -3 give -1 at the origin and 2 beside it.
        let values = cells(&text, 1);
        assert_eq!((lines.len(), values.len()), (7 + 36 * 3, 72));
        for pair in values.chunks_exact(2) {
            assert_eq!(pair[1][0], -2.0 * pair[0][0]);
        }
    }

    #[test]
    fn text_and_xml_files_give_the_same_force_constants() {
        let scratch = Scratch::new("q2r-xml");
        write_matrices(&scratch, false);
        for (ifile, (q, phi)) in (1..).zip(matrices()) {
            let path = scratch.file(&format!("dyn{ifile}"));
            let mut file = DynMatWriter::write_dyn_mat_header(&path, &crystal()).unwrap();
            file.write_dyn_mat(2, 1, &q, &phi).unwrap();
            file.write_dyn_mat_tail(2, &[0.0; 6], &phi).unwrap();
        }
        // Without a file of the grid the input names it and the files.
        let names = |path: &str| format!("2 1 1\n2\n{path}1\n{path}2\n");
        let control = |fildyn| control(&scratch, fildyn);
        let text = control("dyn");
        let output = run(&text, &names(&text.fildyn)).unwrap();
        let fildyn = &text.fildyn;
        assert!(output.starts_with(&format!(
            "\n  file {fildyn}0     not found\n  reading grid info from input\n"
        )));
        let values = cells(&std::fs::read_to_string(&text.flfrc).unwrap(), 1);
        let xml = control("dyn.xml");
        let output = run(&xml, &names(fildyn)).unwrap();
        assert!(output.starts_with(&format!(
            "\n  file {fildyn}0.xml not found\n  file {fildyn}0 not found\n"
        )));
        let mut file = DynMatFile::read_dyn_mat_param(Path::new(&xml.flfrc)).unwrap();
        let header = file.read_dyn_mat_header().unwrap();
        assert_eq!((header.amass, header.lrigid), (vec![24.0, 16.0], false));
        assert_eq!(file.read_ifc_param().unwrap(), [2, 1, 1]);
        let (alph, phid, phid_lr) = file.read_ifc([2, 1, 1], 2).unwrap();
        assert!(alph == 1.0 && phid_lr.is_none());
        // Both files have the cells first, but another order of the blocks.
        let mut entries = values.iter().flatten();
        for j1 in 0..3 {
            for j2 in 0..3 {
                for (na1, na2) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    for cell in 0..2 {
                        let entry = 2 * (block(2, na1, na2) + j1 + 3 * j2) + cell;
                        assert_eq!(entries.next(), Some(&phid[entry]));
                    }
                }
            }
        }
    }

    #[test]
    fn the_long_range_part_is_subtracted_and_can_be_written() {
        for loto_2d in [false, true] {
            let scratch = Scratch::new("q2r-polar");
            write_matrices(&scratch, true);
            std::fs::write(scratch.file("dyn0"), "2 1 1\n2\n").unwrap();
            let mut control = control(&scratch, "dyn");
            control.write_lr = true;
            control.loto_2d = loto_2d;
            let output = run(&control, "").unwrap();
            assert!(output.contains(" macroscopic fields = T\n"));
            assert_eq!(output.matches("  alpha Ewald:    1.621").count(), 2);
            let text = std::fs::read_to_string(&control.flfrc).unwrap();
            let lines: Vec<_> = text.lines().collect();
            assert!(lines[5].starts_with(" T   1.621"));
            assert_eq!(
                lines[6],
                "          3.000000000000          0.000000000000          0.000000000000"
            );
            // The simple sum rule removes the mean charge of the atoms.
            assert_eq!(lines[9], "    1");
            assert_eq!(lines[10], "      1.5000000      0.0000000      0.0000000");
            assert_eq!(lines[14], "     -1.5000000      0.0000000      0.0000000");
            let values = cells(&text, 2);
            assert_eq!(values.len(), 72);
            assert!(values.iter().any(|value| value[1].abs() > 1.0e-3));
            for pair in values.chunks_exact(2) {
                let [origin, neighbor] = [0, 1].map(|cell| pair[cell][0] + pair[cell][1]);
                assert!((neighbor + 2.0 * origin).abs() < 1.0e-11);
            }
        }
    }

    #[test]
    fn a_wrong_grid_is_reported_as_in_the_original() {
        let scratch = Scratch::new("q2r-grid");
        write_matrices(&scratch, false);
        let control = control(&scratch, "dyn");
        let fildyn = &control.fildyn;
        let twice = format!("2 1 1\n2\n{fildyn}2\n{fildyn}2\n");
        let one = format!("2 1 1\n1\n{fildyn}1\n");
        let boundary = format!("1 1 1\n1\n{fildyn}2\n");
        for (input, routine, message) in [
            ("0 1 1\n1\n", "q2r", " nr1 wrong or missing"),
            ("1 1 0\n1\n", "q2r", " nr3 wrong or missing"),
            ("1 1 1\n0\n", "q2r", "too few or too many file"),
            (&boundary, "init", "q not allowed"),
            (&one, "init", " missing q-point(s)!"),
            (
                &twice,
                "init",
                " nc already filled: wrong q grid or wrong nr",
            ),
        ] {
            let error = run(&control, input).unwrap_err();
            let error = error.downcast::<QeError>().unwrap();
            assert_eq!((error.routine, error.message), (routine, message));
        }
        let error = run(&control, "1 1 1\n1\nabsent\n").unwrap_err();
        let error = error.downcast::<QeError>().unwrap();
        assert_eq!(error.message, "file absent missing!");
    }

    #[test]
    fn the_projected_rules_leave_neutral_charges() {
        for (zasr, nr, report) in [
            ("crystal", [2, 2, 2], ""),
            (
                "one-dim",
                [1, 2, 1],
                "zasr rotation axis in 1D system=    2\n",
            ),
            ("zero-dim", [1, 1, 1], ""),
        ] {
            let mut header = crystal();
            header.zstareu = vec![[[2.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]]; 2];
            let mut output = Vec::new();
            set_zasr(&FChar::from(zasr), nr, &mut header, &mut output).unwrap();
            let output = String::from_utf8(output).unwrap();
            let norm = "  Norm of the difference between old and new effective charges: ";
            assert!(output.starts_with(&format!("{report}{norm}")));
            // Two equal charges have no neutral part.
            for zeu in header.zstareu.as_flattened().as_flattened() {
                assert!(zeu.abs() < 1.0e-14);
            }
        }
        let error = set_zasr(&FChar::from("all"), [1; 3], &mut crystal(), &mut Vec::new());
        let error = error.unwrap_err().downcast::<QeError>().unwrap();
        assert_eq!(error.message, "invalid Acoustic Sum Rule for Z*:all");
    }

    #[test]
    fn linewidth_matrices_are_transformed_for_every_broadening() {
        let scratch = Scratch::new("q2r-gamma");
        let elph_dir = format!("{}/", scratch.file("").to_str().unwrap());
        for isig in 1..=2 {
            for (count_q, (q, phi)) in (1..).zip(matrices()) {
                let mut text = format!(" 0.0{isig} 0.5 1.25\n 1\n");
                write_dyn_on_file(q, &phi, 2, &mut text);
                let name = format!("a2Fq2r.{}.{count_q}", 50 + isig);
                std::fs::write(scratch.file(&name), text).unwrap();
            }
        }
        let mut output = Vec::new();
        let at = crystal().at;
        gammaq2r(&elph_dir, 2, 2, 2, [2, 1, 1], &at, &mut output).unwrap();
        let output = String::from_utf8(output).unwrap();
        assert!(output.starts_with(
            "\n   Preparing gamma for a2F \n\n\n Broadening =      0.010\n\
             \x20     q-space grid ok, #points =    2\n\n      fft-check success"
        ));
        let text = std::fs::read_to_string(scratch.file("a2Fmatdyn.62")).unwrap();
        let mut lines = text.lines();
        assert_eq!(
            lines.next().unwrap(),
            "   2.0000000000000000E-002  0.50000000000000000        1.2500000000000000     "
        );
        assert_eq!(lines.next().unwrap(), "   2   1   1");
        for pair in cells(&text, 1).chunks_exact(2) {
            assert_eq!(pair[1][0], -2.0 * pair[0][0]);
        }
        let error = gammaq2r(&elph_dir, 3, 2, 2, [2, 1, 1], &at, &mut Vec::new());
        let error = error.unwrap_err().downcast::<QeError>().unwrap();
        assert!(error.message.starts_with("problem opening file"));
    }
}
