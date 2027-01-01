//! QE 7.6 upflib/read_cpmd.f90, Copyright (C) 2020-2023 Quantum ESPRESSO
//! Foundation. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Read and convert a pseudopotential written in the CPMD format, TYPE:
//! NORMCONSERVING [ NUMERIC, LOGARITHMIC, CAR, GOEDECKER ], single radial
//! grid, to unified pseudopotential format (v.2). The questions about the
//! channels and the wavefunctions are asked on standard output, and the
//! input answers them. No program of QE 7.6 calls this module, and neither
//! does read_ps_new. Statements that end the original with a runtime error
//! or leave its arrays are errors, and so is a table without a potential.
//! The variable alphaxc is absent, because it has no use.

use super::atomic_number::atom_name;
use super::converters::{
    ANALYTICAL_GRID, Projectors, analytical_grid, ask, atomic_charge, core_charge, local_channel,
    logarithmic_grid, next_line, numbers, projector_end, semilocal_potentials,
    separable_projectors, valence_orbitals,
};
use super::pseudo_types::pseudo_upf;
use super::storage::{array, character, need};
use super::upf_const::{e2, pi};
use super::upf_utils::{l_to_spdf, matches};
use crate::fortran::formatted_write::formatted;
use crate::fortran::list_read::{ListValue, RecordFile};
use crate::fortran::stream::{
    Result, integers, read_list, record_integers, record_reals, record_vector,
};
use crate::fortran::{FChar, allocate_with, extent, find, integer_conversion};
use crate::math::erf;
use crate::precision::square;
use std::io::{BufRead, Write};

const lmaxx: i32 = 3;
const ncmax: i32 = 4;
const nlmax: i32 = 3;
const maxinfo: usize = 100;

/// The module variables, and the local variables that read_cpmd saves. They
/// are zero before their first value, as the storage of the original. The
/// functions of r are vectors in the order of the angular momentum.
#[derive(Default)]
pub struct Cpmd {
    ixc: i32,
    pstype: i32,
    z: f64,
    zv: f64,
    // Grid variables
    mesh: i32,
    amesh: f64,
    r: Vec<f64>,
    lmax: i32,
    // Car PP variables
    alphaloc: f64,
    alpha: [f64; 4],
    a: [f64; 4],
    b: [f64; 4],
    // Goedecker PP variables
    nl: [i32; 4],
    rc: f64,
    rl: [f64; 4],
    c: [f64; 4],
    h: [[f64; 6]; 4],
    // Numeric PP variables
    vnl: Option<Vec<Vec<f64>>>,
    chi: Option<Vec<Vec<f64>>>,
    // Core correction variables
    nlcc: bool,
    rho_atc: Option<Vec<f64>>,
    // Variables used for reading and for checks
    info_sect: Option<Vec<FChar<80>>>,
    found: i32,
    closed: i32,
    unknown: i32,
    grid_read: bool,
}

/// ALLOCATE for the data of a section, which may appear only once.
fn allocate<T>(slot: &mut Option<T>, section: &'static str, data: T) -> Result<()> {
    allocate_with(
        slot,
        section,
        |name| format!("read_cpmd: a second section {name}").into(),
        || Ok(data),
    )
}

/// The record of an internal READ.
fn internal(line: &FChar<256>) -> RecordFile {
    RecordFile::from_internal_bytes(line.as_bytes())
}

/// The text after the first "=" of the next line, if there is a line.
fn assignment(iunps: &mut RecordFile) -> Option<RecordFile> {
    let line = FChar::<256>::from_bytes(&iunps.read_record()?);
    let text = line.trimmed_bytes();
    let start = find(text, b"=").map_or(0, |i| i + 1);
    Some(RecordFile::from_internal_bytes(&text[start..]))
}

/// The first row of a table: the radius and as many functions as the line
/// contains, but at least one and at most `functions`.
fn first_row(line: &FChar<256>, functions: i32) -> Option<Vec<f64>> {
    let mut functions = (1..=extent(functions)).rev();
    functions.find_map(|n| record_vector(&mut internal(line), n + 1).ok())
}

/// A message of read_cpmd before it returns with ierr = 1.
fn refuse(stdout: &mut impl Write, message: &str) -> Result<bool> {
    writeln!(stdout, "     read_cpmd: {message}")?;
    Ok(false)
}

impl Cpmd {
    /// The answer is ierr. A positive value follows a message.
    /// QE sets ierr to zero before convert_cpmd. If that routine returns
    /// early for a zero beta function, the incomplete conversion is an error.
    pub fn read_cpmd(
        &mut self,
        iunps: &mut RecordFile,
        upf: &mut pseudo_upf,
        input: &mut impl BufRead,
        stdout: &mut impl Write,
    ) -> Result<i32> {
        while let Some(line) = iunps.read_record() {
            let line = FChar::<256>::from_bytes(&line);
            if !self.section(line, iunps, stdout)? {
                return Ok(1);
            }
        }
        let expected = match (self.pstype, self.nlcc) {
            (3, _) => 3,
            (_, true) => 5,
            (_, false) => 4,
        };
        if self.found != expected {
            refuse(stdout, "some &FIELD card missing")?;
            return Ok(1);
        }
        if self.closed != self.found {
            refuse(stdout, "some &END card missing")?;
            return Ok(1);
        }
        if self.unknown != 0 {
            let warning = "('WARNING: ',i3,' cards not read')";
            stdout.write_all(formatted(warning, &[self.unknown], &[]).as_bytes())?;
        }
        if !self.grid_read {
            self.default_grid(stdout)?;
        }
        self.r.truncate(extent(self.mesh));
        if self.chi.is_none() {
            writeln!(stdout, "Notice: atomic wfcs not found")?;
        }
        if self.pstype == 2 {
            let vnl = (0..extent(self.lmax + 1)).map(|l| self.analytic(l));
            let vnl = vnl.collect();
            allocate(&mut self.vnl, "&POTENTIAL", vnl)?;
        }
        self.convert_cpmd(upf, input, stdout)?;
        Ok(0)
    }

    /// One line, and the section that it opens. The answer is false where
    /// the original returns with ierr = 1.
    fn section(
        &mut self,
        line: FChar<256>,
        iunps: &mut RecordFile,
        stdout: &mut impl Write,
    ) -> Result<bool> {
        let keywords = [
            "&ATOM",
            "&INFO",
            "&POTENTIAL",
            "&WAVEFUNCTION",
            "&NLCC",
            "&ATDENS",
            "&END",
        ];
        let mut keywords = keywords.into_iter();
        match keywords.find(|word| matches(word.as_bytes(), line.trimmed_bytes())) {
            Some("&END") => self.closed += 1,
            Some("&ATDENS") => {
                // skip over the section, add others here, if there are more.
                let mut line = line;
                while !matches(b"&END", line.trimmed_bytes()) {
                    line = next_line(iunps)?;
                }
            }
            Some(section) => {
                self.found += 1;
                return match section {
                    "&ATOM" => self.atom(iunps, stdout),
                    "&INFO" => self.info(iunps),
                    "&POTENTIAL" => self.potential(iunps, stdout),
                    "&WAVEFUNCTION" => self.wavefunction(iunps, stdout),
                    _ => self.core_correction(iunps, stdout),
                };
            }
            None => {
                stdout.write_all(b"     read_cpmd: line ")?;
                stdout.write_all(line.trimmed_bytes())?;
                writeln!(stdout, " ignored")?;
                self.unknown += 1;
            }
        }
        Ok(true)
    }

    fn atom(&mut self, iunps: &mut RecordFile, stdout: &mut impl Write) -> Result<bool> {
        let Some(line) = self.numbers_of_atom(iunps)? else {
            writeln!(stdout, "read_cpmd: error in reading file")?;
            return Ok(false);
        };
        let line = FChar::<256>::from_bytes(&line);
        let line = line.trimmed_bytes();
        if matches(b"NORMCONSERVING", line) {
            if matches(b"NUMERIC", line) || matches(b"LOGARITHMIC", line) {
                self.pstype = 1;
            } else if matches(b"CAR", line) {
                self.pstype = 2;
            } else if matches(b"GOEDECKER", line) {
                self.pstype = 3;
            }
        }
        if self.pstype == 0 {
            stdout.write_all(b"     read_cpmd: unknown type ")?;
            stdout.write_all(line)?;
            writeln!(stdout)?;
        }
        Ok(self.pstype != 0)
    }

    /// Z, Zv and XC. The answer is the next line, TYPE, or None at the end
    /// of the file.
    fn numbers_of_atom(&mut self, iunps: &mut RecordFile) -> Result<Option<Vec<u8>>> {
        for value in [&mut self.z, &mut self.zv] {
            let Some(mut text) = assignment(iunps) else {
                return Ok(None);
            };
            [*value] = record_reals(&mut text)?;
        }
        let Some(mut text) = assignment(iunps) else {
            return Ok(None);
        };
        ([self.ixc], _) = numbers::<i32, 1, f64, 1>(&mut text)?;
        Ok(iunps.read_record())
    }

    /// store info section for later perusal
    fn info(&mut self, iunps: &mut RecordFile) -> Result<bool> {
        let mut info_sect = Vec::new();
        while info_sect.len() < maxinfo {
            let Some(title) = iunps.read_record() else {
                break;
            };
            let title = FChar::<80>::from_bytes(&title);
            if matches(b"&END", title.trimmed_bytes()) {
                self.closed += 1;
                break;
            }
            info_sect.push(title);
        }
        allocate(&mut self.info_sect, "&INFO", info_sect)?;
        Ok(true)
    }

    fn potential(&mut self, iunps: &mut RecordFile, stdout: &mut impl Write) -> Result<bool> {
        let line = next_line(iunps)?;
        match self.pstype {
            1 => {
                let amesh_ = self.grid(&line)?;
                // determine the number of angular momenta
                let row = first_row(&next_line(iunps)?, lmaxx + 1);
                let row = row.ok_or("read_cpmd: no potential in a table")?;
                let vnl = self.table(iunps, row)?;
                self.lmax = vnl.len() as i32 - 1;
                allocate(&mut self.vnl, "&POTENTIAL", vnl)?;
                self.checked_grid(amesh_, stdout)
            }
            2 => self.car(iunps),
            3 => self.goedecker(iunps, stdout),
            _ => Ok(true),
        }
    }

    fn wavefunction(&mut self, iunps: &mut RecordFile, stdout: &mut impl Write) -> Result<bool> {
        let line = next_line(iunps)?;
        let amesh_ = self.grid(&line)?;
        // find number of atomic wavefunctions
        let Some(row) = first_row(&next_line(iunps)?, self.lmax + 1) else {
            return refuse(stdout, "at least one atomic wvfct should be present");
        };
        let chi = self.table(iunps, row)?;
        allocate(&mut self.chi, "&WAVEFUNCTION", chi)?;
        self.checked_grid(amesh_, stdout)
    }

    /// The number of points in the line before a table, and amesh_, which
    /// is negative if it is not in the line. The first table allocates r.
    fn grid(&mut self, line: &FChar<256>) -> Result<f64> {
        let both = numbers::<i32, 1, f64, 1>(&mut internal(line));
        let amesh_ = both.map_or(-1.0, |(_, [amesh_])| amesh_);
        [self.mesh] = record_integers(&mut internal(line))?;
        if !self.grid_read {
            self.r = vec![0.0; extent(self.mesh)];
        }
        Ok(amesh_)
    }

    /// The functions of a table, whose first row is known.
    fn table(&mut self, iunps: &mut RecordFile, mut row: Vec<f64>) -> Result<Vec<Vec<f64>>> {
        let mut functions = vec![Vec::new(); row.len() - 1];
        for i in 0..extent(self.mesh) {
            if i > 0 {
                row = record_vector(iunps, row.len())?;
            }
            self.set_radius(i, row[0])?;
            for (function, &value) in functions.iter_mut().zip(&row[1..]) {
                function.push(value);
            }
        }
        Ok(functions)
    }

    fn set_radius(&mut self, i: usize, value: f64) -> Result<()> {
        let r = self.r.get_mut(i);
        *r.ok_or("read_cpmd: a section has more points than the grid")? = value;
        Ok(())
    }

    /// Check the grid if it belongs to the first table.
    fn checked_grid(&mut self, amesh_: f64, stdout: &mut impl Write) -> Result<bool> {
        if !self.grid_read {
            let Some(amesh) = check_radial_grid(amesh_, &self.r, stdout)? else {
                return Ok(false);
            };
            self.amesh = amesh;
            self.grid_read = true;
        }
        Ok(true)
    }

    fn car(&mut self, iunps: &mut RecordFile) -> Result<bool> {
        let [alphaloc] = record_reals(iunps)?;
        // convert r_c's written in file to alpha's: alpha = 1/r_c^2
        self.alphaloc = 1.0 / square(alphaloc);
        self.lmax = -1;
        for l in 0..4 {
            let line = next_line(iunps)?;
            if matches(b"&END", line.trimmed_bytes()) {
                self.closed += 1;
                break;
            }
            let [alpha, a, b] = record_reals(&mut internal(&line))?;
            (self.alpha[l], self.a[l], self.b[l]) = (1.0 / square(alpha), a, b);
            self.lmax += 1;
        }
        if self.lmax < 0 {
            return Err("read_cpmd: no potential of the type CAR".into());
        }
        Ok(true)
    }

    /// One of the analytic potentials of CAR on the grid.
    fn analytic(&self, l: usize) -> Vec<f64> {
        let (alpha, a, b) = (self.alpha[l], self.a[l], self.b[l]);
        let value = |&r: &f64| {
            (a + b * square(r)) * (-alpha * square(r)).exp()
                - self.zv * erf(self.alphaloc.sqrt() * r) / r
        };
        self.r.iter().map(value).collect()
    }

    fn goedecker(&mut self, iunps: &mut RecordFile, stdout: &mut impl Write) -> Result<bool> {
        self.c = [0.0; 4];
        self.rl = [0.0; 4];
        self.nl = [0; 4];
        self.h = [[0.0; 6]; 4];
        let [lmax] = record_integers(iunps)?;
        self.lmax = lmax - 1;
        if self.lmax > lmaxx {
            return refuse(stdout, "incorrect lmax read");
        }
        [self.rc] = record_reals(iunps)?;
        let line = next_line(iunps)?;
        let [nc] = record_integers(&mut internal(&line))?;
        if nc > ncmax {
            return refuse(stdout, "incorrect nc read");
        }
        let c = record_vector(&mut internal(&line), extent(nc) + 1)?;
        self.c[..extent(nc)].copy_from_slice(&c[1..]);
        for l in 0..extent(self.lmax + 2) {
            let line = next_line(iunps)?;
            if matches(b"&END", line.trimmed_bytes()) {
                self.closed += 1;
                break;
            }
            if l >= self.nl.len() {
                return Err("read_cpmd: more than four angular momenta".into());
            }
            let ([rl], [nl]) = numbers(&mut internal(&line))?;
            (self.rl[l], self.nl[l]) = (rl, nl);
            if nl > nlmax {
                return refuse(stdout, "incorrect nl read");
            }
            if nl > 0 {
                let elements = extent(nl * (nl + 1) / 2);
                let h = record_vector(&mut internal(&line), elements + 2)?;
                self.h[l][..elements].copy_from_slice(&h[2..]);
            }
        }
        Ok(true)
    }

    fn core_correction(&mut self, iunps: &mut RecordFile, stdout: &mut impl Write) -> Result<bool> {
        let line = next_line(iunps)?;
        [self.mesh] = record_integers(iunps)?;
        self.nlcc = self.mesh > 0;
        if self.nlcc {
            if !matches(b"NUMERIC", line.trimmed_bytes()) {
                return refuse(stdout, "only NUMERIC core correction supported");
            }
            let mut rho_atc = Vec::new();
            let numbers = record_vector(iunps, 2 * extent(self.mesh))?;
            for (i, numbers) in numbers.chunks_exact(2).enumerate() {
                self.set_radius(i, numbers[0])?;
                rho_atc.push(numbers[1]);
            }
            allocate(&mut self.rho_atc, "&NLCC", rho_atc)?;
        }
        Ok(true)
    }

    fn default_grid(&mut self, stdout: &mut impl Write) -> Result<()> {
        let [xmin, amesh, rmax] = ANALYTICAL_GRID;
        let title = "A radial grid must be provided. We use the following one:";
        writeln!(stdout, "{title}")?;
        let title = "r_i = e^{xmin+(i-1)*dx}/Z, i=1,mesh, with parameters:";
        writeln!(stdout, "{title}")?;
        let parameters = "('Z=',f6.2,', xmin=',f6.2,' dx=',f8.4,' rmax=',f6.1)";
        let values = [self.z, xmin, amesh, rmax];
        stdout.write_all(formatted(parameters, &[], &values).as_bytes())?;
        self.r = analytical_grid(self.z)?;
        (self.mesh, self.amesh) = (self.r.len() as i32, amesh);
        let last = self.r.last().copied().unwrap_or_default();
        let size = formatted("(I4,' grid points, rmax=',f8.4)", &[self.mesh], &[last]);
        stdout.write_all(size.as_bytes())?;
        self.grid_read = true;
        Ok(())
    }

    /// NOTE: many CPMD pseudopotentials have additional (bogus) entries for
    /// pseudo-potential and wavefunction. In the 'report' they have the same
    /// rc and energy eigenvalue than the previous angular momentum. We need
    /// to be able to ignore that part or the resulting UPF file will be
    /// useless. So we first print the info section and ask for the LMAX to
    /// really use.
    fn convert_cpmd(
        &mut self,
        upf: &mut pseudo_upf,
        input: &mut impl BufRead,
        stdout: &mut impl Write,
    ) -> Result<()> {
        for info_sect in self.info_sect.iter().flatten() {
            stdout.write_all(info_sect.as_bytes())?;
            writeln!(stdout)?;
        }
        let goedecker = self.pstype == 3;
        // not actually used, except by write_upf to write a meaningful message
        let (mut lloc, mut rcloc) = (-3, 0.0);
        if !goedecker {
            ask(stdout, "('max L to use ( <= ',I1,' ) > ')", &[self.lmax])?;
            let [my_lmax] = integers(input)?;
            if my_lmax <= self.lmax && my_lmax >= 0 {
                self.lmax = my_lmax;
            }
            let question = "('local L ( <= ',I1,' ), Rc for local pot (au) > ')";
            ask(stdout, question, &[self.lmax])?;
            let mut answer = [ListValue::Integer(None), ListValue::Real(None)];
            let status = read_list(input, &mut answer)?;
            let (0, [ListValue::Integer(Some(l)), ListValue::Real(Some(radius))]) =
                (status, answer)
            else {
                return Err("missing or invalid local channel or radius".into());
            };
            (lloc, rcloc) = (l, radius);
        }

        let [generated, author, date] = if goedecker {
            [
                "Generated in analytical, separable form",
                "Goedecker/Hartwigsen/Hutter/Teter",
                "Phys.Rev.B58, 3641 (1998); B54, 1703 (1996)",
            ]
        } else {
            ["Generated using unknown code", "unknown", "unknown"]
        };
        upf.generated = Some(generated.into());
        upf.author = Some(author.into());
        upf.date = Some(date.into());
        upf.nv = Some("2.0.1".into());
        upf.comment = Some("Info: automatically converted from CPMD format".into());
        let number = integer_conversion(self.z, true).ok_or("convert_cpmd: invalid Z")?;
        let (psd, warning) = atom_name(number);
        stdout.write_all(&warning)?;
        upf.psd = Some(psd);
        // reasonable assumption
        upf.rel = Some(if self.z > 18.0 { "no" } else { "scalar" }.into());
        upf.typ = Some(if goedecker { "NC" } else { "SL" }.into());
        upf.tvanp = Some(false);
        upf.tpawp = Some(false);
        upf.tcoulombp = Some(false);
        upf.nlcc = Some(self.nlcc);
        let dft = self.functional(input, stdout)?;
        stdout.write_all(b"Assuming DFT: ")?;
        stdout.write_all(dft.trimmed_bytes())?;
        writeln!(stdout, " . Please check this is what you want")?;
        upf.dft = Some(dft);

        let mesh = self.mesh;
        let vnl = cut(self.vnl.take(), mesh)?;
        let chi = cut(self.chi.take(), mesh)?;
        let nwfc = chi.len() as i32;
        upf.zp = Some(self.zv);
        upf.etotps = Some(0.0);
        upf.ecutrho = Some(0.0);
        upf.ecutwfc = Some(0.0);
        local_channel(upf, self.lmax, lloc)?;
        upf.lmax_rho = Some(0);
        upf.nwfc = Some(nwfc);
        valence_orbitals(upf, input, stdout)?;

        logarithmic_grid(upf, self.r.clone(), self.amesh, self.z)?;
        let rho_atc = self.rho_atc.take().filter(|_| self.nlcc);
        let rho_atc = cut(rho_atc.map(|rho_atc| vec![rho_atc]), mesh)?.pop();
        core_charge(upf, rho_atc)?;
        upf.rcloc = Some(rcloc);
        if goedecker {
            let nl = &self.nl[..extent(self.lmax + 1)];
            upf.nbeta = Some(nl.iter().sum());
            self.convert_goedecker(upf, stdout)?;
        } else {
            semilocal_potentials(upf, &vnl)?;
            upf.nbeta = Some(self.lmax);
            if self.lmax > 0 {
                separable_projectors(upf, &vnl, &chi, 1.0)?;
            } else {
                // prevents funny errors when writing file
                upf.dion = array([self.lmax; 2], Vec::new())?;
            }
        }
        atomic_charge(upf, chi.concat())?;
        writeln!(stdout, "Pseudopotential successfully converted")?;
        Ok(())
    }

    /// The name of the functional. The original tests 1134 again for revPBE,
    /// but never gets there.
    fn functional(&self, input: &mut impl BufRead, stdout: &mut impl Write) -> Result<FChar<25>> {
        let name = match self.ixc {
            900 => {
                let warning = "Pade approx. not implemented! assuming Perdew-Zunger LDA";
                writeln!(stdout, "{warning}")?;
                "SLA-PZ-NOGX-NOGC"
            }
            1100 => "SLA-PZ-NOGX-NOGC",
            1111 => "SLA-PZ-B86-P88",
            1134 | 1434 => "SLA-PW-PBX-PBC",
            1197 => "PBESOL",
            1312 => "BLYP",
            362 => "OLYP",
            1372 => "XLYP",
            55 => "HCTH",
            ixc => {
                let question = "('Unknown DFT ixc=',i4,'. Please provide a DFT name > ')";
                ask(stdout, question, &[ixc])?;
                let mut answer = [character(None::<FChar<25>>)];
                let status = read_list(input, &mut answer)?;
                return match answer {
                    [ListValue::Character { value: Some(v), .. }] if status == 0 => {
                        Ok(FChar::from_bytes(&v))
                    }
                    _ => Err("missing name of the functional".into()),
                };
            }
        };
        Ok(name.into())
    }

    /// The local potential and the projectors of the type GOEDECKER.
    fn convert_goedecker(&self, upf: &mut pseudo_upf, stdout: &mut impl Write) -> Result<()> {
        let (mesh, r, [c1, c2, c3, c4]) = (self.mesh, &self.r, self.c);
        // the factor e2=2 converts from Hartree to Rydberg
        let vloc = r.iter().map(|r| {
            let x = r / self.rc;
            let x2 = square(x);
            e2 * (-self.zv * erf(x / 2.0_f64.sqrt()) / r
                + (-0.5 * x2).exp() * (c1 + x2 * (c2 + x2 * (c3 + x2 * c4))))
        });
        upf.vloc = array([mesh], vloc.collect())?;
        let nbeta = need(upf.nbeta, "nbeta")?;
        if nbeta <= 0 {
            upf.dion = array([nbeta; 2], Vec::new())?;
            return Ok(());
        }
        let mut projectors = Projectors::new(mesh, nbeta);
        for l in 0..=self.lmax {
            let (rl, h) = (self.rl[l as usize], &self.h[l as usize]);
            let nl = self.nl[l as usize];
            let mut ij = 0;
            for i in 1..=nl {
                let n = l + 2 * i;
                let fac = (2.0 * rl).sqrt() / (rl.powi(n) * mygamma(n, stdout)?.sqrt());
                let beta: Vec<f64> = r
                    .iter()
                    .map(|&r| {
                        let x2 = square(r / rl);
                        let beta = r.powi(l + 2 * (i - 1)) * (-0.5 * x2).exp() * fac * e2;
                        // ...remember: the beta functions in the UPF format
                        // ...have to be multiplied by a factor r !!!
                        beta * r
                    })
                    .collect();
                // look for index kbeta such that v(i)=0 if i>kbeta
                let Some(kbeta) = projector_end(&beta) else {
                    writeln!(stdout, "cpmd2upf: zero beta function?!?")?;
                    return Err(format!("convert_cpmd: zero beta function for l={l}, i={i}").into());
                };
                let els_beta = [b'0' + i as u8, l_to_spdf(l, None)];
                let iv = projectors.push(FChar::from_bytes(&els_beta), l, kbeta, beta)?;
                for jv in (iv..).take(extent(nl - i + 1)) {
                    let dion = h[ij] / e2;
                    projectors.couple(iv, jv, dion);
                    projectors.couple(jv, iv, dion);
                    ij += 1;
                }
            }
        }
        projectors.store_with_radii(upf)
    }
}

/// The values 1:mesh of functions that may have more points.
fn cut(functions: Option<Vec<Vec<f64>>>, mesh: i32) -> Result<Vec<Vec<f64>>> {
    let mut functions = functions.unwrap_or_default();
    for function in &mut functions {
        if function.len() < extent(mesh) {
            return Err("convert_cpmd: a section has fewer points than the grid".into());
        }
        function.truncate(extent(mesh));
    }
    Ok(functions)
}

/// get amesh if not available directly, check its value otherwise, and check
/// if the grid is what we expect. The answer is None for another grid.
fn check_radial_grid(amesh_: f64, r: &[f64], stdout: &mut impl Write) -> Result<Option<f64>> {
    let (Some(first), Some(last)) = (r.first(), r.last()) else {
        return Err("check_radial_grid: no radial grid".into());
    };
    let mesh = r.len() as i32;
    let size = formatted("('Radial grid r(i) has ',i4,' points')", &[mesh], &[]);
    stdout.write_all(size.as_bytes())?;
    let title = "Assuming log radial grid: r(i)=exp[(i-1)*amesh]*r(1), with:";
    writeln!(stdout, "{title}")?;
    let mut amesh = (last / first).ln() / f64::from(mesh - 1);
    let origin = if amesh_ < 0.0 {
        "log (r(mesh)/r(1))/(mesh-1)"
    } else if (amesh - amesh_).abs() > 1.0E-5 {
        // not clear whether the value of amesh read from file
        // matches the above definition, or if it is exp(amesh) ...
        if (amesh - amesh_.exp()).abs() < 1.0E-5 {
            amesh = amesh_.ln();
            "log (value read from file)"
        } else {
            writeln!(stdout, "check_radial_grid:  unknown real-space grid")?;
            return Ok(None);
        }
    } else {
        amesh = amesh_;
        "value read from file"
    };
    let value = formatted("(f10.6)", &[], &[amesh]);
    write!(stdout, "amesh = {origin} = {value}")?;
    for (i, r) in (1..).zip(r).skip(1) {
        let expected = (f64::from(i - 1) * amesh).exp() * first;
        if (r - expected).abs() > 1.0E-5 {
            let message = "('check_radial_grid: grid point ',i4,', found ',f10.6,\
                           ', expected ',f10.6)";
            let message = formatted(message, &[i], &[*r, expected]);
            stdout.write_all(message.as_bytes())?;
            return Ok(None);
        }
    }
    Ok(Some(amesh))
}

/// mygamma(n)  = \Gamma(n-1/2) = sqrt(pi)*(2n-3)!!/2**(n-1)
pub(super) fn mygamma(n: i32, stdout: &mut impl Write) -> Result<f64> {
    if n < 2 {
        writeln!(stdout, "mygamma: unexpected input argument")?;
    }
    let mut mygamma = pi.sqrt() / 2.0_f64.powi(n - 1);
    // next factor is (2n-3)!!
    for i in (1..=2 * n - 3).rev().step_by(2) {
        mygamma *= f64::from(i);
    }
    Ok(mygamma)
}

#[cfg(test)]
mod tests {
    use super::super::converters::tests::{CHANNELS, check_channels, convert, table};
    use super::super::quadrature::simpson;
    use super::super::storage::{column, element};
    use super::*;

    const AMESH: &str = "0.69314718";

    /// A file with the sections &ATOM, &INFO and &POTENTIAL.
    fn file(ixc: i32, kind: &str, potential: &str) -> String {
        format!(
            "&ATOM\n Z  =  1\n ZV =  1\n XC = {ixc}   .666667\n \
             TYPE = NORMCONSERVING {kind}\n&END\n&INFO\n one electron\n&END\n\
             &POTENTIAL\n{potential}&END\n"
        )
    }

    fn wavefunctions(count: usize) -> String {
        format!("&WAVEFUNCTION\n 5\n{}&END\n", table(&vec![[1.0; 5]; count]))
    }

    fn numeric(potentials: &[[f64; 5]]) -> String {
        let potential = format!(" 5 {AMESH}\n{}", table(potentials));
        file(1134, "NUMERIC", &potential) + &wavefunctions(potentials.len())
    }

    #[test]
    fn tables_become_a_separable_potential() {
        let answers = "1\n1 0.5\n1s 1.0\n2p 0\n";
        let (ierr, upf, text) = convert(Cpmd::read_cpmd, &numeric(&CHANNELS), answers).unwrap();
        let expected = [
            "Radial grid r(i) has    5 points\n",
            "Assuming log radial grid: r(i)=exp[(i-1)*amesh]*r(1), with:\n",
            "amesh = value read from file =   0.693147\n",
            &format!("{:80}\n", " one electron"),
            "max L to use ( <= 1 ) > local L ( <= 1 ), Rc for local pot (au) > ",
            "Assuming DFT: SLA-PW-PBX-PBC . Please check this is what you want\n",
            "Wavefunction # 1: label (e.g. 4s), occupancy > ",
            "Wavefunction # 2: label (e.g. 4s), occupancy > ",
            "Pseudopotential successfully converted\n",
        ];
        assert_eq!((ierr, text), (0, expected.concat()));
        check_channels(&upf);
        assert_eq!(upf.dx, AMESH.parse().ok());
        assert_eq!([upf.xmin, upf.rmax], [0.0, 16.0].map(Some));
        assert_eq!([upf.zmesh, upf.zp, upf.rcloc], [1.0, 1.0, 0.5].map(Some));
        assert_eq!((upf.psd, upf.typ), (Some(" H".into()), Some("SL".into())));
        assert_eq!(upf.rel, Some("scalar".into()));
    }

    #[test]
    fn a_smaller_lmax_leaves_no_room_for_the_other_wavefunctions() {
        let potentials = [CHANNELS[0], CHANNELS[1], CHANNELS[0]];
        let answers = "1\n1 0.5\n1s 1.0\n2p 0\n3d 0\n";
        let error = convert(Cpmd::read_cpmd, &numeric(&potentials), answers).unwrap_err();
        assert_eq!(error.to_string(), "more than 1 projectors");
    }

    fn goedecker_file(channel: &str) -> String {
        let potential = format!(" GOEDECKER\n 1  LMAX\n 0.5  RC\n 1 -1.0  #C\n {channel}  H(s)\n");
        file(900, "GOEDECKER", &potential)
    }

    #[test]
    fn goedecker_projectors_are_normalized_on_the_default_grid() {
        let file = goedecker_file("0.5 1 4.0");
        let (ierr, upf, text) = convert(Cpmd::read_cpmd, &file, "").unwrap();
        let expected = [
            "A radial grid must be provided. We use the following one:\n",
            "r_i = e^{xmin+(i-1)*dx}/Z, i=1,mesh, with parameters:\n",
            "Z=  1.00, xmin= -7.00 dx=  0.0125 rmax= 100.0\n",
            " 929 grid points, rmax= 99.4843\n",
            "Notice: atomic wfcs not found\n",
            &format!("{:80}\n", " one electron"),
            "Pade approx. not implemented! assuming Perdew-Zunger LDA\n",
            "Assuming DFT: SLA-PZ-NOGX-NOGC . Please check this is what you want\n",
            "Pseudopotential successfully converted\n",
        ];
        assert_eq!((ierr, text), (0, expected.concat()));
        let sizes = [upf.nwfc, upf.nbeta, upf.lmax, upf.lloc];
        assert_eq!(sizes, [0, 1, 0, -3].map(Some));
        assert_eq!(column(&upf.els_beta, 1, [1]).unwrap(), ["1S".into()]);
        assert_eq!(element(&upf.dion, [1, 1]).unwrap(), 2.0);
        // The potential of the ion far from it, and the norm e2**2.
        let radius = upf.rmax.unwrap();
        assert_eq!(element(&upf.vloc, [929]).unwrap(), -2.0 / radius);
        let beta = column(&upf.beta, 929, [1, 1]).unwrap();
        let squares: Vec<f64> = beta.iter().map(|beta| beta * beta).collect();
        let norm = simpson(929, &squares, column(&upf.rab, 929, [1]).unwrap()).unwrap();
        assert!((norm - 4.0).abs() < 1.0e-6);
    }

    #[test]
    fn a_zero_goedecker_projector_stops_before_the_charge_is_written() {
        // The first radius is already more than 900 times the projector width.
        let file = goedecker_file("1.0e-6 1 4.0");
        let (error, upf, text) = convert(
            |cpmd: &mut Cpmd, file, upf, input, stdout| {
                Ok(cpmd.read_cpmd(file, upf, input, stdout).unwrap_err())
            },
            &file,
            "",
        )
        .unwrap();
        assert_eq!(
            error.to_string(),
            "convert_cpmd: zero beta function for l=0, i=1"
        );
        assert!(text.ends_with("cpmd2upf: zero beta function?!?\n"));
        assert!(!text.contains("Pseudopotential successfully converted"));
        assert_eq!(upf.nbeta, Some(1));
        assert!(upf.rho_at.is_none());
    }

    #[test]
    fn a_local_goedecker_potential_needs_no_projectors() {
        let file = goedecker_file("0.5 0");
        let (ierr, upf, text) = convert(Cpmd::read_cpmd, &file, "").unwrap();
        assert_eq!((ierr, upf.nbeta), (0, Some(0)));
        assert_eq!(upf.dion.unwrap().shape(), [0, 0]);
        let charge = column(&upf.rho_at, upf.mesh.unwrap(), [1]).unwrap();
        assert!(!charge.is_empty() && charge.iter().all(|&rho| rho == 0.0));
        assert!(text.ends_with("Pseudopotential successfully converted\n"));
    }

    #[test]
    fn a_second_info_section_is_rejected() {
        let file = goedecker_file("0.5 0") + "&INFO\n replacement\n&END\n";
        let error = convert(Cpmd::read_cpmd, &file, "").unwrap_err();
        assert_eq!(error.to_string(), "read_cpmd: a second section &INFO");
    }

    #[test]
    fn car_potentials_are_evaluated_on_the_grid_of_the_wavefunctions() {
        let potential = " CAR\n 0.5\n 0.5 1.0 0.0\n";
        let file = file(1312, "CAR", potential) + &wavefunctions(1);
        let answers = "0\n0 0.5\n1s 1.0\n";
        let (_, upf, text) = convert(Cpmd::read_cpmd, &file, answers).unwrap();
        assert!(text.contains("amesh = log (r(mesh)/r(1))/(mesh-1) =   0.693147\n"));
        // 2 (exp(-4) - erf(2)) at r = 1
        let vloc = element(&upf.vloc, [1]).unwrap();
        assert!((vloc + 1.954013252260437).abs() < 1.0e-14);
        assert_eq!([upf.lmax, upf.nbeta], [-1, 0].map(Some));
        assert_eq!(upf.dft, Some("BLYP".into()));
    }

    #[test]
    fn incomplete_files_are_refused_with_a_message() {
        let numeric = numeric(&CHANNELS);
        let second_end = numeric.clone() + "&END\n";
        let grid = numeric.replacen(" 4.0 ", " 5.0 ", 1);
        for (file, message) in [
            (
                file(1134, "OTHER", ""),
                "     read_cpmd: unknown type  TYPE = NORMCONSERVING OTHER\n",
            ),
            (
                file(1134, "CAR", " CAR\n 0.5\n 0.5 1.0 0.0\n"),
                "     read_cpmd: some &FIELD card missing\n",
            ),
            (second_end, "     read_cpmd: some &END card missing\n"),
            (
                grid,
                "check_radial_grid: grid point    3, found   5.000000, expected   4.000000\n",
            ),
        ] {
            let (ierr, _, text) = convert(Cpmd::read_cpmd, &file, "").unwrap();
            assert_eq!(ierr, 1);
            assert!(text.ends_with(message), "{text}");
        }
    }

    #[test]
    fn mygamma_is_the_gamma_function_of_half_integers() {
        // sqrt(pi)/2 and 15 sqrt(pi)/8
        for (n, expected) in [(2, 0.886226925452758), (4, 3.3233509704478426)] {
            let value = mygamma(n, &mut Vec::new()).unwrap();
            assert!((value - expected).abs() < 1.0e-14, "{n}: {value}");
        }
    }
}
