//! QE 7.6 PHonon/PH/matdyn.f90, Copyright (C) 2001-2012 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Phonon frequencies and modes at any q point from interatomic force
//! constants, their density of states, and the linewidths due to the
//! electron-phonon interaction. The variables with the suffix _blk refer to
//! the original cell, the others to the cell of the calculation, which can
//! be a supercell. The other routines of this source are in `ph::readfc`,
//! `ph::ifconstants`, `ph::setupmat`, `ph::a2Fdos` and `ph::dynamics`.
//!
//! Not included are q points given by the names of high-symmetry points,
//! the symmetry of noncollinear magnetic crystals, and the messages at the
//! start and at the end of a QE program.

#![allow(
    non_snake_case,
    non_upper_case_globals,
    reason = "Keep the original names"
)]

use super::{
    a2Fdos::{a2Fdos, dos_gam},
    displacement::modulus,
    do_q2r::{Q2rControl, do_q2r},
    dynamics::dos_broad,
    find_mode_sym::{ModeLabels, find_mode_sym_new},
    geometry::{Cartesian, Tensor, difference},
    init_representations::SmallGroup,
    io_dyn_mat::{DynMatHeader, has_xml},
    io_dyn_mat_old::write_dyn_on_file,
    prepare_sym_analysis::prepare_sym_analysis,
    q_points::plot_lines,
    readfc::{InteratomicForces, read_xml, readfc, writefc},
    response::generate_k_along_lines,
    rigid::{Splitting, dyndiag, nonanal, nonanal_ifc},
    setupmat::{Interpolation, Supercell},
    symmetry::cartesian,
    write_eigenvectors::{frequency, open, write_eigenvectors, writemodes},
    write_epsilon_and_zeu::write_epsilon_and_zeu,
};
use crate::blas::ZDOTC;
use crate::cell::dot;
use crate::constants::{AMU_RY, RY_TO_CMM1, eps8};
use crate::diagnostics::QeError;
use crate::fortran::format::Format;
use crate::fortran::formatted_write::{formatted, list_integer, list_number, write_formatted};
use crate::fortran::list_read::ListValue;
use crate::fortran::stream::{Result, filename_record, integers, reals, vector_and_integer};
use crate::fortran::{ArrayError, Complex64 as Z, FArray, FChar, integer_conversion};
use crate::precision::complex_product;
use crate::pw::{
    cartesian_column,
    geometry::{kpoint_grid, residual},
    ktetra::tetra_init,
    nonlocal::dimension,
    read_namelists_module::{Section, text},
    symm_base::{Symmetry, s_axis_to_cart},
};
use crate::tools::inpfile::input_from_file;
use crate::xc::error::xclib_infomsg;
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufRead, BufWriter, Write};

/// Largest number of species in the arrays of the program.
const ntypx: usize = 10;

fn failure(message: &'static str, code: i32) -> QeError {
    QeError {
        routine: "matdyn",
        message,
        code,
    }
}

/// The settings of the program. The names have no trailing blanks.
struct MatdynControl {
    flfrc: String,
    amass: [f64; ntypx],
    asr: FChar<10>,
    flfrq: String,
    flvec: String,
    fleig: String,
    fldyn: String,
    fltau: String,
    fldos: String,
    at: Tensor,
    l: [i32; 3],
    ntyp: i32,
    readtau: bool,
    dos: bool,
    nk: [i32; 3],
    ndos: i32,
    DeltaE: f64,
    degauss: f64,
    la2F: bool,
    el_ph_nsigma: i32,
    q_in_band_form: bool,
    q_in_cryst_coord: bool,
    eigen_similarity: bool,
    na_ifc: bool,
    fd: bool,
    nosym: bool,
    loto_2d: bool,
    loto_disable: bool,
    huang: bool,
    read_lr: bool,
    write_frc: bool,
    fildyn: String,
    fildyn_prefix: String,
    remove_interaction_blocks: bool,
}

impl MatdynControl {
    fn read(input: &mut impl BufRead) -> Result<Self> {
        let missing = failure("reading input namelist", 1);
        let mut settings = Section::from_input(input, "input")?.ok_or(missing)?;
        let mut amass = [0.0; ntypx];
        settings.indexed_reals("amass", &mut amass)?;
        let mut at = [[0.0; 3]; 3];
        for (j, column) in (1..).zip(&mut at) {
            for (i, element) in (1..).zip(column) {
                *element = settings.optional_real(&format!("at({i},{j})"), 0.0)?;
            }
        }
        // This setting selects among the names of the q points.
        settings.0.remove("point_label_type");
        let control = Self {
            flfrc: text::<256>(&mut settings, "flfrc", ""),
            amass,
            asr: FChar::from(text::<10>(&mut settings, "asr", "no").as_str()),
            flfrq: text::<256>(&mut settings, "flfrq", "matdyn.freq"),
            flvec: text::<256>(&mut settings, "flvec", "matdyn.modes"),
            fleig: text::<256>(&mut settings, "fleig", ""),
            fldyn: text::<256>(&mut settings, "fldyn", ""),
            fltau: text::<256>(&mut settings, "fltau", ""),
            fldos: text::<256>(&mut settings, "fldos", "matdyn.dos"),
            at,
            l: [
                settings.optional_integer("l1", 1)?,
                settings.optional_integer("l2", 1)?,
                settings.optional_integer("l3", 1)?,
            ],
            ntyp: settings.optional_integer("ntyp", 0)?,
            readtau: settings.logical("readtau", false)?,
            dos: settings.logical("dos", false)?,
            nk: [
                settings.optional_integer("nk1", 0)?,
                settings.optional_integer("nk2", 0)?,
                settings.optional_integer("nk3", 0)?,
            ],
            ndos: settings.optional_integer("ndos", 1)?,
            DeltaE: settings.optional_real("deltae", 1.0)?,
            degauss: settings.optional_real("degauss", 0.0)?,
            la2F: settings.logical("la2f", false)?,
            el_ph_nsigma: settings.optional_integer("el_ph_nsigma", 10)?,
            q_in_band_form: settings.logical("q_in_band_form", false)?,
            q_in_cryst_coord: settings.logical("q_in_cryst_coord", false)?,
            eigen_similarity: settings.logical("eigen_similarity", false)?,
            na_ifc: settings.logical("na_ifc", false)?,
            fd: settings.logical("fd", false)?,
            nosym: settings.logical("nosym", false)?,
            loto_2d: settings.logical("loto_2d", false)?,
            loto_disable: settings.logical("loto_disable", false)?,
            huang: settings.logical("huang", true)?,
            read_lr: settings.logical("read_lr", false)?,
            write_frc: settings.logical("write_frc", false)?,
            fildyn: text::<256>(&mut settings, "fildyn", ""),
            fildyn_prefix: text::<256>(&mut settings, "fildyn_prefix", ""),
            remove_interaction_blocks: settings.logical("remove_interaction_blocks", false)?,
        };
        settings.end()?;
        Ok(control)
    }

    /// The calculation of the force constants from dynamical matrices that
    /// precedes the interpolation.
    fn q2r(&self) -> Q2rControl {
        Q2rControl {
            fildyn: self.fildyn.clone(),
            flfrc: self.flfrc.clone(),
            prefix: self.fildyn_prefix.clone(),
            zasr: self.asr,
            la2F: self.la2F,
            loto_2d: self.loto_2d,
            write_lr: self.read_lr,
            remove_interaction_blocks: self.remove_interaction_blocks,
            el_ph_nsigma: self.el_ph_nsigma,
        }
    }

    /// The number of species and their masses in atomic mass units, from the
    /// input or from the file of force constants.
    fn masses(
        &self,
        header: &DynMatHeader,
        output: &mut impl Write,
    ) -> Result<(usize, [f64; ntypx])> {
        if self.ntyp < 0 {
            return Err(failure("wrong ntyp ", self.ntyp.saturating_abs()).into());
        }
        let ntyp = match self.ntyp as usize {
            0 => header.ntyp,
            ntyp => ntyp,
        };
        if ntyp.max(header.ntyp) > ntypx {
            return Err(format!("matdyn: more than {ntypx} species").into());
        }
        let mut masses = self.amass;
        for (nt, amass) in masses[..ntyp].iter_mut().enumerate() {
            let it = nt as i32 + 1;
            if *amass < 0.0 {
                return Err(failure("wrong mass in the namelist", it).into());
            }
            if *amass == 0.0 {
                let Some(&amass_blk) = header.amass.get(nt) else {
                    return Err(failure("missing mass in the namelist", it).into());
                };
                // The name of the file fills its variable.
                writeln!(
                    output,
                    " mass for atomic type {it:3} not given; uses mass from file {:<256}",
                    self.flfrc
                )?;
                *amass = amass_blk;
            }
        }
        Ok((ntyp, masses))
    }

    /// The lattice vectors of the (super)cell.
    fn lattice(&self, at_blk: &Tensor) -> Result<Tensor> {
        if self.at.as_flattened().iter().any(|&at| at != 0.0) {
            return Ok(self.at);
        }
        if self.l.iter().any(|&l| l <= 0) {
            return Err(failure(" wrong l1,l2 or l3", 1).into());
        }
        Ok(std::array::from_fn(|i| {
            at_blk[i].map(|at| at * f64::from(self.l[i]))
        }))
    }
}

/// A list of q points in units of 2 pi / alat.
pub struct QList {
    pub q: Vec<Cartesian>,
    /// The weight of each point in an integral over the Brillouin zone, or
    /// the length of the path up to it.
    pub wq: Vec<f64>,
    /// The positions in the list of the corners of the tetrahedra. Only a
    /// uniform grid has them.
    pub tetra: Vec<[usize; 4]>,
}

/// The energies Emin, Emin + DeltaE, ... of a density of states.
#[derive(Clone, Copy)]
pub struct Energies {
    pub Emin: f64,
    pub DeltaE: f64,
    pub ndos: i32,
}

/// The program matdyn. The namelist, the positions of the atoms and the q
/// points come from the file named on the command line or from the standard
/// input.
pub fn matdyn(args: &[OsString], input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    let input = &mut input_from_file(args, input, output)?;
    let mut control = MatdynControl::read(input)?;
    if control.loto_2d && control.loto_disable {
        return Err(failure("loto_2d and loto_disable cannot be both true", 1).into());
    }
    if !control.fildyn.is_empty() {
        output.write_all(b"\n     fildyn has been provided, running q2r...\n")?;
        do_q2r(&control.q2r(), input, output)?;
    }
    let xmlifc = has_xml(&mut control.flfrc);
    let mut constants = if xmlifc {
        read_xml(&control.flfrc, control.read_lr, output)?
    } else {
        readfc(&control.flfrc, control.read_lr, output)?
    };
    let header = &constants.header;
    if xmlifc && header.nspin_mag == 4 {
        return Err("matdyn: the symmetry of a noncollinear crystal is not supported".into());
    }

    // Set up the (super)cell.
    let (ntyp, amass) = control.masses(header, output)?;
    let mut cell = Supercell::new(control.lattice(&header.at)?, header, output)?;
    if control.readtau {
        cell.read_tau(ntyp, header, input)?;
    } else {
        cell.set_tau(header)?;
    }
    if cell.ityp.iter().any(|&nt| amass[nt] == 0.0) {
        return Err("matdyn: an atom without a mass".into());
    }
    if !control.fltau.is_empty() {
        cell.write_tau(&control.fltau)?;
    }
    let points = if !control.dos {
        read_q_points(&control, &cell.bg, input)?
    } else if control.nk.iter().all(|&nk| nk > 0) {
        gen_qpoints(&cell, control.nk, control.nosym, output)?
    } else {
        return Err(failure("specify correct q-point grid!", 1).into());
    };

    let asr = control.asr.trimmed_bytes();
    let mut charges = header.zstareu.as_flattened().as_flattened().iter();
    if asr == b"all" && charges.any(|zeu| zeu.abs() > 1.0e-5) && !control.read_lr {
        output.write_all(LONG_RANGE_WARNING.as_bytes())?;
    }
    if asr != b"no" {
        constants.enforce(&control.asr, control.huang, output)?;
    }
    if control.write_frc {
        writefc(&control.flfrc, xmlifc, &constants)?;
    }

    let files = OutputFiles::open(&control)?;
    let mut symmetry = None;
    if xmlifc {
        symmetry = Some(find_symmetry(&cell, output)?);
    }
    let interpolation = Interpolation::new(&constants, &cell, control.fd, output)?;
    let calculation = Calculation {
        control: &control,
        constants: &constants,
        cell: &cell,
        interpolation: &interpolation,
        amass: &amass,
    };
    let modes = calculation.modes(symmetry, files, &points.q, output)?;
    let freq: Vec<_> = modes
        .w2
        .iter()
        .map(|&w2| frequency(w2) * RY_TO_CMM1)
        .collect();
    if !control.flfrq.is_empty() {
        write_frequencies(&control.flfrq, &points, &freq)?;
        if xmlifc {
            write_representations(&control.flfrq, &points.q, &modes)?;
        }
    }
    let mut energies = None;
    if let Some(projections) = modes.projections {
        energies = Some(phonon_dos(&control, &points, &freq, projections)?);
    }
    if control.la2F {
        // Convert the frequencies to Ry.
        let freq: Vec<_> = freq.iter().map(|freq| freq / RY_TO_CMM1).collect();
        let energies = energies.map(|energies| Energies {
            Emin: energies.Emin / RY_TO_CMM1,
            DeltaE: energies.DeltaE / RY_TO_CMM1,
            ..energies
        });
        a2Fdos(
            "",
            control.el_ph_nsigma,
            &control.asr,
            control.huang,
            &constants,
            &interpolation,
            &points,
            &freq,
            &modes.z,
            energies.as_ref(),
            output,
        )?;
    }
    if asr == b"all" {
        writeln!(output, "\n{CITATION:>117.117}\n")?;
    }
    Ok(())
}

const LONG_RANGE_WARNING: &str = r"
     WARNING: To use asr = 'all' for infrared-active solids, i.e., solids with nonzero
     Born effective charge, one must set read_lr = .true. in the matdyn.x input. Also,
     the flfrc file must have been constructed with write_lr = .true. in the q2r.x input.
     If the system is infrared inactive and you have nonzero Born effective charge due to
     numerical noise, you can ignore this warning.

";

/// The backslash belongs to the text of the original.
const CITATION: &str = concat!(
    r#"  You are using asr="all", please consider citing "#,
    r"C. Lin, S. Ponc\'e and N. Marzari, npj Comput Mater 8, 236 (2022)."
);

/// The operations of the crystal, without fractional translations if the
/// cell is a supercell of a smaller one.
fn find_symmetry(cell: &Supercell, output: &mut impl Write) -> Result<Symmetry> {
    let symmetry = Symmetry::crystal(cell.at, cell.bg, &cell.tau, &cell.ityp, false)?;
    if let Some(ft) = symmetry.supercell {
        let found = "5x,'Found identity + (',3f8.4,') symmetry'";
        let disabled = "5x,'This is a supercell, fractional translations are disabled'";
        let report = formatted(&format!("({found},/,{disabled})"), &[], &ft);
        output.write_all(report.as_bytes())?;
    }
    Ok(symmetry)
}

/// The points of a uniform grid that the crystal symmetry leaves, with their
/// weights and the tetrahedra. nosym uses neither the operations of the
/// crystal nor time reversal.
fn gen_qpoints(
    cell: &Supercell,
    nk: [i32; 3],
    nosym: bool,
    output: &mut impl Write,
) -> Result<QList> {
    let mut symmetry = find_symmetry(cell, output)?;
    let mut nrot = symmetry.nrot;
    if nosym {
        nrot = 1;
        symmetry.apply_switches(false, true, true);
    }
    let [nk1, nk2, nk3] = nk;
    let nqx = nk1.checked_mul(nk2).and_then(|n| n.checked_mul(nk3));
    let mut list = kpoint_grid(
        dimension(nrot)?,
        symmetry.time_reversal,
        false,
        &symmetry.s,
        &symmetry.t_rev,
        &cell.bg,
        nqx.ok_or(ArrayError::SizeOverflow)?,
        0,
        0,
        0,
        nk1,
        nk2,
        nk3,
        0,
    )?;
    symmetry.irreducible_BZ(nrot, symmetry.nsym, symmetry.time_reversal, &mut list)?;
    let mut q = Vec::new();
    for ik in 1..=list.nks {
        q.push(cartesian_column(&list.xk, ik)?);
    }
    let tetra = tetra_init(symmetry.nsym, &symmetry, [0; 3], nk, &mut q)?;
    let wq = list.wk.ok_or("missing weights of the q points")?;
    let wq = wq.as_defined_slice()?.to_vec();
    Ok(QList { q, wq, tetra })
}

/// Read the q points, or the ends of the lines of a path, each with the
/// number of points up to the next one.
fn read_q_points(control: &MatdynControl, bg: &Tensor, input: &mut impl BufRead) -> Result<QList> {
    let [nq] = integers(input)?;
    if nq < 1 {
        return Err("matdyn: at least one q point is needed".into());
    }
    let (mut q, mut nqb) = (Vec::new(), Vec::new());
    for _ in 0..nq {
        if control.q_in_band_form {
            let (point, points) = read_corner(input)?;
            q.push(point);
            nqb.push(points);
        } else {
            q.push(reals(input)?);
        }
    }
    if control.q_in_cryst_coord {
        for q in &mut q {
            *q = cartesian(bg, *q);
        }
    }
    let mut wq = vec![0.0; q.len()];
    if control.q_in_band_form {
        (q, wq) = generate_k_along_lines(&q, &nqb)?;
    }
    let tetra = Vec::new();
    Ok(QList { q, wq, tetra })
}

/// The coordinates of one corner of a path and the number after them. Text
/// that follows is ignored, and so are blank lines and those that begin
/// with the character #.
fn read_corner(input: &mut impl BufRead) -> Result<(Cartesian, i32)> {
    let line = loop {
        if input.fill_buf()?.is_empty() {
            return Err(failure("Missing lines", 1).into());
        }
        let line = filename_record::<256>(input)?;
        if !line.trimmed_bytes().is_empty() && line.as_bytes()[0] != b'#' {
            break line;
        }
    };
    // A digit, a sign or a dot begins the coordinates. The range of the
    // original for a letter includes the characters between Z and a.
    let mut bytes = line.as_bytes().iter().copied();
    let first = bytes
        .find(|byte| byte.is_ascii_digit() || matches!(byte, b'+' | b'-' | b'.' | b'A'..=b'z'));
    match first {
        Some(b'A'..=b'z') => Err("matdyn: names of q points are not supported".into()),
        None => Err("matdyn: a corner of the path has no coordinates".into()),
        Some(_) => vector_and_integer(&mut &line.as_bytes()[..]),
    }
}

/// The direction q => 0 for the nonanalytic term at the point n of the
/// list, with the length of the vector it comes from. This is the step to
/// the next point if n is the first point or the previous one is zero as
/// well, otherwise the step from the previous one.
fn direction(q: &[Cartesian], n: usize) -> (Cartesian, f64) {
    let first = n == 0 || q[n - 1] == [0.0; 3];
    let mut qhat = if first && n + 1 < q.len() {
        difference(q[n], q[n + 1])
    } else if n > 0 {
        difference(q[n], q[n - 1])
    } else {
        [0.0; 3]
    };
    let qh = dot(qhat, qhat).sqrt();
    if qh != 0.0 {
        qhat = qhat.map(|qhat| qhat / qh);
    }
    (qhat, qh)
}

fn warn(splitting: Splitting, output: &mut impl Write) -> Result<()> {
    if let Some(warning) = splitting.warning() {
        writeln!(output, "{warning}")?;
    }
    Ok(())
}

/// The files with the results of every q point. A blank name leaves out the
/// file.
struct OutputFiles {
    /// The frequencies with the displacements and with the eigenvectors.
    iout: Option<BufWriter<File>>,
    iout_eig: Option<BufWriter<File>>,
    /// The dynamical matrices.
    iout_dyn: Option<BufWriter<File>>,
    /// The displacements in full precision.
    dyna2F: Option<BufWriter<File>>,
}

impl OutputFiles {
    fn open(control: &MatdynControl) -> Result<Self> {
        let optional = |name: &str| -> Result<Option<BufWriter<File>>> {
            if name.is_empty() {
                return Ok(None);
            }
            Ok(Some(open(name.as_bytes())?))
        };
        Ok(Self {
            iout: optional(&control.flvec)?,
            iout_dyn: optional(&control.fldyn)?,
            iout_eig: optional(&control.fleig)?,
            dyna2F: optional(if control.la2F { "dyna2F" } else { "" })?,
        })
    }
}

/// The part of the modes that belongs to each atom, for a density of states.
enum Projections {
    /// The weights dynq(3*nat,nq) of every atom.
    Tetrahedra(Vec<Vec<f64>>),
    /// The real parts zq(nq,3*nat,3*nat) of the eigenvectors.
    Broadening(Vec<f64>),
}

impl Projections {
    fn new(nq: usize, nat: usize, degauss: f64) -> Self {
        if degauss == 0.0 {
            Self::Tetrahedra(vec![Vec::new(); nat])
        } else {
            Self::Broadening(vec![0.0; nq * 9 * nat * nat])
        }
    }

    /// Store the displacements z at the point n of nq points. `mass` lists
    /// the masses of the atoms.
    fn store(&mut self, n: usize, nq: usize, z: &[Z], mass: &[f64]) {
        let nmodes = 3 * mass.len();
        match self {
            Self::Tetrahedra(dynq) => {
                for (na, dynq) in dynq.iter_mut().enumerate() {
                    for z in z.chunks_exact(nmodes) {
                        let mut norm = 0.0;
                        for &z in &z[3 * na..][..3] {
                            norm += complex_product(z.conj(), z).re;
                        }
                        dynq.push(norm * AMU_RY * mass[na]);
                    }
                }
            }
            Self::Broadening(zq) => {
                for (index, z) in z.iter().enumerate() {
                    let mass = mass[index % nmodes / 3];
                    zq[n + nq * index] = z.re * (AMU_RY * mass).sqrt();
                }
            }
        }
    }
}

/// The modes at all q points.
struct Modes {
    /// The squared frequencies w2(3*nat,nq) in Ry^2.
    w2: Vec<f64>,
    /// The displacements z(3*nat,3*nat) at each point, only with la2F.
    z: Vec<Vec<Z>>,
    /// Only with dos.
    projections: Option<Projections>,
    /// The representation num_rap_mode(3*nat,nq) of each mode, -1 where it
    /// was not searched.
    num_rap_mode: Vec<i32>,
    /// Whether the point group of q changes at this point.
    high_sym: Vec<bool>,
}

/// The input, the crystal and the masses of its species.
struct Calculation<'a> {
    control: &'a MatdynControl,
    constants: &'a InteratomicForces,
    cell: &'a Supercell,
    interpolation: &'a Interpolation,
    amass: &'a [f64],
}

impl Calculation<'_> {
    /// The dynamical matrix at the point n of the list, and whether it has
    /// the nonanalytic term for a direction. This is the case where q is a
    /// reciprocal lattice vector, unless the input or missing effective
    /// charges prevent it.
    fn dynamical_matrix(
        &self,
        q: &[Cartesian],
        n: usize,
        output: &mut impl Write,
    ) -> Result<(Vec<Z>, bool)> {
        let Self {
            control,
            constants,
            cell,
            interpolation,
            ..
        } = self;
        let Interpolation { epsil, zeu, .. } = interpolation;
        let (itau_blk, omega) = (&cell.itau_blk, cell.omega);
        let nat = dimension(cell.tau.len())?;
        let nat_blk = dimension(constants.header.nat)?;
        let xq = q[n];
        let mut f_of_q = None;
        if control.na_ifc {
            let mut qq = dot(xq, xq).sqrt();
            if qq < 1.0e-8 {
                qq = 1.0;
            }
            let qhat = xq.map(|q| q / qq);
            let [nr1, nr2, nr3] = constants.nr;
            let mut term = vec![Z::default(); 9 * cell.tau.len() * cell.tau.len()];
            let splitting = nonanal_ifc(
                nat,
                nat_blk,
                itau_blk,
                epsil,
                &qhat,
                zeu,
                omega,
                &mut [],
                nr1,
                nr2,
                nr3,
                &mut term,
            )?;
            warn(splitting, output)?;
            f_of_q = Some(term);
        }
        let f_of_q = f_of_q.as_deref();
        let mut r#dyn = interpolation.setupmat(&xq, constants, control.loto_2d, f_of_q)?;
        if control.loto_2d {
            return Ok((r#dyn, false));
        }
        for at in cell.at {
            if residual(dot(at, xq))?.abs() > 1.0e-6 {
                return Ok((r#dyn, false));
            }
        }
        let (qhat, qh) = direction(q, n);
        let message = if qh != 0.0 && !constants.header.lrigid {
            let flfrc = &control.flfrc;
            format!("Z* not found in file {flfrc}, TO-LO splitting at q=0 will be absent!")
        } else if control.loto_disable {
            "loto_disable is true. Disable LO-TO splitting at q=0.".to_owned()
        } else {
            let splitting = nonanal(nat, nat_blk, itau_blk, epsil, &qhat, zeu, omega, &mut r#dyn)?;
            warn(splitting, output)?;
            return Ok((r#dyn, true));
        };
        output.write_all(&xclib_infomsg(b"matdyn", message.as_bytes()))?;
        Ok((r#dyn, false))
    }

    /// Diagonalize the matrices of all points and write the files of each.
    /// The symmetry of the crystal, if it is given, classifies the modes,
    /// except where an electric field makes the small group of q useless.
    fn modes(
        &self,
        mut symmetry: Option<Symmetry>,
        files: OutputFiles,
        q: &[Cartesian],
        output: &mut impl Write,
    ) -> Result<Modes> {
        let Self {
            control,
            constants: InteratomicForces { header, .. },
            cell: Supercell { tau, ityp, .. },
            amass,
            ..
        } = self;
        let OutputFiles {
            mut iout,
            mut iout_eig,
            mut iout_dyn,
            mut dyna2F,
        } = files;
        let mass: Vec<_> = ityp.iter().map(|&nt| amass[nt]).collect();
        let nat = tau.len();
        let (nq, nmodes) = (q.len(), 3 * nat);
        let mut found = Modes {
            w2: Vec::with_capacity(nmodes * nq),
            z: Vec::new(),
            projections: control
                .dos
                .then(|| Projections::new(nq, nat, control.degauss)),
            num_rap_mode: vec![-1; nmodes * nq],
            high_sym: vec![true; nq],
        };
        // The original does not set the group before the first point. No group has the code zero.
        let (mut code_group, mut code_group_old) = (0, 0);
        let mut previous: Option<Vec<Z>> = None;
        for (n, xq) in q.iter().enumerate() {
            let (r#dyn, lo_to_split) = self.dynamical_matrix(q, n, output)?;
            if let Some(iout_dyn) = &mut iout_dyn {
                let mut text = String::new();
                write_dyn_on_file(*xq, &r#dyn, nat, &mut text);
                if *xq == [0.0; 3] {
                    // For a supercell the original also reads beyond the
                    // charges of the original atoms.
                    write_epsilon_and_zeu(&header.zstareu, &header.epsil, &mut text);
                }
                iout_dyn.write_all(text.as_bytes())?;
            }
            let (mut w2, mut z) = dyndiag(nat, amass, ityp, &r#dyn, output)?;
            if let Some(projections) = &mut found.projections {
                projections.store(n, nq, &z, &mass);
            }
            if let Some(iout_eig) = &mut iout_eig {
                write_eigenvectors(amass, ityp, xq, &w2, &z, iout_eig)?;
            }
            if let (Some(symmetry), false) = (&mut symmetry, lo_to_split) {
                output.write_all(formatted("(10x,'xq=',3f8.4)", &[], xq).as_bytes())?;
                let num_rap_mode = &mut found.num_rap_mode[nmodes * n..][..nmodes];
                if let Some(code) =
                    self.find_representations_mode_q(symmetry, *xq, &w2, &z, num_rap_mode)?
                {
                    code_group = code;
                }
                let after_high_sym = n > 0 && found.high_sym[n - 1];
                if code_group == code_group_old || after_high_sym {
                    found.high_sym[n] = false;
                }
                code_group_old = code_group;
            }
            if control.eigen_similarity {
                if let Some(previous) = &previous {
                    order_by_similarity(previous, &mut w2, &mut z)?;
                }
                previous = Some(z.clone());
            }
            if let Some(dyna2F) = &mut dyna2F {
                write_displacements(n + 1, &z, nmodes, dyna2F)?;
            }
            if let Some(iout) = &mut iout {
                writemodes(xq, &w2, &z, iout)?;
            }
            found.w2.extend(w2);
            if control.la2F {
                found.z.push(z);
            }
        }
        for mut file in [iout, iout_dyn, iout_eig, dyna2F].into_iter().flatten() {
            file.flush()?;
        }
        Ok(found)
    }

    /// Find the irreducible representation of each mode under the small
    /// group of xq, whose operations are first in `symmetry` afterwards.
    /// Returns the code of its point group. None, with num_rap_mode left as
    /// it is, if an operation has a fractional translation and one of them
    /// sends xq to another vector xq + G.
    fn find_representations_mode_q(
        &self,
        symmetry: &mut Symmetry,
        xq: Cartesian,
        w2: &[f64],
        u: &[Z],
        num_rap_mode: &mut [i32],
    ) -> Result<Option<i32>> {
        let Supercell { tau, ityp, .. } = self.cell;
        let group = SmallGroup::search(symmetry, tau, xq, false)?;
        let nsymq = group.nsymq;
        let ft = symmetry.translations()[..nsymq].as_flattened();
        let gi = group.images.gi[..nsymq].as_flattened();
        if ft.iter().any(|ft| ft.abs() > eps8) && gi.iter().any(|gi| gi.abs() >= eps8) {
            return Ok(None);
        }
        let view = symmetry.view();
        let sr = s_axis_to_cart(&symmetry.rotations()[..nsymq], view.at, view.bg);
        let rap = prepare_sym_analysis(dimension(nsymq)?, &sr, view.t_rev, false)?;
        let context = group.context(&view, symmetry.atom_images(), xq)?;
        let labels = ModeLabels {
            rap: &rap,
            sr: &sr,
            tau,
            amass: self.amass,
            ityp,
        };
        find_mode_sym_new(u, w2, &context, &labels, 1, false, false, num_rap_mode)?;
        Ok(Some(rap.code_group))
    }
}

/// Order the modes by the similarity of their displacements with those at
/// the previous point, one of the previous modes after the other.
fn order_by_similarity(previous: &[Z], w2: &mut [f64], z: &mut [Z]) -> Result<()> {
    let nmodes = w2.len();
    let n = dimension(nmodes)?;
    let (found_w2, found_z) = (w2.to_vec(), z.to_vec());
    let mut mask = vec![true; nmodes];
    for (na, tmp_z) in previous.chunks_exact(nmodes).enumerate() {
        let mut location = (0, -1.0);
        for (i, z) in found_z.chunks_exact(nmodes).enumerate() {
            let similarity = modulus(ZDOTC(n, z, 1, tmp_z, 1)?);
            if mask[i] && similarity > location.1 {
                location = (i, similarity);
            }
        }
        let i = location.0;
        mask[i] = false;
        w2[na] = found_w2[i];
        z[nmodes * na..][..nmodes].copy_from_slice(&found_z[nmodes * i..][..nmodes]);
    }
    Ok(())
}

/// One list-directed COMPLEX(8) with its leading separator.
fn list_complex(z: Z) -> String {
    let [re, im] = [z.re, z.im].map(list_number);
    let pair = format!("({},{})", re.trim(), im.trim());
    format!(" {pair:>53}")
}

/// Write the displacements at the point n by rows.
fn write_displacements(n: usize, z: &[Z], nmodes: usize, dyna2F: &mut impl Write) -> Result<()> {
    writeln!(dyna2F, "{}", list_integer(n))?;
    for na in 0..nmodes {
        for z in z.chunks_exact(nmodes) {
            dyna2F.write_all(list_complex(z[na]).as_bytes())?;
        }
        writeln!(dyna2F)?;
    }
    Ok(())
}

/// Write the frequencies in cm^-1 at every point, for plotband and, against
/// the length of the path, for gnuplot.
fn write_frequencies(flfrq: &str, points: &QList, freq: &[f64]) -> Result<()> {
    let QList { q, wq, .. } = points;
    let weighted = |(&[x, y, z], &wq): (&Cartesian, &f64)| [x, y, z, wq];
    let weighted: Vec<_> = q.iter().zip(wq).map(weighted).collect();
    let mut file = open(flfrq.as_bytes())?;
    file.write_all(plot_lines(&weighted, freq)?.as_bytes())?;
    file.flush()?;

    let mut file = open(format!("{flfrq}.gp").as_bytes())?;
    let mut pathL = 0.0;
    for (n, freq) in freq.chunks_exact(freq.len() / q.len()).enumerate() {
        if n > 0 {
            let step = difference(q[n], q[n - 1]);
            pathL += dot(step, step).sqrt();
        }
        let values = [&[pathL][..], freq].concat();
        file.write_all(formatted("(f10.6,3x,999f10.4)", &[], &values).as_bytes())?;
    }
    Ok(file.flush()?)
}

/// Write the representation of each mode for plotband.
fn write_representations(flfrq: &str, q: &[Cartesian], modes: &Modes) -> Result<()> {
    let nmodes = modes.num_rap_mode.len() / q.len();
    let mut file = open(format!("{flfrq}.rap").as_bytes())?;
    let format = "(' &plot_rap nbnd_rap=',i4,', nks_rap=',i4,' /')";
    let sizes = [dimension(nmodes)?, dimension(q.len())?];
    file.write_all(formatted(format, &sizes, &[]).as_bytes())?;
    let format = Format::parse(b"(10x,3f10.6,l6)")?;
    let points = q.iter().zip(&modes.high_sym);
    for ((q, &high_sym), num_rap_mode) in points.zip(modes.num_rap_mode.chunks_exact(nmodes)) {
        let mut point = q.map(|q| ListValue::Real(Some(q))).to_vec();
        point.push(ListValue::Logical(Some(high_sym)));
        file.write_all(&write_formatted(&format, &point)?)?;
        file.write_all(formatted("(6i10)", num_rap_mode, &[]).as_bytes())?;
    }
    Ok(file.flush()?)
}

/// Write the density of states of the frequencies freq(3*nat,nq) in cm^-1
/// and its projections on the atoms. Returns the energies.
fn phonon_dos(
    control: &MatdynControl,
    points: &QList,
    freq: &[f64],
    projections: Projections,
) -> Result<Energies> {
    let (mut Emin, mut Emax): (f64, f64) = (0.0, 0.0);
    for &freq in freq {
        Emin = Emin.min(freq);
        Emax = Emax.max(freq);
    }
    let (mut DeltaE, mut ndos) = (control.DeltaE, control.ndos);
    if ndos > 1 {
        DeltaE = (Emax - Emin) / f64::from(ndos - 1);
    } else {
        let steps = integer_conversion((Emax - Emin) / DeltaE + 1.51, true);
        ndos = steps.ok_or(ArrayError::SizeOverflow)?;
    }
    let energies = Energies { Emin, DeltaE, ndos };
    let nq = points.q.len();
    let nmodes = freq.len() / nq;
    let nat = nmodes / 3;
    match projections {
        Projections::Tetrahedra(mut dynq) => {
            for dynq in &mut dynq {
                for (dynq, freq) in dynq.iter_mut().zip(freq) {
                    *dynq *= freq;
                }
            }
            write_dos(&control.fldos, &energies, nat, |na, E| {
                let mut DOSofE = 0.0;
                for i in 0..nmodes {
                    DOSofE += dos_gam(nmodes, i, &dynq[na], freq, &points.tetra, E)?;
                }
                Ok(DOSofE)
            })?;
        }
        Projections::Broadening(zq) => {
            let zq = FArray::from_vec([nq, nmodes, nmodes], [1; 3], zq)?;
            let et = FArray::from_vec([nmodes, nq], [1; 2], freq.to_vec())?;
            let (nbndx, nq) = (dimension(nmodes)?, dimension(nq)?);
            let (wq, degauss) = (&points.wq, control.degauss);
            write_dos(&control.fldos, &energies, nat, |na, E| {
                let iatom = dimension(na + 1)?;
                Ok(dos_broad(iatom, nbndx, nq, &et, &zq, wq, E, degauss)?)
            })?;
        }
    }
    Ok(energies)
}

/// Write the density of states, the sum of the densities DOSofE(na, E) of
/// the nat atoms, with these densities.
fn write_dos(
    fldos: &str,
    &Energies { Emin, DeltaE, ndos }: &Energies,
    nat: usize,
    DOSofE: impl Fn(usize, f64) -> Result<f64>,
) -> Result<()> {
    let mut file = open(fldos.as_bytes())?;
    writeln!(file, " # Frequency[cm^-1] DOS PDOS")?;
    for n in 0..ndos {
        let E = Emin + f64::from(n) * DeltaE;
        let mut values = vec![E, 0.0];
        for na in 0..nat {
            let density = DOSofE(na, E)?;
            values[1] += density;
            values.push(density);
        }
        file.write_all(formatted("(2es18.10,1000es12.4)", &[], &values).as_bytes())?;
    }
    Ok(file.flush()?)
}

#[cfg(test)]
mod tests {
    use super::super::io_dyn_mat::tests::Scratch;
    use super::super::readfc::tests::chain;
    use super::super::setupmat::tests::supercell;
    use super::*;

    /// The mass of the atoms in the runs of the program. The frequencies of
    /// the chain are then 100 |sin(pi q)| in cm^-1.
    fn mass() -> f64 {
        (RY_TO_CMM1 / 100.0) * (RY_TO_CMM1 / 100.0) / AMU_RY
    }

    /// A folder with a file of force constants for the runs of the program.
    struct Folder {
        scratch: Scratch,
        flfrc: String,
    }

    impl Folder {
        fn new(constants: &InteratomicForces, xmlifc: bool) -> Self {
            let scratch = Scratch::new("matdyn");
            let mut folder = Self {
                scratch,
                flfrc: String::new(),
            };
            let flfrc = folder.name("chain");
            writefc(&flfrc, xmlifc, constants).unwrap();
            let suffix = if xmlifc { ".matdyn.xml" } else { ".matdyn" };
            folder.flfrc = flfrc + suffix;
            folder
        }

        fn name(&self, file: &str) -> String {
            self.scratch.file(file).to_str().unwrap().to_owned()
        }

        /// Run the program with these settings and lines after them.
        fn run(&self, settings: &str, lines: &str) -> Result<String> {
            let [flfrq, flvec] = ["freq", "modes"].map(|file| self.name(file));
            let input = format!(
                "&input\n flfrc='{}'\n flfrq='{flfrq}', flvec='{flvec}'\n amass(1)={}\n \
                 {settings}\n/\n{lines}",
                self.flfrc,
                mass()
            );
            let mut output = Vec::new();
            matdyn(&[], &mut input.as_bytes(), &mut output)?;
            Ok(String::from_utf8(output)?)
        }

        fn read(&self, file: &str) -> String {
            std::fs::read_to_string(self.scratch.file(file)).unwrap()
        }

        /// The numbers in the lines of a file after the first one.
        fn numbers(&self, file: &str) -> Vec<Vec<f64>> {
            let row = |line: &str| -> Vec<f64> {
                let numbers = line.split_whitespace();
                numbers.map(|number| number.parse().unwrap()).collect()
            };
            self.read(file).lines().skip(1).map(row).collect()
        }
    }

    #[test]
    fn a_list_of_points_gives_the_dispersion_of_the_chain() {
        let folder = Folder::new(&chain(), false);
        let output = folder.run("asr='simple'", "3\n0 0 0\n0.25 0 0\n0.5 0 0\n");
        // There is a direction at the first point, but no effective charge.
        let expected = format!(
            "     Message from routine matdyn:\n     Z* not found in file {}, \
             TO-LO splitting at q=0 will be absent!\n",
            folder.flfrc
        );
        assert_eq!(output.unwrap(), expected);
        let expected = concat!(
            " &plot nbnd=   3, nks=   3 /\n",
            "            0.000000  0.000000  0.000000  0.000000\n",
            "    0.0000    0.0000    0.0000\n",
            "            0.250000  0.000000  0.000000  0.000000\n",
            "   70.7107   70.7107   70.7107\n",
            "            0.500000  0.000000  0.000000  0.000000\n",
            "  100.0000  100.0000  100.0000\n",
        );
        assert_eq!(folder.read("freq"), expected);
        let expected = concat!(
            "  0.000000       0.0000    0.0000    0.0000\n",
            "  0.250000      70.7107   70.7107   70.7107\n",
            "  0.500000     100.0000  100.0000  100.0000\n",
        );
        assert_eq!(folder.read("freq.gp"), expected);
    }

    #[test]
    fn every_point_has_its_modes_and_its_matrix() {
        let folder = Folder::new(&chain(), false);
        let [fldyn, fleig] = ["dyn", "eig"].map(|file| folder.name(file));
        let settings = format!("fldyn='{fldyn}' fleig='{fleig}' eigen_similarity=.true.");
        folder.run(&settings, "2\n0 0 0\n0.5 0 0\n").unwrap();
        for (file, text, count) in [
            ("modes", "     freq (", 6),
            ("eig", "     freq (", 6),
            ("dyn", "Dynamical  Matrix", 2),
            ("dyn", "Dielectric Tensor", 1),
        ] {
            assert_eq!(folder.read(file).matches(text).count(), count);
        }
    }

    #[test]
    fn a_path_is_read_with_its_comments() {
        let control = |settings: &str| {
            let text = format!("&input q_in_band_form=.true. {settings} /\n");
            MatdynControl::read(&mut text.as_bytes()).unwrap()
        };
        let lines =
            "4 corners\n# the first line\n 0 0 0 2 !G\n\n.5 0 0 0\n 0.0 0.5 0 1\n+.5 .5 0 7\n";
        let bg = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]];
        let points = read_q_points(&control(""), &bg, &mut lines.as_bytes()).unwrap();
        let expected = [
            [0.0, 0.0, 0.0],
            [0.25, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.5, 0.5, 0.0],
        ];
        assert_eq!(points.q, expected);
        assert_eq!(points.wq, [0.0, 0.25, 0.5, 0.5, 1.0]);
        let crystal = control("q_in_cryst_coord=.true.");
        let points = read_q_points(&crystal, &bg, &mut lines.as_bytes()).unwrap();
        assert_eq!(points.q[4], [0.5, 1.0, 0.0]);

        let error = |lines: &str| {
            let points = read_q_points(&control(""), &bg, &mut lines.as_bytes());
            points.err().unwrap()
        };
        let missing = error("2\n0 0 0 1\n").downcast::<QeError>().unwrap();
        assert_eq!((missing.message, missing.code), ("Missing lines", 1));
        assert!(
            error("2\ngG 10\nX 1\n")
                .to_string()
                .contains("names of q points")
        );
        assert!(
            error("1\n0 0 0\n")
                .to_string()
                .contains("missing integer after a vector")
        );
        assert!(error("0\n").to_string().contains("at least one"));
    }

    #[test]
    fn the_direction_at_zero_follows_the_neighbors_in_the_list() {
        let zero = [0.0; 3];
        let (left, right) = ([-0.5, 0.0, 0.0], [0.0, 2.0, 0.0]);
        for (list, n, expected) in [
            (vec![zero], 0, (zero, 0.0)),
            (vec![zero, right], 0, ([0.0, -1.0, 0.0], 2.0)),
            (vec![left, zero, right], 1, ([1.0, 0.0, 0.0], 0.5)),
            // Zero twice has both directions.
            (vec![left, zero, zero, right], 1, ([1.0, 0.0, 0.0], 0.5)),
            (vec![left, zero, zero, right], 2, ([0.0, -1.0, 0.0], 2.0)),
            (vec![left, zero, zero], 2, (zero, 0.0)),
        ] {
            assert_eq!(direction(&list, n), expected);
        }
    }

    #[test]
    fn the_density_of_states_counts_the_modes() {
        // A weak spring to its site keeps every atom from moving freely.
        // The lowest frequency is a quarter of the largest one of the chain.
        let mut bound = chain();
        for i in 1..=3 {
            bound.frc.set([1, 1, 1, i, i, 1, 1], 0.5625).unwrap();
        }
        let settings = |folder: &Folder, settings: &str| {
            let fldos = folder.name("dos");
            format!("dos=.true. fldos='{fldos}' nk2=1 nk3=1 {settings}")
        };
        let folder = Folder::new(&bound, false);
        folder
            .run(&settings(&folder, "nk1=16 ndos=2001"), "")
            .unwrap();
        let title = " # Frequency[cm^-1] DOS PDOS";
        assert_eq!(folder.read("dos").lines().next(), Some(title));
        let rows = folder.numbers("dos");
        assert_eq!(rows.len(), 2001);
        let last = 100.0 * 1.0625_f64.sqrt();
        assert!((rows[2000][0] - last).abs() < 1.0e-6);
        for row in &rows {
            assert!((row[1] - row[2]).abs() <= 1.0e-4 * row[1]);
            assert!(row[0] > 24.99 || row[1] == 0.0);
        }
        let total: f64 = rows.iter().map(|row| row[1]).sum();
        assert!((total * last / 2000.0 - 3.0).abs() < 0.03, "{total}");

        // Two points with the same weight and the frequencies 0 and 100.
        let folder = Folder::new(&chain(), false);
        let broadened = settings(&folder, "nk1=2 degauss=40 deltaE=25");
        folder.run(&broadened, "").unwrap();
        let rows = folder.numbers("dos");
        assert_eq!(rows.len(), 6);
        let gauss = |x: f64| (-(x / 40.0) * (x / 40.0)).exp();
        for (n, row) in rows.iter().enumerate() {
            let energy = 25.0 * n as f64;
            let sum = gauss(energy) + gauss(energy - 100.0);
            let expected = 1.5 * sum / 40.0 / std::f64::consts::PI.sqrt();
            assert!((row[0] - energy).abs() < 1.0e-6);
            assert!((row[1] / expected - 1.0).abs() < 1.0e-6);
        }
    }

    #[test]
    fn force_constants_in_xml_give_the_representations() {
        let folder = Folder::new(&chain(), true);
        let output = folder.run("", "3\n0 0 0\n0.25 0 0\n0.5 0 0\n").unwrap();
        assert!(output.contains("\n          xq=  0.2500  0.0000  0.0000\n"));
        let text = folder.read("freq.rap");
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 7);
        assert_eq!(lines[0], " &plot_rap nbnd_rap=   3, nks_rap=   3 /");
        // The group changes at the zone center and at the zone boundary.
        for (line, high_sym) in [(1, "T"), (3, "F"), (5, "T")] {
            assert!(lines[line].ends_with(&format!("     {high_sym}")));
        }
        let representations = |line: &str| -> Vec<i32> {
            let numbers = line.split_whitespace();
            numbers.map(|number| number.parse().unwrap()).collect()
        };
        // Modes with the frequency zero are not classified. On the axis one
        // mode is parallel to q and two are perpendicular to it.
        assert_eq!(representations(lines[2]), [0; 3]);
        for line in [lines[4], lines[6]] {
            let found = representations(line);
            assert!(found[0] > 0 && found[0] != found[1] && found[1] == found[2]);
        }
    }

    #[test]
    fn modes_follow_those_of_the_previous_point() {
        let unit = |entry: usize| Z::from_real(if entry % 4 == 0 { 1.0 } else { 0.0 });
        let previous: Vec<_> = (0..9).map(unit).collect();
        // The columns are exchanged cyclically and one of them has a phase.
        let mut z = [&previous[3..], &previous[..3]].concat();
        z[1] = Z { re: 0.0, im: 1.0 };
        let mut w2 = [2.0, 3.0, 1.0];
        order_by_similarity(&previous, &mut w2, &mut z).unwrap();
        assert_eq!(w2, [1.0, 2.0, 3.0]);
        assert_eq!((z[0], z[4].im, z[8]), (previous[0], 1.0, previous[8]));
    }

    #[test]
    fn a_supercell_is_reported_and_its_modes_are_folded() {
        let cell = supercell([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let mut output = Vec::new();
        let points = gen_qpoints(&cell, [2, 1, 1], false, &mut output).unwrap();
        assert_eq!(
            String::from_utf8(output).unwrap(),
            concat!(
                "     Found identity + ( -0.5000  0.0000  0.0000) symmetry\n",
                "     This is a supercell, fractional translations are disabled\n"
            )
        );
        assert_eq!((points.q.len(), points.tetra.len()), (2, 12));
        assert_eq!(points.wq, [0.5, 0.5]);
        let points = gen_qpoints(&cell, [2, 2, 1], true, &mut Vec::new()).unwrap();
        assert_eq!(points.wq, [0.25; 4]);

        let folder = Folder::new(&chain(), false);
        folder.run("l1=2", "1\n0.1 0 0\n").unwrap();
        let found = &folder.numbers("freq")[1];
        assert_eq!(found.len(), 6);
        for (found, q) in found.iter().zip([0.1, 0.1, 0.1, 0.4, 0.4, 0.4]) {
            let expected = 100.0 * (std::f64::consts::PI * q).sin();
            assert!((found - expected).abs() < 1.0e-4);
        }
    }

    #[test]
    fn wrong_settings_stop_the_program() {
        let folder = Folder::new(&chain(), false);
        for (settings, message, code) in [
            (
                "loto_2d=.true. loto_disable=.true.",
                "loto_2d and loto_disable cannot be both true",
                1,
            ),
            ("ntyp=-2", "wrong ntyp ", 2),
            ("ntyp=2", "missing mass in the namelist", 2),
            ("ntyp=2 amass(2)=-1", "wrong mass in the namelist", 2),
            ("l2=0", " wrong l1,l2 or l3", 1),
            ("dos=.true. nk1=2", "specify correct q-point grid!", 1),
        ] {
            let error = folder.run(settings, "1\n0 0 0\n").unwrap_err();
            let error = error.downcast::<QeError>().unwrap();
            let found = (error.routine, error.message, error.code);
            assert_eq!(found, ("matdyn", message, code));
        }
        let error = MatdynControl::read(&mut "no namelist\n".as_bytes());
        let error = error.err().unwrap().downcast::<QeError>().unwrap();
        assert_eq!(error.message, "reading input namelist");
    }

    #[test]
    fn complex_numbers_are_right_justified() {
        let z = Z {
            re: 0.5,
            im: -1.0e-20,
        };
        let expected = "(0.50000000000000000,-9.9999999999999995E-021)";
        assert_eq!(list_complex(z), format!("{expected:>54}"));
    }
}
