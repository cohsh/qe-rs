//! Steps that several converters of QE 7.6 upflib have in common: the call
//! of read_ps_new in upfconv.f90 and virtual_v2.f90, and the passages that
//! casino_pp.f90, read_cpmd.f90, read_fhi.f90, read_ncpp.f90 and gth.f90
//! repeat. Part of the Quantum ESPRESSO distribution. GPL-2.0-or-later.
//! Rust translation, 2026-12-31, updated 2027-01-01.

use super::pseudo_types::pseudo_upf;
use super::quadrature::simpson;
pub(super) use super::radial_grids::ANALYTICAL_GRID;
use super::radial_grids::analytical_mesh;
use super::read_ps::{ReadPs, ReadPsError};
use super::storage::{
    Destination, IntegerOverflow, allocated, array, character, column, element, need,
    read_destinations, sub,
};
use super::upf_const::e2;
use super::upf_utils::spdf_to_l;
use super::write_upf_new::write_upf;
use super::{read_psml_module::PsmlError, read_uspp_module::UsppError, upf_invmat::InvmatError};
use crate::fortran::formatted_write::formatted;
use crate::fortran::list_read::{ListValue, RecordFile};
use crate::fortran::stream::{Result, prompt, read_list};
use crate::fortran::{ArrayError, FArray, FChar, extent};
use crate::precision::square;
use std::io::{BufRead, Write};

/// The status and the data of read_ps_new, whose messages go to `stdout`.
/// The answer is None where a reader stops with exit status zero.
///
/// Two readers leave numbers undefined, and the originals write what the
/// memory holds: the projectors of the old PWscf format beyond kkbeta, and
/// all occupations of a PSML file but the last. They are zero here.
pub(super) fn read_pseudo(
    psfile: &[u8],
    stdout: &mut impl Write,
) -> Result<Option<(i32, pseudo_upf)>> {
    let mut reader = ReadPs::new();
    let mut upf = pseudo_upf::default();
    let status = reader.read_ps_new(psfile, &mut upf, false);
    stdout.write_all(&reader.stdout)?;
    let ierr = match status {
        Err(ReadPsError::Psml(PsmlError::OriginalStop { .. })) => return Ok(None),
        Err(ReadPsError::Uspp(UsppError::Inverse(InvmatError::Stop(stop)))) => {
            return Err(stop.into());
        }
        status => status?,
    };
    match ierr {
        -3 => define(&mut upf.oc)?,
        -6 => define(&mut upf.beta)?,
        _ => {}
    }
    Ok(Some((ierr, upf)))
}

/// Zero for the elements of an array that have no value.
fn define<const R: usize>(slot: &mut Option<FArray<f64, R>>) -> Result<()> {
    if let Some(array) = slot {
        for offset in 0..array.len() {
            if !array.defined()[offset] {
                array.set_linear(offset, 0.0)?;
            }
        }
    }
    Ok(())
}

/// Write a file of the version 2, whose name appears on standard output with
/// its trailing blanks.
pub(super) fn output_upf(fileout: &str, upf: &pseudo_upf, stdout: &mut impl Write) -> Result<()> {
    let fileout = FChar::<256>::from(fileout);
    stdout.write_all(b"Output PP file in UPF format :  ")?;
    stdout.write_all(fileout.as_bytes())?;
    writeln!(stdout)?;
    let schema = Some(b"v2".as_slice());
    write_upf(fileout.trimmed_bytes(), upf, schema, None, None, stdout)
}

/// A READ of the next line without END= and ERR=.
pub(super) fn next_line(file: &mut RecordFile) -> Result<FChar<256>> {
    let record = file.read_record().ok_or("unexpected end of file")?;
    Ok(FChar::from_bytes(&record))
}

/// A list-directed READ of N numbers of one type and then M of another.
pub(super) fn numbers<A, const N: usize, B, const M: usize>(
    file: &mut RecordFile,
) -> Result<([A; N], [B; M])>
where
    Option<A>: Destination,
    Option<B>: Destination,
{
    let mut first = [(); N].map(|()| None::<A>);
    let mut second = [(); M].map(|()| None::<B>);
    let status = {
        let mut values: Vec<&mut dyn Destination> = Vec::new();
        for value in &mut first {
            values.push(value);
        }
        for value in &mut second {
            values.push(value);
        }
        read_destinations(file, &mut values)
    };
    if status != 0 || first.iter().any(Option::is_none) || second.iter().any(Option::is_none) {
        return Err("missing or invalid number in a data record".into());
    }
    Ok((first.map(Option::unwrap), second.map(Option::unwrap)))
}

/// A formatted WRITE of integers to standard output that does not advance.
pub(super) fn ask(stdout: &mut impl Write, question: &str, values: &[i32]) -> Result<()> {
    let question = formatted(question, values, &[]);
    prompt(stdout, question.trim_end_matches('\n').as_bytes())?;
    Ok(())
}

/// Ask for the labels and the occupations of the nwfc wavefunctions, which
/// the formats of CPMD and FHI do not contain.
pub(super) fn valence_orbitals(
    upf: &mut pseudo_upf,
    input: &mut impl BufRead,
    stdout: &mut impl Write,
) -> Result<()> {
    let (mut els, mut oc) = (Vec::new(), Vec::new());
    let (mut nchi, mut lchi) = (Vec::new(), Vec::new());
    let question = "('Wavefunction # ',i1,': label (e.g. 4s), occupancy > ')";
    for i in 1..=need(upf.nwfc, "nwfc")? {
        loop {
            ask(stdout, question, &[i])?;
            let mut answer = [character(None::<FChar<2>>), ListValue::Real(None)];
            if read_list(input, &mut answer)? != 0 {
                return Err("invalid label or occupancy of a wavefunction".into());
            }
            let [
                ListValue::Character {
                    value: Some(label), ..
                },
                ListValue::Real(Some(occupancy)),
            ] = answer
            else {
                return Err("missing label or occupancy of a wavefunction".into());
            };
            // The first character is a number, or the question is repeated.
            let mut number = [ListValue::Integer(None)];
            let status = RecordFile::from_internal_bytes(&label[..1]).read_values(&mut number);
            if status.iostat > 0 {
                continue;
            }
            let [ListValue::Integer(Some(l))] = number else {
                return Err("no quantum number in the label of a wavefunction".into());
            };
            els.push(FChar::from_bytes(&label));
            oc.push(occupancy);
            nchi.push(l);
            lchi.push(spdf_to_l(label[1]));
            break;
        }
    }
    set_orbitals(upf, els, [nchi, lchi], oc)
}

/// The labels, the quantum numbers n and l and the occupations of the nwfc
/// wavefunctions, whose other properties are unknown.
pub(super) fn set_orbitals(
    upf: &mut pseudo_upf,
    els: Vec<FChar<2>>,
    [nchi, lchi]: [Vec<i32>; 2],
    oc: Vec<f64>,
) -> Result<()> {
    let nwfc = need(upf.nwfc, "nwfc")?;
    upf.els = array([nwfc], els)?;
    for (slot, numbers) in [(&mut upf.nchi, nchi), (&mut upf.lchi, lchi)] {
        *slot = array([nwfc], numbers)?;
    }
    upf.oc = array([nwfc], oc)?;
    let zeros = array([nwfc], vec![0.0; extent(nwfc)])?;
    for slot in [&mut upf.rcut_chi, &mut upf.rcutus_chi, &mut upf.epseu] {
        slot.clone_from(&zeros);
    }
    Ok(())
}

/// The grid r(i) = r(1) * exp((i-1)*dx) of an atom with the charge zmesh.
pub(super) fn logarithmic_grid(
    upf: &mut pseudo_upf,
    r: Vec<f64>,
    dx: f64,
    zmesh: f64,
) -> Result<()> {
    let (Some(first), Some(&last)) = (r.first(), r.last()) else {
        return Err("a radial grid without points".into());
    };
    let mesh = r.len() as i32;
    upf.mesh = Some(mesh);
    upf.dx = Some(dx);
    upf.rmax = Some(last);
    upf.xmin = Some((zmesh * first).ln());
    upf.zmesh = Some(zmesh);
    upf.rab = array([mesh], r.iter().map(|r| r * dx).collect())?;
    upf.r = array([mesh], r)?;
    Ok(())
}

/// The radii exp(xmin+(i-1)*dx)/Z of this grid.
pub(super) fn analytical_grid(z: f64) -> Result<Vec<f64>> {
    let (_, points) = analytical_mesh(z).ok_or("no radial grid for the atomic number")?;
    Ok(points.map(|(_, r)| r).collect())
}

/// The number of points up to the last value of a projector, which is made
/// odd for the integrals. There is no answer if only the first point has a
/// value, or none.
pub(super) fn projector_end(beta: &[f64]) -> Option<i32> {
    let ir = beta.iter().rposition(|beta| beta.abs() > 1.0E-12)?;
    let kbeta = ((ir + 1) | 1).min(beta.len());
    (ir > 0).then_some(kbeta as i32)
}

/// The core charge. Without a core correction the array has no values.
pub(super) fn core_charge(upf: &mut pseudo_upf, rho_atc: Option<Vec<f64>>) -> Result<()> {
    let mesh = need(upf.mesh, "mesh")?;
    upf.rho_atc = match rho_atc {
        Some(rho_atc) => array([mesh], rho_atc)?,
        None => Some(FArray::uninitialized([extent(mesh)], [1])?),
    };
    Ok(())
}

/// CPMD and FHI include every wavefunction in the charge.
pub(super) fn atomic_charge(upf: &mut pseudo_upf, chi: Vec<f64>) -> Result<()> {
    atomic_charge_if(upf, chi, |_| true)
}

/// Store the wavefunctions and form the charge with the reader's occupation test.
pub(super) fn atomic_charge_if(
    upf: &mut pseudo_upf,
    chi: Vec<f64>,
    include: impl Fn(f64) -> bool,
) -> Result<()> {
    let (mesh, nwfc) = (need(upf.mesh, "mesh")?, need(upf.nwfc, "nwfc")?);
    upf.chi = array([mesh, nwfc], chi)?;
    let mut rho_at = FArray::uninitialized([extent(mesh)], [1])?;
    sum_atomic_charge(
        &mut rho_at,
        nwfc,
        allocated(&upf.oc)?,
        allocated(&upf.chi)?,
        include,
    )?;
    upf.rho_at = Some(rho_at);
    Ok(())
}

/// Accumulate in orbital order. Read each selected column in radial order
/// so read_ncpp retains earlier stores if an element of chi is undefined.
pub(super) fn sum_atomic_charge(
    rho_at: &mut FArray<f64, 1>,
    nwfc: i32,
    oc: &FArray<f64, 1>,
    chi: &FArray<f64, 2>,
    include: impl Fn(f64) -> bool,
) -> std::result::Result<(), ArrayError> {
    rho_at.fill(0.0);
    let rho_at = rho_at.defined_prefix_mut(rho_at.len())?;
    for nb in 1..=nwfc {
        let oc = *oc.get([nb])?;
        if include(oc) {
            for (ir, value) in (1..).zip(rho_at.iter_mut()) {
                *value += oc * square(*chi.get([ir, nb])?);
            }
        }
    }
    Ok(())
}

/// The function of an angular momentum.
pub(super) fn channel(functions: &[Vec<f64>], l: i32) -> Result<&[f64]> {
    let position = usize::try_from(l).ok();
    let function = position.and_then(|l| functions.get(l)).map(Vec::as_slice);
    Ok(function.ok_or_else(|| format!("no radial function for l = {l}"))?)
}

/// The local channel, and the last one of the others.
pub(super) fn local_channel(
    upf: &mut pseudo_upf,
    lmax: i32,
    lloc: i32,
) -> std::result::Result<(), IntegerOverflow> {
    upf.lmax = Some(if lmax == lloc { sub(lmax, 1)? } else { lmax });
    upf.lloc = Some(lloc);
    Ok(())
}

/// The local and the other potentials in Rydberg units. `vnl` has them in
/// Hartree units and in the order of the angular momentum.
pub(super) fn semilocal_potentials(upf: &mut pseudo_upf, vnl: &[Vec<f64>]) -> Result<()> {
    let (mesh, lmax) = (need(upf.mesh, "mesh")?, need(upf.lmax, "lmax")?);
    let rydberg = |l: i32| -> Result<Vec<f64>> {
        let vnl = channel(vnl, l)?;
        Ok(vnl.iter().map(|vnl| vnl * e2).collect())
    };
    upf.vloc = array([mesh], rydberg(need(upf.lloc, "lloc")?)?)?;
    let potentials: Result<Vec<_>> = (0..=lmax).map(rydberg).collect();
    let shape = [extent(mesh), potentials.as_ref().map_or(0, Vec::len), 1];
    upf.vnl = Some(FArray::from_vec(shape, [1, 0, 1], potentials?.concat())?);
    Ok(())
}

/// The projectors beta of a separable potential in their order, and dion.
pub(super) struct Projectors {
    mesh: i32,
    nbeta: i32,
    els_beta: Vec<FChar<2>>,
    lll: Vec<i32>,
    kbeta: Vec<i32>,
    beta: Vec<f64>,
    dion: Vec<f64>,
}

impl Projectors {
    pub(super) fn new(mesh: i32, nbeta: i32) -> Self {
        Self {
            mesh,
            nbeta,
            els_beta: Vec::new(),
            lll: Vec::new(),
            kbeta: Vec::new(),
            beta: Vec::new(),
            dion: vec![0.0; extent(nbeta) * extent(nbeta)],
        }
    }

    pub(super) fn count(&self) -> usize {
        self.lll.len()
    }

    /// The next projector, which is zero beyond the given values of beta.
    /// The answer is its number, starting from zero.
    pub(super) fn push(
        &mut self,
        els: FChar<2>,
        lll: i32,
        kbeta: i32,
        mut beta: Vec<f64>,
    ) -> Result<usize> {
        let iv = self.count();
        if iv >= extent(self.nbeta) {
            return Err(format!("more than {} projectors", self.nbeta).into());
        }
        self.els_beta.push(els);
        self.lll.push(lll);
        self.kbeta.push(kbeta);
        beta.resize(extent(self.mesh), 0.0);
        self.beta.append(&mut beta);
        Ok(iv)
    }

    /// The element (iv,jv) of dion.
    pub(super) fn couple(&mut self, iv: usize, jv: usize, dion: f64) {
        self.dion[iv + jv * extent(self.nbeta)] = dion;
    }

    pub(super) fn store(self, upf: &mut pseudo_upf) -> Result<()> {
        let Self { mesh, nbeta, .. } = self;
        if self.count() < extent(nbeta) {
            return Err(format!("{} instead of {nbeta} projectors", self.count()).into());
        }
        upf.els_beta = array([nbeta], self.els_beta)?;
        upf.lll = array([nbeta], self.lll)?;
        upf.kbeta = array([nbeta], self.kbeta)?;
        upf.beta = array([mesh, nbeta], self.beta)?;
        upf.dion = array([nbeta; 2], self.dion)?;
        Ok(())
    }

    /// As `store` for formats without radii: rcut is the end of a projector.
    pub(super) fn store_with_radii(self, upf: &mut pseudo_upf) -> Result<()> {
        let nbeta = self.nbeta;
        let rcut = self.kbeta.iter().map(|&kbeta| element(&upf.r, [kbeta]));
        let rcut = rcut.collect::<Result<Vec<f64>>>()?;
        upf.rcut = array([nbeta], rcut)?;
        upf.rcutus = array([nbeta], vec![0.0; extent(nbeta)])?;
        upf.kkbeta = self.kbeta.iter().max().copied();
        self.store(upf)
    }
}

/// The separable form of the potentials `vnl` with the wavefunctions `chi`,
/// both in Hartree units and in the order of the angular momentum. The
/// projectors include points up to the last where `unit` times the
/// difference from the local potential is not zero.
pub(super) fn separable_projectors(
    upf: &mut pseudo_upf,
    vnl: &[Vec<f64>],
    chi: &[Vec<f64>],
    unit: f64,
) -> Result<()> {
    let (mesh, lloc) = (need(upf.mesh, "mesh")?, need(upf.lloc, "lloc")?);
    let rab = column(&upf.rab, mesh, [1])?;
    let mut projectors = Projectors::new(mesh, need(upf.nbeta, "nbeta")?);
    for i in 1..=need(upf.nwfc, "nwfc")? {
        let l = element(&upf.lchi, [i])?;
        if l == lloc {
            continue;
        }
        let chi = channel(chi, l)?;
        let pairs = channel(vnl, l)?.iter().zip(channel(vnl, lloc)?);
        let nonlocal: Vec<f64> = pairs.map(|(vnl, local)| vnl - local).collect();
        let limit = f64::from(1.0E-6_f32);
        let last = nonlocal.iter().rposition(|v| (unit * v).abs() > limit);
        let mut kbeta = last.map_or(mesh, |ir| ir as i32 + 2);
        // the number of points used in the evaluation of integrals should
        // be odd (for simpson integration)
        if kbeta % 2 == 0 {
            kbeta += 1;
        }
        let kbeta = kbeta.min(mesh);
        // the factor e2 converts from Hartree to Rydberg
        let points = chi.iter().zip(&nonlocal).take(extent(kbeta));
        let beta: Vec<f64> = points.map(|(chi, v)| e2 * chi * v).collect();
        let points = chi.iter().zip(&beta);
        let aux: Vec<f64> = points.map(|(chi, beta)| chi * beta).collect();
        let vll = simpson(kbeta, &aux, rab)?;
        let iv = projectors.push(element(&upf.els, [i])?, l, kbeta, beta)?;
        projectors.couple(iv, iv, 1.0 / vll);
    }
    projectors.store_with_radii(upf)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    const RADII: [f64; 5] = [1.0, 2.0, 4.0, 8.0, 16.0];
    /// Potentials of s and p on this grid in Hartree units.
    pub(in crate::upf) const CHANNELS: [[f64; 5]; 2] = [[0.0, 1.0, 0.0, 0.0, 0.0], [0.0; 5]];

    #[test]
    fn a_projector_must_exceed_the_threshold_beyond_the_first_point() {
        assert_eq!(projector_end(&[1.0, -1.0e-12, 0.0]), None);
        assert_eq!(projector_end(&[1.0, -2.0e-12, 0.0]), Some(3));
    }

    /// The lines of a table: the radius and the functions.
    pub(in crate::upf) fn table(functions: &[[f64; 5]]) -> String {
        let mut table = String::new();
        for (i, r) in RADII.iter().enumerate() {
            table += &format!(" {r:.1}");
            for function in functions {
                table += &format!(" {:.1}", function[i]);
            }
            table.push('\n');
        }
        table
    }

    /// The answer of a reader for the text of a file and for the lines of
    /// standard input, the data and the messages.
    pub(in crate::upf) fn convert<R: Default, T>(
        reader: impl Fn(
            &mut R,
            &mut RecordFile,
            &mut pseudo_upf,
            &mut &'static [u8],
            &mut Vec<u8>,
        ) -> Result<T>,
        file: &str,
        input: &'static str,
    ) -> Result<(T, pseudo_upf, String)> {
        let (mut iunps, mut input) = (RecordFile::from_bytes(file.as_bytes()), input.as_bytes());
        let (mut upf, mut out) = (pseudo_upf::default(), Vec::new());
        let mut variables = R::default();
        let answer = reader(&mut variables, &mut iunps, &mut upf, &mut input, &mut out)?;
        Ok((answer, upf, String::from_utf8(out)?))
    }

    /// Check the separable form of `CHANNELS`, where p is local, 1s has one
    /// electron, 2p has none, and both wavefunctions are one. The projector
    /// is e2 at the second point, and the integral of its product with the
    /// wavefunction over the points 1:3 is 4 * e2 * rab(2) / 3 = 16 dx / 3.
    pub(in crate::upf) fn check_channels(upf: &pseudo_upf) {
        let dx = upf.dx.unwrap();
        let on_grid = |slot: &Option<FArray<f64, 1>>| column(slot, 5, [1]).unwrap().to_vec();
        assert_eq!(on_grid(&upf.r), RADII);
        assert_eq!(on_grid(&upf.rab), RADII.map(|r| r * dx));
        assert_eq!(on_grid(&upf.vloc), [0.0; 5]);
        assert_eq!(on_grid(&upf.rho_at), [1.0; 5]);
        let expected = CHANNELS[0].map(|potential| 2.0 * potential);
        assert_eq!(column(&upf.vnl, 5, [1, 0, 1]).unwrap(), expected);
        assert_eq!(column(&upf.beta, 5, [1, 1]).unwrap(), expected);
        assert_eq!(upf.chi.as_ref().unwrap().data(), [1.0; 10]);
        let sizes = [upf.nwfc, upf.nbeta, upf.lmax, upf.lloc, upf.kkbeta];
        assert_eq!(sizes, [2, 1, 0, 1, 3].map(Some));
        assert_eq!(column(&upf.nchi, 2, [1]).unwrap(), [1, 2]);
        assert_eq!(column(&upf.lchi, 2, [1]).unwrap(), [0, 1]);
        assert_eq!(column(&upf.oc, 2, [1]).unwrap(), [1.0, 0.0]);
        assert_eq!(column(&upf.els_beta, 1, [1]).unwrap(), ["1s".into()]);
        assert_eq!(element(&upf.lll, [1]).unwrap(), 0);
        assert_eq!(element(&upf.kbeta, [1]).unwrap(), 3);
        assert_eq!(element(&upf.rcut, [1]).unwrap(), 4.0);
        let integral = 1.0 / element(&upf.dion, [1, 1]).unwrap();
        assert!((integral / (16.0 * dx / 3.0) - 1.0).abs() < 1.0e-14);
    }
}
