//! QE 7.6 PHonon/PH/io_dyn_mat.f90 and Modules/has_xml.f90, Copyright (C)
//! 2010 Quantum ESPRESSO group. GPL-2.0-or-later. Rust translation,
//! 2026-12-31.
//!
//! Dynamical matrices and interatomic force constants as XML files. The
//! reader and the writer hold the state that the original keeps in its
//! module, and the tags follow in the original order. A single process
//! reads and writes, so the broadcasts are absent. A missing tag is an
//! error here; the original prints a message and continues with zeros.

use super::geometry::block;
use crate::cell::transpose;
use crate::constants::{BOHR_RADIUS_ANGS, RY_TO_CMM1, RY_TO_THZ, fpi};
use crate::diagnostics::QeError;
use crate::fortran::stream::reals;
use crate::fortran::{Complex64 as Z, FArray, FChar};
use crate::precision::square;
use crate::pw::electrons::Result;
use crate::upf::upf_utils::imatches;
use crate::upf::xmltools::{XmlError, XmlTools, r2c};
use std::path::{Path, PathBuf};

/// The status of a routine of xmltools. Positive values are failures.
type Status = std::result::Result<i32, XmlError>;

/// The arguments of write_dyn_mat_header and read_dyn_mat_header.
///
/// `at` and `bg` hold one lattice vector per entry. `epsil[i][j]` and
/// `zstareu[na][i][j]` are the elements (i,j) of the original, and
/// `ramtns(3,3,3,nat)` is stored in Fortran order. A Raman tensor that
/// was read is in A^2, the unit of the file; the writer takes it in
/// atomic units and converts it, as in the original.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DynMatHeader {
    pub ntyp: usize,
    pub nat: usize,
    pub ibrav: i32,
    pub nspin_mag: i32,
    pub celldm: [f64; 6],
    pub at: [[f64; 3]; 3],
    pub bg: [[f64; 3]; 3],
    pub omega: f64,
    pub atm: Vec<String>,
    /// Masses in atomic mass units.
    pub amass: Vec<f64>,
    pub tau: Vec<[f64; 3]>,
    /// Species of each atom, counted from zero.
    pub ityp: Vec<usize>,
    /// Used only for a noncollinear magnetization, nspin_mag = 4.
    pub m_loc: Vec<[f64; 3]>,
    pub nqs: usize,
    /// The dielectric tensor is present.
    pub lrigid: bool,
    pub epsil: [[f64; 3]; 3],
    /// One tensor per atom, or empty to write no effective charges.
    pub zstareu: Vec<[[f64; 3]; 3]>,
    pub lraman: bool,
    pub ramtns: Vec<f64>,
}

impl DynMatHeader {
    fn check(&self) -> Result<()> {
        let consistent = self.atm.len() == self.ntyp
            && self.amass.len() == self.ntyp
            && self.tau.len() == self.nat
            && self.ityp.len() == self.nat
            && self.ityp.iter().all(|&nt| nt < self.ntyp)
            && (self.nspin_mag != 4 || self.m_loc.len() == self.nat)
            && (self.zstareu.is_empty() || self.zstareu.len() == self.nat)
            && (!self.lraman || self.ramtns.len() == 27 * self.nat);
        if !consistent {
            return Err("inconsistent sizes in the header of a dynamical matrix".into());
        }
        Ok(())
    }
}

/// QE 7.6 Modules/has_xml.f90. Whether the name ends in .xml or .XML,
/// which is then removed. A name of three letters does not end in .xml;
/// the original compares it all the same and writes outside the string.
pub fn has_xml(inp_string: &mut String) -> bool {
    let leng = inp_string.trim_end_matches(' ').len();
    let Some(start) = leng.checked_sub(4) else {
        return false;
    };
    let found = imatches(&inp_string.as_bytes()[start..leng], b".xml");
    if found {
        inp_string.truncate(start);
    }
    found
}

fn xml_name(fildyn: &Path) -> PathBuf {
    let mut name = fildyn.as_os_str().to_owned();
    name.push(".xml");
    name.into()
}

fn open_error(routine: &'static str) -> QeError {
    QeError {
        routine,
        message: "error opening the dyn mat file",
        code: 1,
    }
}

fn mesh_size(nr: [i32; 3]) -> Result<[usize; 3]> {
    let [nr1, nr2, nr3] = nr;
    Ok([
        usize::try_from(nr1)?,
        usize::try_from(nr2)?,
        usize::try_from(nr3)?,
    ])
}

/// A file opened by read_dyn_mat_param. The other routines are called in
/// the order of the original: the header, then either every matrix and
/// the tail or the two force-constant routines.
pub struct DynMatFile {
    xml: XmlTools,
    path: PathBuf,
    ntyp: usize,
    nat: usize,
}

impl DynMatFile {
    /// Lines that the original prints on standard output, such as the
    /// warning that Root is still open after read_ifc.
    pub fn take_messages(&mut self) -> Vec<String> {
        self.xml.take_messages()
    }

    fn require(&self, tag: &str, found: bool) -> Result<()> {
        if !found {
            let path = self.path.display();
            return Err(format!("the tag {tag} is missing or invalid in {path}").into());
        }
        Ok(())
    }

    fn open(&mut self, tag: &str) -> Result<()> {
        let status = self.xml.xmlr_opentag(tag.as_bytes(), false)?;
        self.require(tag, status == 0)
    }

    /// Search again from the first line, status -10, if the tag does not
    /// follow. The file stays at its first line if there is no such tag.
    fn open_if_present(&mut self, tag: &str) -> Result<bool> {
        let status = self.xml.xmlr_opentag(tag.as_bytes(), true)?;
        self.require(tag, matches!(status, 0 | 1 | -10))?;
        Ok(status != 1)
    }

    fn close(&mut self) -> Result<()> {
        let status = self.xml.xmlr_closetag(None, false)?;
        self.require("that ends a block", status == 0)
    }

    /// Read a tag into `value` with a routine of xmltools. The status is
    /// negative for a scalar without a value, which `empty` permits, and for
    /// a tag above the current line, which belongs to another block.
    fn read<T>(
        &mut self,
        tag: &str,
        mut value: T,
        empty: bool,
        readtag: impl FnOnce(&mut XmlTools, &[u8], &mut T, bool) -> Status,
    ) -> Result<T> {
        let status = readtag(&mut self.xml, tag.as_bytes(), &mut value, false)?;
        self.require(tag, status == 0 || (empty && status < 0))?;
        Ok(value)
    }

    fn integer(&mut self, tag: &str) -> Result<i32> {
        self.read(tag, 0, true, XmlTools::readtag_i)
    }

    fn real(&mut self, tag: &str) -> Result<f64> {
        self.read(tag, 0.0, true, XmlTools::readtag_r)
    }

    fn label(&mut self, tag: &str) -> Result<String> {
        let value = self.read(tag, FChar::<6>::blank(), true, XmlTools::readtag_c)?;
        Ok(String::from_utf8_lossy(value.trimmed_bytes()).into_owned())
    }

    fn vector<const N: usize>(&mut self, tag: &str) -> Result<[f64; N]> {
        let blank = FArray::<f64, 1>::uninitialized([N], [1])?;
        let value = self.read(tag, blank, false, XmlTools::readtag_rv)?;
        Ok(value.as_defined_slice()?.try_into()?)
    }

    /// The nine elements of a matrix in Fortran order.
    fn matrix(&mut self, tag: &str) -> Result<[f64; 9]> {
        let blank = FArray::<f64, 2>::uninitialized([3, 3], [1; 2])?;
        let value = self.read(tag, blank, false, XmlTools::readtag_rm)?;
        Ok(value.as_defined_slice()?.try_into()?)
    }

    fn complex(&mut self, tag: &str, size: usize) -> Result<Vec<Z>> {
        let blank = FArray::<Z, 1>::uninitialized([size], [1])?;
        let value = self.read(tag, blank, false, XmlTools::readtag_zv)?;
        Ok(value.as_defined_slice()?.to_vec())
    }

    /// Open the file `fildyn`.xml and read the numbers of species and of
    /// atoms, which the header returns.
    pub fn read_dyn_mat_param(fildyn: &Path) -> Result<Self> {
        let path = xml_name(fildyn);
        let mut xml = XmlTools::new();
        // The original creates a file that does not exist and then finds
        // none of the tags in it.
        if !path.is_file() || xml.xml_open_file(&path) == -1 {
            return Err(open_error("read_dyn_mat_param").into());
        }
        let mut file = Self {
            xml,
            path,
            ntyp: 0,
            nat: 0,
        };
        file.open("Root")?;
        file.open("GEOMETRY_INFO")?;
        file.ntyp = usize::try_from(file.integer("NUMBER_OF_TYPES")?)?;
        file.nat = usize::try_from(file.integer("NUMBER_OF_ATOMS")?)?;
        file.close()?;
        file.xml.rewind()?;
        Ok(file)
    }

    pub fn read_dyn_mat_header(&mut self) -> Result<DynMatHeader> {
        let (ntyp, nat) = (self.ntyp, self.nat);
        let mut header = DynMatHeader {
            ntyp,
            nat,
            zstareu: vec![[[0.0; 3]; 3]; nat],
            ramtns: vec![0.0; 27 * nat],
            ..DynMatHeader::default()
        };
        self.open("GEOMETRY_INFO")?;
        header.ibrav = self.integer("BRAVAIS_LATTICE_INDEX")?;
        header.nspin_mag = self.integer("SPIN_COMPONENTS")?;
        header.celldm = self.vector("CELL_DIMENSIONS")?;
        header.at = columns(self.matrix("AT")?);
        header.bg = columns(self.matrix("BG")?);
        header.omega = self.real("UNIT_CELL_VOLUME_AU")?;
        for nt in 1..=ntyp {
            header.atm.push(self.label(&format!("TYPE_NAME.{nt}"))?);
            header.amass.push(self.real(&format!("MASS.{nt}"))?);
        }
        for na in 1..=nat {
            // An empty tag that carries its values as attributes.
            let atom = format!("ATOM.{na}");
            self.label(&atom)?;
            let nt = usize::try_from(self.xml.get_i_attr(b"INDEX")?)?;
            self.require(&atom, (1..=ntyp).contains(&nt))?;
            header.ityp.push(nt - 1);
            let tau = self.xml.get_c_attr::<80>(b"TAU");
            header.tau.push(reals(&mut tau.trimmed_bytes())?);
            header.m_loc.push(if header.nspin_mag == 4 {
                self.vector(&format!("STARTING_MAG_.{na}"))?
            } else {
                [0.0; 3]
            });
        }
        header.nqs = usize::try_from(self.integer("NUMBER_OF_Q")?)?;
        self.close()?;
        if !self.open_if_present("DIELECTRIC_PROPERTIES")? {
            return Ok(header);
        }
        header.lrigid = self.xml.get_l_attr(b"epsil")?;
        let found_z = self.xml.get_l_attr(b"zstar")?;
        header.lraman = self.xml.get_l_attr(b"raman")?;
        if header.lrigid {
            header.epsil = transpose(columns(self.matrix("EPSILON")?));
            if found_z {
                self.open("ZSTAR")?;
                for (na, zstareu) in header.zstareu.iter_mut().enumerate() {
                    let aux = self.matrix(&format!("Z_AT_.{}", na + 1))?;
                    *zstareu = transpose(columns(aux));
                }
                self.close()?;
            }
            if header.lraman {
                self.open("RAMAN_TENSOR_A2")?;
                for (index, ramtns) in header.ramtns.chunks_exact_mut(9).enumerate() {
                    let (na, kc) = (index / 3 + 1, index % 3 + 1);
                    let aux = self.matrix(&format!("RAMAN_S_ALPHA.{na}.{kc}"))?;
                    ramtns.copy_from_slice(&aux);
                }
                self.close()?;
            }
        }
        self.close()?;
        Ok(header)
    }

    /// The wave vector number `iq`, counted from one, and its dynamical
    /// matrix phi(3,3,nat,nat).
    pub fn read_dyn_mat(&mut self, nat: usize, iq: usize) -> Result<([f64; 3], Vec<Z>)> {
        self.open(&format!("DYNAMICAL_MAT_.{iq}"))?;
        let xq = self.vector("Q_POINT")?;
        let mut phi = vec![Z::default(); 9 * nat * nat];
        for na in 0..nat {
            for nb in 0..nat {
                let aux = self.complex(&format!("PHI.{}.{}", na + 1, nb + 1), 9)?;
                phi[block(nat, na, nb)..][..9].copy_from_slice(&aux);
            }
        }
        self.close()?;
        Ok((xq, phi))
    }

    /// Close the file. The frequencies in Ry and the displacements
    /// u(3*nat,3*nat) are returned if the file contains them.
    pub fn read_dyn_mat_tail(&mut self, nat: usize) -> Result<Option<(Vec<f64>, Vec<Z>)>> {
        let modes = if self.open_if_present("FREQUENCIES_THZ_CMM1")? {
            let mut omega = Vec::with_capacity(3 * nat);
            let mut u = Vec::with_capacity(9 * nat * nat);
            for mu in 1..=3 * nat {
                let omega_: [f64; 2] = self.vector(&format!("OMEGA.{mu}"))?;
                omega.push(omega_[0] / RY_TO_THZ);
                u.extend(self.complex(&format!("DISPLACEMENT.{mu}"), 3 * nat)?);
            }
            self.close()?;
            Some((omega, u))
        } else {
            None
        };
        self.close()?;
        self.xml.xml_closefile()?;
        Ok(modes)
    }

    /// The mesh nr1, nr2, nr3 of the force constants. Call read_ifc next.
    pub fn read_ifc_param(&mut self) -> Result<[i32; 3]> {
        self.open("INTERATOMIC_FORCE_CONSTANTS")?;
        let blank = FArray::<i32, 1>::uninitialized([3], [1])?;
        let meshfft = self.read("MESH_NQ1_NQ2_NQ3", blank, false, XmlTools::readtag_iv)?;
        self.close()?;
        Ok(meshfft.as_defined_slice()?.try_into()?)
    }

    /// The Ewald parameter, the force constants phid(nr1*nr2*nr3,3,3,nat,nat)
    /// and, if the file contains it, their long-range part. The file is
    /// closed with Root still open, which leaves a message.
    pub fn read_ifc(
        &mut self,
        nr: [i32; 3],
        nat: usize,
    ) -> Result<(f64, Vec<f64>, Option<Vec<f64>>)> {
        let [nr1, nr2, nr3] = mesh_size(nr)?;
        let size = nr1 * nr2 * nr3;
        let tag = "INTERATOMIC_FORCE_CONSTANTS";
        let found = self.open_if_present(tag)?;
        self.require(tag, found)?;
        let mut alph = 0.0;
        let ierr = self.xml.readtag_r(b"alpha_ewald", &mut alph, true)?;
        if ierr != 0 || alph < 1.0e-8 {
            alph = 1.0; // for files written before this tag existed
        }
        // The caller of the original states whether the long-range part is
        // read. Here a look at the first block decides.
        let long_range = self.open_if_present("IFC_LR")?;
        if long_range {
            self.close()?;
        }
        self.xml.rewind()?;
        let mut phid = vec![0.0; 9 * size * nat * nat];
        let mut phid_lr = vec![0.0; if long_range { phid.len() } else { 0 }];
        for na in 0..nat {
            for nb in 0..nat {
                let mut nn = 0;
                for m3 in 1..=nr3 {
                    for m2 in 1..=nr2 {
                        for m1 in 1..=nr1 {
                            self.open(&cell_tag(na, nb, [m1, m2, m3]))?;
                            let entry = |ij: usize| nn + size * (ij + block(nat, na, nb));
                            for (ij, aux) in self.matrix("IFC")?.into_iter().enumerate() {
                                phid[entry(ij)] = aux;
                            }
                            if long_range {
                                for (ij, aux) in self.matrix("IFC_LR")?.into_iter().enumerate() {
                                    phid_lr[entry(ij)] = aux;
                                }
                            }
                            self.close()?;
                            nn += 1;
                        }
                    }
                }
            }
        }
        self.close()?;
        self.xml.xml_closefile()?;
        Ok((alph, phid, long_range.then_some(phid_lr)))
    }
}

fn columns(elements: [f64; 9]) -> [[f64; 3]; 3] {
    std::array::from_fn(|j| std::array::from_fn(|i| elements[i + 3 * j]))
}

fn cell_tag(na: usize, nb: usize, [m1, m2, m3]: [usize; 3]) -> String {
    format!("s_s1_m1_m2_m3.{}.{}.{m1}.{m2}.{m3}", na + 1, nb + 1)
}

/// The original prints a message and continues after a failed write.
fn written(status: Status) -> Result<()> {
    let status = status?;
    if status > 0 {
        return Err(format!("cannot write a tag of the dyn mat file ({status})").into());
    }
    Ok(())
}

fn vector(elements: &[f64]) -> Result<FArray<f64, 1>> {
    Ok(FArray::from_vec([elements.len()], [1], elements.to_vec())?)
}

fn matrix(elements: &[f64]) -> Result<FArray<f64, 2>> {
    Ok(FArray::from_vec([3, 3], [1; 2], elements.to_vec())?)
}

/// A file opened by write_dyn_mat_header. Either every matrix and the
/// tail or the force constants follow.
pub struct DynMatWriter {
    xml: XmlTools,
}

impl DynMatWriter {
    fn open(&mut self, tag: &str) -> Result<()> {
        written(self.xml.xmlw_opentag(tag.as_bytes(), false, false))
    }

    fn close(&mut self) -> Result<()> {
        Ok(self.xml.xmlw_closetag(None, false)?)
    }

    /// Create the file `fildyn`.xml. The optional arguments of the
    /// original are present as stated by `lrigid`, `zstareu` and `lraman`.
    pub fn write_dyn_mat_header(fildyn: &Path, header: &DynMatHeader) -> Result<Self> {
        header.check()?;
        let mut file = Self {
            xml: XmlTools::new(),
        };
        if file.xml.xml_open_file(&xml_name(fildyn)) == -1 {
            return Err(open_error("write_dyn_mat_header").into());
        }
        file.xml.add_c_attr(b"version", b"1.0");
        file.xml.add_c_attr(b"encoding", b"UTF-8");
        written(file.xml.writetag_c(b"xml", b"?", false))?;
        file.open("Root")?;
        file.geometry(header)?;
        file.dielectric_properties(header)?;
        Ok(file)
    }

    fn geometry(&mut self, header: &DynMatHeader) -> Result<()> {
        self.open("GEOMETRY_INFO")?;
        let xml = &mut self.xml;
        let [ntyp, nat, nqs] = [
            i32::try_from(header.ntyp)?,
            i32::try_from(header.nat)?,
            i32::try_from(header.nqs)?,
        ];
        written(xml.writetag_i(b"NUMBER_OF_TYPES", ntyp, false))?;
        written(xml.writetag_i(b"NUMBER_OF_ATOMS", nat, false))?;
        written(xml.writetag_i(b"BRAVAIS_LATTICE_INDEX", header.ibrav, false))?;
        written(xml.writetag_i(b"SPIN_COMPONENTS", header.nspin_mag, false))?;
        written(xml.writetag_rv(b"CELL_DIMENSIONS", &vector(&header.celldm)?, false))?;
        written(xml.writetag_rm(b"AT", &matrix(header.at.as_flattened())?, false))?;
        written(xml.writetag_rm(b"BG", &matrix(header.bg.as_flattened())?, false))?;
        written(xml.writetag_r(b"UNIT_CELL_VOLUME_AU", header.omega, false))?;
        for (nt, (atm, &amass)) in (1..).zip(header.atm.iter().zip(&header.amass)) {
            let tag = format!("TYPE_NAME.{nt}");
            written(xml.writetag_c(tag.as_bytes(), atm.as_bytes(), false))?;
            written(xml.writetag_r(format!("MASS.{nt}").as_bytes(), amass, false))?;
        }
        for (na, (&ityp, tau)) in header.ityp.iter().zip(&header.tau).enumerate() {
            xml.add_c_attr(b"SPECIES", header.atm[ityp].as_bytes());
            xml.add_i_attr(b"INDEX", i32::try_from(ityp + 1)?);
            xml.add_c_attr(b"TAU", &tau.map(r2c).join(&b' '));
            written(xml.writetag_c(format!("ATOM.{}", na + 1).as_bytes(), b"", false))?;
            if header.nspin_mag == 4 {
                let tag = format!("STARTING_MAG_.{}", na + 1);
                written(xml.writetag_rv(tag.as_bytes(), &vector(&header.m_loc[na])?, false))?;
            }
        }
        written(xml.writetag_i(b"NUMBER_OF_Q", nqs, false))?;
        self.close()
    }

    fn dielectric_properties(&mut self, header: &DynMatHeader) -> Result<()> {
        let zstareu_ = header.lrigid && !header.zstareu.is_empty();
        self.xml.add_l_attr(b"epsil", header.lrigid);
        self.xml.add_l_attr(b"zstar", zstareu_);
        self.xml.add_l_attr(b"raman", header.lraman);
        self.open("DIELECTRIC_PROPERTIES")?;
        if header.lrigid {
            let epsil = transpose(header.epsil);
            written(
                self.xml
                    .writetag_rm(b"EPSILON", &matrix(epsil.as_flattened())?, false),
            )?;
            if zstareu_ {
                self.open("ZSTAR")?;
                for (na, &zstareu) in header.zstareu.iter().enumerate() {
                    let tag = format!("Z_AT_.{}", na + 1);
                    let zstareu = matrix(transpose(zstareu).as_flattened())?;
                    written(self.xml.writetag_rm(tag.as_bytes(), &zstareu, false))?;
                }
                self.close()?;
            }
            if header.lraman {
                let convfact = square(BOHR_RADIUS_ANGS);
                self.open("RAMAN_TENSOR_A2")?;
                for (index, ramtns) in header.ramtns.chunks_exact(9).enumerate() {
                    let tag = format!("RAMAN_S_ALPHA.{}.{}", index / 3 + 1, index % 3 + 1);
                    let aux: Vec<_> = ramtns
                        .iter()
                        .map(|&ramtns| ramtns * header.omega / fpi * convfact)
                        .collect();
                    written(self.xml.writetag_rm(tag.as_bytes(), &matrix(&aux)?, false))?;
                }
                self.close()?;
            }
        }
        self.close()
    }

    /// Append the matrix phi(3,3,nat,nat) of the wave vector number `iq`,
    /// counted from one.
    pub fn write_dyn_mat(&mut self, nat: usize, iq: usize, xq: &[f64; 3], phi: &[Z]) -> Result<()> {
        if phi.len() != 9 * nat * nat {
            return Err("wrong size of a dynamical matrix".into());
        }
        self.open(&format!("DYNAMICAL_MAT_.{iq}"))?;
        written(self.xml.writetag_rv(b"Q_POINT", &vector(xq)?, false))?;
        for na in 0..nat {
            for nb in 0..nat {
                let aux = phi[block(nat, na, nb)..][..9].to_vec();
                let aux = FArray::from_vec([3, 3], [1; 2], aux)?;
                let tag = format!("PHI.{}.{}", na + 1, nb + 1);
                written(self.xml.writetag_zm(tag.as_bytes(), &aux, false))?;
            }
        }
        self.close()
    }

    /// Append the frequencies, given as squares in Ry^2, and the
    /// displacements u(3*nat,3*nat), and close the file.
    pub fn write_dyn_mat_tail(mut self, nat: usize, omega2: &[f64], u: &[Z]) -> Result<()> {
        if omega2.len() != 3 * nat || u.len() != 9 * nat * nat {
            return Err("wrong size of the modes of a dynamical matrix".into());
        }
        self.open("FREQUENCIES_THZ_CMM1")?;
        for (mu, &omega2) in omega2.iter().enumerate() {
            let om = omega2.abs().sqrt().copysign(omega2);
            let omega = vector(&[om * RY_TO_THZ, om * RY_TO_CMM1])?;
            let tag = format!("OMEGA.{}", mu + 1);
            written(self.xml.writetag_rv(tag.as_bytes(), &omega, false))?;
            let u = FArray::from_vec([3 * nat], [1], u[3 * nat * mu..][..3 * nat].to_vec())?;
            let tag = format!("DISPLACEMENT.{}", mu + 1);
            written(self.xml.writetag_zv(tag.as_bytes(), &u, false))?;
        }
        self.close()?;
        self.close()?;
        Ok(self.xml.xml_closefile()?)
    }

    /// Append the real part of the force constants
    /// phid(nr1*nr2*nr3,3,3,nat,nat) and close the file.
    pub fn write_ifc(
        mut self,
        alph: f64,
        nr: [i32; 3],
        nat: usize,
        phid: &[Z],
        phid_lr: Option<&[Z]>,
    ) -> Result<()> {
        let [nr1, nr2, nr3] = mesh_size(nr)?;
        let size = nr1 * nr2 * nr3;
        let entries = 9 * size * nat * nat;
        if phid.len() != entries || phid_lr.is_some_and(|phid| phid.len() != entries) {
            return Err("wrong size of the interatomic force constants".into());
        }
        self.open("INTERATOMIC_FORCE_CONSTANTS")?;
        let meshfft = FArray::from_vec([3], [1], nr.to_vec())?;
        written(self.xml.writetag_iv(b"MESH_NQ1_NQ2_NQ3", &meshfft, false))?;
        written(self.xml.writetag_r(b"alpha_ewald", alph, false))?;
        for na in 0..nat {
            for nb in 0..nat {
                let mut nn = 0;
                for m3 in 1..=nr3 {
                    for m2 in 1..=nr2 {
                        for m1 in 1..=nr1 {
                            let aux = |phid: &[Z]| -> [f64; 9] {
                                std::array::from_fn(|ij| {
                                    phid[nn + size * (ij + block(nat, na, nb))].re
                                })
                            };
                            self.open(&cell_tag(na, nb, [m1, m2, m3]))?;
                            written(self.xml.writetag_rm(b"IFC", &matrix(&aux(phid))?, false))?;
                            if let Some(phid_lr) = phid_lr {
                                let aux = matrix(&aux(phid_lr))?;
                                written(self.xml.writetag_rm(b"IFC_LR", &aux, false))?;
                            }
                            self.close()?;
                            nn += 1;
                        }
                    }
                }
            }
        }
        self.close()?;
        self.close()?;
        Ok(self.xml.xml_closefile()?)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A directory for the files of one test, removed at its end.
    pub(in crate::ph) struct Scratch(PathBuf);

    impl Scratch {
        pub(in crate::ph) fn new(purpose: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let number = NEXT.fetch_add(1, Ordering::Relaxed);
            let process = std::process::id();
            let path = std::env::temp_dir().join(format!("qe-rs-{purpose}-{process}-{number}"));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }

        pub(in crate::ph) fn file(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn ramp(size: usize, first: f64) -> Vec<f64> {
        (0..size).map(|n| first + n as f64 / 8.0).collect()
    }

    fn complex_ramp(size: usize, first: f64) -> Vec<Z> {
        let value = |re| Z { re, im: 0.5 - re };
        ramp(size, first).into_iter().map(value).collect()
    }

    /// Two species and two atoms with every optional block.
    pub(in crate::ph) fn header() -> DynMatHeader {
        DynMatHeader {
            ntyp: 2,
            nat: 2,
            ibrav: 2,
            nspin_mag: 4,
            celldm: [10.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            at: [[-0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [-0.5, 0.5, 0.0]],
            bg: [[-1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, -1.0]],
            omega: 289.40625,
            atm: vec!["Al".into(), "As".into()],
            amass: vec![26.98, 74.92],
            tau: vec![[0.0; 3], [0.25, 0.25, -0.25]],
            ityp: vec![1, 0],
            m_loc: vec![[0.0, 0.5, 0.0], [0.125, 0.0, -1.0]],
            nqs: 2,
            lrigid: true,
            epsil: [[8.0, 1.0, 2.0], [3.0, 9.0, 4.0], [5.0, 6.0, 10.0]],
            zstareu: vec![
                [[2.0, 0.25, 0.5], [0.75, 2.5, 1.0], [1.25, 1.5, 3.0]],
                [[-2.0, 0.0, 0.5], [0.0, -2.5, 0.0], [0.0, 0.0, -3.0]],
            ],
            lraman: true,
            ramtns: ramp(54, -1.0),
        }
    }

    #[test]
    fn the_xml_suffix_is_removed_from_a_name() {
        for (name, found, rest) in [
            ("alas.dyn1.xml", true, "alas.dyn1"),
            ("ALAS.XML", true, "ALAS"),
            ("a.xml  ", true, "a"),
            (".xml", true, ""),
            ("alas.dyn1", false, "alas.dyn1"),
            ("a.xmls", false, "a.xmls"),
            ("xml", false, "xml"),
            ("", false, ""),
        ] {
            let mut string = name.to_string();
            assert_eq!(has_xml(&mut string), found, "{name}");
            assert_eq!(string, rest);
        }
    }

    #[test]
    fn a_dynamical_matrix_returns_from_its_file() {
        let scratch = Scratch::new("dyn-mat");
        let (path, header) = (scratch.file("alas.dyn2"), header());
        let xq = [[0.0, 0.5, -0.25], [0.0, -0.5, 0.25]];
        let phi = [complex_ramp(36, -2.0), complex_ramp(36, 7.0)];
        let u = complex_ramp(36, 0.25);
        let omega2 = [-4.0, 0.0, 1.0, 4.0, 9.0, 16.0];

        let mut file = DynMatWriter::write_dyn_mat_header(&path, &header).unwrap();
        for iq in 0..2 {
            file.write_dyn_mat(2, iq + 1, &xq[iq], &phi[iq]).unwrap();
        }
        file.write_dyn_mat_tail(2, &omega2, &u).unwrap();

        let text = std::fs::read_to_string(scratch.file("alas.dyn2.xml")).unwrap();
        for line in [
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>",
            "    <NUMBER_OF_TYPES>2</NUMBER_OF_TYPES>",
            "    <TYPE_NAME.2>As</TYPE_NAME.2>",
            "    <ATOM.2 SPECIES=\"Al\" INDEX=\"1\" TAU=\"0.25000000000000000 \
             0.25000000000000000 -0.25000000000000000\"/>",
            "  <DIELECTRIC_PROPERTIES epsil=\"true\" zstar=\"true\" raman=\"true\">",
            "      <Z_AT_.1>",
            "      <RAMAN_S_ALPHA.2.3>",
            "    <PHI.1.2>",
            "    <OMEGA.6>",
            "</Root>",
        ] {
            assert!(text.lines().any(|found| found == line), "{line}");
        }

        let mut file = DynMatFile::read_dyn_mat_param(&path).unwrap();
        let mut found = file.read_dyn_mat_header().unwrap();
        // The file holds the Raman tensor of the original unit, A^2.
        let convfact = square(BOHR_RADIUS_ANGS);
        for (found, given) in found.ramtns.iter().zip(&header.ramtns) {
            let expected = given * header.omega / fpi * convfact;
            assert!((found - expected).abs() <= 1.0e-15 * expected.abs());
        }
        found.ramtns.clone_from(&header.ramtns);
        assert_eq!(found, header);
        for iq in 0..2 {
            let (found_q, found_phi) = file.read_dyn_mat(2, iq + 1).unwrap();
            assert_eq!((found_q, &found_phi), (xq[iq], &phi[iq]));
        }
        let (omega, found_u) = file.read_dyn_mat_tail(2).unwrap().unwrap();
        for (found, expected) in omega.iter().zip([-2.0, 0.0, 1.0, 2.0, 3.0, 4.0]) {
            assert!((found - expected).abs() < 1.0e-14);
        }
        assert_eq!(found_u, u);
        assert!(file.take_messages().is_empty());
    }

    #[test]
    fn optional_header_blocks_can_be_absent() {
        let scratch = Scratch::new("dyn-header");
        let path = scratch.file("dyn");
        let mut given = header();
        given.nspin_mag = 1;
        given.zstareu.clear();
        given.lraman = false;
        for lrigid in [true, false] {
            given.lrigid = lrigid;
            // Neither matrices nor a tail: only the header is read.
            drop(DynMatWriter::write_dyn_mat_header(&path, &given).unwrap());
            let mut file = DynMatFile::read_dyn_mat_param(&path).unwrap();
            let found = file.read_dyn_mat_header().unwrap();
            assert_eq!((found.lrigid, found.lraman), (lrigid, false));
            let epsil = if lrigid { given.epsil } else { [[0.0; 3]; 3] };
            assert_eq!(found.epsil, epsil);
            assert_eq!(found.zstareu, [[[0.0; 3]; 3]; 2]);
            assert_eq!(found.m_loc, [[0.0; 3]; 2]);
            assert!(found.ramtns.iter().all(|&ramtns| ramtns == 0.0));
        }
    }

    #[test]
    fn force_constants_return_from_their_file() {
        let scratch = Scratch::new("ifc");
        let path = scratch.file("alas.fc");
        let nr = [2, 1, 3];
        let size = 9 * 6 * 4;
        let (phid, phid_lr) = (complex_ramp(size, -9.0), complex_ramp(size, 11.0));
        let real = |phid: &[Z]| phid.iter().map(|phid| phid.re).collect::<Vec<_>>();
        for (alph, long_range) in [(0.75, true), (0.75, false), (0.0, false)] {
            let file = DynMatWriter::write_dyn_mat_header(&path, &header()).unwrap();
            let phid_lr = long_range.then_some(phid_lr.as_slice());
            file.write_ifc(alph, nr, 2, &phid, phid_lr).unwrap();
            let mut file = DynMatFile::read_dyn_mat_param(&path).unwrap();
            file.read_dyn_mat_header().unwrap();
            assert_eq!(file.read_ifc_param().unwrap(), nr);
            let (found_alph, found, found_lr) = file.read_ifc(nr, 2).unwrap();
            // A vanishing parameter stands for an old file.
            assert_eq!(found_alph, if alph == 0.0 { 1.0 } else { alph });
            assert_eq!(found, real(&phid));
            assert_eq!(found_lr, phid_lr.map(real));
            assert_eq!(
                file.take_messages(),
                ["warning: file closed at level 1 with tag Root open"]
            );
        }
    }

    /// The layout of older releases: every value on lines of its own,
    /// attributes on each tag, and complex numbers separated by commas.
    #[test]
    fn files_of_older_releases_can_be_read() {
        let phi: String = (0..9)
            .map(|n| format!(" {n}.5E+000,-{n}.0E+000\n"))
            .collect();
        let text = format!(
            "<?xml version=\"1.0\"?>\n<Root>\n  <GEOMETRY_INFO>\n\
             <NUMBER_OF_TYPES type=\"integer\" size=\"1\">\n         1\n</NUMBER_OF_TYPES>\n\
             <NUMBER_OF_ATOMS type=\"integer\" size=\"1\">\n         1\n</NUMBER_OF_ATOMS>\n\
             <BRAVAIS_LATTICE_INDEX type=\"integer\" size=\"1\">\n 1\n</BRAVAIS_LATTICE_INDEX>\n\
             <SPIN_COMPONENTS type=\"integer\" size=\"1\">\n 1\n</SPIN_COMPONENTS>\n\
             <CELL_DIMENSIONS type=\"real\" size=\"6\">\n 8.0E+000\n 0.0\n 0.0\n 0.0\n 0.0\n 0.0\n\
             </CELL_DIMENSIONS>\n\
             <AT type=\"real\" size=\"9\" columns=\"3\">\n 1.0 0.0 0.0 \n 0.0 1.0 0.0 \n 0.0 0.0 1.0\n</AT>\n\
             <BG type=\"real\" size=\"9\" columns=\"3\">\n 1.0 0.0 0.0 \n 0.0 1.0 0.0 \n 0.0 0.0 1.0\n</BG>\n\
             <UNIT_CELL_VOLUME_AU type=\"real\" size=\"1\">\n 5.12E+002\n</UNIT_CELL_VOLUME_AU>\n\
             <TYPE_NAME.1 type=\"character\" size=\"1\" len=\"3\">\nSi \n</TYPE_NAME.1>\n\
             <MASS.1 type=\"real\" size=\"1\">\n 2.8E+001\n</MASS.1>\n\
             <ATOM.1 SPECIES=\"Si \" INDEX=\"1\" TAU=\"0.0E+000 5.0E-001 0.0E+000\"/>\n\
             <NUMBER_OF_Q type=\"integer\" size=\"1\">\n         1\n</NUMBER_OF_Q>\n\
             </GEOMETRY_INFO>\n  <DYNAMICAL_MAT_.1>\n\
             <Q_POINT type=\"real\" size=\"3\" columns=\"3\">\n 0.0E+000  0.0E+000  5.0E-001\n</Q_POINT>\n\
             <PHI.1.1 type=\"complex\" size=\"9\">\n{phi}</PHI.1.1>\n  </DYNAMICAL_MAT_.1>\n</Root>\n"
        );
        let scratch = Scratch::new("old-dyn-mat");
        std::fs::write(scratch.file("si.dyn.xml"), text).unwrap();
        let mut file = DynMatFile::read_dyn_mat_param(&scratch.file("si.dyn")).unwrap();
        let header = file.read_dyn_mat_header().unwrap();
        assert_eq!((header.ntyp, header.nat, header.nqs), (1, 1, 1));
        assert_eq!((header.atm[0].as_str(), header.amass[0]), ("Si", 28.0));
        assert_eq!((header.celldm[0], header.omega), (8.0, 512.0));
        assert_eq!(header.tau, [[0.0, 0.5, 0.0]]);
        assert!(!header.lrigid && !header.lraman);
        let (xq, phi) = file.read_dyn_mat(1, 1).unwrap();
        assert_eq!(xq, [0.0, 0.0, 0.5]);
        assert_eq!((phi[5].re, phi[5].im), (5.5, -5.0));
        // No frequencies: the search for them ends at the first line, and
        // the end of Root is still found.
        assert!(file.read_dyn_mat_tail(1).unwrap().is_none());
        assert!(file.take_messages().is_empty());
    }

    #[test]
    fn missing_files_and_tags_are_errors() {
        let scratch = Scratch::new("no-dyn-mat");
        let path = scratch.file("absent");
        let error = DynMatFile::read_dyn_mat_param(&path).err().unwrap();
        let error = error.downcast::<QeError>().unwrap();
        assert_eq!((error.routine, error.code), ("read_dyn_mat_param", 1));
        assert!(!scratch.file("absent.xml").exists());

        let mut file = DynMatWriter::write_dyn_mat_header(&path, &header()).unwrap();
        file.write_dyn_mat(2, 1, &[0.0; 3], &complex_ramp(36, 0.0))
            .unwrap();
        file.write_dyn_mat_tail(2, &[0.0; 6], &complex_ramp(36, 0.0))
            .unwrap();
        let mut file = DynMatFile::read_dyn_mat_param(&path).unwrap();
        file.read_dyn_mat_header().unwrap();
        let error = file.read_dyn_mat(2, 3).unwrap_err().to_string();
        assert!(error.contains("DYNAMICAL_MAT_.3"), "{error}");
    }

    #[test]
    fn sizes_are_checked_before_writing() {
        let scratch = Scratch::new("bad-dyn-mat");
        let path = scratch.file("dyn");
        let mut bad = header();
        bad.amass.pop();
        assert!(DynMatWriter::write_dyn_mat_header(&path, &bad).is_err());
        assert!(!scratch.file("dyn.xml").exists());
        let mut file = DynMatWriter::write_dyn_mat_header(&path, &header()).unwrap();
        assert!(file.write_dyn_mat(2, 1, &[0.0; 3], &[]).is_err());
        assert!(file.write_ifc(1.0, [1, 1, 1], 2, &[], None).is_err());
    }
}
