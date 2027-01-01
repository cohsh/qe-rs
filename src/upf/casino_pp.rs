//! QE 7.6 upflib/casino_pp.f90, part of the Quantum ESPRESSO distribution
//! (the file has no copyright line of its own). GPL-2.0-or-later. Rust
//! translation, 2026-12-31.
//!
//! Norm-conserving pseudopotentials from and to the tabulated format of
//! CASINO. The module variables are the fields of one value; nlc, nnl,
//! bhstype and numeric are absent, because no statement uses them, and the
//! linked lists are vectors. The value of a projector at the last point of
//! an even mesh, which the original leaves undefined, is zero. Projectors
//! without a wavefunction and input that addresses data outside an array
//! are errors. For a potential without projectors the original also lists
//! one undefined angular momentum.

use super::converters::{Projectors, atomic_charge_if, channel, local_channel, set_orbitals};
use super::storage::{add, array, character, column, element, need};
use super::{
    atomic_number::atomic_number, error::upf_error, pseudo_types::pseudo_upf, quadrature::simpson,
};
use crate::fortran::format::Format;
use crate::fortran::formatted_write::{formatted, list_integer};
use crate::fortran::list_read::{ListValue, RecordFile};
use crate::fortran::stream::{
    Result, fields, open, record_integers, record_reals, record_vector, skip_record, skip_records,
    vector_status,
};
use crate::fortran::{FChar, extent, trim};
use crate::precision::square;
use std::io::Write;

/// One wavefunction of the awfn files. The numbers of electrons, eup and
/// edwn, belong to a file and are local variables; occ has no use.
pub struct wavfun_list {
    pub nquant: i32,
    pub lquant: i32,
    pub label: FChar<2>,
    pub wavefunc: Vec<f64>,
}

/// One potential times r, and the angular momentum in its title. As in the
/// original only the position in the file has an effect.
pub struct channel_list {
    pub lquant: i32,
    pub channel: Vec<f64>,
}

/// The module variables. The arrays are empty before their allocation, and
/// the second index is that of a vector: the angular momentum for vnl, the
/// wavefunction for chi_.
pub struct CasinoPp {
    dft_: FChar<20>,
    psd_: FChar<2>,
    zp_: f64,
    lmax_: i32,
    lloc: i32,
    nchi: i32,
    rel_: i32,
    nlcc_: bool,
    els_: Vec<FChar<2>>,
    zmesh: f64,
    pub xmin: f64,
    pub dx: f64,
    pub tn_prefac: f64,
    pub tn_grid: bool,
    r_: Vec<f64>,
    mesh_: i32,
    vnl: Vec<Vec<f64>>,
    lchi_: Vec<i32>,
    nns_: Vec<i32>,
    chi_: Vec<Vec<f64>>,
    oc_: Vec<f64>,
}

impl Default for CasinoPp {
    fn default() -> Self {
        Self {
            dft_: FChar::blank(),
            psd_: FChar::blank(),
            zp_: 0.0,
            lmax_: -1,
            lloc: 0,
            nchi: 0,
            rel_: 0,
            nlcc_: false,
            els_: Vec::new(),
            zmesh: 0.0,
            xmin: -7.0,
            dx: 20.0 / 1500.0,
            tn_prefac: 0.75E-6,
            tn_grid: true,
            r_: Vec::new(),
            mesh_: 0,
            vnl: Vec::new(),
            lchi_: Vec::new(),
            nns_: Vec::new(),
            chi_: Vec::new(),
            oc_: Vec::new(),
        }
    }
}

/// A formatted READ of labels with two characters.
fn labels<const N: usize>(file: &mut RecordFile, format: &str) -> Result<[FChar<2>; N]> {
    let format = Format::parse(format.as_bytes())?;
    let destinations = [None::<FChar<2>>; N].map(character);
    let values = fields(file, Some(&format), destinations)?;
    Ok(values.map(|value| match value {
        ListValue::Character {
            value: Some(label), ..
        } => FChar::from_bytes(&label),
        _ => unreachable!("character input destinations"),
    }))
}

/// Count an electron in the rows (nquant, lquant, occupation) of the ground
/// state. As in the original an orbital counts as found only if it is in
/// the first row: a match in a later row is counted there, too, but also
/// starts a new row if one is free.
fn count_electron(gs: &mut [[i32; 3]], nquant: i32, lquant: i32) {
    let mut found = true;
    for row in gs.iter_mut() {
        if row[..2] == [nquant, lquant] {
            row[2] += 1;
            break;
        }
        found = false;
    }
    if !found {
        if let Some(row) = gs.iter_mut().find(|row| row[0] == 0) {
            *row = [nquant, lquant, 1];
        }
    }
}

impl CasinoPp {
    /// Read a CASINO tabulated pp file and its associated awfn files. Some
    /// basic processing such as removing the r factors from the potentials
    /// is also performed.
    pub fn read_casino(
        &mut self,
        iunps: &mut RecordFile,
        waveunit: &mut [RecordFile],
        stderr: &mut impl Write,
    ) -> Result<()> {
        self.dft_ = "HF".into(); // hardcoded in the original, too
        self.nlcc_ = false; // always false for CASINO pps
        let [rellab, psd_] = labels(iunps, "(a2,35x,a2)")?;
        self.psd_ = psd_;
        skip_record(iunps)?;
        self.rel_ = i32::from(rellab.trimmed_bytes() == b"DF");
        // atomic number and pseudo charge
        [self.zmesh, self.zp_] = record_reals(iunps)?;
        skip_records(iunps, 3)?;
        [self.lloc] = record_integers(iunps)?;
        if self.zp_ <= 0.0 {
            upf_error(b"read_casino", b"Wrong zp ", 1)?;
        }
        if self.lloc > 3 || self.lloc < 0 {
            upf_error(b"read_casino", b"Wrong lloc ", 1)?;
        }
        // the radial mesh
        skip_records(iunps, 3)?;
        [self.mesh_] = record_integers(iunps)?;
        let mesh_ = extent(self.mesh_);
        skip_record(iunps)?;
        self.r_.clear();
        for _ in 0..mesh_ {
            let [r_] = record_reals(iunps)?;
            self.r_.push(r_);
        }
        // Read in the different channels of V_nl, up to the first record
        // that is not a title. The title of the first one is required.
        let title = Format::parse(b"(15x,I1,7x)")?;
        let [ListValue::Integer(Some(mut lquant))] =
            fields(iunps, Some(&title), [ListValue::Integer(None)])?
        else {
            return Err("missing angular momentum of a potential".into());
        };
        let mut channels = Vec::new();
        loop {
            let channel = record_vector(iunps, mesh_)?;
            channels.push(channel_list { lquant, channel });
            let mut next = [ListValue::Integer(None)];
            let ios = iunps.read_formatted(&title, &mut next)?.iostat;
            match next {
                [ListValue::Integer(Some(l))] if ios == 0 => lquant = l,
                _ => break,
            }
        }
        self.lmax_ = channels.len() as i32 - 1;
        let r_ = &self.r_;
        self.vnl = channels
            .into_iter()
            .map(|pptr| {
                // Removing the factor of r CASINO has
                let quotients = pptr.channel.iter().zip(r_).map(|(v, r)| v / r);
                let mut vnl: Vec<_> = quotients.collect();
                // correcting for possible divide by zero
                if r_.first() == Some(&0.0) {
                    vnl[0] = 0.0;
                }
                vnl
            })
            .collect();
        self.read_wavefunctions(waveunit)?;
        writeln!(stderr, "Pseudopotential successfully read")?;
        Ok(())
    }

    /// The part of read_casino for the awfn files. The first of them is the
    /// ground state, whose orbitals are all kept.
    fn read_wavefunctions(&mut self, waveunit: &mut [RecordFile]) -> Result<()> {
        let mesh_ = extent(self.mesh_);
        let mut gs = Vec::new();
        let mut wavefunctions: Vec<wavfun_list> = Vec::new();
        for (j, file) in waveunit.iter_mut().enumerate() {
            let groundstate = j == 0;
            skip_records(file, 4)?;
            let [orbs] = record_integers(file)?;
            if groundstate {
                gs = vec![[0; 3]; extent(orbs)];
            }
            skip_records(file, 2)?;
            let [eup, edwn] = record_integers(file)?;
            skip_record(file)?;
            for _ in 0..add(eup, edwn)? {
                let [_, nquant, lquant] = record_integers(file)?;
                if groundstate {
                    count_electron(&mut gs, nquant, lquant);
                }
            }
            skip_records(file, 2)?;
            skip_records(file, mesh_)?;
            for _ in 0..orbs {
                let [label] = labels(file, "(13x,a2)")?;
                let [_, nquant, lquant] = record_integers(file)?;
                let found = gs.iter().any(|row| row[..2] == [nquant, lquant])
                    || wavefunctions
                        .iter()
                        .any(|mptr| [mptr.nquant, mptr.lquant] == [nquant, lquant]);
                if !groundstate && found {
                    skip_records(file, mesh_)?;
                    continue;
                }
                let (iostat, wavefunc) = vector_status(file, mesh_)?;
                if iostat > 0 {
                    upf_error(b"read_casino", b"pseudo file is empty or wrong", 1)?;
                } else if iostat < 0 {
                    return Err("end of file in a wavefunction".into());
                }
                wavefunctions.push(wavfun_list {
                    nquant,
                    lquant,
                    label,
                    wavefunc,
                });
            }
        }
        if wavefunctions.is_empty() {
            return Err("read_casino: no wavefunction in the awfn files".into());
        }
        self.nchi = i32::try_from(wavefunctions.len())?;
        // Sort out the occupation numbers
        self.oc_ = gs.iter().map(|row| f64::from(row[2])).collect();
        self.oc_.resize(wavefunctions.len(), 0.0);
        (self.nns_, self.lchi_) = (Vec::new(), Vec::new());
        (self.els_, self.chi_) = (Vec::new(), Vec::new());
        for mptr in wavefunctions {
            self.nns_.push(mptr.nquant);
            self.lchi_.push(mptr.lquant);
            self.els_.push(mptr.label);
            self.chi_.push(mptr.wavefunc);
        }
        Ok(())
    }

    pub fn convert_casino(&mut self, upf_out: &mut pseudo_upf) -> Result<()> {
        let (lmax_, lloc, nchi, mesh) = (self.lmax_, self.lloc, self.nchi, self.mesh_);
        let r = std::mem::take(&mut self.r_);
        let mut vnl = std::mem::take(&mut self.vnl);
        let lchi_ = std::mem::take(&mut self.lchi_);
        let chi_ = std::mem::take(&mut self.chi_);

        upf_out.nv = Some("2.0.1".into());
        for absent in [
            &mut upf_out.tvanp,
            &mut upf_out.tpawp,
            &mut upf_out.tcoulombp,
            &mut upf_out.has_so,
            &mut upf_out.has_wfc,
            &mut upf_out.has_gipaw,
            &mut upf_out.paw_as_gipaw,
            &mut upf_out.with_metagga_info,
        ] {
            *absent = Some(false);
        }
        upf_out.generated = Some("From a Trail & Needs tabulated PP for CASINO".into());
        upf_out.author = Some("unknown".into());
        upf_out.date = Some("unknown".into());
        upf_out.comment = Some("Info: automatically converted from CASINO Tabulated format".into());
        let rel = match self.rel_ {
            0 => "no",
            1 => "scalar",
            _ => "full",
        };
        upf_out.rel = Some(rel.into());

        if self.xmin == 0.0 {
            let second = r.get(1).ok_or("a mesh with fewer than two points")?;
            self.xmin = (self.zmesh * second).ln();
        }
        // The radial grid
        let (zmesh, dx) = (self.zmesh, self.dx);
        upf_out.mesh = Some(mesh);
        upf_out.zmesh = Some(zmesh);
        upf_out.dx = Some(dx);
        upf_out.xmin = Some(self.xmin);
        let rmax = r.iter().copied().fold(f64::MIN, f64::max);
        upf_out.rmax = Some(rmax);

        // subtract out the local part from the different potential channels
        let vloc = channel(&vnl, lloc)?.to_vec();
        for (l, vnl) in (0..).zip(&mut vnl) {
            if l != lloc {
                for (vnl, vloc) in vnl.iter_mut().zip(&vloc) {
                    *vnl -= vloc;
                }
            }
        }
        upf_out.vloc = array([mesh], vloc)?;

        // Compute the derivatives of the grid. The Trail and Needs grids use
        // r(i) = (tn_prefac / zmesh)*( exp(i*dx) - 1 ) so must be treated
        // differently to standard QE grids.
        let rab: Vec<f64> = if self.tn_grid {
            let offset = self.tn_prefac / zmesh;
            r.iter().map(|r| dx * (r + offset)).collect()
        } else {
            r.iter().map(|r| dx * r).collect()
        };

        // The pseudo wavefunctions are just given directly
        upf_out.nwfc = Some(nchi);
        let numbers = [std::mem::take(&mut self.nns_), lchi_.clone()];
        let oc_ = std::mem::take(&mut self.oc_);
        set_orbitals(upf_out, self.els_.clone(), numbers, oc_)?;
        atomic_charge_if(upf_out, chi_.concat(), |oc| oc != 0.0)?;

        upf_out.psd = Some(self.psd_);
        upf_out.typ = Some("NC".into());
        upf_out.nlcc = Some(self.nlcc_);
        upf_out.zp = Some(self.zp_);
        upf_out.etotps = Some(0.0);
        upf_out.ecutrho = Some(0.0);
        upf_out.ecutwfc = Some(0.0);
        local_channel(upf_out, lmax_, lloc)?;
        let nbeta = lmax_;
        upf_out.nbeta = Some(nbeta);
        upf_out.rcut = array([nbeta], vec![0.0; extent(nbeta)])?;
        upf_out.rcutus = array([nbeta], vec![0.0; extent(nbeta)])?;
        upf_out.dft = Some(FChar::from_bytes(self.dft_.as_bytes()));

        if nbeta > 0 {
            let beyond = r.iter().position(|&r| r > rmax);
            let mut kkbeta = beyond.map_or(mesh, |ir| ir as i32 + 1);
            // make sure kkbeta is odd as required for simpson
            if kkbeta % 2 == 0 {
                kkbeta -= 1;
            }
            upf_out.kkbeta = Some(kkbeta);
            let mut projectors = Projectors::new(mesh, nbeta);
            for ((&l, chi_), &els) in lchi_.iter().zip(&chi_).zip(&self.els_) {
                if l != lloc {
                    let points = chi_.iter().zip(channel(&vnl, l)?);
                    let points = points.take(extent(kkbeta));
                    let beta: Vec<f64> = points.clone().map(|(chi, vnl)| chi * vnl).collect();
                    let aux: Vec<f64> = points.map(|(&chi, vnl)| square(chi) * vnl).collect();
                    let vll = simpson(kkbeta, &aux, &rab)?;
                    // the last point with a value of the projector
                    let ikk2 = beta.iter().rposition(|beta| beta.abs() > 1.0E-12);
                    let kbeta = ikk2.map_or(kkbeta, |ir| ir as i32 + 1);
                    let iv = projectors.push(els, l, kbeta, beta)?;
                    projectors.couple(iv, iv, 1.0 / vll);
                }
                if projectors.count() >= extent(nbeta) {
                    break; // skip additional pseudo wfns
                }
            }
            projectors.store(upf_out)?;
        } else {
            upf_out.els_beta = array([nbeta], Vec::new())?;
        }
        upf_out.r = array([mesh], r)?;
        upf_out.rab = array([mesh], rab)?;
        Ok(())
    }

    /// Write the file of CASINO from the potentials of conv_upf2casino.
    /// Standard output receives the warning of atomic_number.
    pub fn write_casino_tab(
        &mut self,
        upf_in: &pseudo_upf,
        fileout: &[u8],
        stdout: &mut impl Write,
    ) -> Result<()> {
        let mesh = need(upf_in.mesh, "mesh")?;
        let psd = need(upf_in.psd, "psd")?;
        let mut unout_ = open(trim(fileout))?;
        unout_.write_all(b" Converted Pseudopotential in REAL space for ")?;
        unout_.write_all(psd.as_bytes())?;
        writeln!(unout_, "\n Atomic number and pseudo-charge")?;
        let (atomic_number, warning) = atomic_number(psd.as_bytes())?;
        stdout.write_all(&warning)?;
        let zp = need(upf_in.zp, "zp")?;
        let lloc = need(upf_in.lloc, "lloc")?;
        let mut text = formatted("(I3,F8.2)", &[atomic_number], &[zp]);
        text += " Energy units (rydberg/hartree/ev):\n";
        text += " rydberg\n";
        text += " Angular momentum of local component (0=s,1=p,2=d..)\n";
        text += &formatted("(I2)", &[lloc], &[]);
        text += " NLRULE override (1) VMC/DMC (2) config gen (0 ==> input/default VALUE)\n";
        text += " 0 0\n";
        text += " Number of grid points\n";
        text += &list_integer(extent(mesh));
        text += "\n R(i) in atomic units\n";
        text += &formatted("(3x,E22.15)", &[], column(&upf_in.r, mesh, [1])?);
        for (l, vnl) in (0..).zip(std::mem::take(&mut self.vnl)) {
            text += &formatted("('r*potential (L=',I1,') in Ry')", &[l], &[]);
            text += &formatted("(3x,E22.15)", &[], &vnl);
        }
        unout_.write_all(text.as_bytes())?;
        unout_.flush()?;
        Ok(())
    }

    /// The potentials times r for write_casino_tab. The answer is false
    /// where the original stops with exit status zero.
    pub fn conv_upf2casino(
        &mut self,
        upf_in: &pseudo_upf,
        stderr: &mut impl Write,
    ) -> Result<bool> {
        // This is an offset added to the wavefunctions to eliminate any
        // divide by zeros that may be caused by zeroed wavefunction terms.
        const offset: f64 = 1.0E-20;

        if need(upf_in.typ, "typ")?.trimmed_bytes() != b"NC" {
            writeln!(stderr, " \n WRONG PSEUDOPOTENTIAL!")?;
            let requirement = " Only norm-conserving pps can be used in CASINO!";
            writeln!(stderr, "{requirement}")?;
            return Ok(false);
        }
        let mesh = need(upf_in.mesh, "mesh")?;
        let nbeta = need(upf_in.nbeta, "nbeta")?;
        let channels = extent(add(nbeta, 1)?);
        let number = |n: i32| list_integer(n as usize);
        writeln!(stderr, " Number of grid points: {}", number(mesh))?;
        writeln!(stderr, " Number of KB projectors: {}", number(nbeta))?;
        write!(stderr, " Channel(s) of KB projectors: ")?;
        for i in 1..=nbeta {
            write!(stderr, "{}", number(element(&upf_in.lll, [i])?))?;
        }
        let title = "\n Number of channels to be re-constructed: ";
        writeln!(stderr, "{title}{}", list_integer(channels))?;

        // Set up the local component of each channel
        let r = column(&upf_in.r, mesh, [1])?;
        let vloc = column(&upf_in.vloc, mesh, [1])?;
        let local: Vec<f64> = r.iter().zip(vloc).map(|(r, vloc)| r * vloc).collect();
        self.vnl = vec![local; channels];
        for i in 1..=nbeta {
            let lll = element(&upf_in.lll, [i])?;
            let chi = column(&upf_in.chi, mesh, [1, add(lll, 1)?])?;
            let beta = column(&upf_in.beta, mesh, [1, i])?;
            // Check if any wfc components have been zeroed and apply the
            // offset IF they have
            let zeroed = chi.contains(&0.0);
            if zeroed {
                let format =
                    "('Applying ',ES10.3,' offset to wavefunction to avoid divide by zero')";
                stderr.write_all(formatted(format, &[], &[offset]).as_bytes())?;
            }
            let shift = if zeroed { offset } else { 0.0 };
            let vnl = usize::try_from(lll).ok().and_then(|l| self.vnl.get_mut(l));
            let vnl = vnl.ok_or("a projector beyond the channels of the CASINO file")?;
            for (((vnl, beta), chi), r) in vnl.iter_mut().zip(beta).zip(chi).zip(r) {
                *vnl += beta / (chi + shift) * r;
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::write_upf_new::tests::hydrogen;
    use super::*;
    use crate::ph::io_dyn_mat::tests::Scratch;

    pub(in crate::upf) const POTENTIALS: &str = "DF Pseudopotential in real space for H
Atomic number and pseudo-charge
 2 1.0
Energy units (rydberg/hartree/ev):
rydberg
Angular momentum of local component (0=s,1=p,2=d..)
 1
NLRULE override (1) VMC/DMC (2) config gen (0 ==> input/default value)
 0 0
Number of grid points
 3
R(i) in atomic units
 0.0
 1.0
 2.0
r*potential (L=0) in Ry
 0.0
 -1.0
 -4.0
r*potential (L=1) in Ry
 0.0
 -2.0 -2.0
";

    /// The states, then the wavefunctions with their label and l.
    pub(in crate::upf) fn awfn(states: &str, orbitals: &[(&str, i32, &str)]) -> String {
        let mut text = format!(
            "title\nAtomic number\n 2\nTotal number of orbitals\n {}\n\
             configuration\nNumber of up, downspin electrons\n {} 0\nStates\n{states}\
             Radial grid (a.u.)\n 3\n 0.0\n 1.0\n 2.0\n",
            orbitals.len(),
            states.lines().count(),
        );
        for (number, (label, l, values)) in (1..).zip(orbitals) {
            let n = &label[..1];
            text += &format!("Orbital # {number} [{label}]\n 0 {n} {l}\n{values}\n");
        }
        text
    }

    fn tabulated_potential(unoccupied: &str) -> CasinoPp {
        let ground = awfn(" 1 1 0\n", &[("1S", 0, " 1.0\n 2.0\n 3.0")]);
        // Only the second orbital of the excited state is new.
        let excited = [("1S", 0, " 7.0\n 7.0\n 7.0"), ("2P", 1, unoccupied)];
        let excited = awfn(" 1 2 1\n", &excited);
        let mut casino = CasinoPp {
            xmin: -2.0,
            dx: 0.5,
            tn_prefac: 1.0,
            ..CasinoPp::default()
        };
        let mut iunps = RecordFile::from_bytes(POTENTIALS.as_bytes());
        let mut waveunit = [ground, excited].map(|file| RecordFile::from_bytes(file.as_bytes()));
        let mut stderr = Vec::new();
        casino
            .read_casino(&mut iunps, &mut waveunit, &mut stderr)
            .unwrap();
        assert_eq!(stderr, b"Pseudopotential successfully read\n");
        casino
    }

    #[test]
    fn an_unoccupied_orbital_is_stored_without_squaring_it() {
        // Squaring the last value before multiplying by zero would produce NaN.
        let mut casino = tabulated_potential(" 0.0\n 1.0\n 1.0e200");
        let mut upf = pseudo_upf::default();
        casino.convert_casino(&mut upf).unwrap();
        assert_eq!(element(&upf.chi, [3, 2]).unwrap(), 1.0e200);
        assert_eq!(upf.rho_at, array([3], vec![1.0, 4.0, 9.0]).unwrap());
    }

    #[test]
    fn a_tabulated_potential_becomes_separable() {
        let mut casino = tabulated_potential(" 0.0\n 1.0\n 4.0");
        // The potentials without the factor r
        assert_eq!(casino.vnl, [[0.0, -1.0, -2.0], [0.0, -2.0, -1.0]]);

        let mut upf = pseudo_upf::default();
        casino.convert_casino(&mut upf).unwrap();
        assert_eq!(upf.psd, Some("H".into()));
        assert_eq!(upf.rel, Some("scalar".into()));
        assert_eq!(upf.dft, Some("HF".into()));
        assert_eq!([upf.lmax, upf.lloc, upf.nbeta], [Some(0), Some(1), Some(1)]);
        assert_eq!([upf.zmesh, upf.zp, upf.rmax], [2.0, 1.0, 2.0].map(Some));
        assert_eq!(upf.vloc, array([3], vec![0.0, -2.0, -1.0]).unwrap());
        // dx * (r + tn_prefac / zmesh)
        assert_eq!(upf.rab, array([3], vec![0.25, 0.75, 1.25]).unwrap());
        assert_eq!(upf.lchi, array([2], vec![0, 1]).unwrap());
        assert_eq!(upf.els, array([2], vec!["1S".into(), "2P".into()]).unwrap());
        assert_eq!(upf.oc, array([2], vec![1.0, 0.0]).unwrap());
        assert_eq!(upf.rho_at, array([3], vec![1.0, 4.0, 9.0]).unwrap());
        // The wavefunction times the difference (0, 1, -1), and the inverse
        // of its integral (0 + 4*4*0.75 - 9*1.25)/3
        assert_eq!(upf.beta, array([3, 1], vec![0.0, 2.0, -3.0]).unwrap());
        assert_eq!(upf.dion, array([1, 1], vec![4.0]).unwrap());
        assert_eq!(upf.kbeta, array([1], vec![3]).unwrap());
        // The module arrays are deallocated.
        assert!(casino.convert_casino(&mut upf).is_err());
    }

    #[test]
    fn wrong_headers_stop_with_the_original_message() {
        for (old, new, message) in [
            (" 2 1.0\n", " 2 0.0\n", b"Wrong zp".as_slice()),
            ("=d..)\n 1\n", "=d..)\n 4\n", b"Wrong lloc".as_slice()),
        ] {
            let text = POTENTIALS.replacen(old, new, 1);
            let mut iunps = RecordFile::from_bytes(text.as_bytes());
            let error = CasinoPp::default()
                .read_casino(&mut iunps, &mut [], &mut Vec::new())
                .unwrap_err();
            let stop = error
                .downcast_ref::<crate::upf::error::UpfStop>()
                .expect("the original calls upf_error");
            assert_eq!(trim(&stop.message), message);
        }
    }

    #[test]
    fn electrons_of_a_later_orbital_also_take_a_free_row() {
        let mut gs = [[0; 3]; 3];
        for (nquant, lquant) in [(3, 0), (3, 0), (3, 1), (3, 1)] {
            count_electron(&mut gs, nquant, lquant);
        }
        assert_eq!(gs, [[3, 0, 2], [3, 1, 2], [3, 1, 1]]);
        let mut gs = [[0; 3]; 2];
        for (nquant, lquant) in [(3, 0), (3, 1), (3, 1), (3, 1)] {
            count_electron(&mut gs, nquant, lquant);
        }
        assert_eq!(gs, [[3, 0, 1], [3, 1, 3]]);
    }

    #[test]
    fn the_casino_file_has_the_layout_of_the_original() {
        let upf = hydrogen();
        let mut casino = CasinoPp::default();
        let mut stderr = Vec::new();
        assert!(casino.conv_upf2casino(&upf, &mut stderr).unwrap());
        let expected = " Number of grid points:            2
 Number of KB projectors:            1
 Channel(s) of KB projectors:            0
 Number of channels to be re-constructed:            2
";
        assert_eq!(String::from_utf8(stderr).unwrap(), expected);
        let scratch = Scratch::new("casino");
        let path = scratch.file("H.out");
        let name = path.as_os_str().as_encoded_bytes();
        let mut stdout = Vec::new();
        casino.write_casino_tab(&upf, name, &mut stdout).unwrap();
        assert!(stdout.is_empty());
        let text = std::fs::read_to_string(&path).unwrap();
        // r*vloc for l = 1, and with beta/chi*r = r in addition for l = 0
        let expected = r"
 Atomic number and pseudo-charge
  1    1.00
 Energy units (rydberg/hartree/ev):
 rydberg
 Angular momentum of local component (0=s,1=p,2=d..)
-1
 NLRULE override (1) VMC/DMC (2) config gen (0 ==> input/default VALUE)
 0 0
 Number of grid points
           2
 R(i) in atomic units
    0.250000000000000E+00
    0.500000000000000E+00
r*potential (L=0) in Ry
    0.000000000000000E+00
   -0.500000000000000E+00
r*potential (L=1) in Ry
   -0.250000000000000E+00
   -0.100000000000000E+01
";
        let title = " Converted Pseudopotential in REAL space for H ";
        assert_eq!(text, format!("{title}{expected}"));
    }

    #[test]
    fn zeros_of_a_wavefunction_receive_an_offset() {
        let mut upf = hydrogen();
        upf.chi = array([2, 1], vec![0.0, 1.0]).unwrap();
        upf.beta = array([2, 1], vec![0.0, 1.0]).unwrap();
        let mut casino = CasinoPp::default();
        let mut stderr = Vec::new();
        assert!(casino.conv_upf2casino(&upf, &mut stderr).unwrap());
        let message = "Applying  1.000E-20 offset to wavefunction to avoid divide by zero\n";
        assert!(String::from_utf8(stderr).unwrap().ends_with(message));
        assert_eq!(casino.vnl, [[-0.25, -0.5], [-0.25, -1.0]]);
        upf.typ = Some("US".into());
        let mut stderr = Vec::new();
        assert!(!casino.conv_upf2casino(&upf, &mut stderr).unwrap());
        assert!(stderr.starts_with(b" \n WRONG PSEUDOPOTENTIAL!\n Only norm-conserving"));
    }
}
