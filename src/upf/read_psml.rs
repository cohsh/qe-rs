//! Direct port of all seven procedures in QE 7.6 `upflib/read_psml.f90`.
//! Copyright (C) 2023 Quantum ESPRESSO Foundation. GPL-2.0-or-later.
//! Reference: 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
//!
//! Original IERR, PRINT/bare STOP, allocation order, two-pass XML scans and
//! undefined output elements are preserved. Rust errors separately detect
//! undefined operands, invalid storage, overflow and allocation misuse.
//! Canonical original module: `read_psml_module`. `ReadPsml` and XML/array
//! helpers are additional Rust context. Original interpolation input arrays
//! retain `rint`, `betaint` and `chint`; output temporaries are Rust additions.
use super::pseudo_types::{pseudo_upf, reset_upf};
use super::splinelib::{SplineError, dosplineint_1D};
use super::storage::{
    add, allocate_one_based as allocate, allocated as arr, allocated_mut as am, need,
};
use super::upf_utils::spdf_to_l;
use super::xmltools::{XmlError, XmlTools};
use crate::fortran::extent;
use crate::fortran::{ArrayError, FArray, FChar};
use crate::upf::upf_const::{e2, fpi};
use std::fmt;
use std::path::Path;

#[derive(Debug)]
pub enum PsmlError {
    Array(ArrayError),
    Xml(XmlError),
    Spline(SplineError),
    UndefinedField(&'static str),
    AlreadyAllocated(&'static str),
    IntegerOverflow,
    OriginalStop { tag: FChar<30>, ierr: i32 },
}
impl fmt::Display for PsmlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PSML reader: {self:?}")
    }
}
impl std::error::Error for PsmlError {}
impl From<SplineError> for PsmlError {
    fn from(value: SplineError) -> Self {
        Self::Spline(value)
    }
}
fn prefix(array: &FArray<f64, 1>, count: i32) -> Result<Vec<f64>, PsmlError> {
    (1..=count).map(|i| Ok(*array.get([i])?)).collect()
}
fn interpolate(upf: &pseudo_upf, old: &FArray<f64, 1>) -> Result<Vec<f64>, PsmlError> {
    let count = i32::try_from(old.len()).map_err(|_| PsmlError::IntegerOverflow)?;
    let r = prefix(arr(&upf.r)?, count)?;
    let new_r = arr(&upf.rab)?.as_defined_slice()?;
    let mut output = vec![0.0; extent(need(upf.mesh, "mesh")?)];
    dosplineint_1D(&r, old.as_defined_slice()?, new_r, &mut output)?;
    Ok(output)
}

/// Public module function; extra functionals after the first two are ignored.
pub fn libxc_to_qe(nxc: i32, xc: &[i32]) -> Result<FChar<25>, PsmlError> {
    if nxc >= 2 && xc.len() < 2 {
        return Err(ArrayError::LengthMismatch {
            expected: 2,
            actual: xc.len(),
        }
        .into());
    }
    let libxc_to_qe: &[u8] = if nxc < 2 {
        b"Not Recognized"
    } else {
        match (xc[0], xc[1]) {
            (1, 9) => b"SLA-PZ",
            (1, 12) => b"SLA-PW",
            (101, 130) => b"SLA-PW-PBX-PBC",
            (116, 133) => b"SLA-PW-PSX-PSC",
            _ => b"Not Recognized",
        }
    };
    Ok(FChar::from_bytes(libxc_to_qe))
}

/// The original host-associated XML unit and exact diagnostic WRITE records.
#[derive(Default)]
pub struct ReadPsml {
    pub xml: XmlTools,
    pub messages: Vec<Vec<u8>>,
}
impl ReadPsml {
    fn sync(&mut self) {
        self.messages.extend(self.xml.take_message_bytes());
    }
    fn open(&mut self, tag: &[u8], with_ierr: bool) -> Result<i32, PsmlError> {
        let result = self.xml.xmlr_opentag(tag, with_ierr);
        self.sync();
        Ok(result?)
    }
    fn close(&mut self) -> Result<(), PsmlError> {
        let result = self.xml.xmlr_closetag(None, false);
        self.sync();
        result?;
        Ok(())
    }
    fn ci<const N: usize>(&mut self, name: &[u8]) -> FChar<N> {
        let result = self.xml.get_c_attr(name);
        self.sync();
        result
    }
    fn ii(&mut self, name: &[u8]) -> Result<Option<i32>, PsmlError> {
        let result = self.xml.get_i_attr_option(name);
        self.sync();
        Ok(result?)
    }
    fn rr(&mut self, name: &[u8]) -> Result<Option<f64>, PsmlError> {
        let result = self.xml.get_r_attr_option(name);
        self.sync();
        Ok(result?)
    }
    fn tc<const N: usize>(&mut self, tag: &[u8], value: &mut FChar<N>) -> Result<i32, PsmlError> {
        let result = self.xml.readtag_c(tag, value, true);
        self.sync();
        Ok(result?)
    }
    fn read_reals(&mut self, value: &mut FArray<f64, 1>) -> Result<(), PsmlError> {
        let result = self.xml.read_real_record(value);
        self.sync();
        Ok(result?)
    }
    fn stop(&mut self, tag: FChar<30>, ierr: i32) -> PsmlError {
        let mut line = b" read_psml: error reading tag ".to_vec();
        line.extend_from_slice(tag.trimmed_bytes());
        self.messages.push(line);
        PsmlError::OriginalStop { tag, ierr }
    }
    pub fn read_psml(&mut self, filename: &Path, upf: &mut pseudo_upf) -> Result<i32, PsmlError> {
        reset_upf(upf);
        let iun = self.xml.xml_open_file(filename);
        self.sync();
        if iun == -1 {
            return Err(self.stop(FChar::from_bytes(b"file"), 1));
        }
        let mut tag = FChar::<30>::from_bytes(b"psml");
        let mut ierr = self.open(tag.trimmed_bytes(), true)?;
        if ierr != 0 {
            return Err(self.stop(tag, ierr));
        }
        upf.nv = Some(self.ci(b"version"));
        upf.author = Some(self.ci(b"uuid"));
        tag = FChar::from_bytes(b"provenance");
        ierr = self.open(tag.trimmed_bytes(), true)?;
        if ierr != 0 {
            return Err(self.stop(tag, ierr));
        }
        upf.generated = Some(self.ci(b"creator"));
        let mut author = b"UUID: ".to_vec();
        author.extend_from_slice(need(upf.author, "author")?.trimmed_bytes());
        upf.author = Some(FChar::from_bytes(&author));
        upf.date = Some(self.ci(b"date"));
        let mut comment = b"PSML file v. ".to_vec();
        comment.extend_from_slice(need(upf.nv, "nv")?.trimmed_bytes());
        upf.comment = Some(FChar::from_bytes(&comment));
        self.close()?;
        tag = FChar::from_bytes(b"pseudo-atom-spec");
        ierr = self.read_psml_pseudo_atom_spec(upf, &mut tag)?;
        if ierr != 0 {
            return Err(self.stop(tag, ierr));
        }
        tag = FChar::from_bytes(b"grid");
        ierr = self.read_psml_grid(upf)?;
        if ierr != 0 {
            return Err(self.stop(tag, ierr));
        }
        tag = FChar::from_bytes(b"valence-charge");
        let mut slot = upf.rho_at.take();
        let result = self.read_psml_radialfunc(upf, tag.trimmed_bytes(), &mut slot);
        upf.rho_at = slot;
        ierr = result?;
        if ierr != 0 {
            return Err(self.stop(tag, ierr));
        }
        if need(upf.nlcc, "nlcc")? {
            tag = FChar::from_bytes(b"pseudocore-charge");
            let mut slot = upf.rho_atc.take();
            let result = self.read_psml_radialfunc(upf, tag.trimmed_bytes(), &mut slot);
            upf.rho_atc = slot;
            ierr = result?;
            if ierr != 0 {
                return Err(self.stop(tag, ierr));
            }
            let a = am(&mut upf.rho_atc)?;
            for i in 0..a.len() {
                let v = *a.get([i32::try_from(i).map_err(|_| PsmlError::IntegerOverflow)? + 1])?;
                a.set_linear(i, v / fpi)?;
            }
        }
        tag = FChar::from_bytes(b"local-potential");
        let mut slot = upf.vloc.take();
        let result = self.read_psml_radialfunc(upf, tag.trimmed_bytes(), &mut slot);
        upf.vloc = slot;
        ierr = result?;
        if ierr != 0 {
            return Err(self.stop(tag, ierr));
        }
        tag = FChar::from_bytes(b"nonlocal-projectors");
        ierr = self.read_psml_nonlocal_projectors(upf)?;
        if ierr != 0 {
            return Err(self.stop(tag, ierr));
        }
        tag = FChar::from_bytes(b"pseudo-wave-functions");
        ierr = self.read_psml_pseudo_wave_functions(upf)?;
        if ierr != 0 {
            let mut line = b" read_psml: tag ".to_vec();
            line.extend_from_slice(tag.trimmed_bytes());
            line.extend_from_slice(b" not present");
            self.messages.push(line);
            upf.nwfc = Some(0);
        }
        self.close()?;
        let result = self.xml.xml_closefile();
        self.sync();
        result?;
        upf.r = None;
        allocate(&mut upf.r, [extent(need(upf.mesh, "mesh")?)], "r")?;
        let rab = arr(&upf.rab)?.as_defined_slice()?.to_vec();
        for (i, v) in rab.into_iter().enumerate() {
            am(&mut upf.r)?.set_linear(i, v)?;
        }
        am(&mut upf.rab)?.fill(need(upf.dx, "dx")?);
        let a = am(&mut upf.vloc)?;
        for i in 0..a.len() {
            let v = *a.get([i32::try_from(i).map_err(|_| PsmlError::IntegerOverflow)? + 1])?;
            a.set_linear(i, e2 * v)?;
        }
        let d = am(&mut upf.dion)?;
        for i in 0..d.len() {
            let v = d.as_defined_slice()?[i];
            d.set_linear(i, e2 * v)?;
        }
        Ok(0)
    }

    pub fn read_psml_pseudo_atom_spec(
        &mut self,
        upf: &mut pseudo_upf,
        tag: &mut FChar<30>,
    ) -> Result<i32, PsmlError> {
        upf.typ = Some(FChar::from_bytes(b"NC"));
        let mut ierr = self.open(b"pseudo-atom-spec", true)?;
        if ierr != 0 {
            return Ok(ierr);
        }
        upf.psd = Some(self.ci(b"atomic-label"));
        upf.zmesh = self.rr(b"atomic-number")?;
        upf.rel = Some(self.ci(b"relativity"));
        if need(upf.rel, "rel")?.as_bytes()[..5] == *b"dirac" {
            upf.rel = Some(FChar::from_bytes(b"full"));
            upf.has_so = Some(true);
        }
        let cc: FChar<3> = self.ci(b"core-corrections");
        upf.nlcc = Some(cc.as_bytes() == b"yes");
        *tag = FChar::from_bytes(b"exchange-correlation");
        ierr = self.open(tag.trimmed_bytes(), true)?;
        if ierr != 0 {
            return Ok(ierr);
        }
        *tag = FChar::from_bytes(b"libxc-info");
        ierr = self.open(tag.trimmed_bytes(), true)?;
        if ierr != 0 {
            return Ok(ierr);
        }
        let nxc = need(self.ii(b"number-of-functionals")?, "nxc")?;
        let mut xc = FArray::<i32, 1>::uninitialized([6], [1])?;
        for n in 1..=nxc {
            *tag = FChar::from_bytes(b"functional");
            let mut value = None;
            let result = self
                .xml
                .readtag_i_option(tag.trimmed_bytes(), &mut value, true);
            self.sync();
            ierr = result?;
            if ierr > 0 {
                return Ok(ierr);
            }
            value = self.ii(b"id")?;
            if let Some(v) = value {
                xc.set([n], v)?;
            } else {
                xc.set_undefined([n])?;
            }
        }
        self.close()?;
        self.close()?;
        // libxc_to_qe inspects only the first two elements when nxc >= 2.
        let ids: Vec<_> = (1..=if nxc >= 2 { 2 } else { 0 })
            .map(|n| xc.get([n]).copied())
            .collect::<Result<_, _>>()?;
        upf.dft = Some(libxc_to_qe(nxc, &ids)?);
        *tag = FChar::from_bytes(b"valence-configuration");
        ierr = self.open(tag.trimmed_bytes(), true)?;
        if ierr != 0 {
            return Ok(ierr);
        }
        *tag = FChar::from_bytes(b"total-valence-charge");
        upf.zp = self.rr(tag.trimmed_bytes())?;
        let mut n = 0;
        loop {
            *tag = FChar::from_bytes(b"shell");
            let mut cc = FChar::<3>::blank();
            ierr = self.tc(tag.trimmed_bytes(), &mut cc)?;
            if ierr != -1 {
                break;
            }
            n = add(n, 1)?;
        }
        upf.nwfc = Some(n);
        self.close()?;
        self.close()?;
        Ok(0)
    }

    #[allow(
        unused_variables,
        reason = "Retain original unused source declaration spelling"
    )]
    pub fn read_psml_grid(&mut self, upf: &mut pseudo_upf) -> Result<i32, PsmlError> {
        let mut ierr = self.open(b"grid", true)?;
        if ierr != 0 {
            return Ok(ierr);
        }
        let npt = need(self.ii(b"npts")?, "npt")?;
        allocate(&mut upf.r, [extent(npt)], "r")?;
        let mut dum = FChar::<1>::blank();
        ierr = self.tc(b"annotation", &mut dum)?;
        if ierr > 0 {
            return Ok(ierr);
        }
        let step = self.rr(b"step")?;
        let r0 = self.rr(b"scale")?;
        let delta = self.rr(b"delta")?;
        let result = self.xml.readtag_rv(b"grid-data", am(&mut upf.r)?, true);
        self.sync();
        ierr = result?;
        if ierr != 0 {
            return Ok(ierr);
        }
        self.close()?;
        upf.dx = Some(0.01);
        upf.rmax = Some(5.0);
        upf.mesh = Some((5.0_f64 / 0.01 + 1.0) as i32);
        let mesh = need(upf.mesh, "mesh")?;
        allocate(&mut upf.rab, [extent(mesh)], "rab")?;
        for n in 1..=mesh {
            am(&mut upf.rab)?.set([n], f64::from(n - 1) * 0.01)?;
        }
        Ok(ierr)
    }

    pub fn read_psml_radialfunc(
        &mut self,
        upf: &pseudo_upf,
        tag: &[u8],
        rho: &mut Option<FArray<f64, 1>>,
    ) -> Result<i32, PsmlError> {
        let mut ierr = self.open(tag, true)?;
        if ierr != 0 {
            return Ok(ierr);
        }
        ierr = self.open(b"radfunc", true)?;
        if ierr != 0 {
            return Ok(ierr);
        }
        ierr = self.open(b"data", true)?;
        if ierr != 0 {
            return Ok(ierr);
        }
        let npt = need(self.ii(b"npts")?, "npt")?;
        if extent(npt) > arr(&upf.r)?.len() {
            return Ok(1);
        }
        let mut rint = FArray::uninitialized([extent(npt)], [1])?;
        allocate(rho, [extent(need(upf.mesh, "mesh")?)], "rho")?;
        self.read_reals(&mut rint)?;
        let output = interpolate(upf, &rint)?;
        for (i, v) in output.into_iter().enumerate() {
            am(rho)?.set_linear(i, v)?;
        }
        self.close()?;
        self.close()?;
        self.close()?;
        Ok(ierr)
    }

    pub fn read_psml_nonlocal_projectors(
        &mut self,
        upf: &mut pseudo_upf,
    ) -> Result<i32, PsmlError> {
        let mut ierr = self.open(b"nonlocal-projectors", true)?;
        if ierr != 0 {
            return Ok(ierr);
        }
        upf.nbeta = Some(0);
        upf.kkbeta = Some(0);
        let mut nb = 0;
        loop {
            ierr = self.open(b"proj", true)?;
            let spdf: FChar<1> = self.ci(b"l");
            let j = self.rr(b"j")?;
            let ekb = self.rr(b"ekb")?;
            self.open(b"radfunc", false)?;
            if ierr == -10 && upf.nbeta == Some(0) {
                upf.nbeta = Some(nb);
                let n = extent(nb);
                allocate(&mut upf.els_beta, [n], "els_beta")?;
                allocate(&mut upf.lll, [n], "lll")?;
                allocate(&mut upf.kbeta, [n], "kbeta")?;
                allocate(&mut upf.rcut, [n], "rcut")?;
                allocate(&mut upf.rcutus, [n], "rcutus")?;
                allocate(&mut upf.dion, [n, n], "dion")?;
                allocate(&mut upf.qqq, [n, n], "qqq")?;
                allocate(&mut upf.beta, [extent(need(upf.mesh, "mesh")?), n], "beta")?;
                if need(upf.has_so, "has_so")? {
                    allocate(&mut upf.jjj, [n], "jjj")?;
                }
                am(&mut upf.rcut)?.fill(0.0);
                am(&mut upf.rcutus)?.fill(0.0);
                am(&mut upf.dion)?.fill(0.0);
                am(&mut upf.qqq)?.fill(0.0);
                nb = 0;
            }
            nb = add(nb, 1)?;
            ierr = self.open(b"data", true)?;
            let npt = need(self.ii(b"npts")?, "npt")?;
            if need(upf.nbeta, "nbeta")? > 0 {
                let mut betaint = FArray::uninitialized([extent(npt)], [1])?;
                self.read_reals(&mut betaint)?;
                let output = interpolate(upf, &betaint)?;
                for (i, v) in output.into_iter().enumerate() {
                    am(&mut upf.beta)?.set(
                        [
                            i32::try_from(i).map_err(|_| PsmlError::IntegerOverflow)? + 1,
                            nb,
                        ],
                        v,
                    )?;
                }
                for n in 1..=need(upf.mesh, "mesh")? {
                    let v = *arr(&upf.beta)?.get([n, nb])? * *arr(&upf.rab)?.get([n])?;
                    am(&mut upf.beta)?.set([n, nb], v)?;
                }
                am(&mut upf.dion)?.set([nb, nb], need(ekb, "ekb")?)?;
                am(&mut upf.els_beta)?.set([nb], FChar::from_bytes(&[b'*', spdf.as_bytes()[0]]))?;
                am(&mut upf.lll)?.set([nb], spdf_to_l(spdf.as_bytes()[0]))?;
                if need(upf.has_so, "has_so")? {
                    am(&mut upf.jjj)?.set([nb], need(j, "j")?)?;
                }
                am(&mut upf.kbeta)?.set([nb], npt)?;
            } else {
                upf.kkbeta = Some(need(upf.kkbeta, "kkbeta")?.max(npt));
            }
            self.close()?;
            self.close()?;
            self.close()?;
            if nb == need(upf.nbeta, "nbeta")? {
                break;
            }
        }
        self.close()?;
        Ok(ierr)
    }

    pub fn read_psml_pseudo_wave_functions(
        &mut self,
        upf: &mut pseudo_upf,
    ) -> Result<i32, PsmlError> {
        let mut ierr = self.open(b"pseudo-wave-functions", true)?;
        if ierr != 0 {
            return Ok(ierr);
        }
        let nw = need(upf.nwfc, "nwfc")?;
        let n = extent(nw);
        allocate(&mut upf.chi, [extent(need(upf.mesh, "mesh")?), n], "chi")?;
        allocate(&mut upf.els, [n], "els")?;
        allocate(&mut upf.oc, [n], "oc")?;
        allocate(&mut upf.lchi, [n], "lchi")?;
        allocate(&mut upf.nchi, [n], "nchi")?;
        allocate(&mut upf.rcut_chi, [n], "rcut_chi")?;
        allocate(&mut upf.rcutus_chi, [n], "rcutus_chi")?;
        allocate(&mut upf.epseu, [n], "epseu")?;
        am(&mut upf.rcut_chi)?.fill(0.0);
        am(&mut upf.rcutus_chi)?.fill(0.0);
        am(&mut upf.oc)?.set([nw], 0.0)?;
        if need(upf.has_so, "has_so")? {
            allocate(&mut upf.jchi, [n], "jchi")?;
        }
        for n in 1..=nw {
            ierr = self.open(b"pswf", true)?;
            if ierr != 0 {
                return Ok(ierr);
            }
            let spdf: FChar<1> = self.ci(b"l");
            let nchi = self.ii(b"n")?;
            if let Some(v) = nchi {
                am(&mut upf.nchi)?.set([n], v)?;
            } else {
                am(&mut upf.nchi)?.set_undefined([n])?;
            }
            if need(upf.has_so, "has_so")? {
                let value = self.rr(b"j")?;
                if let Some(v) = value {
                    am(&mut upf.jchi)?.set([n], v)?;
                } else {
                    am(&mut upf.jchi)?.set_undefined([n])?;
                }
            }
            let energy = self.rr(b"energy_level")?;
            if let Some(v) = energy {
                am(&mut upf.epseu)?.set([n], v)?;
            } else {
                am(&mut upf.epseu)?.set_undefined([n])?;
            }
            am(&mut upf.lchi)?.set([n], spdf_to_l(spdf.as_bytes()[0]))?;
            let value = need(nchi, "nchi")?;
            let digit = if (0..=9).contains(&value) {
                b'0' + value as u8
            } else {
                b'*'
            };
            am(&mut upf.els)?.set([n], FChar::from_bytes(&[digit, spdf.as_bytes()[0]]))?;
            self.open(b"radfunc", false)?;
            ierr = self.open(b"data", true)?;
            let npt = need(self.ii(b"npts")?, "npt")?;
            if extent(npt) > arr(&upf.r)?.len() {
                return Ok(1);
            }
            let mut chint = FArray::uninitialized([extent(npt)], [1])?;
            self.read_reals(&mut chint)?;
            let output = interpolate(upf, &chint)?;
            for (i, v) in output.into_iter().enumerate() {
                am(&mut upf.chi)?.set(
                    [
                        i32::try_from(i).map_err(|_| PsmlError::IntegerOverflow)? + 1,
                        n,
                    ],
                    v,
                )?;
            }
            self.close()?;
            self.close()?;
            self.close()?;
        }
        self.close()?;
        Ok(ierr)
    }
}
