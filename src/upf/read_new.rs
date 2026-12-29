// Direct port of QE 7.6 upflib/read_upf_new.f90, all 13 module procedures.
// Copyright (C) 2020 Quantum ESPRESSO group. GPL-2.0-or-later; see License.
// Reference: 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.

//! Stateful UPF v2/schema reader. Original IERR values are successful Rust
//! returns; Rust errors describe undefined/unallocated inputs or safe runtime
//! constraints. Fields and allocations already changed remain changed on error.
//! Canonical original module: `read_upf_new_module`. `ReadUpfNew` and the
//! XML/storage helpers are additional Rust context; original IERR OUTs keep
//! their existing Rust result representation. Original locals keep their names.

use super::pseudo_types::pseudo_upf;
use super::storage::{self, allocate as alloc, allocated as a, allocated_mut as am, need};
use super::xmltools::{XmlError, XmlTools};
use crate::fortran::{ArrayError, FArray, FChar};
use crate::fortran::{extent, maxval_i32};
use std::fmt;
use std::path::Path;

#[derive(Debug)]
pub enum UpfReadError {
    Array(ArrayError),
    Lex(crate::fortran::list_read::LexError),
    Xml(XmlError),
    UndefinedField(&'static str),
    AlreadyAllocated(&'static str),
    IntegerOverflow,
}

impl fmt::Display for UpfReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UPF reader: {self:?}")
    }
}
impl std::error::Error for UpfReadError {}
impl From<crate::fortran::list_read::LexError> for UpfReadError {
    fn from(value: crate::fortran::list_read::LexError) -> Self {
        Self::Lex(value)
    }
}

fn twice(value: i32) -> Result<i32, UpfReadError> {
    storage::mul(value, 2).map_err(Into::into)
}
fn plus_one(value: i32) -> Result<i32, UpfReadError> {
    storage::add(value, 1).map_err(Into::into)
}
fn tag_fixed<const N: usize>(tag: String) -> Vec<u8> {
    FChar::<N>::from_bytes(tag.as_bytes())
        .trimmed_bytes()
        .to_vec()
}

/// Replacement for the original module's `iun`, `v2`, and diagnostic state.
pub struct ReadUpfNew {
    pub xml: XmlTools,
    pub v2: bool,
    /// One original WRITE record per string, in call order.
    pub messages: Vec<String>,
    /// Exact original diagnostic bytes, one record per entry. `messages` is
    /// the convenience UTF-8 view and can replace invalid UTF-8 sequences.
    pub message_bytes: Vec<Vec<u8>>,
}

impl Default for ReadUpfNew {
    fn default() -> Self {
        Self::new(false)
    }
}

impl ReadUpfNew {
    pub fn new(v2: bool) -> Self {
        Self {
            xml: XmlTools::new(),
            v2,
            messages: Vec::new(),
            message_bytes: Vec::new(),
        }
    }
    fn sync(&mut self) {
        for message in self.xml.take_message_bytes() {
            self.messages
                .push(String::from_utf8_lossy(&message).into_owned());
            self.message_bytes.push(message);
        }
    }
    fn message(&mut self, message: &str) {
        self.messages.push(message.to_owned());
        self.message_bytes.push(message.as_bytes().to_vec());
    }
    pub fn capitalize_if_v2(&self, strin: &[u8]) -> Vec<u8> {
        crate::fortran::trim(strin)
            .iter()
            .map(|c| if self.v2 { c.to_ascii_uppercase() } else { *c })
            .collect()
    }
    fn tag(&self, name: &str) -> Vec<u8> {
        self.capitalize_if_v2(name.as_bytes())
    }
    fn open(&mut self, tag: &[u8], with_ierr: bool) -> Result<i32, UpfReadError> {
        let result = self.xml.xmlr_opentag(tag, with_ierr);
        self.sync();
        Ok(result?)
    }
    fn close(&mut self) -> Result<(), UpfReadError> {
        let result = self.xml.xmlr_closetag(None, false);
        self.sync();
        result?;
        Ok(())
    }
    fn ci<const N: usize>(&mut self, name: &[u8], slot: &mut Option<FChar<N>>) {
        *slot = Some(self.xml.get_c_attr(name));
        self.sync();
    }
    fn ii(&mut self, name: &[u8], slot: &mut Option<i32>) -> Result<(), UpfReadError> {
        *slot = None;
        let result = self.xml.get_i_attr_option(name);
        self.sync();
        *slot = result?;
        Ok(())
    }
    fn rr(&mut self, name: &[u8], slot: &mut Option<f64>) -> Result<(), UpfReadError> {
        *slot = None;
        let result = self.xml.get_r_attr_option(name);
        self.sync();
        *slot = result?;
        Ok(())
    }
    fn ll(&mut self, name: &[u8], slot: &mut Option<bool>) -> Result<(), UpfReadError> {
        *slot = None;
        let result = self.xml.get_l_attr_option(name);
        self.sync();
        *slot = result?;
        Ok(())
    }
    fn tc<const N: usize>(
        &mut self,
        tag: &[u8],
        slot: &mut Option<FChar<N>>,
    ) -> Result<i32, UpfReadError> {
        let mut value = FChar::blank();
        let status = self.xml.readtag_c(tag, &mut value, false);
        self.sync();
        *slot = Some(value);
        Ok(status?)
    }
    fn ti(&mut self, tag: &[u8], slot: &mut Option<i32>) -> Result<i32, UpfReadError> {
        let status = self.xml.readtag_i_option(tag, slot, false);
        self.sync();
        Ok(status?)
    }
    fn tr(&mut self, tag: &[u8], slot: &mut Option<f64>) -> Result<i32, UpfReadError> {
        let status = self.xml.readtag_r_option(tag, slot, false);
        self.sync();
        Ok(status?)
    }
    fn tl(&mut self, tag: &[u8], slot: &mut Option<bool>) -> Result<i32, UpfReadError> {
        let status = self.xml.readtag_l_option(tag, slot, false);
        self.sync();
        Ok(status?)
    }
    fn rv(
        &mut self,
        tag: &[u8],
        array: &mut FArray<f64, 1>,
        with_ierr: bool,
    ) -> Result<i32, UpfReadError> {
        let status = self.xml.readtag_rv(tag, array, with_ierr);
        self.sync();
        Ok(status?)
    }
    fn rm(&mut self, tag: &[u8], array: &mut FArray<f64, 2>) -> Result<i32, UpfReadError> {
        let status = self.xml.readtag_rm(tag, array, false);
        self.sync();
        Ok(status?)
    }
    fn rt(&mut self, tag: &[u8], array: &mut FArray<f64, 3>) -> Result<i32, UpfReadError> {
        let status = self.xml.readtag_rt(tag, array, false);
        self.sync();
        Ok(status?)
    }
    fn column(
        &mut self,
        tag: &[u8],
        array: &mut FArray<f64, 2>,
        column: i32,
    ) -> Result<i32, UpfReadError> {
        let mesh = array.shape()[0];
        let lo = array.lower_bounds()[0];
        let mut temp = FArray::uninitialized([mesh], [lo])?;
        let result = self.rv(tag, &mut temp, false);
        for offset in 0..mesh {
            let indices = [
                lo + i32::try_from(offset).map_err(|_| UpfReadError::IntegerOverflow)?,
                column,
            ];
            if temp.defined()[offset] {
                array.set(indices, temp.data()[offset])?;
            } else {
                array.set_undefined(indices)?;
            }
        }
        result
    }
    fn ci_at<const N: usize>(
        &mut self,
        name: &[u8],
        array: &mut FArray<FChar<N>, 1>,
        i: i32,
    ) -> Result<(), UpfReadError> {
        let mut v = None;
        self.ci(name, &mut v);
        array.set([i], need(v, "character attribute")?)?;
        Ok(())
    }
    fn ii_at(
        &mut self,
        name: &[u8],
        array: &mut FArray<i32, 1>,
        i: i32,
    ) -> Result<(), UpfReadError> {
        let mut v = None;
        self.ii(name, &mut v)?;
        if let Some(v) = v {
            array.set([i], v)?;
        } else {
            array.set_undefined([i])?;
        }
        Ok(())
    }
    fn rr_at(
        &mut self,
        name: &[u8],
        array: &mut FArray<f64, 1>,
        i: i32,
    ) -> Result<(), UpfReadError> {
        let mut v = None;
        self.rr(name, &mut v)?;
        if let Some(v) = v {
            array.set([i], v)?;
        } else {
            array.set_undefined([i])?;
        }
        Ok(())
    }

    /// Original top-level procedure, with the same positive/negative IERRs.
    pub fn read_upf_new(
        &mut self,
        filename: &Path,
        upf: &mut pseudo_upf,
    ) -> Result<i32, UpfReadError> {
        let iun = self.xml.xml_open_file(filename);
        self.sync();
        if iun == -1 {
            let close = self.xml.xml_closefile();
            self.sync();
            close?;
            return Ok(81);
        }
        let result = (|| {
            let mut ierr = self.open(b"qe_pp:pseudo", true)?;
            if ierr == 0 {
                self.v2 = false;
            } else if ierr == 1 {
                self.xml.rewind()?;
                ierr = self.open(b"UPF", true)?;
                if ierr == 0 {
                    self.v2 = true;
                    self.ci(b"version", &mut upf.nv);
                }
            } else {
                return Ok(ierr);
            }
            if ierr > 0 {
                return Ok(ierr);
            }
            if self.v2 {
                self.read_pp_header_v2(upf)?;
            } else {
                self.read_pp_header_schema(upf)?;
            }
            upf.is_gth = Some(false);
            upf.is_multiproj = Some(true);
            self.read_pp_mesh(upf)?;
            let mesh = extent(need(upf.mesh, "mesh")?);
            alloc(&mut upf.rho_atc, [mesh], [1], "rho_atc")?;
            if need(upf.nlcc, "nlcc")? {
                self.rv(&self.tag("pp_nlcc"), am(&mut upf.rho_atc)?, false)?;
            } else {
                am(&mut upf.rho_atc)?.fill(0.0);
            }
            if !need(upf.tcoulombp, "tcoulombp")? {
                alloc(&mut upf.vloc, [mesh], [1], "vloc")?;
                ierr = self.rv(&self.tag("pp_local"), am(&mut upf.vloc)?, true)?;
                if ierr == -10 {
                    ierr = 0;
                }
                if ierr != 0 {
                    return Ok(ierr);
                }
            }
            self.read_pp_semilocal(upf, &mut ierr)?;
            if ierr > 0 {
                return Ok(ierr);
            }
            self.read_pp_nonlocal(upf, &mut ierr)?;
            if ierr > 0 {
                return Ok(ierr);
            }
            self.read_pp_pswfc(upf, &mut ierr)?;
            if ierr > 0 {
                return Ok(ierr);
            }
            self.read_pp_full_wfc(upf, &mut ierr)?;
            if ierr > 0 {
                return Ok(ierr);
            }
            alloc(&mut upf.rho_at, [mesh], [1], "rho_at")?;
            self.rv(&self.tag("pp_rhoatom"), am(&mut upf.rho_at)?, false)?;
            self.read_pp_metagga(upf, &mut ierr)?;
            if ierr > 0 {
                return Ok(ierr);
            }
            self.read_pp_spinorb(upf, &mut ierr)?;
            if ierr > 0 {
                return Ok(ierr);
            }
            self.read_pp_paw(upf, &mut ierr)?;
            if ierr > 0 {
                return Ok(ierr);
            }
            self.read_pp_gipaw(upf, &mut ierr)?;
            if ierr > 0 {
                return Ok(ierr);
            }
            self.close()?;
            Ok(if self.v2 { -2 } else { ierr })
        })();
        let close = self.xml.xml_closefile();
        self.sync();
        match result {
            Err(error) => Err(error),
            Ok(ierr) => {
                close?;
                Ok(ierr)
            }
        }
    }

    pub fn read_pp_header_v2(&mut self, upf: &mut pseudo_upf) -> Result<(), UpfReadError> {
        let mut dummy = FChar::<1>::blank();
        let status = self
            .xml
            .readtag_c(&self.tag("pp_header"), &mut dummy, false);
        self.sync();
        status?;
        self.ci(b"generated", &mut upf.generated);
        self.ci(b"author", &mut upf.author);
        self.ci(b"date", &mut upf.date);
        self.ci(b"comment", &mut upf.comment);
        self.ci(b"element", &mut upf.psd);
        self.ci(b"pseudo_type", &mut upf.typ);
        self.ci(b"relativistic", &mut upf.rel);
        self.ll(b"is_ultrasoft", &mut upf.tvanp)?;
        self.ll(b"is_paw", &mut upf.tpawp)?;
        self.ll(b"is_coulomb", &mut upf.tcoulombp)?;
        self.ll(b"has_so", &mut upf.has_so)?;
        self.ll(b"has_wfc", &mut upf.has_wfc)?;
        self.ll(b"has_gipaw", &mut upf.has_gipaw)?;
        self.ll(b"paw_as_gipaw", &mut upf.paw_as_gipaw)?;
        self.ll(b"core_correction", &mut upf.nlcc)?;
        self.ll(b"with_metagga_info", &mut upf.with_metagga_info)?;
        self.ci(b"functional", &mut upf.dft);
        self.rr(b"z_valence", &mut upf.zp)?;
        self.rr(b"total_psenergy", &mut upf.etotps)?;
        self.rr(b"wfc_cutoff", &mut upf.ecutwfc)?;
        self.rr(b"rho_cutoff", &mut upf.ecutrho)?;
        self.ii(b"l_max", &mut upf.lmax)?;
        self.ii(b"l_max_rho", &mut upf.lmax_rho)?;
        self.ii(b"l_local", &mut upf.lloc)?;
        self.ii(b"mesh_size", &mut upf.mesh)?;
        self.ii(b"number_of_wfc", &mut upf.nwfc)?;
        self.ii(b"number_of_proj", &mut upf.nbeta)?;
        Ok(())
    }
    pub fn read_pp_header_schema(&mut self, upf: &mut pseudo_upf) -> Result<(), UpfReadError> {
        self.open(&self.tag("pp_header"), false)?;
        self.tc(b"element", &mut upf.psd)?;
        self.tr(b"z_valence", &mut upf.zp)?;
        self.tc(b"type", &mut upf.typ)?;
        self.tc(b"functional", &mut upf.dft)?;
        self.tc(b"relativistic", &mut upf.rel)?;
        self.tl(b"is_ultrasoft", &mut upf.tvanp)?;
        self.tl(b"is_paw", &mut upf.tpawp)?;
        self.tl(b"is_coulomb", &mut upf.tcoulombp)?;
        self.tl(b"has_so", &mut upf.has_so)?;
        self.tl(b"has_wfc", &mut upf.has_wfc)?;
        self.tl(b"has_gipaw", &mut upf.has_gipaw)?;
        self.tl(b"paw_as_gipaw", &mut upf.paw_as_gipaw)?;
        self.tl(b"core_correction", &mut upf.nlcc)?;
        self.tl(b"with_metagga_info", &mut upf.with_metagga_info)?;
        self.tr(b"total_psenergy", &mut upf.etotps)?;
        self.tr(b"wfc_cutoff", &mut upf.ecutwfc)?;
        self.tr(b"rho_cutoff", &mut upf.ecutrho)?;
        self.ti(b"l_max", &mut upf.lmax)?;
        self.ti(b"l_max_rho", &mut upf.lmax_rho)?;
        self.ti(b"l_local", &mut upf.lloc)?;
        self.ti(b"mesh_size", &mut upf.mesh)?;
        self.ti(b"number_of_wfc", &mut upf.nwfc)?;
        self.ti(b"number_of_proj", &mut upf.nbeta)?;
        self.close()
    }
    pub fn read_pp_mesh(&mut self, upf: &mut pseudo_upf) -> Result<(), UpfReadError> {
        self.open(&self.tag("pp_mesh"), false)?;
        let mut mesh = None;
        self.ii(b"mesh", &mut mesh)?;
        let mesh = need(mesh, "mesh attr")?;
        if mesh != 0 && mesh != need(upf.mesh, "mesh")? {
            self.message("read_pp_mesh; mismatch in mesh size, discarding the one in header");
            upf.mesh = Some(mesh);
        }
        self.rr(b"dx", &mut upf.dx)?;
        self.rr(b"xmin", &mut upf.xmin)?;
        self.rr(b"rmax", &mut upf.rmax)?;
        self.rr(b"zmesh", &mut upf.zmesh)?;
        let mesh = extent(need(upf.mesh, "mesh")?);
        alloc(&mut upf.r, [mesh], [1], "r")?;
        self.rv(&self.tag("pp_r"), am(&mut upf.r)?, false)?;
        alloc(&mut upf.rab, [mesh], [1], "rab")?;
        self.rv(&self.tag("pp_rab"), am(&mut upf.rab)?, false)?;
        self.close()
    }
    pub fn read_pp_semilocal(
        &mut self,
        upf: &mut pseudo_upf,
        ierr: &mut i32,
    ) -> Result<(), UpfReadError> {
        if need(upf.typ, "typ")?.trimmed_bytes() != b"SL" {
            return Ok(());
        }
        let mesh = extent(need(upf.mesh, "mesh")?);
        let lmax = need(upf.lmax, "lmax")?;
        let has_so = need(upf.has_so, "has_so")?;
        alloc(
            &mut upf.vnl,
            [mesh, extent(plus_one(lmax)?), if has_so { 2 } else { 1 }],
            [1, 0, 1],
            "vnl",
        )?;
        let mut vnl = FArray::uninitialized([mesh], [1])?;
        self.open(&self.tag("pp_semilocal"), false)?;
        for nb in 1..=need(upf.nbeta, "nbeta")? {
            if self.v2 && nb - 1 == need(upf.lloc, "lloc")? {
                continue;
            }
            let tag = if self.v2 {
                tag_fixed::<9>(format!("PP_VNL.{}", nb - 1))
            } else {
                b"vnl".to_vec()
            };
            *ierr = self.rv(&tag, &mut vnl, true)?;
            if *ierr != 0 {
                self.message("read_pp_semiloca: error reading SL PPs");
                return Ok(());
            }
            let mut l = None;
            self.ii(b"l", &mut l)?;
            let l = need(l, "l attr")?;
            let mut ind = 1;
            if has_so {
                let mut j = None;
                self.ii(b"j", &mut j)?;
                let j = need(j, "j attr")?;
                if l > 0
                    && (f64::from(j.checked_sub(l).ok_or(UpfReadError::IntegerOverflow)?) - 0.5)
                        .abs()
                        < 0.001
                {
                    ind = 2;
                }
                if self.v2 {
                    self.message("read_pp_semilocal: check spinorbit case");
                    *ierr = 1;
                    return Ok(());
                }
            }
            for i in 0..mesh {
                if vnl.defined()[i] {
                    am(&mut upf.vnl)?.set([i as i32 + 1, l, ind], vnl.data()[i])?;
                } else {
                    am(&mut upf.vnl)?.set_undefined([i as i32 + 1, l, ind])?;
                }
            }
        }
        self.close()
    }
}

impl ReadUpfNew {
    pub fn read_pp_nonlocal(
        &mut self,
        upf: &mut pseudo_upf,
        ierr: &mut i32,
    ) -> Result<(), UpfReadError> {
        let nbeta = need(upf.nbeta, "nbeta")?;
        let nb = if nbeta == 0 { 1 } else { nbeta };
        let n = extent(nb);
        let mesh = extent(need(upf.mesh, "mesh")?);
        alloc(&mut upf.beta, [mesh, n], [1, 1], "beta")?;
        alloc(&mut upf.els_beta, [n], [1], "els_beta")?;
        alloc(&mut upf.lll, [n], [1], "lll")?;
        alloc(&mut upf.kbeta, [n], [1], "kbeta")?;
        alloc(&mut upf.rcut, [n], [1], "rcut")?;
        alloc(&mut upf.rcutus, [n], [1], "rcutus")?;
        alloc(&mut upf.dion, [n, n], [1, 1], "dion")?;
        alloc(&mut upf.qqq, [n, n], [1, 1], "qqq")?;
        let has_so = need(upf.has_so, "has_so")?;
        if has_so {
            alloc(&mut upf.jjj, [extent(nbeta)], [1], "jjj")?;
        }
        if nbeta == 0 {
            upf.nqf = Some(0);
            upf.nqlc = Some(0);
            upf.kkbeta = Some(0);
            upf.qqq_eps = Some(-1.0);
            return Ok(());
        }
        self.open(&self.tag("pp_nonlocal"), false)?;
        for nb in 1..=nbeta {
            let tag = if self.v2 {
                tag_fixed::<15>(format!("PP_BETA.{nb}"))
            } else {
                b"pp_beta".to_vec()
            };
            self.column(&tag, am(&mut upf.beta)?, nb)?;
            let mut mb = None;
            self.ii(b"index", &mut mb)?;
            if !self.v2 && nb != need(mb, "index attr")? {
                self.message("read_pp_nonlocal: mismatch");
                *ierr = nb;
                return Ok(());
            }
            self.ci_at(b"label", am(&mut upf.els_beta)?, nb)?;
            self.ii_at(b"angular_momentum", am(&mut upf.lll)?, nb)?;
            if !self.v2 && has_so {
                self.rr_at(b"tot_ang_mom", am(&mut upf.jjj)?, nb)?;
            }
            self.ii_at(b"cutoff_radius_index", am(&mut upf.kbeta)?, nb)?;
            self.rr_at(b"cutoff_radius", am(&mut upf.rcut)?, nb)?;
            self.rr_at(b"ultrasoft_cutoff_radius", am(&mut upf.rcutus)?, nb)?;
            if *a(&upf.rcutus)?.get([nb])? == 0.0 {
                self.rr_at(b"norm_conserving_radius", am(&mut upf.rcutus)?, nb)?;
            }
        }
        self.rm(&self.tag("pp_dij"), am(&mut upf.dion)?)?;
        let tpawp = need(upf.tpawp, "tpawp")?;
        if need(upf.tvanp, "tvanp")? || tpawp {
            self.open(&self.tag("pp_augmentation"), false)?;
            if self.v2 {
                self.ll(b"q_with_l", &mut upf.q_with_l)?;
                self.ii(b"nqf", &mut upf.nqf)?;
                self.ii(b"nqlc", &mut upf.nqlc)?;
                if tpawp {
                    self.ci(b"shape", &mut upf.paw.augshape);
                    self.rr(b"cutoff_r", &mut upf.paw.raug)?;
                    self.ii(b"cutoff_r_index", &mut upf.paw.iraug)?;
                    self.rr(b"augmentation_epsilon", &mut upf.qqq_eps)?;
                    self.ii(b"l_max_aug", &mut upf.paw.lmax_aug)?;
                }
            } else {
                self.tl(b"q_with_l", &mut upf.q_with_l)?;
                self.ti(b"nqf", &mut upf.nqf)?;
                self.ti(b"nqlc", &mut upf.nqlc)?;
                if tpawp {
                    self.tc(b"shape", &mut upf.paw.augshape)?;
                    self.tr(b"cutoff_r", &mut upf.paw.raug)?;
                    self.ti(b"cutoff_r_index", &mut upf.paw.iraug)?;
                    self.tr(b"augmentation_epsilon", &mut upf.qqq_eps)?;
                    self.ti(b"l_max_aug", &mut upf.paw.lmax_aug)?;
                }
            }
            self.rm(&self.tag("pp_q"), am(&mut upf.qqq)?)?;
            let lmax = need(upf.lmax, "lmax")?;
            let l_extent = extent(plus_one(twice(lmax)?)?);
            if tpawp {
                alloc(
                    &mut upf.paw.augmom,
                    [extent(nbeta), extent(nbeta), l_extent],
                    [1, 1, 0],
                    "augmom",
                )?;
                self.rt(&self.tag("pp_multipoles"), am(&mut upf.paw.augmom)?)?;
            }
            if need(upf.nqlc, "nqlc")? == 0 {
                upf.nqlc = Some(plus_one(twice(lmax)?)?);
            }
            let nqlc = need(upf.nqlc, "nqlc")?;
            let nqf = need(upf.nqf, "nqf")?;
            alloc(&mut upf.rinner, [extent(nqlc)], [1], "rinner")?;
            if self.v2 && nqf > 0 {
                alloc(
                    &mut upf.qfcoef,
                    [extent(nqf), extent(nqlc), extent(nbeta), extent(nbeta)],
                    [1; 4],
                    "qfcoef",
                )?;
                self.open(b"PP_QFCOEF", false)?;
                let status = self.xml.read_real_record(am(&mut upf.qfcoef)?);
                self.sync();
                status?;
                self.close()?;
                self.rv(b"PP_RINNER", am(&mut upf.rinner)?, false)?;
            } else if nqf == 0 {
                alloc(&mut upf.qfcoef, [1; 4], [1; 4], "qfcoef")?;
                am(&mut upf.qfcoef)?.fill(0.0);
            }
            let composites = storage::pair_count(nbeta)?;
            let q_with_l = need(upf.q_with_l, "q_with_l")?;
            if q_with_l {
                alloc(
                    &mut upf.qfuncl,
                    [mesh, extent(composites), l_extent],
                    [1, 1, 0],
                    "qfuncl",
                )?;
                am(&mut upf.qfuncl)?.fill(0.0);
            } else {
                alloc(&mut upf.qfunc, [mesh, extent(composites)], [1, 1], "qfunc")?;
                am(&mut upf.qfunc)?.fill(0.0);
            }
            let mut aux = FArray::uninitialized([mesh], [1])?;
            // PP_QIJL and PP_QIJ use the same vector/index record.
            let read_composite = |reader: &mut Self,
                                  tag: &[u8],
                                  aux: &mut FArray<f64, 1>|
             -> Result<i32, UpfReadError> {
                reader.rv(tag, aux, false)?;
                let mut nmb = None;
                reader.ii(b"composite_index", &mut nmb)?;
                need(nmb, "composite_index").map_err(Into::into)
            };
            for nb in 1..=nbeta {
                let ln = *a(&upf.lll)?.get([nb])?;
                for mb in nb..=nbeta {
                    let lm = *a(&upf.lll)?.get([mb])?;
                    let ind = storage::pair_index(nb, mb)?;
                    if q_with_l {
                        let begin = ln
                            .checked_sub(lm)
                            .and_then(i32::checked_abs)
                            .ok_or(UpfReadError::IntegerOverflow)?;
                        let end = ln.checked_add(lm).ok_or(UpfReadError::IntegerOverflow)?;
                        for l in (begin..=end).step_by(2) {
                            if tpawp
                                && a(&upf.paw.augmom)?.get([nb, mb, l])?.abs()
                                    < need(upf.qqq_eps, "qqq_eps")?
                            {
                                continue;
                            }
                            let tag = if self.v2 {
                                tag_fixed::<15>(format!("PP_QIJL.{nb}.{mb}.{l}"))
                            } else {
                                b"pp_qijl".to_vec()
                            };
                            let nmb = read_composite(self, &tag, &mut aux)?;
                            if nmb != ind {
                                self.message("read_pp_nonlocal: mismatch");
                                *ierr = 1;
                                return Ok(());
                            }
                            let mut l_ = None;
                            self.ii(b"angular_momentum", &mut l_)?;
                            if l != need(l_, "angular_momentum")? {
                                self.message("read_pp_nonlocal: mismatch");
                                *ierr = 2;
                                return Ok(());
                            }
                            for i in 0..mesh {
                                let indices = [i as i32 + 1, nmb, l];
                                storage::put(
                                    am(&mut upf.qfuncl)?,
                                    indices,
                                    storage::optional_linear(&aux, i)?,
                                )?;
                            }
                            if tpawp {
                                for i in need(upf.paw.iraug, "iraug")?..need(upf.mesh, "mesh")? {
                                    am(&mut upf.qfuncl)?.set([i + 1, nmb, l], 0.0)?;
                                }
                            }
                        }
                    } else {
                        if tpawp
                            && a(&upf.qqq)?.get([nb, mb])?.abs() < need(upf.qqq_eps, "qqq_eps")?
                        {
                            continue;
                        }
                        let tag = if self.v2 {
                            tag_fixed::<15>(format!("PP_QIJ.{nb}.{mb}"))
                        } else {
                            b"pp_qij".to_vec()
                        };
                        let nmb = read_composite(self, &tag, &mut aux)?;
                        if nmb != ind {
                            self.message("read_pp_nonlocal: mismatch");
                            *ierr = 3;
                            return Ok(());
                        }
                        for i in 0..mesh {
                            let indices = [i as i32 + 1, nmb];
                            storage::put(
                                am(&mut upf.qfunc)?,
                                indices,
                                storage::optional_linear(&aux, i)?,
                            )?;
                        }
                    }
                }
            }
            self.close()?;
        }
        self.close()?;
        let mut kkbeta = maxval_i32(nbeta, |nb| -> Result<_, UpfReadError> {
            Ok(*a(&upf.kbeta)?.get([nb])?)
        })?;
        if tpawp {
            kkbeta = kkbeta.max(need(upf.paw.iraug, "iraug")?);
        }
        upf.kkbeta = Some(kkbeta);
        Ok(())
    }

    pub fn read_pp_pswfc(
        &mut self,
        upf: &mut pseudo_upf,
        ierr: &mut i32,
    ) -> Result<(), UpfReadError> {
        let mesh = extent(need(upf.mesh, "mesh")?);
        let nwfc = need(upf.nwfc, "nwfc")?;
        let n = extent(nwfc);
        alloc(&mut upf.chi, [mesh, n], [1, 1], "chi")?;
        alloc(&mut upf.els, [n], [1], "els")?;
        alloc(&mut upf.oc, [n], [1], "oc")?;
        alloc(&mut upf.lchi, [n], [1], "lchi")?;
        alloc(&mut upf.nchi, [n], [1], "nchi")?;
        alloc(&mut upf.rcut_chi, [n], [1], "rcut_chi")?;
        alloc(&mut upf.rcutus_chi, [n], [1], "rcutus_chi")?;
        alloc(&mut upf.epseu, [n], [1], "epseu")?;
        let has_so = need(upf.has_so, "has_so")?;
        if has_so {
            alloc(&mut upf.jchi, [n], [1], "jchi")?;
        }
        self.open(&self.tag("pp_pswfc"), false)?;
        for nw in 1..=nwfc {
            let tag = if self.v2 {
                tag_fixed::<9>(format!("PP_CHI.{nw}"))
            } else {
                b"pp_chi".to_vec()
            };
            self.column(&tag, am(&mut upf.chi)?, nw)?;
            let mut ind = None;
            self.ii(b"index", &mut ind)?;
            if !self.v2 && need(ind, "index")? != nw {
                self.message("read_pp_pswfc: mismatch reading PSWFC");
                *ierr = nw;
                return Ok(());
            }
            self.ci_at(b"label", am(&mut upf.els)?, nw)?;
            self.ii_at(b"l", am(&mut upf.lchi)?, nw)?;
            if !self.v2 && has_so {
                self.rr_at(b"jchi", am(&mut upf.jchi)?, nw)?;
            }
            self.rr_at(b"occupation", am(&mut upf.oc)?, nw)?;
            self.ii_at(b"n", am(&mut upf.nchi)?, nw)?;
            self.rr_at(b"pseudo_energy", am(&mut upf.epseu)?, nw)?;
            self.rr_at(b"cutoff_radius", am(&mut upf.rcut_chi)?, nw)?;
            self.rr_at(b"ultrasoft_cutoff_radius", am(&mut upf.rcutus_chi)?, nw)?;
        }
        self.close()
    }
    pub fn read_pp_full_wfc(
        &mut self,
        upf: &mut pseudo_upf,
        ierr: &mut i32,
    ) -> Result<(), UpfReadError> {
        if !need(upf.has_wfc, "has_wfc")? {
            return Ok(());
        }
        let mesh = extent(need(upf.mesh, "mesh")?);
        let nbeta = need(upf.nbeta, "nbeta")?;
        let n = extent(nbeta);
        alloc(&mut upf.aewfc, [mesh, n], [1, 1], "aewfc")?;
        self.open(&self.tag("pp_full_wfc"), false)?;
        // Keep the common column loop in the scope of read_pp_full_wfc:
        // v2 tolerates absent indices but still reads their attributes.
        let mut read_columns = |slot: &mut Option<FArray<f64, 2>>,
                                label: &str,
                                mismatch: i32|
         -> Result<bool, UpfReadError> {
            for nb in 1..=nbeta {
                let tag = if self.v2 {
                    tag_fixed::<15>(format!("{}.{nb}", label.to_ascii_uppercase()))
                } else {
                    label.as_bytes().to_vec()
                };
                self.column(&tag, am(slot)?, nb)?;
                let mut mb = None;
                self.ii(b"index", &mut mb)?;
                if !self.v2 && nb != need(mb, "index")? {
                    self.message("read_pp_full_wfc: mismatch");
                    *ierr = mismatch;
                    return Ok(false);
                }
            }
            Ok(true)
        };
        if !read_columns(&mut upf.aewfc, "pp_aewfc", 1)? {
            return Ok(());
        }
        if need(upf.has_so, "has_so")? && need(upf.tpawp, "tpawp")? {
            alloc(&mut upf.paw.aewfc_rel, [mesh, n], [1, 1], "aewfc_rel")?;
            if !read_columns(&mut upf.paw.aewfc_rel, "pp_aewfc_rel", 2)? {
                return Ok(());
            }
        }
        alloc(&mut upf.pswfc, [mesh, n], [1, 1], "pswfc")?;
        if !read_columns(&mut upf.pswfc, "pp_pswfc", 3)? {
            return Ok(());
        }
        self.close()
    }
    pub fn read_pp_metagga(
        &mut self,
        upf: &mut pseudo_upf,
        ierr: &mut i32,
    ) -> Result<(), UpfReadError> {
        *ierr = 0;
        if !need(upf.with_metagga_info, "with_metagga_info")? {
            return Ok(());
        }
        let mesh = extent(need(upf.mesh, "mesh")?);
        alloc(&mut upf.tau_core, [mesh], [1], "tau_core")?;
        alloc(&mut upf.tau_atom, [mesh], [1], "tau_atom")?;
        self.rv(&self.tag("pp_taumod"), am(&mut upf.tau_core)?, false)?;
        self.rv(&self.tag("pp_tauatom"), am(&mut upf.tau_atom)?, false)?;
        Ok(())
    }
    pub fn read_pp_spinorb(
        &mut self,
        upf: &mut pseudo_upf,
        ierr: &mut i32,
    ) -> Result<(), UpfReadError> {
        if !self.v2 || !need(upf.has_so, "has_so")? {
            return Ok(());
        }
        self.open(b"PP_SPIN_ORB", false)?;
        for nw in 1..=need(upf.nwfc, "nwfc")? {
            let mut dummy = FChar::<1>::blank();
            let status =
                self.xml
                    .readtag_c(format!("PP_RELWFC.{nw}").as_bytes(), &mut dummy, false);
            self.sync();
            status?;
            let mut nb = None;
            self.ii(b"index", &mut nb)?;
            if !self.v2 && need(nb, "index")? != nw {
                self.message("read_pp_spinor: mismatch");
                *ierr = 1;
                return Ok(());
            }
            let mut nn = None;
            self.ii(b"nn", &mut nn)?;
            self.rr_at(b"jchi", am(&mut upf.jchi)?, nw)?;
        }
        for nb in 1..=need(upf.nbeta, "nbeta")? {
            let mut dummy = FChar::<1>::blank();
            let status =
                self.xml
                    .readtag_c(format!("PP_RELBETA.{nb}").as_bytes(), &mut dummy, true);
            self.sync();
            *ierr = status?;
            if *ierr > 0 {
                return Ok(());
            }
            let mut nw = None;
            self.ii(b"index", &mut nw)?;
            if !self.v2 && nb != need(nw, "index")? {
                self.message("read_pp_spinorb: mismatch");
                *ierr = 2;
            }
            self.ii_at(b"lll", am(&mut upf.lll)?, nb)?;
            self.rr_at(b"jjj", am(&mut upf.jjj)?, nb)?;
        }
        self.close()
    }
}

pub fn read_upf_new(filename: &Path, upf: &mut pseudo_upf) -> Result<i32, UpfReadError> {
    ReadUpfNew::default().read_upf_new(filename, upf)
}

impl ReadUpfNew {
    #[allow(
        unused_variables,
        reason = "Retain original unused source declaration spelling"
    )]
    pub fn read_pp_paw(
        &mut self,
        upf: &mut pseudo_upf,
        ierr: &mut i32,
    ) -> Result<(), UpfReadError> {
        if !need(upf.tpawp, "tpawp")? {
            return Ok(());
        }
        let mesh = need(upf.mesh, "mesh")?;
        let nbeta = need(upf.nbeta, "nbeta")?;
        let m = extent(mesh);
        let n = extent(nbeta);
        self.open(&self.tag("pp_paw"), false)?;
        self.ii(b"paw_data_format", &mut upf.paw_data_format)?;
        self.rr(b"core_energy", &mut upf.paw.core_energy)?;
        alloc(&mut upf.paw.oc, [n], [1], "paw.oc")?;
        alloc(&mut upf.paw.ae_rho_atc, [m], [1], "paw.ae_rho_atc")?;
        alloc(&mut upf.paw.ae_vloc, [m], [1], "paw.ae_vloc")?;
        self.rv(&self.tag("pp_occupations"), am(&mut upf.paw.oc)?, false)?;
        self.rv(&self.tag("pp_ae_nlcc"), am(&mut upf.paw.ae_rho_atc)?, false)?;
        self.rv(&self.tag("pp_ae_vloc"), am(&mut upf.paw.ae_vloc)?, false)?;
        self.close()?;
        alloc(&mut upf.paw.pfunc, [m, n, n], [1; 3], "paw.pfunc")?;
        am(&mut upf.paw.pfunc)?.fill(0.0);
        let has_so = need(upf.has_so, "has_so")?;
        if has_so {
            alloc(&mut upf.paw.pfunc_rel, [m, n, n], [1; 3], "paw.pfunc_rel")?;
            am(&mut upf.paw.pfunc_rel)?.fill(0.0);
        }
        // No original array section references iraug when nbeta <= 0.
        let iraug = if nbeta > 0 {
            need(upf.paw.iraug, "iraug")?
        } else {
            0
        };
        for nb in 1..=nbeta {
            for mb in 1..=nb {
                for i in 1..=mesh {
                    let product = *a(&upf.aewfc)?.get([i, nb])? * *a(&upf.aewfc)?.get([i, mb])?;
                    am(&mut upf.paw.pfunc)?.set([i, nb, mb], product)?;
                }
                if has_so {
                    for i in 1..=iraug {
                        let product = *a(&upf.paw.aewfc_rel)?.get([i, nb])?
                            * *a(&upf.paw.aewfc_rel)?.get([i, mb])?;
                        am(&mut upf.paw.pfunc_rel)?.set([i, nb, mb], product)?;
                    }
                    for i in 1..=iraug {
                        let value = *a(&upf.paw.pfunc)?.get([i, nb, mb])?
                            + *a(&upf.paw.pfunc_rel)?.get([i, nb, mb])?;
                        am(&mut upf.paw.pfunc)?.set([i, nb, mb], value)?;
                    }
                }
                for i in iraug..mesh {
                    am(&mut upf.paw.pfunc)?.set([i + 1, nb, mb], 0.0)?;
                }
                for i in 1..=mesh {
                    let value = *a(&upf.paw.pfunc)?.get([i, nb, mb])?;
                    am(&mut upf.paw.pfunc)?.set([i, mb, nb], value)?;
                }
                if has_so {
                    for i in 1..=mesh {
                        let value = *a(&upf.paw.pfunc_rel)?.get([i, nb, mb])?;
                        am(&mut upf.paw.pfunc_rel)?.set([i, mb, nb], value)?;
                    }
                }
            }
        }
        alloc(&mut upf.paw.ptfunc, [m, n, n], [1; 3], "paw.ptfunc")?;
        am(&mut upf.paw.ptfunc)?.fill(0.0);
        for nb in 1..=nbeta {
            for mb in 1..=nbeta {
                for i in 1..=mesh {
                    let product = *a(&upf.pswfc)?.get([i, nb])? * *a(&upf.pswfc)?.get([i, mb])?;
                    am(&mut upf.paw.ptfunc)?.set([i, nb, mb], product)?;
                }
                for i in iraug..mesh {
                    am(&mut upf.paw.ptfunc)?.set([i + 1, nb, mb], 0.0)?;
                }
                for i in 1..=mesh {
                    let value = *a(&upf.paw.ptfunc)?.get([i, nb, mb])?;
                    am(&mut upf.paw.ptfunc)?.set([i, mb, nb], value)?;
                }
            }
        }
        Ok(())
    }
    fn allocate_gipaw_valence(&self, upf: &mut pseudo_upf) -> Result<(), UpfReadError> {
        let m = extent(need(upf.mesh, "mesh")?);
        let n = extent(need(upf.gipaw_wfs_nchannels, "gipaw_wfs_nchannels")?);
        alloc(&mut upf.gipaw_wfs_el, [n], [1], "gipaw_wfs_el")?;
        alloc(&mut upf.gipaw_wfs_ll, [n], [1], "gipaw_wfs_ll")?;
        alloc(&mut upf.gipaw_wfs_rcut, [n], [1], "gipaw_wfs_rcut")?;
        alloc(&mut upf.gipaw_wfs_rcutus, [n], [1], "gipaw_wfs_rcutus")?;
        alloc(&mut upf.gipaw_wfs_ae, [m, n], [1, 1], "gipaw_wfs_ae")?;
        alloc(&mut upf.gipaw_wfs_ps, [m, n], [1, 1], "gipaw_wfs_ps")?;
        Ok(())
    }
    pub fn read_pp_gipaw(
        &mut self,
        upf: &mut pseudo_upf,
        ierr: &mut i32,
    ) -> Result<(), UpfReadError> {
        if !need(upf.has_gipaw, "has_gipaw")? {
            return Ok(());
        }
        let mesh = need(upf.mesh, "mesh")?;
        let m = extent(mesh);
        self.open(&self.tag("pp_gipaw"), false)?;
        self.ii(b"gipaw_data_format", &mut upf.gipaw_data_format)?;
        if self.v2 {
            *ierr = self.open(b"PP_GIPAW_CORE_ORBITALS", true)?;
            self.ii(b"number_of_core_orbitals", &mut upf.gipaw_ncore_orbitals)?;
        } else {
            self.ti(b"number_of_core_orbitals", &mut upf.gipaw_ncore_orbitals)?;
            if !need(upf.paw_as_gipaw, "paw_as_gipaw")? {
                self.ti(b"number_of_valence_orbitals", &mut upf.gipaw_wfs_nchannels)?;
            }
        }
        let ncore = need(upf.gipaw_ncore_orbitals, "gipaw_ncore_orbitals")?;
        let nc = extent(ncore);
        alloc(
            &mut upf.gipaw_core_orbital,
            [m, nc],
            [1, 1],
            "gipaw_core_orbital",
        )?;
        alloc(
            &mut upf.gipaw_core_orbital_n,
            [nc],
            [1],
            "gipaw_core_orbital_n",
        )?;
        alloc(
            &mut upf.gipaw_core_orbital_el,
            [nc],
            [1],
            "gipaw_core_orbital_el",
        )?;
        alloc(
            &mut upf.gipaw_core_orbital_l,
            [nc],
            [1],
            "gipaw_core_orbital_l",
        )?;
        for nb in 1..=ncore {
            let tag = if self.v2 {
                tag_fixed::<24>(format!("PP_GIPAW_CORE_ORBITAL.{nb}"))
            } else {
                b"pp_gipaw_core_orbital".to_vec()
            };
            self.column(&tag, am(&mut upf.gipaw_core_orbital)?, nb)?;
            let mut mb = None;
            self.ii(b"index", &mut mb)?;
            if nb != need(mb, "index")? {
                self.message("read_pp_gipaw: mismatch");
                *ierr = 1;
                return Ok(());
            }
            self.ci_at(b"label", am(&mut upf.gipaw_core_orbital_el)?, nb)?;
            // Both n/l components are REAL in the pinned pseudo_upf type.
            self.rr_at(b"n", am(&mut upf.gipaw_core_orbital_n)?, nb)?;
            self.rr_at(b"l", am(&mut upf.gipaw_core_orbital_l)?, nb)?;
        }
        if self.v2 && *ierr == 0 {
            self.close()?;
        }
        if need(upf.paw_as_gipaw, "paw_as_gipaw")? {
            let nbeta = need(upf.nbeta, "nbeta")?;
            upf.gipaw_wfs_nchannels = Some(nbeta);
            self.allocate_gipaw_valence(upf)?;
            for nb in 1..=nbeta {
                am(&mut upf.gipaw_wfs_el)?.set([nb], *a(&upf.els_beta)?.get([nb])?)?;
                am(&mut upf.gipaw_wfs_ll)?.set([nb], *a(&upf.lll)?.get([nb])?)?;
                for i in 1..=mesh {
                    let value = *a(&upf.aewfc)?.get([i, nb])?;
                    am(&mut upf.gipaw_wfs_ae)?.set([i, nb], value)?;
                }
            }
            for nb in 1..=nbeta {
                for i in 1..=mesh {
                    let value = *a(&upf.pswfc)?.get([i, nb])?;
                    am(&mut upf.gipaw_wfs_ps)?.set([i, nb], value)?;
                }
            }
            alloc(&mut upf.gipaw_vlocal_ae, [m], [1], "gipaw_vlocal_ae")?;
            alloc(&mut upf.gipaw_vlocal_ps, [m], [1], "gipaw_vlocal_ps")?;
            for i in 1..=mesh {
                let value = *a(&upf.paw.ae_vloc)?.get([i])?;
                am(&mut upf.gipaw_vlocal_ae)?.set([i], value)?;
            }
            for i in 1..=mesh {
                let value = *a(&upf.vloc)?.get([i])?;
                am(&mut upf.gipaw_vlocal_ps)?.set([i], value)?;
            }
            for nb in 1..=nbeta {
                let cutoff = *a(&upf.rcut)?.get([nb])?;
                let ultrasoft = *a(&upf.rcutus)?.get([nb])?;
                am(&mut upf.gipaw_wfs_rcut)?.set([nb], cutoff)?;
                am(&mut upf.gipaw_wfs_rcutus)?.set([nb], ultrasoft)?;
            }
        } else {
            if self.v2 {
                self.open(b"PP_GIPAW_ORBITALS", false)?;
                self.ii(b"number_of_valence_orbitals", &mut upf.gipaw_wfs_nchannels)?;
            }
            self.allocate_gipaw_valence(upf)?;
            for nb in 1..=need(upf.gipaw_wfs_nchannels, "gipaw_wfs_nchannels")? {
                let tag = if self.v2 {
                    tag_fixed::<24>(format!("PP_GIPAW_ORBITAL.{nb}"))
                } else {
                    b"pp_gipaw_orbital".to_vec()
                };
                self.open(&tag, false)?;
                let mut mb = None;
                self.ii(b"index", &mut mb)?;
                if nb != need(mb, "index")? {
                    self.message("read_pp_gipaw: mismatch");
                    *ierr = 2;
                    return Ok(());
                }
                self.ci_at(b"label", am(&mut upf.gipaw_wfs_el)?, nb)?;
                self.ii_at(b"l", am(&mut upf.gipaw_wfs_ll)?, nb)?;
                self.rr_at(b"cutoff_radius", am(&mut upf.gipaw_wfs_rcut)?, nb)?;
                self.rr_at(
                    b"ultrasoft_cutoff_radius",
                    am(&mut upf.gipaw_wfs_rcutus)?,
                    nb,
                )?;
                self.column(&self.tag("pp_gipaw_wfs_ae"), am(&mut upf.gipaw_wfs_ae)?, nb)?;
                self.column(&self.tag("pp_gipaw_wfs_ps"), am(&mut upf.gipaw_wfs_ps)?, nb)?;
                self.close()?;
            }
            if self.v2 {
                self.close()?;
            }
            alloc(&mut upf.gipaw_vlocal_ae, [m], [1], "gipaw_vlocal_ae")?;
            alloc(&mut upf.gipaw_vlocal_ps, [m], [1], "gipaw_vlocal_ps")?;
            self.open(&self.tag("pp_gipaw_vlocal"), false)?;
            self.rv(
                &self.tag("pp_gipaw_vlocal_ae"),
                am(&mut upf.gipaw_vlocal_ae)?,
                false,
            )?;
            self.rv(
                &self.tag("pp_gipaw_vlocal_ps"),
                am(&mut upf.gipaw_vlocal_ps)?,
                false,
            )?;
            self.close()?;
        }
        self.close()
    }
}
