//! Complete direct port of QE 7.6 `upflib/gth.f90` (eight procedures).
//! Copyright (C) 2015 Sebastiano Caravati;
//! atmlength (C) 2000-2010 ABINIT group (DCA, XG, MT).
//! GPL-2.0-or-later. Fixed source blob ca9fe066adbac14d8783976842fb80dcbe9d3403.
//!
//! One explicit owner represents the source module's private saved pointer.
//! Undefined components and failed-read entries are retained, not repaired.
//! Canonical original module/type/saved pointer: `m_gth`, `gth_parameters`,
//! `gth_p`. `GthState` and checked storage/read helpers are Rust additions;
//! entries() is an additional observation accessor, not an old-name type alias.
use super::atomic_number::atom_name;
use super::error::{UpfStop, upf_error};
use super::pseudo_types::{pseudo_upf, reset_upf};
use super::storage::{
    Destination, add, allocate_one_based as alloc, allocated as ar, allocated_mut as am, linear,
    mul, need, opt, put, read_destinations, read_real_list, sub,
};
use super::upf_utils::l_to_spdf;
use crate::fortran::extent;
use crate::fortran::format::{Format, FormatError};
use crate::fortran::formatted_write::write_internal;
use crate::fortran::list_read::{CountedReadError, ListValue, RecordFile};
use crate::fortran::{ArrayError, FArray, FChar, FPointer, PointerError};
use crate::upf::upf_const::{e2, eps8, fpi, pi, tpi};
use std::fmt;

#[derive(Clone, Debug, Default)]
pub struct gth_parameters {
    pub itype: Option<i32>,
    pub lloc: Option<i32>,
    pub lmax: Option<i32>,
    pub rloc: Option<f64>,
    pub cc: [Option<f64>; 4],
    pub lll: FPointer<i32, 1>,
    pub ipr: FPointer<i32, 1>,
    pub rrl: FPointer<f64, 1>,
}

#[derive(Debug)]
pub enum GthError {
    Array(ArrayError),
    Pointer(PointerError),
    Format(FormatError),
    CountedRead(CountedReadError),
    FortranStop(UpfStop),
    UndefinedField(&'static str),
    AlreadyAllocated(&'static str),
    IntegerOverflow,
    UndefinedIntegerConversion,
    AllocationFailure,
    UntrappedRead { iostat: i32 },
}
impl fmt::Display for GthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GTH: {self:?}")
    }
}
impl std::error::Error for GthError {}
crate::diagnostics::wrap_errors!(
    GthError,
    Pointer(PointerError),
    Format(FormatError),
    FortranStop(UpfStop),
    CountedRead(CountedReadError)
);
fn integer_conversion(v: f64, nearest: bool) -> Result<i32, GthError> {
    crate::fortran::integer_conversion(v, nearest).ok_or(GthError::UndefinedIntegerConversion)
}
fn output_entry(v: &mut FArray<f64, 1>, n: i32) -> Result<(), GthError> {
    v.undefine();
    if v.len() < extent(n) {
        return Err(ArrayError::LinearIndexOutOfBounds {
            index: extent(n) - 1,
            size: v.len(),
        }
        .into());
    }
    Ok(())
}

/// The global source pointer is initially disassociated. Entries include
/// partially initialized failed reads; their component pointers can be undefined.
#[derive(Debug, Default)]
pub struct GthState {
    gth_p: Option<Vec<gth_parameters>>,
    pub stdout: Vec<u8>,
    pub ierr: Option<i32>,
    pub position: Option<usize>,
}

fn read_status(status: i32) -> Result<i32, GthError> {
    if status < 0 {
        Err(GthError::UntrappedRead { iostat: status })
    } else {
        Ok(status)
    }
}
fn read_reals<const R: usize>(
    file: &mut RecordFile,
    a: &mut FArray<f64, R>,
    indices: &[[i32; R]],
) -> Result<i32, GthError> {
    read_status(read_real_list(file, a, indices)?)
}
macro_rules! read {
    ($file:expr; $($d:expr),+ $(,)?) => {
        read_status(read_destinations($file, &mut [$(&mut $d as &mut dyn Destination),+]))?
    };
}

impl GthState {
    pub fn entries(&self) -> Option<&[gth_parameters]> {
        self.gth_p.as_deref()
    }

    fn wrong_file(&mut self) -> i32 {
        self.message("     readgth: pseudo file is empty or wrong")
    }
    fn message(&mut self, text: &str) -> i32 {
        self.stdout.extend_from_slice(text.as_bytes());
        self.stdout.push(b'\n');
        1
    }

    /// None is an explicit failed OPEN. It is handled only after the original
    /// entry append, RESET_UPF and zero-length LCHI allocation have occurred.
    pub fn readgth(
        &mut self,
        psfile: Option<&[u8]>,
        np: i32,
        upf: &mut pseudo_upf,
    ) -> Result<i32, GthError> {
        self.ierr = Some(1);
        self.position = None;
        let os = self.gth_p.as_ref().map_or(0, Vec::len);
        let ns = add(i32::try_from(os).map_err(|_| GthError::IntegerOverflow)?, 1)?;
        let mut next = Vec::new();
        next.try_reserve_exact(extent(ns))
            .map_err(|_| GthError::AllocationFailure)?;
        if let Some(old) = &self.gth_p {
            next.extend(old.iter().cloned())
        }
        next.push(gth_parameters {
            itype: Some(np),
            ..gth_parameters::default()
        });
        self.gth_p = Some(next);
        reset_upf(upf);
        upf.is_gth = Some(true);
        upf.is_multiproj = Some(true);
        upf.generated = Some(FChar::from_bytes(
            b"GTH norm-conserving PP, generated by Matthias Krack",
        ));
        upf.author = Some(FChar::from_bytes(
            b"Goedecker/Hartwigsen/Hutter/Teter/Krack",
        ));
        upf.comment = Some(FChar::from_bytes(b"GTH analytical, separable"));
        upf.rel = Some(FChar::from_bytes(b"scalar"));
        upf.typ = Some(FChar::from_bytes(b"NC"));
        upf.nwfc = Some(0);
        alloc(&mut upf.lchi, [0], "lchi")?;
        am(&mut upf.lchi)?.fill(0);
        let Some(bytes) = psfile else {
            return Ok(self.wrong_file());
        };
        let mut file = RecordFile::from_bytes(bytes);
        let result = self.readgth_body(&mut file, os, upf);
        self.position = Some(file.position());
        result
    }

    #[allow(clippy::manual_range_contains)]
    fn readgth_body(
        &mut self,
        file: &mut RecordFile,
        entry: usize,
        upf: &mut pseudo_upf,
    ) -> Result<i32, GthError> {
        let mut info = [ListValue::Character {
            width: 256,
            value: None,
        }];
        if file
            .read_formatted(&Format::parse(b"(a)")?, &mut info)?
            .iostat
            != 0
        {
            return Ok(self.wrong_file());
        }
        let (mut znucl, mut pspdat) = (None::<f64>, None::<i32>);
        if read!(file;znucl,upf.zp,pspdat) > 0 {
            return Ok(self.wrong_file());
        }
        let zp = need(upf.zp, "zp")?;
        if zp <= 0.0 || zp > 100.0 {
            return Ok(self.message("     readgth: Wrong zp "));
        }
        let znucl = need(znucl, "znucl")?;
        let (psd, bytes) = atom_name(integer_conversion(znucl, true)?);
        upf.psd = Some(psd);
        self.stdout.extend(bytes);
        gth_grid_for_rho(upf, znucl)?;
        let (mut pspcod, mut pspxc, mut lmax, mut lloc, mut mmax, mut r2well) = (
            None::<i32>,
            None::<i32>,
            None::<i32>,
            None::<i32>,
            None::<i32>,
            None::<f64>,
        );
        if read!(file;pspcod,pspxc,lmax,lloc,mmax,r2well) > 0 {
            return Ok(self.wrong_file());
        }
        let pspcod = need(pspcod, "pspcod")?;
        if pspcod != 10 && pspcod != 12 {
            return Ok(self.message("     readgth: unknown/invalid pspcod"));
        }
        if pspcod == 12 {
            upf.nlcc = Some(true);
            upf.generated = Some(FChar::from_bytes(
                b"New Soft-Accurate NLCC pseudopotentials, generated by Santanu Saha",
            ));
            let mut author = need(upf.author, "author")?.trimmed_bytes().to_vec();
            author.extend_from_slice(b"/Saha");
            upf.author = Some(FChar::from_bytes(&author));
        }
        let lmax = need(lmax, "lmax")?;
        if sub(lmax, 1)? > 4 {
            upf_error(b"readgth", b"strange lmax", sub(lmax, 1)?)?
        }
        let lloc = need(lloc, "lloc")?;
        upf.lmax = Some(if lmax == lloc { sub(lmax, 1)? } else { lmax });
        upf.lloc = Some(lloc);
        let p = &mut self.gth_p.as_mut().unwrap()[entry];
        p.lloc = Some(lloc);
        p.lmax = Some(lmax);
        upf.dft = Some(FChar::from_bytes(match need(pspxc, "pspxc")? {
            1 => b"PZ".as_slice(),
            7 => b"PW".as_slice(),
            11 => b"PBE".as_slice(),
            18 => b"BLYP".as_slice(),
            -101130 => b"PBE".as_slice(),
            _ => return Ok(self.message("     readgth: unknown/invalid pspxc code")),
        }));
        let (mut rloc, mut nn) = (None::<f64>, None::<i32>);
        let mut cc = [Some(0.0); 4];
        let mut prefix = [ListValue::Real(rloc), ListValue::Integer(nn)];
        let result = file.read_counted_reals(&mut prefix, 1, &mut cc);
        if let ListValue::Real(v) = prefix[0] {
            rloc = v
        }
        if let ListValue::Integer(v) = prefix[1] {
            nn = v
        }
        let _nn = nn;
        if read_status(result?.iostat)? > 0 {
            return Ok(self.wrong_file());
        }
        let p = &mut self.gth_p.as_mut().unwrap()[entry];
        p.rloc = rloc;
        p.cc = cc;
        let mut nnonloc = None::<i32>;
        if read!(file;nnonloc) > 0 {
            return Ok(self.wrong_file());
        }
        let angular = extent(add(lmax, 1)?);
        let mut hij = FArray::<f64, 3>::uninitialized([angular, 3, 3], [0, 1, 1])?;
        let mut kij = FArray::<f64, 3>::uninitialized([angular, 3, 3], [0, 1, 1])?;
        let mut nproj = FArray::<i32, 1>::uninitialized([angular], [1])?;
        self.gth_p.as_mut().unwrap()[entry]
            .rrl
            .allocate([angular], [0])?;
        hij.fill(0.0);
        kij.fill(0.0);
        upf.nbeta = Some(0);
        let (mut rrl, mut nprl) = (None::<f64>, None::<i32>);
        for ll in 0..=lmax {
            let mut tail = [None; 3];
            for jj in 1..=3 {
                tail[extent(jj - 1)] = opt(&hij, [ll, 1, jj])?
            }
            let mut prefix = [ListValue::Real(rrl), ListValue::Integer(nprl)];
            let result = file.read_counted_reals(&mut prefix, 1, &mut tail);
            if let ListValue::Real(v) = prefix[0] {
                rrl = v
            }
            if let ListValue::Integer(v) = prefix[1] {
                nprl = v
            }
            for jj in 1..=3 {
                put(&mut hij, [ll, 1, jj], tail[extent(jj - 1)])?
            }
            if read_status(result?.iostat)? > 0 {
                return Ok(self.wrong_file());
            }
            let nprl = need(nprl, "nprl")?;
            upf.nbeta = Some(add(need(upf.nbeta, "nbeta")?, nprl)?);
            let p = &self.gth_p.as_ref().unwrap()[entry];
            match rrl {
                Some(v) => p.rrl.set([ll], v)?,
                None => p.rrl.set_undefined([ll])?,
            }
            for ii in 2..=nprl {
                if read_reals(
                    file,
                    &mut hij,
                    &(ii..=nprl).map(|jj| [ll, ii, jj]).collect::<Vec<_>>(),
                )? > 0
                {
                    return Ok(self.wrong_file());
                }
            }
            nproj.set([add(ll, 1)?], nprl)?;
            if ll == 0 {
                continue;
            }
            for ii in 1..=nprl {
                if read_reals(
                    file,
                    &mut kij,
                    &(ii..=nprl).map(|jj| [ll, ii, jj]).collect::<Vec<_>>(),
                )? > 0
                {
                    return Ok(self.wrong_file());
                }
            }
        }
        if need(upf.nlcc, "nlcc")? {
            let (mut rcore, mut qcore) = (None::<f64>, None::<f64>);
            if read!(file;rcore,qcore) > 0 {
                return Ok(self.wrong_file());
            }
            let mesh = need(upf.mesh, "mesh")?;
            alloc(&mut upf.rho_atc, [extent(mesh)], "rho_atc")?;
            let rcore = need(rcore, "rcore")?;
            let rc2 = rcore.powi(2);
            let prefact = need(qcore, "qcore")? * (znucl - need(upf.zp, "zp")?)
                / (tpi.sqrt() * rcore).powi(3);
            for ii in 1..=mesh {
                let v = prefact * (-0.5 * ar(&upf.r)?.get([ii])?.powi(2) / rc2).exp();
                am(&mut upf.rho_atc)?.set([ii], v)?
            }
        }
        let nbeta = need(upf.nbeta, "nbeta")?;
        let n = extent(nbeta);
        alloc(&mut upf.lll, [n], "lll")?;
        alloc(&mut upf.els_beta, [n], "els_beta")?;
        alloc(&mut upf.dion, [n, n], "dion")?;
        alloc(&mut upf.rcut, [n], "rcut")?;
        alloc(&mut upf.rcutus, [n], "rcutus")?;
        alloc(&mut upf.kbeta, [n], "kbeta")?;
        am(&mut upf.rcut)?.fill(0.0);
        am(&mut upf.rcutus)?.fill(0.0);
        am(&mut upf.kbeta)?.fill(0);
        let p = &mut self.gth_p.as_mut().unwrap()[entry];
        p.lll.allocate([n], [1])?;
        p.ipr.allocate([n], [1])?;
        let mut iv = 0_i32;
        for ll in 0..=lmax {
            let nprl = *nproj.get([add(ll, 1)?])?;
            for ii in 1..=nprl {
                iv = add(iv, 1)?;
                p.lll.set([iv], ll)?;
                p.ipr.set([iv], ii)?;
                am(&mut upf.lll)?.set([iv], ll)?;
                let label = write_internal(
                    &Format::parse(b"(i1,a1)")?,
                    &[
                        ListValue::Integer(Some(ii)),
                        ListValue::Character {
                            width: 1,
                            value: Some(vec![l_to_spdf(ll, None)]),
                        },
                    ],
                    2,
                )?;
                am(&mut upf.els_beta)?.set([iv], FChar::from_bytes(&label))?;
                for jj in ii..=nprl {
                    let jv = sub(add(iv, jj)?, ii)?;
                    let v = *hij.get([ll, ii, jj])? / e2;
                    am(&mut upf.dion)?.set([iv, jv], v)?;
                    if jj > ii {
                        am(&mut upf.dion)?.set([jv, iv], v)?
                    }
                }
            }
        }
        self.ierr = Some(0);
        Ok(0)
    }
    fn find(
        &self,
        itype: i32,
        routine: &[u8],
        message: &[u8],
    ) -> Result<&gth_parameters, GthError> {
        let gth_p = self.gth_p.as_ref().ok_or(PointerError::Disassociated)?;
        for p in gth_p {
            if need(p.itype, "gth_p%itype")? == itype {
                return Ok(p);
            }
        }
        upf_error(routine, message, itype)?;
        // IERR=0 makes the original error routine return, then GTH indexes 0.
        Err(ArrayError::IndexOutOfBounds {
            axis: 0,
            index: 0,
            lower: 1,
            extent: gth_p.len(),
        }
        .into())
    }
    fn projector(
        &self,
        itype: i32,
        ibeta: i32,
        routine: &[u8],
    ) -> Result<(i32, i32, f64), GthError> {
        let p = self.find(itype, routine, b"cannot map itype in some gtp param. set")?;
        let iproj = p.ipr.get([ibeta])?;
        let ll = p.lll.get([ibeta])?;
        // The source dereferences RRL before checking the angular momentum.
        let rrl = p.rrl.get([ll])?;
        if !(0..=3).contains(&ll) {
            upf_error(routine, b"wrong l:", ll)?
        }
        let maximum = match ll {
            0 | 1 => 3,
            2 => 2,
            3 => 1,
            _ => return Err(GthError::UndefinedField("nprj_max subscript")),
        };
        if iproj > maximum {
            upf_error(routine, b"projector exceeds max. n. of projectors", iproj)?
        }
        Ok((ll, iproj, rrl))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mk_ffnl_gth(
        &self,
        itype: i32,
        ibeta: i32,
        nq: i32,
        omega: f64,
        qg: &FArray<f64, 1>,
        vq: &mut FArray<f64, 1>,
    ) -> Result<(), GthError> {
        output_entry(vq, nq)?;
        let (ll, iproj, rrl) = self.projector(itype, ibeta, b"mk_ffnl_gth")?;
        if ll == 0 {
            if iproj == 1 {
                for ii in 0..extent(nq) {
                    let qr2 = (linear(qg, ii)? * rrl).powi(2);
                    vq.set_linear(ii, (-0.5 * qr2).exp())?
                }
            } else if iproj == 2 {
                for ii in 0..extent(nq) {
                    let qr2 = (linear(qg, ii)? * rrl).powi(2);
                    vq.set_linear(ii, 2.0 / 15.0_f64.sqrt() * (-0.5 * qr2).exp() * (3.0 - qr2))?
                }
            } else if iproj == 3 {
                for ii in 0..extent(nq) {
                    let qr2 = (linear(qg, ii)? * rrl).powi(2);
                    vq.set_linear(
                        ii,
                        (4.0 / 3.0) / 105.0_f64.sqrt()
                            * (-0.5 * qr2).exp()
                            * (15.0 - 10.0 * qr2 + qr2.powi(2)),
                    )?
                }
            }
        } else if ll == 1 {
            if iproj == 1 {
                for ii in 0..extent(nq) {
                    let q = linear(qg, ii)?;
                    let qr2 = (q * rrl).powi(2);
                    vq.set_linear(ii, (1.0 / 3.0_f64.sqrt()) * (-0.5 * qr2).exp() * q)?
                }
            } else if iproj == 2 {
                for ii in 0..extent(nq) {
                    let q = linear(qg, ii)?;
                    let qr2 = (q * rrl).powi(2);
                    vq.set_linear(
                        ii,
                        (2.0 / 105.0_f64.sqrt()) * (-0.5 * qr2).exp() * q * (5.0 - qr2),
                    )?
                }
            } else if iproj == 3 {
                for ii in 0..extent(nq) {
                    let q = linear(qg, ii)?;
                    let qr2 = (q * rrl).powi(2);
                    vq.set_linear(
                        ii,
                        (4.0 / 3.0) / 1155.0_f64.sqrt()
                            * (-0.5 * qr2).exp()
                            * q
                            * (35.0 - 14.0 * qr2 + qr2.powi(2)),
                    )?
                }
            }
        } else if ll == 2 {
            if iproj == 1 {
                for ii in 0..extent(nq) {
                    let q = linear(qg, ii)?;
                    let qr2 = (q * rrl).powi(2);
                    vq.set_linear(ii, (1.0 / 15.0_f64.sqrt()) * (-0.5 * qr2).exp() * q.powi(2))?
                }
            } else if iproj == 2 {
                for ii in 0..extent(nq) {
                    let q = linear(qg, ii)?;
                    let qr2 = (q * rrl).powi(2);
                    vq.set_linear(
                        ii,
                        (2.0 / 3.0) / 105.0_f64.sqrt()
                            * (-0.5 * qr2).exp()
                            * q.powi(2)
                            * (7.0 - qr2),
                    )?
                }
            }
        } else if ll == 3 {
            for ii in 0..extent(nq) {
                let q = linear(qg, ii)?;
                let qr2 = (q * rrl).powi(2);
                vq.set_linear(ii, q.powi(3) * (-0.5 * qr2).exp() / 105.0_f64.sqrt())?
            }
        }
        let fact = e2
            * fpi
            * pi.powf(0.25)
            * (2.0_f64.powi(add(ll, 1)?) * rrl.powi(add(mul(2, ll)?, 3)?) / omega).sqrt();
        for ii in 0..extent(nq) {
            let v = fact * linear(vq, ii)?;
            vq.set_linear(ii, v)?
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mk_dffnl_gth(
        &self,
        itype: i32,
        ibeta: i32,
        nq: i32,
        omega: f64,
        tpiba: f64,
        qg: &FArray<f64, 1>,
        dvq: &mut FArray<f64, 1>,
    ) -> Result<(), GthError> {
        output_entry(dvq, nq)?;
        let (ll, iproj, rrl) = self.projector(itype, ibeta, b"mk_dffnl_gth")?;
        if ll == 0 {
            if iproj == 1 {
                for ii in 0..extent(nq) {
                    let qt = linear(qg, ii)?.sqrt() * tpiba;
                    let rl2 = rrl.powi(2);
                    let qr2 = qt * qt * rl2;
                    let e_qr2_h = (-0.5 * qr2).exp();
                    dvq.set_linear(ii, -qt * rl2 * e_qr2_h)?
                }
            } else if iproj == 2 {
                for ii in 0..extent(nq) {
                    let qt = linear(qg, ii)?.sqrt() * tpiba;
                    let rl2 = rrl.powi(2);
                    let q1r2 = qt * rl2;
                    let qr2 = qt * q1r2;
                    let q3r4 = qr2 * q1r2;
                    let e_qr2_h = (-0.5 * qr2).exp();
                    dvq.set_linear(ii, 2.0 / 15.0_f64.sqrt() * e_qr2_h * (-5.0 * q1r2 + q3r4))?
                }
            } else if iproj == 3 {
                for ii in 0..extent(nq) {
                    let qt = linear(qg, ii)?.sqrt() * tpiba;
                    let rl2 = rrl.powi(2);
                    let q1r2 = qt * rl2;
                    let qr2 = qt * q1r2;
                    let q3r4 = qr2 * q1r2;
                    let q5r6 = qr2 * q3r4;
                    let e_qr2_h = (-0.5 * qr2).exp();
                    dvq.set_linear(
                        ii,
                        (4.0 / 3.0) / 105.0_f64.sqrt()
                            * e_qr2_h
                            * (-35.0 * q1r2 + 14.0 * q3r4 - q5r6),
                    )?
                }
            }
        } else if ll == 1 {
            if iproj == 1 {
                for ii in 0..extent(nq) {
                    let qt = linear(qg, ii)?.sqrt() * tpiba;
                    let qr2 = (qt * rrl).powi(2);
                    let e_qr2_h = (-0.5 * qr2).exp();
                    dvq.set_linear(ii, (1.0 / 3.0_f64.sqrt()) * e_qr2_h * (1.0 - qr2))?
                }
            } else if iproj == 2 {
                for ii in 0..extent(nq) {
                    let qt = linear(qg, ii)?.sqrt() * tpiba;
                    let qr2 = (qt * rrl).powi(2);
                    let qr4 = qr2.powi(2);
                    let e_qr2_h = (-0.5 * qr2).exp();
                    dvq.set_linear(
                        ii,
                        (2.0 / 105.0_f64.sqrt()) * e_qr2_h * (5.0 - 8.0 * qr2 + qr4),
                    )?
                }
            } else if iproj == 3 {
                for ii in 0..extent(nq) {
                    let qt = linear(qg, ii)?.sqrt() * tpiba;
                    let qr2 = (qt * rrl).powi(2);
                    let qr4 = qr2.powi(2);
                    let qr6 = qr4 * qr2;
                    let e_qr2_h = (-0.5 * qr2).exp();
                    dvq.set_linear(
                        ii,
                        (4.0 / 3.0) / 1155.0_f64.sqrt()
                            * e_qr2_h
                            * (35.0 - 77.0 * qr2 + 19.0 * qr4 - qr6),
                    )?
                }
            }
        } else if ll == 2 {
            if iproj == 1 {
                for ii in 0..extent(nq) {
                    let qt = linear(qg, ii)?.sqrt() * tpiba;
                    let qr2 = (qt * rrl).powi(2);
                    let e_qr2_h = (-0.5 * qr2).exp();
                    dvq.set_linear(ii, (1.0 / 15.0_f64.sqrt()) * e_qr2_h * qt * (2.0 - qr2))?
                }
            } else if iproj == 2 {
                for ii in 0..extent(nq) {
                    let qt = linear(qg, ii)?.sqrt() * tpiba;
                    let qr2 = (qt * rrl).powi(2);
                    let qr4 = qr2.powi(2);
                    let e_qr2_h = (-0.5 * qr2).exp();
                    dvq.set_linear(
                        ii,
                        (2.0 / 3.0) / 105.0_f64.sqrt() * e_qr2_h * qt * (14.0 - 11.0 * qr2 + qr4),
                    )?
                }
            }
        } else if ll == 3 {
            for ii in 0..extent(nq) {
                let qt = linear(qg, ii)? * tpiba.powi(2);
                let qr2 = qt * rrl.powi(2);
                let e_qr2_h = (-0.5 * qr2).exp();
                dvq.set_linear(ii, e_qr2_h * qt * (3.0 - qr2) / 105.0_f64.sqrt())?
            }
        }
        let fact = e2
            * fpi
            * pi.powf(0.25)
            * (2.0_f64.powi(add(ll, 1)?) * rrl.powi(add(mul(2, ll)?, 3)?) / omega).sqrt();
        for ii in 0..extent(nq) {
            let v = fact * linear(dvq, ii)?;
            dvq.set_linear(ii, v)?
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vloc_gth(
        &self,
        itype: i32,
        zion: f64,
        tpiba2: f64,
        ngl: i32,
        gl: &FArray<f64, 1>,
        omega: f64,
        vloc: &mut FArray<f64, 1>,
    ) -> Result<(), GthError> {
        output_entry(vloc, ngl)?;
        let p = self.find(
            itype,
            b"vloc_gth",
            b"cannot map itype in some gth param. set",
        )?;
        let rloc = need(p.rloc, "rloc")?;
        let [cc1, cc2, cc3, cc4] = coefficients(p)?;
        let epsatm = 2.0 * pi * rloc.powi(2) * zion
            + (2.0 * pi).powf(1.5) * rloc.powi(3) * (cc1 + 3.0 * cc2 + 15.0 * cc3 + 105.0 * cc4);
        for igl in 0..extent(ngl) {
            let g = linear(gl, igl)?;
            let v = if g < eps8 {
                epsatm * e2 / omega
            } else {
                let gx2 = g * tpiba2;
                let rq2 = gx2 * rloc.powi(2);
                let rl3 = rloc.powi(3);
                let e_rq2h = (-0.5 * rq2).exp();
                fpi * e_rq2h
                    * (-zion / gx2
                        + (pi / 2.0).sqrt()
                            * rl3
                            * (cc1
                                + cc2 * (3.0 - rq2)
                                + cc3 * (15.0 - 10.0 * rq2 + rq2.powi(2))
                                + cc4 * (105.0 - rq2 * (105.0 - rq2 * (21.0 - rq2)))))
                    * e2
                    / omega
            };
            vloc.set_linear(igl, v)?
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn dvloc_gth(
        &self,
        itype: i32,
        zion: f64,
        tpiba2: f64,
        ngl: i32,
        gl: &FArray<f64, 1>,
        omega: f64,
        dvloc: &mut FArray<f64, 1>,
    ) -> Result<(), GthError> {
        output_entry(dvloc, ngl)?;
        let p = self.find(
            itype,
            b"dvloc_gth",
            b"cannot map itype in some gtp param. set",
        )?;
        let rloc = need(p.rloc, "rloc")?;
        let [cc1, cc2, cc3, cc4] = coefficients(p)?;
        // The source accesses GL(1) even for NGL<=0 and only checks its zero.
        if ngl <= 0 {
            return Err(ArrayError::LinearIndexOutOfBounds { index: 0, size: 0 }.into());
        }
        let gl1 = linear(gl, 0)?;
        let igl0 = if gl1 < eps8 {
            dvloc.set_linear(0, 0.0)?;
            1
        } else {
            0
        };
        let fact = tpi * e2 / omega;
        for igl in igl0..extent(ngl) {
            let gx = (linear(gl, igl)? * tpiba2).sqrt();
            let gx2 = gx.powi(2);
            let gx3 = gx * gx2;
            let rl2 = rloc.powi(2);
            let rl3 = rloc * rl2;
            let rq2 = gx2 * rl2;
            let r2q = gx * rl2;
            let r4g3 = rl2 * rl2 * gx3;
            let r6g5 = r4g3 * rl2 * gx2;
            let e_rq2h = (-0.5 * rq2).exp();
            let v = fact
                * e_rq2h
                * (zion * (rq2 + 2.0) / gx3
                    + (pi / 2.0).sqrt()
                        * rl3
                        * ((-2.0 * r2q * (cc2 + 10.0 * cc3 + 105.0 * cc4)
                            + 4.0 * r4g3 * (cc3 + 21.0 * cc4)
                            - 6.0 * r6g5 * cc4)
                            - r2q
                                * (cc1
                                    + cc2 * (3.0 - rq2)
                                    + cc3 * (15.0 - 10.0 * rq2 + rq2.powi(2))
                                    + cc4 * (105.0 - rq2 * (105.0 - rq2 * (21.0 - rq2))))))
                / gx;
            dvloc.set_linear(igl, v)?
        }
        Ok(())
    }

    pub fn deallocate_gth(&mut self, lflag: bool) -> Result<(), GthError> {
        if lflag {
            if let Some(gth_p) = &mut self.gth_p {
                for p in gth_p {
                    p.lll.deallocate()?;
                    p.ipr.deallocate()?;
                    p.rrl.deallocate()?
                }
                self.gth_p = None
            }
        }
        Ok(())
    }
}
fn coefficients(p: &gth_parameters) -> Result<[f64; 4], GthError> {
    Ok([
        need(p.cc[0], "cc(1)")?,
        need(p.cc[1], "cc(2)")?,
        need(p.cc[2], "cc(3)")?,
        need(p.cc[3], "cc(4)")?,
    ])
}

/// Private upstream helper, exposed for independent safe-boundary unit tests.
/// Its nonzero DENSTY override is unreachable through the original public API.
pub fn atmlength(densty: f64, zion: f64, znucl: f64) -> Result<f64, GthError> {
    use crate::upf::upf_const::eps8 as tol10;
    if densty.abs() > tol10 {
        return Ok(densty);
    }
    let coreel = znucl - zion;
    let nval = integer_conversion(zion, true)?;
    if nval == 0 {
        return Ok(0.0);
    }
    let (data_length, default): (&[f64], f64) = if coreel < 0.5 {
        (&[0.6, 0.4, 0.3, 0.25], 0.2)
    } else if coreel < 2.5 {
        (&[1.8, 1.4, 1.0, 0.7, 0.6, 0.5, 0.4, 0.35], 0.3)
    } else if coreel < 10.5 {
        (&[2.0, 1.6, 1.25, 1.1, 1.0, 0.9, 0.8, 0.7, 0.7, 0.7], 0.6)
    } else if coreel < 12.5 {
        (&[1.9, 1.5, 1.15, 1.0, 0.9, 0.8, 0.7, 0.6, 0.6, 0.6], 0.5)
    } else if coreel < 18.5 {
        (
            &[
                2.0, 1.8, 1.5, 1.2, 1.0, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.65,
            ],
            0.6,
        )
    } else if coreel < 28.5 {
        (
            &[
                1.5, 1.25, 1.15, 1.05, 1.0, 0.95, 0.95, 0.9, 0.9, 0.85, 0.85, 0.80, 0.8, 0.75,
            ],
            0.7,
        )
    } else if coreel < 36.5 {
        (
            &[
                2.0, 2.0, 1.60, 1.40, 1.25, 1.10, 1.0, 0.95, 0.90, 0.85, 0.80, 0.75,
            ],
            0.7,
        )
    } else {
        (
            &[
                2.0, 2.0, 1.55, 1.25, 1.15, 1.10, 1.05, 1.0, 0.95, 0.9, 0.85, 0.85,
            ],
            0.8,
        )
    };
    if nval <= data_length.len() as i32 {
        if nval < 1 {
            return Err(ArrayError::IndexOutOfBounds {
                axis: 0,
                index: nval,
                lower: 1,
                extent: data_length.len(),
            }
            .into());
        }
        Ok(data_length[extent(nval - 1)])
    } else {
        Ok(default)
    }
}

pub fn gth_grid_for_rho(upf: &mut pseudo_upf, znucl: f64) -> Result<(), GthError> {
    let xmin = -7.0;
    let amesh = 0.0125;
    let rmax = 100.0;
    let mesh = integer_conversion(1.0 + ((znucl * rmax).ln() - xmin) / amesh, false)?;
    let mesh = add(mul(mesh / 2, 2)?, 1)?;
    let length = atmlength(0.0, need(upf.zp, "zp")?, znucl)?;
    let two_l2 = 2.0 * length.powi(2);
    let znorml = fpi * need(upf.zp, "zp")? / (pi * two_l2).powf(1.5);
    alloc(&mut upf.r, [extent(mesh)], "r")?;
    alloc(&mut upf.rab, [extent(mesh)], "rab")?;
    alloc(&mut upf.rho_at, [extent(mesh)], "rho_at")?;
    for i in 1..=mesh {
        let rr = (xmin + f64::from(i - 1) * amesh).exp() / znucl;
        let rab = rr * amesh;
        am(&mut upf.r)?.set([i], rr)?;
        am(&mut upf.rab)?.set([i], rab)?;
        am(&mut upf.rho_at)?.set([i], znorml * (-rr.powi(2) / two_l2).exp() * rr.powi(2))?
    }
    upf.mesh = Some(mesh);
    upf.xmin = Some(xmin);
    upf.rmax = Some(rmax);
    upf.zmesh = Some(znucl);
    upf.dx = Some(amesh);
    Ok(())
}
