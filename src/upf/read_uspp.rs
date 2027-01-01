//! Direct port of QE 7.6 `upflib/read_uspp.f90`, all five procedures.
//! Copyright (C) 2006-2007 Quantum ESPRESSO group; GPL-2.0-or-later.
//!
//! Original IERR exits and bytes written to stdout are distinct from safe
//! errors for undefined values, invalid subscripts and integer overflow.
//! Canonical original module: `read_uspp_module`. `ReadUspp`, record/array
//! storage and formatting helpers are Rust additions. Source unit iunps and
//! IERR OUTs retain their existing context/return-value representation.
use super::pseudo_types::{pseudo_upf, reset_upf};
use super::storage::{
    self, Destination, add, allocate_one_based as alloc, allocated as ar, allocated_mut as am,
    character, item, mul, need, opt, put, sub,
};
use super::upf_invmat::{InvmatError, invmat};
use crate::fortran::format::{Format, FormatError};
use crate::fortran::formatted_write::{write_formatted, write_internal};
use crate::fortran::list_read::{ListValue, RecordFile};
use crate::fortran::{ArrayError, FArray, FChar, extent};
use crate::upf::upf_const::fpi;
use std::fmt;

const lmaxx: i32 = 4;
const lqmax: i32 = 9;

#[derive(Debug)]
pub enum UsppError {
    Array(ArrayError),
    Format(FormatError),
    Inverse(InvmatError),
    UndefinedField(&'static str),
    AlreadyAllocated(&'static str),
    IntegerOverflow,
    UndefinedIntegerConversion,
    UntrappedRead { routine: &'static str, iostat: i32 },
}
impl fmt::Display for UsppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "USPP reader: {self:?}")
    }
}
impl std::error::Error for UsppError {}
impl From<FormatError> for UsppError {
    fn from(e: FormatError) -> Self {
        Self::Format(e)
    }
}
impl From<InvmatError> for UsppError {
    fn from(e: InvmatError) -> Self {
        Self::Inverse(e)
    }
}
fn pairs(n: i32) -> Result<usize, UsppError> {
    Ok(extent(storage::pair_count(n)?))
}
fn vector(n: i32) -> Result<FArray<f64, 1>, ArrayError> {
    FArray::uninitialized([extent(n)], [1])
}
fn matrix(n: i32, m: i32) -> Result<FArray<f64, 2>, ArrayError> {
    FArray::uninitialized([extent(n), extent(m)], [1, 1])
}
fn real(v: Option<f64>) -> ListValue {
    ListValue::Real(v)
}
fn integer(v: Option<i32>) -> ListValue {
    ListValue::Integer(v)
}
fn take_real(v: ListValue) -> Option<f64> {
    if let ListValue::Real(v) = v {
        v
    } else {
        unreachable!()
    }
}
fn take_int(v: ListValue) -> Option<i32> {
    if let ListValue::Integer(v) = v {
        v
    } else {
        unreachable!()
    }
}
fn read_values(
    file: &mut RecordFile,
    format: Option<&[u8]>,
    values: &mut [ListValue],
) -> Result<i32, UsppError> {
    Ok(match format {
        Some(f) => file.read_formatted(&Format::parse(f)?, values)?.iostat,
        None => file.read_values(values).iostat,
    })
}
macro_rules! read {
    ($s:expr, $f:expr; $($d:expr),+ $(,)?) => {
        storage::read_with(&mut [$(&mut $d as &mut dyn Destination),+], |values| {
            read_values(&mut $s.file, $f, values)
        })?
    };
}

#[derive(Clone, Debug)]
pub struct ReadUspp {
    pub file: RecordFile,
    pub stdout: Vec<u8>,
    /// The original output argument, including IERR=0 before VAN reporting.
    pub ierr: Option<i32>,
}
impl ReadUspp {
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            file: RecordFile::from_bytes(bytes),
            stdout: Vec::new(),
            ierr: None,
        }
    }
    fn message(&mut self, text: &str) -> i32 {
        self.stdout.extend_from_slice(text.as_bytes());
        self.stdout.push(b'\n');
        1
    }
    fn van_error(&mut self) -> i32 {
        self.message("     readvan: error reading pseudo file")
    }
    fn rrkj_error(&mut self) -> i32 {
        self.message("     readrrkj: error reading PP file")
    }
    fn write(&mut self, format: &[u8], values: &[ListValue]) -> Result<(), UsppError> {
        match write_formatted(&Format::parse(format)?, values) {
            Ok(bytes) => {
                self.stdout.extend(bytes);
                Ok(())
            }
            Err(e) => {
                self.stdout.extend_from_slice(&e.partial_output);
                Err(e.into())
            }
        }
    }
    fn read_reals<const R: usize>(
        &mut self,
        format: Option<&[u8]>,
        a: &mut FArray<f64, R>,
        indices: &[[i32; R]],
    ) -> Result<i32, UsppError> {
        storage::read_reals(a, indices, |values| {
            read_values(&mut self.file, format, values)
        })
    }

    // NaNs must pass the original ordered comparisons.
    #[allow(clippy::manual_range_contains)]
    pub fn readvan(&mut self, upf: &mut pseudo_upf) -> Result<i32, UsppError> {
        reset_upf(upf);
        self.ierr = Some(1);
        let (mut v1, mut v2, mut v3, mut id1, mut id2, mut id3) = (
            None::<i32>,
            None::<i32>,
            None::<i32>,
            None::<i32>,
            None::<i32>,
            None::<i32>,
        );
        if read!(self,None;v1,v2,v3,id1,id2,id3) > 0 {
            return Ok(self.van_error());
        }
        let generated = write_internal(
            &Format::parse(b"('Generated by Vanderbilt code, v. ',i1,'.',i1,'.',i1)")?,
            &[integer(v1), integer(v2), integer(v3)],
            80,
        )?;
        upf.generated = Some(FChar::from_bytes(&generated));
        let (v1, v2, v3) = (
            need(v1, "iver(1)")?,
            need(v2, "iver(2)")?,
            need(v3, "iver(3)")?,
        );
        if !(1..=7).contains(&v1) || !(0..=9).contains(&v2) || !(0..=9).contains(&v3) {
            return Ok(self.message("     readvan: wrong file version read"));
        }
        let (mut title, mut exfact, mut etotpseu, mut keyps, mut ifpcor, mut rinner1) = (
            None::<FChar<20>>,
            None::<f64>,
            None::<f64>,
            None::<i32>,
            None::<i32>,
            None::<f64>,
        );
        if read!(self,Some(b"(a20,3f15.9)".as_slice());title,upf.zmesh,upf.zp,exfact) > 0 {
            return Ok(self.van_error());
        }
        upf.psd = Some(FChar::from_bytes(&need(title, "title")?.as_bytes()[..2]));
        let zmesh = need(upf.zmesh, "zmesh")?;
        if zmesh < 1.0 || zmesh > 100.0 {
            return Ok(self.message("     readvan: wrong zmesh read"));
        }
        let zp = need(upf.zp, "zp")?;
        if zp <= 0.0 || zp > 100.0 {
            return Ok(self.message("     readvan: wrong atomic charge read"));
        }
        let exfact_value = need(exfact, "exfact")?;
        if !(-6.0..=6.0).contains(&exfact_value) && !exfact_value.is_nan() {
            return Ok(self.message("     readvan: wrong exch-corr read"));
        }
        let rounded = crate::fortran::integer_conversion(exfact_value, true)
            .ok_or(UsppError::UndefinedIntegerConversion)?;
        let (dft, bytes) = dftname_qe(rounded);
        upf.dft = Some(dft);
        self.stdout.extend(bytes);
        if dft.trimmed_bytes() == b"UNKNOWN" {
            return Ok(1);
        }
        if read!(self,Some(b"(2i5,1pe19.11)".as_slice());upf.nwfc,upf.mesh,etotpseu) > 0 {
            return Ok(self.van_error());
        }
        let nwfc = need(upf.nwfc, "nwfc")?;
        if nwfc < 0 {
            return Ok(self.message("     readvan: wrong nchi read"));
        }
        let mesh = need(upf.mesh, "mesh")?;
        if mesh < 0 {
            return Ok(self.message("     readvan: wrong mesh read"));
        }
        alloc(&mut upf.oc, [extent(nwfc)], "oc")?;
        alloc(&mut upf.lchi, [extent(nwfc)], "lchi")?;
        alloc(&mut upf.nchi, [extent(nwfc)], "nchi")?;
        let mut nnlz = FArray::<i32, 1>::uninitialized([extent(nwfc)], [1])?;
        let mut ee = vector(nwfc)?;
        let mut values = Vec::new();
        for _ in 1..=nwfc {
            values.extend([integer(None), real(None), real(None)])
        }
        let ios = read_values(&mut self.file, Some(b"(i5,2f15.9)"), &mut values)?;
        let mut values = values.into_iter();
        for iv in 1..=nwfc {
            put(&mut nnlz, [iv], take_int(values.next().unwrap()))?;
            put(am(&mut upf.oc)?, [iv], take_real(values.next().unwrap()))?;
            put(&mut ee, [iv], take_real(values.next().unwrap()))?
        }
        if ios > 0 {
            return Ok(self.van_error());
        }
        for iv in 1..=nwfc {
            let n = *nnlz.get([iv])?;
            let i = n / 100;
            am(&mut upf.lchi)?.set([iv], sub(n / 10, mul(i, 10)?)?)?;
            am(&mut upf.nchi)?.set([iv], i)?
        }
        if read!(self,Some(b"(2i5,f15.9)".as_slice());keyps,ifpcor,rinner1) > 0 {
            return Ok(self.van_error());
        }
        upf.nlcc = Some(need(ifpcor, "ifpcor")? == 1);
        let keyps = need(keyps, "keyps")?;
        if !(0..4).contains(&keyps) {
            return Ok(self.message("     readvan: wrong or unimplemented keyps"));
        }
        upf.tvanp = Some(keyps == 3);
        let (mut nang, mut lloc, mut eloc, mut ifqopt, mut dummy, mut irel) = (
            None::<i32>,
            None::<i32>,
            None::<f64>,
            None::<i32>,
            None::<f64>,
            None::<i32>,
        );
        if v1 >= 3 {
            if read!(self,Some(b"(2i5,f9.5,2i5,f9.5)".as_slice());nang,lloc,eloc,ifqopt,upf.nqf,dummy)
                > 0
            {
                return Ok(self.van_error());
            }
            let na = need(nang, "nang")?;
            if na < 0 {
                return Ok(self.message("     readvan: wrong nang read"));
            }
            if need(lloc, "lloc")? == -1 {
                lloc = Some(add(na, 1)?)
            }
            let lo = need(lloc, "lloc")?;
            if lo > add(na, 1)? || lo < 0 {
                return Ok(self.message("     readvan: wrong lloc read"));
            }
            if need(upf.nqf, "nqf")? < 0 {
                return Ok(self.message("     readvan: wrong nqf read"));
            }
            if need(ifqopt, "ifqopt")? < 0 {
                return Ok(self.message("     readvan: wrong ifqopt read"));
            }
        } else {
            nang = Some(nwfc)
        }
        let nang = need(nang, "nang")?;
        let angular = sub(mul(2, nang)?, 1)?;
        alloc(&mut upf.rinner, [extent(angular)], "rinner")?;
        if add(mul(10, v1)?, v2)? >= 51 {
            if self.read_reals(
                None,
                am(&mut upf.rinner)?,
                &(1..=angular).map(|i| [i]).collect::<Vec<_>>(),
            )? > 0
            {
                return Ok(self.van_error());
            }
            for lp in 1..=angular {
                if *ar(&upf.rinner)?.get([lp])? < 0.0 {
                    return Ok(self.message("     readvan: wrong rinner read"));
                }
            }
        } else if v1 > 3 {
            for lp in 2..=angular {
                put(am(&mut upf.rinner)?, [lp], rinner1)?
            }
        }
        if v1 >= 4 && read!(self,Some(b"(i5)".as_slice());irel) > 0 {
            return Ok(self.van_error());
        }
        if v1 == 1 {
            upf.nqf = Some(3);
            upf.nqlc = Some(5)
        } else if v1 == 2 {
            upf.nqf = Some(3);
            upf.nqlc = Some(angular)
        } else {
            upf.nqlc = Some(angular)
        }
        let nqlc = need(upf.nqlc, "nqlc")?;
        if !(0..=lqmax).contains(&nqlc) {
            return Ok(self.message("     readvan: wrong nqlc read"));
        }
        let nqf = need(upf.nqf, "nqf")?;
        let mut rc = vector(nang)?;
        if self.read_reals(
            Some(b"(1p4e19.11)"),
            &mut rc,
            &(1..=nang).map(|i| [i]).collect::<Vec<_>>(),
        )? > 0
        {
            return Ok(self.van_error());
        }
        if read!(self,Some(b"(2i5)".as_slice());upf.nbeta,upf.kkbeta) > 0 {
            return Ok(self.van_error());
        }
        let nbeta = need(upf.nbeta, "nbeta")?;
        alloc(&mut upf.kbeta, [extent(nbeta)], "kbeta")?;
        for i in 1..=nbeta {
            put(am(&mut upf.kbeta)?, [i], upf.kkbeta)?
        }
        if nbeta < 0 {
            return Ok(self.message("     readvan: wrong nbeta read"));
        }
        let kkbeta = need(upf.kkbeta, "kkbeta")?;
        if kkbeta > mesh || kkbeta < 0 {
            return Ok(self.message("     readvan: kkbeta wrong or too large"));
        }
        alloc(&mut upf.lll, [extent(nbeta)], "lll")?;
        alloc(&mut upf.beta, [extent(mesh), extent(nbeta)], "beta")?;
        alloc(&mut upf.dion, [extent(nbeta), extent(nbeta)], "dion")?;
        alloc(&mut upf.qqq, [extent(nbeta), extent(nbeta)], "qqq")?;
        alloc(&mut upf.qfunc, [extent(mesh), pairs(nbeta)?], "qfunc")?;
        alloc(
            &mut upf.qfcoef,
            [extent(nqf), extent(nqlc), extent(nbeta), extent(nbeta)],
            "qfcoef",
        )?;
        let mut ddd = matrix(nbeta, nbeta)?;
        let mut eee = vector(nbeta)?;
        for iv in 1..=nbeta {
            let ios = read!(self,Some(b"(i5)".as_slice());item(am(&mut upf.lll)?, [iv])?);
            if ios > 0 {
                return Ok(self.van_error());
            }
            let mut values = vec![real(opt(&eee, [iv])?)];
            for ir in 1..=kkbeta {
                values.push(real(opt(ar(&upf.beta)?, [ir, iv])?))
            }
            let ios = read_values(&mut self.file, Some(b"(1p4e19.11)"), &mut values)?;
            let mut values = values.into_iter();
            put(&mut eee, [iv], take_real(values.next().unwrap()))?;
            for ir in 1..=kkbeta {
                put(
                    am(&mut upf.beta)?,
                    [ir, iv],
                    take_real(values.next().unwrap()),
                )?
            }
            if ios > 0 {
                return Ok(self.van_error());
            }
            for ir in add(kkbeta, 1)?..=mesh {
                am(&mut upf.beta)?.set([ir, iv], 0.0)?
            }
            let lll = *ar(&upf.lll)?.get([iv])?;
            if !(0..=lmaxx).contains(&lll) {
                return Ok(self.message("     readvan: lll wrong or too large"));
            }
            for jv in iv..=nbeta {
                let ijv = storage::pair_index(iv, jv)?;
                let mut values = vec![
                    real(opt(ar(&upf.dion)?, [iv, jv])?),
                    real(opt(&ddd, [iv, jv])?),
                    real(opt(ar(&upf.qqq)?, [iv, jv])?),
                ];
                for ir in 1..=kkbeta {
                    values.push(real(opt(ar(&upf.qfunc)?, [ir, ijv])?))
                }
                for lp in 1..=nqlc {
                    for i in 1..=nqf {
                        values.push(real(opt(ar(&upf.qfcoef)?, [i, lp, iv, jv])?))
                    }
                }
                let ios = read_values(&mut self.file, Some(b"(1p4e19.11)"), &mut values)?;
                let mut values = values.into_iter();
                put(
                    am(&mut upf.dion)?,
                    [iv, jv],
                    take_real(values.next().unwrap()),
                )?;
                put(&mut ddd, [iv, jv], take_real(values.next().unwrap()))?;
                put(
                    am(&mut upf.qqq)?,
                    [iv, jv],
                    take_real(values.next().unwrap()),
                )?;
                for ir in 1..=kkbeta {
                    put(
                        am(&mut upf.qfunc)?,
                        [ir, ijv],
                        take_real(values.next().unwrap()),
                    )?
                }
                for lp in 1..=nqlc {
                    for i in 1..=nqf {
                        put(
                            am(&mut upf.qfcoef)?,
                            [i, lp, iv, jv],
                            take_real(values.next().unwrap()),
                        )?
                    }
                }
                if ios > 0 {
                    return Ok(self.van_error());
                }
                for ir in add(kkbeta, 1)?..=mesh {
                    am(&mut upf.qfunc)?.set([ir, ijv], 0.0)?
                }
                if iv != jv {
                    let d = opt(ar(&upf.dion)?, [iv, jv])?;
                    put(am(&mut upf.dion)?, [jv, iv], d)?;
                    let q = opt(ar(&upf.qqq)?, [iv, jv])?;
                    put(am(&mut upf.qqq)?, [jv, iv], q)?;
                    for lp in 1..=nqlc {
                        for i in 1..=nqf {
                            let q = opt(ar(&upf.qfcoef)?, [i, lp, iv, jv])?;
                            put(am(&mut upf.qfcoef)?, [i, lp, jv, iv], q)?
                        }
                    }
                }
            }
        }
        dummy_fields(upf, nwfc, nbeta)?;
        drop(ddd);
        if add(mul(10, v1)?, v2)? >= 72 {
            let mut iptype = vec![integer(None); extent(nbeta)];
            if read_values(&mut self.file, Some(b"(6i5)"), &mut iptype)? > 0 {
                return Ok(self.van_error());
            }
            let mut npf = None::<i32>;
            if read!(self,Some(b"(i5,f15.9)".as_slice());npf,dummy) > 0 {
                return Ok(self.van_error());
            }
        }
        alloc(&mut upf.vloc, [extent(mesh)], "vloc")?;
        let mut rcloc = None;
        let mut values = vec![real(rcloc)];
        values.extend((1..=mesh).map(|_| real(None)));
        let ios = read_values(&mut self.file, Some(b"(1p4e19.11)"), &mut values)?;
        let mut values = values.into_iter();
        rcloc = take_real(values.next().unwrap());
        for ir in 1..=mesh {
            put(am(&mut upf.vloc)?, [ir], take_real(values.next().unwrap()))?
        }
        if ios > 0 {
            return Ok(self.van_error());
        }
        if need(upf.nlcc, "nlcc")? {
            alloc(&mut upf.rho_atc, [extent(mesh)], "rho_atc")?;
            if v1 >= 7 && read!(self,Some(b"(1p4e19.11)".as_slice());dummy) > 0 {
                return Ok(self.van_error());
            }
            if self.read_reals(
                Some(b"(1p4e19.11)"),
                am(&mut upf.rho_atc)?,
                &(1..=mesh).map(|i| [i]).collect::<Vec<_>>(),
            )? > 0
            {
                return Ok(self.van_error());
            }
        }
        alloc(&mut upf.rho_at, [extent(mesh)], "rho_at")?;
        for _ in 0..2 {
            if self.read_reals(
                Some(b"(1p4e19.11)"),
                am(&mut upf.rho_at)?,
                &(1..=mesh).map(|i| [i]).collect::<Vec<_>>(),
            )? > 0
            {
                return Ok(self.van_error());
            }
        }
        alloc(&mut upf.r, [extent(mesh)], "r")?;
        alloc(&mut upf.rab, [extent(mesh)], "rab")?;
        if v1 > 1 {
            if self.read_reals(
                Some(b"(1p4e19.11)"),
                am(&mut upf.r)?,
                &(1..=mesh).map(|i| [i]).collect::<Vec<_>>(),
            )? > 0
            {
                return Ok(self.van_error());
            }
            if self.read_reals(
                Some(b"(1p4e19.11)"),
                am(&mut upf.rab)?,
                &(1..=mesh).map(|i| [i]).collect::<Vec<_>>(),
            )? > 0
            {
                return Ok(self.van_error());
            }
        } else {
            herman_skillman_grid(
                mesh,
                need(upf.zmesh, "zmesh")?,
                am(&mut upf.r)?,
                am(&mut upf.rab)?,
            )?
        }
        for ir in 2..=mesh {
            let v = *ar(&upf.vloc)?.get([ir])? / *ar(&upf.r)?.get([ir])?;
            am(&mut upf.vloc)?.set([ir], v)?
        }
        let v = *ar(&upf.vloc)?.get([2])?;
        am(&mut upf.vloc)?.set([1], v)?;
        if need(upf.nlcc, "nlcc")? {
            am(&mut upf.rho_atc)?.set([1], 0.0)?;
            for ir in 2..=mesh {
                let v = *ar(&upf.rho_atc)?.get([ir])? / fpi / ar(&upf.r)?.get([ir])?.powi(2);
                am(&mut upf.rho_atc)?.set([ir], v)?
            }
        }
        if v1 >= 7 {
            let mut i = None::<i32>;
            if read!(self,None;i) > 0 {
                return Ok(self.van_error());
            }
            if need(i, "i")? != nwfc {
                return Ok(self.message("     readvan: unexpected or unimplemented case"));
            }
        }
        alloc(&mut upf.chi, [extent(mesh), extent(nwfc)], "chi")?;
        if v1 >= 6 {
            let indices = (1..=nwfc)
                .flat_map(|iv| (1..=mesh).map(move |ir| [ir, iv]))
                .collect::<Vec<_>>();
            if self.read_reals(None, am(&mut upf.chi)?, &indices)? > 0 {
                return Ok(self.van_error());
            }
        }
        if v1 == 1 {
            let ierr = self.fit_qrl(upf)?;
            if ierr != 0 {
                return Ok(ierr);
            }
        }
        self.ierr = Some(0);
        self.van_report(
            upf,
            [v1, v2, v3],
            title,
            exfact,
            ifpcor,
            etotpseu,
            nang,
            &nnlz,
            &ee,
            &eee,
            &rc,
            rcloc,
        )?;
        Ok(0)
    }

    #[allow(clippy::too_many_arguments)]
    fn van_report(
        &mut self,
        upf: &pseudo_upf,
        version: [i32; 3],
        title: Option<FChar<20>>,
        exfact: Option<f64>,
        ifpcor: Option<i32>,
        etotpseu: Option<f64>,
        nang: i32,
        nnlz: &FArray<i32, 1>,
        ee: &FArray<f64, 1>,
        eee: &FArray<f64, 1>,
        rc: &FArray<f64, 1>,
        rcloc: Option<f64>,
    ) -> Result<(), UsppError> {
        self.write(
            b"(/4x,60('=')/4x,'|  pseudopotential report for atomic species: ',a2,11x,'|')",
            &[character(upf.psd)],
        )?;
        self.write(
            b"(4x,'|  ',1a30,3i4,13x,' |'/4x,60('-'))",
            &[
                character(Some(FChar::<24>::from_bytes(b"pseudo potential version"))),
                integer(Some(version[0])),
                integer(Some(version[1])),
                integer(Some(version[2])),
            ],
        )?;
        self.write(
            b"(4x,'|  ',2a20,' exchange-corr  |')",
            &[character(title), character(upf.dft)],
        )?;
        self.write(
            b"(4x,'|  z =',f5.0,4x,'zval =',f5.0,5x,'exfact =',f10.5,9x,'|')",
            &[real(upf.zmesh), real(upf.zp), real(exfact)],
        )?;
        self.write(
            b"(4x,'|  ifpcor = ',i2,10x,' atomic energy =',f10.5,' Ry',6x,'|')",
            &[integer(ifpcor), real(etotpseu)],
        )?;
        self.write(
            b"(4x,'|  index    orbital      occupation    energy',14x,'|')",
            &[],
        )?;
        let nwfc = need(upf.nwfc, "nwfc")?;
        let mut values = Vec::new();
        for iv in 1..=nwfc {
            values.extend([
                integer(Some(iv)),
                integer(opt(nnlz, [iv])?),
                real(opt(ar(&upf.oc)?, [iv])?),
                real(opt(ee, [iv])?),
            ])
        }
        self.write(b"(4x,'|',i5,i11,5x,f10.2,f12.2,15x,'|')", &values)?;
        if version[0] >= 3 && nang > 0 {
            let count = sub(mul(2, nang)?, 1)?;
            let spaces = if nang < 4 {
                sub(40, mul(8, sub(mul(2, nang)?, 2)?)?)?
            } else {
                1
            };
            let fmt = write_internal(
                &Format::parse(b"('(4x,\"|  rinner =\",',i1,'f8.4,',i2,'x,\"|\")')")?,
                &[integer(Some(count)), integer(Some(spaces))],
                60,
            )?;
            let values = (1..=count)
                .map(|lp| Ok(real(opt(ar(&upf.rinner)?, [lp])?)))
                .collect::<Result<Vec<_>, UsppError>>()?;
            self.write(&fmt, &values)?;
        }
        self.write(b"(4x,'|    new generation scheme:',32x,'|')", &[])?;
        self.write(b"(4x,'|    nbeta = ',i2,5x,'kkbeta =',i5,5x,'rcloc =',f10.4,4x,'|'/4x,'|    ibeta    l     epsilon   rcut',25x,'|')",&[integer(upf.nbeta),integer(upf.kkbeta),real(rcloc)])?;
        for iv in 1..=need(upf.nbeta, "nbeta")? {
            let l = *ar(&upf.lll)?.get([iv])?;
            self.write(
                b"(4x,'|',5x,i2,6x,i2,4x,2f7.2,25x,'|')",
                &[
                    integer(Some(iv)),
                    integer(Some(l)),
                    real(opt(eee, [iv])?),
                    real(opt(rc, [add(l, 1)?])?),
                ],
            )?
        }
        self.write(b"(4x,60('='))", &[])?;
        Ok(())
    }

    #[allow(
        unused_variables,
        reason = "Retain original unused source declaration spelling"
    )]
    fn fit_qrl(&mut self, upf: &mut pseudo_upf) -> Result<i32, UsppError> {
        self.ierr = Some(1);
        let nqf = need(upf.nqf, "nqf")?;
        let kkbeta = need(upf.kkbeta, "kkbeta")?;
        let nqlc = need(upf.nqlc, "nqlc")?;
        let nbeta = need(upf.nbeta, "nbeta")?;
        let mut a = matrix(nqf, nqf)?;
        let mut ainv = matrix(nqf, nqf)?;
        let mut b = vector(nqf)?;
        let x = vector(nqf)?;
        let mut qrl = matrix(kkbeta, nqlc)?;
        for iv in 1..=nbeta {
            for jv in iv..=nbeta {
                let li = *ar(&upf.lll)?.get([iv])?;
                let lj = *ar(&upf.lll)?.get([jv])?;
                let lmin = add(
                    sub(lj, li)?
                        .checked_abs()
                        .ok_or(UsppError::IntegerOverflow)?,
                    1,
                )?;
                let lmax = add(add(lj, li)?, 1)?;
                if lmin < 1 || extent(lmax) > qrl.shape()[1] {
                    return Ok(self.message("     fit_qrl: bad 2rd dimension for array qrl"));
                }
                let indices = (lmin..=lmax)
                    .flat_map(|l| (1..=kkbeta).map(move |ir| [ir, l]))
                    .collect::<Vec<_>>();
                let status = self.read_reals(None, &mut qrl, &indices)?;
                if status > 0 {
                    return Ok(self.message("fit_qrl: error reading Q_L(r)"));
                }
                if status < 0 {
                    return Err(UsppError::UntrappedRead {
                        routine: "fit_qrl",
                        iostat: status,
                    });
                }
                let ijv = storage::pair_index(iv, jv)?;
                for l in lmin..=lmax {
                    let mut last = 0;
                    for ir in (1..=kkbeta).rev() {
                        if (*qrl.get([ir, l])? - *ar(&upf.qfunc)?.get([ir, ijv])?).abs() > 1.0e-6 {
                            last = ir;
                            break;
                        }
                    }
                    let irinner = add(last, 1)?;
                    let r = *ar(&upf.r)?.get([irinner])?;
                    am(&mut upf.rinner)?.set([l], r)?;
                    a.fill(0.0);
                    b.fill(0.0);
                    for i in 1..=nqf {
                        let exponent_i = add(add(sub(mul(2, i)?, 2)?, l)?, 1)?;
                        for ir in 1..=irinner {
                            let v = *b.get([i])?
                                + ar(&upf.r)?.get([ir])?.powi(exponent_i) * qrl.get([ir, l])?;
                            b.set([i], v)?
                        }
                        for j in i..=nqf {
                            let exponent_j = add(add(sub(mul(2, j)?, 2)?, l)?, 1)?;
                            for ir in 1..=irinner {
                                let v = *a.get([i, j])?
                                    + ar(&upf.r)?.get([ir])?.powi(exponent_i)
                                        * ar(&upf.r)?.get([ir])?.powi(exponent_j);
                                a.set([i, j], v)?
                            }
                            if j > i {
                                let v = *a.get([i, j])?;
                                a.set([j, i], v)?
                            }
                        }
                    }
                    invmat(nqf, &a, &mut ainv)?;
                    for i in 1..=nqf {
                        let mut sum = 0.0;
                        for j in 1..=nqf {
                            sum += ainv.get([i, j])? * b.get([j])?
                        }
                        am(&mut upf.qfcoef)?.set([i, l, iv, jv], sum)?;
                        if iv != jv {
                            am(&mut upf.qfcoef)?.set([i, l, jv, iv], sum)?
                        }
                    }
                }
            }
        }
        self.ierr = Some(0);
        Ok(0)
    }

    // NaNs must pass the original ordered comparisons.
    #[allow(clippy::manual_range_contains)]
    #[allow(
        unused_variables,
        reason = "Retain original unused source declaration spelling"
    )]
    pub fn readrrkj(&mut self, upf: &mut pseudo_upf) -> Result<i32, UsppError> {
        // Unlike readvan, the original deliberately does not call reset_upf.
        self.ierr = Some(1);
        let (mut titleps, mut pseudotype) = (None::<FChar<75>>, None::<i32>);
        if read!(self,Some(b"(a75)".as_slice());titleps) > 0 {
            return Ok(self.rrkj_error());
        }
        upf.psd = Some(FChar::from_bytes(
            &need(titleps, "titleps")?.as_bytes()[6..8],
        ));
        if read!(self,Some(b"(i5)".as_slice());pseudotype) > 0 {
            return Ok(self.rrkj_error());
        }
        let pseudotype = need(pseudotype, "pseudotype")?;
        upf.tvanp = Some(pseudotype == 3);
        upf.is_multiproj = Some(pseudotype == 2);
        upf.is_gth = Some(false);
        upf.has_so = Some(false);
        upf.tpawp = Some(false);
        upf.tcoulombp = Some(false);
        upf.q_with_l = Some(false);
        upf.has_wfc = Some(false);
        upf.has_gipaw = Some(false);
        upf.with_metagga_info = Some(false);
        upf.generated = Some(FChar::from_bytes(if pseudotype == 3 {
            b"RRKJ3 Ultrasoft PP, generated by Andrea Dal Corso code".as_slice()
        } else {
            b"RRKJ3 norm-conserving PP, generated by Andrea Dal Corso code".as_slice()
        }));
        let (mut rel, mut iexch, mut icorr, mut igcx, mut igcc) = (
            None::<bool>,
            None::<i32>,
            None::<i32>,
            None::<i32>,
            None::<i32>,
        );
        if read!(self,Some(b"(2l5)".as_slice());rel,upf.nlcc) > 0 {
            return Ok(self.rrkj_error());
        }
        if read!(self,Some(b"(4i5)".as_slice());iexch,icorr,igcx,igcc) > 0 {
            return Ok(self.rrkj_error());
        }
        let dft = write_internal(
            &Format::parse(b"('INDEX:',6i2)")?,
            &[
                integer(iexch),
                integer(icorr),
                integer(igcx),
                integer(igcc),
                integer(Some(0)),
                integer(Some(0)),
            ],
            25,
        )?;
        upf.dft = Some(FChar::from_bytes(&dft));
        let (mut etotps, mut lmax, mut rdum) = (None::<f64>, None::<i32>, None::<f64>);
        let ios = read!(self,Some(b"(2e17.11,i5)".as_slice());upf.zp,etotps,lmax);
        if ios != 0 {
            return Err(UsppError::UntrappedRead {
                routine: "readrrkj",
                iostat: ios,
            });
        }
        let zp = need(upf.zp, "zp")?;
        if zp < 1.0 || zp > 100.0 {
            return Ok(self.message("readrrkj: wrong potential read"));
        }
        if read!(self,Some(b"(4e17.11,i5)".as_slice());upf.xmin,rdum,upf.zmesh,upf.dx,upf.mesh) > 0
        {
            return Ok(self.rrkj_error());
        }
        let mesh = need(upf.mesh, "mesh")?;
        if mesh < 0 {
            return Ok(self.message("readrrkj: wrong number of grid points"));
        }
        if read!(self,Some(b"(2i5)".as_slice());upf.nwfc,upf.nbeta) > 0 {
            return Ok(self.rrkj_error());
        }
        let nbeta = need(upf.nbeta, "nbeta")?;
        if nbeta < 0 {
            return Ok(self.message("readrrkj: wrong nbeta"));
        }
        let nwfc = need(upf.nwfc, "nwfc")?;
        if nwfc < 0 {
            return Ok(self.message("readrrkj: wrong nchi"));
        }
        for _ in 0..2 {
            let mut values = vec![real(rdum); extent(nwfc)];
            let ios = read_values(&mut self.file, Some(b"(1p4e19.11)"), &mut values)?;
            for v in values {
                rdum = take_real(v)
            }
            if ios > 0 {
                return Ok(self.rrkj_error());
            }
        }
        alloc(&mut upf.oc, [extent(nwfc)], "oc")?;
        alloc(&mut upf.lchi, [extent(nwfc)], "lchi")?;
        alloc(&mut upf.nchi, [extent(nwfc)], "nchi")?;
        alloc(&mut upf.lll, [extent(nbeta)], "lll")?;
        let (mut adum, mut ndum) = (None::<FChar<2>>, None);
        for nb in 1..=nwfc {
            let ios = read!(self,Some(b"(a2,2i3,f6.2)".as_slice());
                adum, ndum, item(am(&mut upf.lchi)?, [nb])?, item(am(&mut upf.oc)?, [nb])?);
            if ios > 0 {
                return Ok(self.rrkj_error());
            }
            if nb <= nbeta {
                put(am(&mut upf.lll)?, [nb], opt(ar(&upf.lchi)?, [nb])?)?
            }
            put(am(&mut upf.nchi)?, [nb], ndum)?;
            if *ar(&upf.oc)?.get([nb])? <= 0.0 {
                am(&mut upf.oc)?.set([nb], -1.0)?
            }
        }
        alloc(&mut upf.kbeta, [extent(nbeta)], "kbeta")?;
        alloc(&mut upf.dion, [extent(nbeta), extent(nbeta)], "dion")?;
        alloc(&mut upf.qqq, [extent(nbeta), extent(nbeta)], "qqq")?;
        alloc(&mut upf.beta, [extent(mesh), extent(nbeta)], "beta")?;
        alloc(&mut upf.qfunc, [extent(mesh), pairs(nbeta)?], "qfunc")?;
        upf.kkbeta = Some(0);
        for nb in 1..=nbeta {
            let ios = read!(self,Some(b"(i6)".as_slice());item(am(&mut upf.kbeta)?, [nb])?);
            if ios > 0 {
                return Ok(self.rrkj_error());
            }
            let kb = *ar(&upf.kbeta)?.get([nb])?;
            upf.kkbeta = Some(need(upf.kkbeta, "kkbeta")?.max(kb));
            if self.read_reals(
                Some(b"(1p4e19.11)"),
                am(&mut upf.beta)?,
                &(1..=kb).map(|ir| [ir, nb]).collect::<Vec<_>>(),
            )? > 0
            {
                return Ok(self.rrkj_error());
            }
            for ir in add(kb, 1)?..=mesh {
                am(&mut upf.beta)?.set([ir, nb], 0.0)?
            }
            for mb in 1..=nb {
                let ijv = storage::pair_index(mb, nb)?;
                if self.read_reals(Some(b"(1p4e19.11)"), am(&mut upf.dion)?, &[[nb, mb]])? > 0 {
                    return Ok(self.rrkj_error());
                }
                if pseudotype == 3 {
                    if self.read_reals(Some(b"(1p4e19.11)"), am(&mut upf.qqq)?, &[[nb, mb]])? > 0 {
                        return Ok(self.rrkj_error());
                    }
                    if self.read_reals(
                        Some(b"(1p4e19.11)"),
                        am(&mut upf.qfunc)?,
                        &(1..=mesh).map(|ir| [ir, ijv]).collect::<Vec<_>>(),
                    )? > 0
                    {
                        return Ok(self.rrkj_error());
                    }
                } else {
                    am(&mut upf.qqq)?.set([nb, mb], 0.0)?;
                    for ir in 1..=mesh {
                        am(&mut upf.qfunc)?.set([ir, ijv], 0.0)?
                    }
                }
                if mb != nb {
                    let d = opt(ar(&upf.dion)?, [nb, mb])?;
                    put(am(&mut upf.dion)?, [mb, nb], d)?;
                    let q = opt(ar(&upf.qqq)?, [nb, mb])?;
                    put(am(&mut upf.qqq)?, [mb, nb], q)?
                }
            }
        }
        alloc(&mut upf.vloc, [extent(mesh)], "vloc")?;
        let mut values = vec![real(rdum)];
        values.extend((1..=mesh).map(|_| real(None)));
        let ios = read_values(&mut self.file, Some(b"(1p4e19.11)"), &mut values)?;
        let mut values = values.into_iter();
        let rdum = take_real(values.next().unwrap());
        for ir in 1..=mesh {
            put(am(&mut upf.vloc)?, [ir], take_real(values.next().unwrap()))?
        }
        if ios > 0 {
            return Ok(self.rrkj_error());
        }
        alloc(&mut upf.rho_at, [extent(mesh)], "rho_at")?;
        if self.read_reals(
            Some(b"(1p4e19.11)"),
            am(&mut upf.rho_at)?,
            &(1..=mesh).map(|i| [i]).collect::<Vec<_>>(),
        )? > 0
        {
            return Ok(self.rrkj_error());
        }
        if need(upf.nlcc, "nlcc")? {
            alloc(&mut upf.rho_atc, [extent(mesh)], "rho_atc")?;
            if self.read_reals(
                Some(b"(1p4e19.11)"),
                am(&mut upf.rho_atc)?,
                &(1..=mesh).map(|i| [i]).collect::<Vec<_>>(),
            )? > 0
            {
                return Ok(self.rrkj_error());
            }
        }
        alloc(&mut upf.chi, [extent(mesh), extent(nwfc)], "chi")?;
        let indices = (1..=nwfc)
            .flat_map(|nb| (1..=mesh).map(move |ir| [ir, nb]))
            .collect::<Vec<_>>();
        if self.read_reals(Some(b"(1p4e19.11)"), am(&mut upf.chi)?, &indices)? > 0 {
            return Ok(self.rrkj_error());
        }
        upf.nqf = Some(0);
        let nqlc = add(mul(2, need(lmax, "lmax")?)?, 1)?;
        upf.nqlc = Some(nqlc);
        if !(0..=lqmax).contains(&nqlc) {
            return Ok(self.message("readrrkj: wrong nqlc"));
        }
        alloc(&mut upf.rinner, [extent(nqlc)], "rinner")?;
        am(&mut upf.rinner)?.fill(0.0);
        alloc(&mut upf.r, [extent(mesh)], "r")?;
        alloc(&mut upf.rab, [extent(mesh)], "rab")?;
        for ir in 1..=mesh {
            let x = need(upf.xmin, "xmin")? + f64::from(ir - 1) * need(upf.dx, "dx")?;
            let r = x.exp() / need(upf.zmesh, "zmesh")?;
            am(&mut upf.r)?.set([ir], r)?;
            am(&mut upf.rab)?.set([ir], need(upf.dx, "dx")? * r)?
        }
        if need(upf.nlcc, "nlcc")? {
            for ir in 1..=mesh {
                let v = *ar(&upf.rho_atc)?.get([ir])? / fpi / ar(&upf.r)?.get([ir])?.powi(2);
                am(&mut upf.rho_atc)?.set([ir], v)?
            }
        }
        dummy_fields(upf, nwfc, nbeta)?;
        alloc(&mut upf.qfcoef, [1, 1, 1, 1], "qfcoef")?;
        am(&mut upf.qfcoef)?.set([1, 1, 1, 1], 0.0)?;
        self.ierr = Some(0);
        Ok(0)
    }
}

fn dummy_fields(upf: &mut pseudo_upf, nwfc: i32, nbeta: i32) -> Result<(), UsppError> {
    alloc(&mut upf.els, [extent(nwfc)], "els")?;
    alloc(&mut upf.epseu, [extent(nwfc)], "epseu")?;
    am(&mut upf.els)?.fill(FChar::from_bytes(b"nX"));
    am(&mut upf.epseu)?.fill(0.0);
    alloc(&mut upf.rcut_chi, [extent(nwfc)], "rcut_chi")?;
    alloc(&mut upf.rcutus_chi, [extent(nwfc)], "rcutus_chi")?;
    am(&mut upf.rcut_chi)?.fill(0.0);
    am(&mut upf.rcutus_chi)?.fill(0.0);
    alloc(&mut upf.els_beta, [extent(nbeta)], "els_beta")?;
    am(&mut upf.els_beta)?.fill(FChar::from_bytes(b"nX"));
    alloc(&mut upf.rcut, [extent(nbeta)], "rcut")?;
    alloc(&mut upf.rcutus, [extent(nbeta)], "rcutus")?;
    am(&mut upf.rcut)?.fill(0.0);
    am(&mut upf.rcutus)?.fill(0.0);
    Ok(())
}

/// Source-private helper is public for direct mask/bounds tests. The original
/// module remains unmodified in the process oracle and reaches it via readvan.
pub fn herman_skillman_grid(
    mesh: i32,
    z: f64,
    r: &mut FArray<f64, 1>,
    rab: &mut FArray<f64, 1>,
) -> Result<(), UsppError> {
    let count = extent(mesh);
    for size in [r.len(), rab.len()] {
        if size < count {
            return Err(ArrayError::LinearIndexOutOfBounds {
                index: count - 1,
                size,
            }
            .into());
        }
    }
    let pi = 4.0 * 1.0_f64.atan();
    let nblock = mesh / 40;
    let mut i = 1_i32;
    if count == 0 {
        return Err(ArrayError::LinearIndexOutOfBounds { index: 0, size: 0 }.into());
    }
    r.set_linear(0, 0.0)?;
    let mut deltax = 0.0025 * 0.5 * (3.0 * pi / 4.0).powf(2.0 / 3.0) / z.powf(1.0 / 3.0);
    for _ in 1..=nblock {
        for _ in 1..=40 {
            i = add(i, 1)?;
            let offset = extent(i - 1);
            if offset >= count {
                return Err(ArrayError::LinearIndexOutOfBounds {
                    index: offset,
                    size: count,
                }
                .into());
            }
            let previous = offset - 1;
            let defined = r.defined()[previous];
            if !defined {
                return Err(ArrayError::UndefinedElement { offset: previous }.into());
            }
            let v = r.data()[previous] + deltax;
            r.set_linear(offset, v)?;
            rab.set_linear(offset, deltax)?
        }
        deltax += deltax
    }
    Ok(())
}

/// Exchange-correlation table, including the original stdout on UNKNOWN.
pub fn dftname_qe(exfact: i32) -> (FChar<25>, Vec<u8>) {
    let dft: &[u8] = match exfact {
        0 => b"PZ",
        1 => b"BLYP",
        2 => b"B88",
        -5 | 3 => b"BP",
        -6 | 4 => b"PW91",
        5 => b"PBE",
        -1 => b"WIG",
        -2 => b"HL",
        -3 => b"GL",
        6 => b"TPSS",
        _ => b"UNKNOWN",
    };
    (
        FChar::from_bytes(dft),
        if dft == b"UNKNOWN" {
            b"dftname_qe: unknown DFT name\n".to_vec()
        } else {
            Vec::new()
        },
    )
}
