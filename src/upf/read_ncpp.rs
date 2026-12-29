//! Complete direct port of QE 7.6 `upflib/read_ncpp.f90`.
//! Copyright (C) 2001-2007 Quantum ESPRESSO group; GPL-2.0-or-later.
//!
//! Original IERR/WRITE records are kept separate from safe precondition errors.
//! In particular beta suffixes and zero-projector dummy arrays are not defined.
//! This file implements original external `read_ncpp` and `bachel`; it does
//! not declare an upstream module. `ReadNcpp` and checked record/array helpers
//! are Rust additions; source unit and OUTs retain context/result adaptation.
use super::pseudo_types::{pseudo_upf, reset_upf};
use super::quadrature::{QuadratureError, simpson};
use super::storage::{
    add, allocate, allocated, allocated_mut, linear, mul, need, opt, optional_linear, put, read,
    read_real_list,
};
use crate::fortran::extent;
use crate::fortran::list_read::{ListValue, RecordFile};
use crate::fortran::{ArrayError, FArray, FChar};
use crate::upf::upf_const::pi;
use std::fmt;

const lmaxx: i32 = 4;
#[derive(Debug)]
pub enum NcppError {
    Array(ArrayError),
    Quadrature(QuadratureError),
    UndefinedField(&'static str),
    AlreadyAllocated(&'static str),
    IntegerOverflow,
}
impl fmt::Display for NcppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Old NC reader: {self:?}")
    }
}
impl std::error::Error for NcppError {}
impl From<QuadratureError> for NcppError {
    fn from(value: QuadratureError) -> Self {
        Self::Quadrature(value)
    }
}
#[derive(Clone, Debug)]
pub struct ReadNcpp {
    pub file: RecordFile,
    /// Original WRITE records, excluding each trailing record newline.
    pub messages: Vec<Vec<u8>>,
}
impl ReadNcpp {
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            file: RecordFile::from_bytes(bytes),
            messages: Vec::new(),
        }
    }
    fn message(&mut self, text: &str) -> i32 {
        self.messages
            .push(format!("     read_ncpp: {text}").into_bytes());
        1
    }
    fn wrong_file(&mut self) -> i32 {
        self.message("PP file is empty or wrong")
    }
    fn read_real_array<const R: usize>(
        &mut self,
        a: &mut FArray<f64, R>,
        indices: &[[i32; R]],
    ) -> Result<i32, NcppError> {
        read_real_list(&mut self.file, a, indices).map_err(Into::into)
    }
    // A formatted empty I/O list discards one record. The GNU IOSTAT value
    // after ENDFILE is supplied by the same record model as list-directed IO.
    fn discard_record(&mut self) -> i32 {
        self.file.read_raw_result().0
    }

    pub fn read_ncpp(&mut self, upf: &mut pseudo_upf) -> Result<i32, NcppError> {
        reset_upf(upf);
        let ios = read!(self;upf.dft);
        if ios != 0 {
            return Ok(self.wrong_file());
        }
        if need(upf.dft, "dft")?.as_bytes()[..2] == *b"**" {
            upf.dft = Some(FChar::from_bytes(b"PZ"));
        }
        let (mut lmax, mut nlc, mut nnl, mut lloc, mut bhstype) = (None, None, None, None, None);
        if read!(self;upf.psd,upf.zp,lmax,nlc,nnl,upf.nlcc,lloc,bhstype) > 0 {
            return Ok(self.wrong_file());
        }
        let (nlc, nnl) = (need(nlc, "nlc")?, need(nnl, "nnl")?);
        if nlc > 2 || nnl > 3 || mul(nlc, nnl)? < 0 {
            return Ok(self.message("Wrong nlc and/or nnl"));
        }
        let zp = need(upf.zp, "zp")?;
        if zp <= 0.0 || zp > 100.0 {
            return Ok(self.message("Wrong zp"));
        }
        let numeric = nlc <= 0 && nnl <= 0;
        let lmax = need(lmax, "lmax")?;
        let mut lloc = need(lloc, "lloc")?;
        if lloc == -1000 {
            lloc = lmax;
        }
        if lloc < 0
            || lmax < 0
            || (!numeric && (lloc > add(lmax, 1)?.min(lmaxx + 1) || lmax > lmaxx.max(lloc)))
            || (numeric && (lloc > lmax || lmax > lmaxx))
        {
            return Ok(self.message("Wrong lmax and/or lloc"));
        }
        let mut alpc: [Option<f64>; 2] = [None; 2];
        let mut cc: [Option<f64>; 2] = [None; 2];
        let mut alps = FArray::uninitialized([3, 4, 1], [1, 0, 1])?;
        let mut aps = FArray::uninitialized([6, 4, 1], [1, 0, 1])?;
        let (mut a_nlcc, mut b_nlcc, mut alpha_nlcc): (Option<f64>, Option<f64>, Option<f64>) =
            (None, None, None);
        if !numeric {
            let (mut a1, mut a2, mut c1, mut c2) = (alpc[0], alpc[1], cc[0], cc[1]);
            let ios = read!(self;a1,a2,c1,c2);
            alpc = [a1, a2];
            cc = [c1, c2];
            if ios > 0 {
                return Ok(self.wrong_file());
            }
            if (need(cc[0], "cc(1)")? + need(cc[1], "cc(2)")? - 1.0).abs() > 1.0e-6 {
                return Ok(self.message("Wrong PP coefficients"));
            }
            for l in 0..=lmax {
                let mut values = Vec::new();
                for i in 1..=3 {
                    values.push(ListValue::Real(opt(&alps, [i, l, 1])?));
                }
                for i in 1..=6 {
                    values.push(ListValue::Real(opt(&aps, [i, l, 1])?));
                }
                let ios = self.file.read_values(&mut values).iostat;
                for (i, value) in values.into_iter().enumerate() {
                    if let ListValue::Real(v) = value {
                        let (a, k) = if i < 3 {
                            (&mut alps, i + 1)
                        } else {
                            (&mut aps, i - 2)
                        };
                        put(a, [k as i32, l, 1], v)?;
                    }
                }
                if ios > 0 {
                    return Ok(self.wrong_file());
                }
            }
            if need(upf.nlcc, "nlcc")? {
                if read!(self;a_nlcc,b_nlcc,alpha_nlcc) > 0 {
                    return Ok(self.wrong_file());
                }
                if need(alpha_nlcc, "alpha_nlcc")? <= 0.0 {
                    return Ok(self.message("wrong alpha_nlcc"));
                }
            }
        }
        if read!(self;upf.zmesh,upf.xmin,upf.dx,upf.mesh,upf.nwfc) > 0 {
            return Ok(self.wrong_file());
        }
        let mesh = need(upf.mesh, "mesh")?;
        if mesh <= 0 {
            return Ok(self.message("wrong number of mesh points"));
        }
        let nwfc = need(upf.nwfc, "nwfc")?;
        if nwfc < 0 || (nwfc < lmax && lloc == lmax) || (nwfc < add(lmax, 1)? && lloc != lmax) {
            return Ok(self.message("wrong number of wavefunctions"));
        }
        allocate(&mut upf.chi, [extent(mesh), extent(nwfc)], [1, 1], "chi")?;
        allocate(&mut upf.rho_atc, [extent(mesh)], [1], "rho_atc")?;
        allocated_mut(&mut upf.rho_atc)?.fill(0.0);
        allocate(&mut upf.lchi, [extent(nwfc)], [1], "lchi")?;
        allocate(&mut upf.oc, [extent(nwfc)], [1], "oc")?;
        let mut vnl = FArray::uninitialized([extent(mesh), extent(add(lmax, 1)?)], [1, 0])?;
        if numeric {
            for l in 0..=lmax {
                if self.discard_record() > 0 {
                    return Ok(self.wrong_file());
                }
                if self
                    .read_real_array(&mut vnl, &(1..=mesh).map(|i| [i, l]).collect::<Vec<_>>())?
                    > 0
                {
                    return Ok(self.wrong_file());
                }
            }
            if need(upf.nlcc, "nlcc")?
                && self.read_real_array(
                    allocated_mut(&mut upf.rho_atc)?,
                    &(1..=mesh).map(|i| [i]).collect::<Vec<_>>(),
                )? > 0
            {
                return Ok(self.wrong_file());
            }
        }
        for nb in 1..=nwfc {
            if self.discard_record() > 0 {
                return Ok(self.wrong_file());
            }
            let mut lchi = optional_linear(allocated(&upf.lchi)?, extent(nb - 1))?;
            let mut oc = optional_linear(allocated(&upf.oc)?, extent(nb - 1))?;
            let ios = read!(self;lchi,oc);
            put(allocated_mut(&mut upf.lchi)?, [nb], lchi)?;
            put(allocated_mut(&mut upf.oc)?, [nb], oc)?;
            if ios > 0 {
                return Ok(self.wrong_file());
            }
            let lchi = need(lchi, "lchi")?;
            if nb <= lmax && add(lchi, 1)? != nb {
                return Ok(self.message("wrong order of wavefunctions"));
            }
            if !(0..=lmaxx).contains(&lchi) {
                return Ok(self.message("wrong lchi"));
            }
            let oc = need(oc, "oc")?;
            if oc < 0.0 || oc > 2.0 * f64::from(add(mul(2, lchi)?, 1)?) {
                return Ok(self.message("wrong oc"));
            }
            if self.read_real_array(
                allocated_mut(&mut upf.chi)?,
                &(1..=mesh).map(|ir| [ir, nb]).collect::<Vec<_>>(),
            )? > 0
            {
                return Ok(self.wrong_file());
            }
        }
        // Original sets IERR=0 before all following postprocessing.
        upf.generated = Some(FChar::from_bytes(if numeric {
            b"Generated by old ld1 code (numerical format)"
        } else {
            b"From published tables, or generated by old fitcar code (analytical format)"
        }));
        let mut actual_beta = 0;
        for l in 0..=lmax {
            if l != lloc {
                actual_beta = add(actual_beta, 1)?;
            }
        }
        upf.nbeta = Some(actual_beta);
        let nbeta = actual_beta.max(1);
        allocate(&mut upf.lll, [extent(nbeta)], [1], "lll")?;
        let mut nb = 0;
        for l in 0..=lmax {
            if l != lloc {
                nb += 1;
                allocated_mut(&mut upf.lll)?.set([nb], l)?;
            }
        }
        allocate(&mut upf.r, [extent(mesh)], [1], "r")?;
        allocate(&mut upf.rab, [extent(mesh)], [1], "rab")?;
        for ir in 1..=mesh {
            let x = need(upf.xmin, "xmin")? + f64::from(ir - 1) * need(upf.dx, "dx")?;
            let r = x.exp() / need(upf.zmesh, "zmesh")?;
            allocated_mut(&mut upf.r)?.set([ir], r)?;
            allocated_mut(&mut upf.rab)?.set([ir], need(upf.dx, "dx")? * r)?;
        }
        let mut kkbeta = mesh;
        for ir in 1..=mesh {
            if *allocated(&upf.r)?.get([ir])? > 10.0 {
                kkbeta = ir;
                break;
            }
        }
        kkbeta = add(mul(2, add(kkbeta, 1)? / 2)?, -1)?;
        upf.kkbeta = Some(kkbeta);
        allocate(&mut upf.kbeta, [extent(nbeta)], [1], "kbeta")?;
        allocated_mut(&mut upf.kbeta)?.fill(kkbeta);
        allocate(&mut upf.vloc, [extent(mesh)], [1], "vloc")?;
        allocated_mut(&mut upf.vloc)?.fill(0.0);
        if !numeric {
            if nlc == 2 && nnl == 3 && need(bhstype, "bhstype")? {
                bachel(1, &FArray::from_vec([1], [1], vec![lmax])?, &alps, &mut aps)?;
            }
            for i in 0..extent(nlc) {
                for ir in 1..=kkbeta {
                    let r = *allocated(&upf.r)?.get([ir])?;
                    let v = *allocated(&upf.vloc)?.get([ir])?
                        - zp * 2.0
                            * need(cc[i], "cc")?
                            * crate::math::erf(need(alpc[i], "alpc")?.sqrt() * r)
                            / r;
                    allocated_mut(&mut upf.vloc)?.set([ir], v)?;
                }
            }
            for l in 0..=lmax {
                for ir in 1..=mesh {
                    vnl.set([ir, l], *allocated(&upf.vloc)?.get([ir])?)?;
                }
                for i in 1..=nnl {
                    for ir in 1..=mesh {
                        let r = *allocated(&upf.r)?.get([ir])?;
                        let value = *vnl.get([ir, l])?
                            + 2.0
                                * (*aps.get([i, l, 1])? + *aps.get([i + 3, l, 1])? * (r * r))
                                * (-(r * r) * *alps.get([i, l, 1])?).exp();
                        vnl.set([ir, l], value)?;
                    }
                }
            }
            if need(upf.nlcc, "nlcc")? {
                for ir in 1..=mesh {
                    let r = *allocated(&upf.r)?.get([ir])?;
                    allocated_mut(&mut upf.rho_atc)?.set(
                        [ir],
                        (need(a_nlcc, "a_nlcc")? + need(b_nlcc, "b_nlcc")? * (r * r))
                            * (-(r * r) * need(alpha_nlcc, "alpha_nlcc")?).exp(),
                    )?;
                }
            }
        }
        if lloc <= lmax {
            for ir in 1..=mesh {
                allocated_mut(&mut upf.vloc)?.set([ir], *vnl.get([ir, lloc])?)?;
            }
        }
        for l in 0..=lmax {
            if l != lloc {
                for ir in 1..=mesh {
                    vnl.set(
                        [ir, l],
                        *vnl.get([ir, l])? - *allocated(&upf.vloc)?.get([ir])?,
                    )?;
                }
            }
        }
        allocate(&mut upf.rho_at, [extent(mesh)], [1], "rho_at")?;
        allocated_mut(&mut upf.rho_at)?.fill(0.0);
        for nb in 1..=nwfc {
            let oc = *allocated(&upf.oc)?.get([nb])?;
            if oc > 0.0 {
                for ir in 1..=mesh {
                    let chi = *allocated(&upf.chi)?.get([ir, nb])?;
                    let value = *allocated(&upf.rho_at)?.get([ir])? + oc * (chi * chi);
                    allocated_mut(&mut upf.rho_at)?.set([ir], value)?;
                }
            }
        }
        allocate(&mut upf.beta, [extent(mesh), extent(nbeta)], [1, 1], "beta")?;
        allocate(
            &mut upf.dion,
            [extent(nbeta), extent(nbeta)],
            [1, 1],
            "dion",
        )?;
        allocated_mut(&mut upf.dion)?.fill(0.0);
        let mut nb = 0;
        for l in 0..=lmax {
            if l != lloc {
                nb += 1;
                let mut work = Vec::with_capacity(extent(kkbeta));
                let mut rab = Vec::with_capacity(extent(kkbeta));
                for ir in 1..=kkbeta {
                    let chi = *allocated(&upf.chi)?.get([ir, l + 1])?;
                    let value = (chi * chi) * *vnl.get([ir, l])?;
                    allocated_mut(&mut upf.beta)?.set([ir, nb], value)?;
                    work.push(value);
                    rab.push(*allocated(&upf.rab)?.get([ir])?);
                }
                let vll = simpson(kkbeta, &work, &rab)?;
                allocated_mut(&mut upf.dion)?.set([nb, nb], 1.0 / vll)?;
                for ir in 1..=kkbeta {
                    allocated_mut(&mut upf.beta)?.set(
                        [ir, nb],
                        *vnl.get([ir, l])? * *allocated(&upf.chi)?.get([ir, l + 1])?,
                    )?;
                }
                allocated_mut(&mut upf.lll)?.set([nb], l)?;
            }
        }
        allocate(&mut upf.els, [extent(nwfc)], [1], "els")?;
        allocate(&mut upf.nchi, [extent(nwfc)], [1], "nchi")?;
        allocate(&mut upf.epseu, [extent(nwfc)], [1], "epseu")?;
        allocated_mut(&mut upf.els)?.fill(FChar::from_bytes(b"nX"));
        allocated_mut(&mut upf.nchi)?.fill(0);
        allocated_mut(&mut upf.epseu)?.fill(0.0);
        allocate(&mut upf.rcut_chi, [extent(nwfc)], [1], "rcut_chi")?;
        allocate(&mut upf.rcutus_chi, [extent(nwfc)], [1], "rcutus_chi")?;
        allocated_mut(&mut upf.rcut_chi)?.fill(0.0);
        allocated_mut(&mut upf.rcutus_chi)?.fill(0.0);
        allocate(&mut upf.els_beta, [extent(nbeta)], [1], "els_beta")?;
        allocated_mut(&mut upf.els_beta)?.fill(FChar::from_bytes(b"nX"));
        allocate(&mut upf.rcut, [extent(nbeta)], [1], "rcut")?;
        allocate(&mut upf.rcutus, [extent(nbeta)], [1], "rcutus")?;
        allocated_mut(&mut upf.rcut)?.fill(0.0);
        allocated_mut(&mut upf.rcutus)?.fill(0.0);
        Ok(0)
    }
}

/// Original Bachelet conversion; all dummy lower bounds are explicit-shape
/// bounds and therefore rebase the supplied storage sequence.
pub fn bachel(
    npseu: i32,
    lmax: &FArray<i32, 1>,
    alps: &FArray<f64, 3>,
    aps: &mut FArray<f64, 3>,
) -> Result<(), NcppError> {
    for np in 0..extent(npseu) {
        let lmx = linear(lmax, np)?;
        for l in 0..=lmx {
            if l > 3 {
                return Err(ArrayError::IndexOutOfBounds {
                    axis: 1,
                    index: l,
                    lower: 0,
                    extent: 4,
                }
                .into());
            }
            let mut s = FArray::uninitialized([6, 6], [1, 1])?;
            for k in 1..=6 {
                let ka = (k - 1) % 3 + 1;
                let alpl = linear(alps, np * 12 + extent(l) * 3 + extent(ka - 1))?;
                for i in 1..=k {
                    let ia = (i - 1) % 3 + 1;
                    let alpi = linear(alps, np * 12 + extent(l) * 3 + extent(ia - 1))?;
                    let ail = alpi + alpl;
                    s.set([i, k], (pi / ail).sqrt() / 4.0 / ail)?;
                    let nik = (k - 1) / 3 + (i - 1) / 3 + 1;
                    for j in 2..=nik {
                        s.set([i, k], *s.get([i, k])? / 2.0 / ail * f64::from(2 * j - 1))?;
                    }
                }
            }
            for i in 1..=6 {
                for j in i..=6 {
                    for k in 1..i {
                        s.set([i, j], *s.get([i, j])? - *s.get([k, i])? * *s.get([k, j])?)?;
                    }
                    s.set(
                        [i, j],
                        if i == j {
                            s.get([i, i])?.sqrt()
                        } else {
                            *s.get([i, j])? / *s.get([i, i])?
                        },
                    )?;
                }
            }
            let base = np * 24 + extent(l) * 6;
            aps.set_linear(base + 5, -linear(aps, base + 5)? / *s.get([6, 6])?)?;
            for i in (1..=5).rev() {
                let offset = base + extent(i - 1);
                aps.set_linear(offset, -linear(aps, offset)?)?;
                for k in i + 1..=6 {
                    aps.set_linear(
                        offset,
                        linear(aps, offset)?
                            - linear(aps, base + extent(k - 1))? * *s.get([i, k])?,
                    )?;
                }
                aps.set_linear(offset, linear(aps, offset)? / *s.get([i, i])?)?;
            }
        }
    }
    Ok(())
}
