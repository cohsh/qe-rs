//! Complete port of QE 7.6 `upflib/upf_to_internal.f90`.
//! Copyright (C) 2004-2007 Quantum ESPRESSO group; GPL-2.0-or-later.
//!
//! Original undefined scalars, pointer associations and INTENT(OUT) suffixes
//! remain undefined. Safe calling errors do not manufacture QE output values.
//! Internal errors, pointer/definedness helpers and GNU observation records are
//! Rust additions; the original procedures/dummies retain their declaration names.

use super::pseudo_types::pseudo_upf;
use super::radial_grids::{RadialError, allocate_radial_grid, radial_grid_type};
use super::storage::{self, linear};
use crate::fortran::extent;
use crate::fortran::{ArrayError, FArray, PointerError};
use std::fmt;

#[derive(Debug)]
pub enum InternalError {
    Array(ArrayError),
    Pointer(PointerError),
    Radial(RadialError),
    UndefinedField(&'static str),
    IntegerOverflow,
    UndefinedIlLast { nb: i32, mb: i32, l: i32 },
}
impl fmt::Display for InternalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UPF internal conversion: {self:?}")
    }
}
impl std::error::Error for InternalError {}
crate::diagnostics::wrap_errors!(
    InternalError,
    Array(ArrayError),
    Pointer(PointerError),
    Radial(RadialError)
);
pub(crate) fn need<T>(value: Option<T>, name: &'static str) -> Result<T, InternalError> {
    storage::need(value, name).map_err(|error| InternalError::UndefinedField(error.0))
}

pub(crate) fn array<'a, T, const R: usize>(
    slot: &'a Option<FArray<T, R>>,
    name: &'static str,
) -> Result<&'a FArray<T, R>, InternalError> {
    need(slot.as_ref(), name)
}

impl From<storage::IntegerOverflow> for InternalError {
    fn from(_: storage::IntegerOverflow) -> Self {
        Self::IntegerOverflow
    }
}

pub(crate) fn plus(a: i32, b: i32) -> Result<i32, InternalError> {
    storage::add(a, b).map_err(Into::into)
}

pub(crate) fn times(a: i32, b: i32) -> Result<i32, InternalError> {
    storage::mul(a, b).map_err(Into::into)
}

/// OUT entry invalidates the old associations without deallocating their targets.
/// `rmax` is deliberately not assigned by the original procedure.
pub fn add_upf_grid(upf: &pseudo_upf, grid: &mut radial_grid_type) -> Result<(), InternalError> {
    grid.mesh = None;
    grid.xmin = None;
    grid.rmax = None;
    grid.zmesh = None;
    grid.dx = None;
    grid.r.undefine();
    grid.r2.undefine();
    grid.rab.undefine();
    grid.sqr.undefine();
    grid.rm1.undefine();
    grid.rm2.undefine();
    grid.rm3.undefine();
    let mesh = need(upf.mesh, "mesh")?;
    allocate_radial_grid(grid, mesh)?;
    grid.dx = upf.dx;
    grid.xmin = upf.xmin;
    grid.zmesh = upf.zmesh;
    grid.mesh = Some(mesh);
    let r = array(&upf.r, "r")?;
    let rab = array(&upf.rab, "rab")?;
    for i in 1..=mesh {
        grid.r.set([i], *r.get([i])?)?;
    }
    for i in 1..=mesh {
        grid.rab.set([i], *rab.get([i])?)?;
    }
    // Whole-array expressions have the complete UPF array shape, not a prefix.
    let count = r.len();
    if grid.r2.borrow()?.len() != count {
        return Err(ArrayError::LengthMismatch {
            expected: grid.r2.borrow()?.len(),
            actual: count,
        }
        .into());
    }
    for i in 0..count {
        let value = linear(r, i)?;
        grid.r2.set_linear(i, value * value)?;
    }
    for i in 0..count {
        grid.sqr.set_linear(i, linear(r, i)?.sqrt())?;
    }
    let first = *r.get([1])?;
    let start = if first > 1.0e-16 {
        0
    } else {
        grid.rm1.set([1], 0.0)?;
        grid.rm2.set([1], 0.0)?;
        grid.rm3.set([1], 0.0)?;
        1
    };
    for i in start..count {
        grid.rm1.set_linear(i, 1.0 / linear(r, i)?)?;
    }
    for i in start..count {
        let value = linear(r, i)?;
        grid.rm2.set_linear(i, 1.0 / (value * value))?;
    }
    for i in start..count {
        let value = linear(r, i)?;
        grid.rm3.set_linear(i, 1.0 / ((value * value) * value))?;
    }
    Ok(())
}

/// Unify augmentation data without resetting the original local `ilast` between
/// angular channels or packed pairs. A first use before any assignment is an error.
pub fn set_upf_q(upf: &mut pseudo_upf) -> Result<(), InternalError> {
    set_upf_q_impl(upf, false, &mut Vec::new())
}

/// Explicit observation of GNU retaining the pre-call defined qfunc copy in
/// the unwritten OUT suffix. This is not portable Fortran-defined output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GnuRetainedSuffix {
    pub nb: i32,
    pub mb: i32,
    pub packed_pair: i32,
    pub l: i32,
    pub first: i32,
    pub last: i32,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GnuSetQReport {
    pub observations: Vec<GnuRetainedSuffix>,
}
#[derive(Debug)]
pub struct GnuSetQError {
    pub source: InternalError,
    pub observations: Vec<GnuRetainedSuffix>,
}
impl fmt::Display for GnuSetQError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GNU setQ observation: {}", self.source)
    }
}
impl std::error::Error for GnuSetQError {}
/// Strict ILAST/error handling is retained. Only a normally completed
/// polynomial call can restore values captured before INTENT(OUT) entry.
pub fn set_upf_q_gnu_reference(upf: &mut pseudo_upf) -> Result<GnuSetQReport, GnuSetQError> {
    let mut observations = Vec::new();
    match set_upf_q_impl(upf, true, &mut observations) {
        Ok(()) => Ok(GnuSetQReport { observations }),
        Err(source) => Err(GnuSetQError {
            source,
            observations,
        }),
    }
}
fn set_upf_q_impl(
    upf: &mut pseudo_upf,
    gnu_reference: bool,
    observations: &mut Vec<GnuRetainedSuffix>,
) -> Result<(), InternalError> {
    if !(need(upf.tvanp, "tvanp")? && !need(upf.q_with_l, "q_with_l")?) {
        return Ok(());
    }
    let mesh = need(upf.mesh, "mesh")?;
    let nbeta = need(upf.nbeta, "nbeta")?;
    let nqlc = need(upf.nqlc, "nqlc")?;
    let pairs = storage::pair_count(nbeta)?;
    if upf.qfuncl.is_some() {
        return Err(InternalError::UndefinedField("qfuncl already allocated"));
    }
    let mut q = FArray::uninitialized([extent(mesh), extent(pairs), extent(nqlc)], [1, 1, 0])?;
    q.fill(0.0);
    upf.qfuncl = Some(q);
    let mut ilast = None;
    for nb in 1..=nbeta {
        for mb in nb..=nbeta {
            let ijv = storage::pair_index(nb, mb)?;
            let lll = array(&upf.lll, "lll")?;
            let l1 = *lll.get([nb])?;
            let l2 = *lll.get([mb])?;
            let first = l1
                .checked_sub(l2)
                .and_then(i32::checked_abs)
                .ok_or(InternalError::IntegerOverflow)?;
            let last = plus(l1, l2)?;
            for l in (first..=last).step_by(2) {
                for ir in 1..=mesh {
                    let value = *array(&upf.qfunc, "qfunc")?.get([ir, ijv])?;
                    upf.qfuncl.as_mut().unwrap().set([ir, ijv, l], value)?;
                }
            }
            if need(upf.nqf, "nqf")? > 0 {
                for l in (first..=last).step_by(2) {
                    let angular = plus(l, 1)?;
                    let rinner = *array(&upf.rinner, "rinner")?.get([angular])?;
                    if rinner > 0.0 {
                        for ir in 1..=need(upf.kkbeta, "kkbeta")? {
                            if *array(&upf.r, "r")?.get([ir])? < rinner {
                                ilast = Some(ir);
                            }
                        }
                        let ilast = ilast.ok_or(InternalError::UndefinedIlLast { nb, mb, l })?;
                        let nqf = need(upf.nqf, "nqf")?;
                        let coefficients = array(&upf.qfcoef, "qfcoef")?;
                        let mut coeff = FArray::uninitialized([extent(nqf)], [1])?;
                        for i in 1..=nqf {
                            // The whole first-axis section is associated with
                            // the explicit-shape qfcoef(1:nqf) dummy.
                            let actual = plus(coefficients.lower_bounds()[0], i - 1)?;
                            coeff.set([i], *coefficients.get([actual, angular, nb, mb])?)?;
                        }
                        let r = array(&upf.r, "r")?;
                        let mut rho = FArray::uninitialized([extent(mesh)], [1])?;
                        let mut retained = Vec::new();
                        if gnu_reference && ilast < mesh {
                            retained
                                .try_reserve_exact(extent(mesh - ilast))
                                .map_err(|_| ArrayError::AllocationFailure)?;
                            for ir in plus(ilast, 1)?..=mesh {
                                retained
                                    .push((ir, *upf.qfuncl.as_ref().unwrap().get([ir, ijv, l])?));
                            }
                        }
                        // The whole actual column becomes undefined on OUT entry.
                        // Clear it before a possible safe error within setqfnew too.
                        for ir in 1..=mesh {
                            upf.qfuncl.as_mut().unwrap().set_undefined([ir, ijv, l])?;
                        }
                        let result = setqfnew(nqf, &coeff, ilast, r, l, 2, &mut rho);
                        for ir in 1..=mesh {
                            let offset = extent(ir - 1);
                            if rho.defined()[offset] {
                                upf.qfuncl
                                    .as_mut()
                                    .unwrap()
                                    .set([ir, ijv, l], rho.data()[offset])?;
                            }
                        }
                        result?;
                        if !retained.is_empty() {
                            for (ir, value) in retained {
                                upf.qfuncl.as_mut().unwrap().set([ir, ijv, l], value)?;
                            }
                            observations.push(GnuRetainedSuffix {
                                nb,
                                mb,
                                packed_pair: ijv,
                                l,
                                first: plus(ilast, 1)?,
                                last: mesh,
                            });
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Original private polynomial evaluator, exposed for validation. Array lower
/// bounds are rebased by explicit-shape dummy association. The full actual rho
/// becomes undefined, and only the written prefix regains definedness.
pub fn setqfnew(
    nqf: i32,
    qfcoef: &FArray<f64, 1>,
    mesh: i32,
    r: &FArray<f64, 1>,
    l: i32,
    n: i32,
    rho: &mut FArray<f64, 1>,
) -> Result<(), InternalError> {
    let count = extent(mesh);
    for (actual, expected) in [
        (rho.len(), count),
        (r.len(), count),
        (qfcoef.len(), extent(nqf)),
    ] {
        if actual < expected {
            return Err(ArrayError::LengthMismatch { expected, actual }.into());
        }
    }
    rho.undefine();
    for ir in 0..count {
        let radius = linear(r, ir)?;
        let rr = radius * radius;
        rho.set_linear(ir, linear(qfcoef, 0)?)?;
        for i in 2..=nqf {
            let value = linear(rho, ir)? + linear(qfcoef, extent(i - 1))? * rr.powi(i - 1);
            rho.set_linear(ir, value)?;
        }
        rho.set_linear(ir, linear(rho, ir)? * radius.powi(plus(l, n)?))?;
    }
    Ok(())
}
