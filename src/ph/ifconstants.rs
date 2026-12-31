//! QE 7.6 PHonon/PH/matdyn.f90, Copyright (C) 2001-2012 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Dynamically allocated cell data and the acoustic sum rule projection.
//! All scalar products retain the source order of atom and cell indices.
#![allow(
    non_camel_case_types,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "Keep matdyn identifiers, argument lists and loop order"
)]

use super::dynamics::{ForceConstants, cells, charge_product, grid, grid_shape, sp1, sp2, sp3};
use super::geometry::{Cartesian, GeometryError, Tensor};
use crate::blas::DNRM2;
use crate::cell::cartesian_component;
use crate::constants::{eps8, eps16};
use crate::fortran::{
    ArrayError, FArray, FChar, FPointer, PointerError, allocate, extent, workspace,
};

/// One independently reusable instance of the Fortran module ifconstants.
#[derive(Default, Debug)]
pub struct IfConstants {
    pub frc: Option<ForceConstants>,
    pub frc_lr: Option<ForceConstants>,
    pub tau_blk: Option<FArray<f64, 2>>,
    pub zeu: Option<FArray<f64, 3>>,
    pub m_loc: Option<FArray<f64, 2>>,
    pub ityp_blk: Option<FArray<i32, 1>>,
    pub atm: Option<FArray<FChar<6>, 1>>,
}

/// The set_asr pointer target is rank seven. The charge projection
/// reuses the same orthogonalization with rank-three columns of zeu_u.
#[derive(Clone, Default)]
struct vector<const D: usize = 7> {
    vec: FPointer<f64, D>,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub enum AsrInput {
    AlreadyAllocated(&'static str),
    Unallocated(&'static str),
    InvalidRule(FChar<10>),
    UndefinedAxis,
    InvalidGrid,
}

crate::diagnostics::wrap_errors! {
    #[derive(Debug, Clone, Eq, PartialEq)]
    pub enum AsrError {
        Input(AsrInput),
        Array(ArrayError),
        Geometry(GeometryError),
        Pointer(PointerError),
    }
}
impl std::error::Error for AsrError {}

impl std::fmt::Display for AsrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(AsrInput::InvalidRule(asr)) => write!(
                f,
                "set_asr: invalid Acoustic Sum Rule:{}",
                String::from_utf8_lossy(asr.as_bytes())
            ),
            Self::Input(AsrInput::UndefinedAxis) => {
                f.write_str("set_asr: too many directions of periodicity in 1D system")
            }
            _ => write!(f, "matdyn force constants: {self:?}"),
        }
    }
}
type Result<T> = std::result::Result<T, AsrError>;

/// Numeric and discrete diagnostics in place of the formatted WRITE records.
#[derive(Debug, Default, PartialEq)]
pub struct AsrReport {
    pub axis: Option<i32>,
    pub axis_warning: bool,
    pub zeu_norm: Option<f64>,
    pub frc_norm: Option<f64>,
    pub huang_residuals: Vec<([i32; 4], f64)>,
}

impl IfConstants {
    /// Allocate the original-cell arrays with undefined elements.
    pub fn allocate_cell(
        &mut self,
        nr1: i32,
        nr2: i32,
        nr3: i32,
        nat_blk: i32,
        ntyp_blk: i32,
    ) -> Result<()> {
        let nat = extent(nat_blk);
        let shape = grid_shape(nr1, nr2, nr3, nat_blk);
        macro_rules! field {
            ($name:ident, $shape:expr) => {
                allocate(
                    &mut self.$name,
                    $shape,
                    $shape.map(|_| 1),
                    stringify!($name),
                    |name| AsrError::Input(AsrInput::AlreadyAllocated(name)),
                )?
            };
        }
        field!(m_loc, [3, nat]);
        field!(tau_blk, [3, nat]);
        field!(ityp_blk, [nat]);
        field!(atm, [extent(ntyp_blk)]);
        field!(zeu, [3, 3, nat]);
        field!(frc, shape);
        field!(frc_lr, shape);
        Ok(())
    }

    /// Apply the selected rule to this cell and retain the updated arrays.
    pub fn enforce(
        &mut self,
        asr: &FChar<10>,
        ibrav: i32,
        at_blk: &Tensor,
        huang: bool,
    ) -> Result<AsrReport> {
        let frc = self.frc.as_mut().ok_or(AsrInput::Unallocated("frc"))?;
        let [nr1, nr2, nr3, _, _, nat, _] = frc.shape();
        let dim = |size| i32::try_from(size).map_err(|_| ArrayError::SizeOverflow);
        set_asr(
            asr,
            dim(nr1)?,
            dim(nr2)?,
            dim(nr3)?,
            frc,
            self.frc_lr
                .as_ref()
                .ok_or(AsrInput::Unallocated("frc_lr"))?,
            self.zeu.as_mut().ok_or(AsrInput::Unallocated("zeu"))?,
            dim(nat)?,
            ibrav,
            self.tau_blk
                .as_ref()
                .ok_or(AsrInput::Unallocated("tau_blk"))?,
            at_blk,
            huang,
        )
    }
}

/// Find the nearest images in the original search order. The first neq
/// columns are the result. Earlier candidates can remain beyond that prefix.
pub fn ws_all(
    tau: &mut FArray<f64, 2>,
    neq: &mut i32,
    nr1: i32,
    nr2: i32,
    nr3: i32,
    r_ws: &Cartesian,
    at_blk: &Tensor,
) -> Result<()> {
    tau.undefine();
    let eps = 1.0e-5;
    let sizes = [nr1, nr2, nr3];
    let at: Tensor = std::array::from_fn(|i| at_blk[i].map(|value| value * f64::from(sizes[i])));
    let mut rmin = f64::MAX;
    *neq = 0;
    for n1 in -2..=2 {
        for n2 in -2..=2 {
            for n3 in -2..=2 {
                let tau_tmp: Cartesian = std::array::from_fn(|d| {
                    r_ws[d]
                        + f64::from(n1) * at[0][d]
                        + f64::from(n2) * at[1][d]
                        + f64::from(n3) * at[2][d]
                });
                let rnorm = DNRM2(3, &tau_tmp, 1).expect("three contiguous Cartesian components");
                if (rnorm - rmin).abs() > eps {
                    if rnorm >= rmin {
                        continue;
                    }
                    *neq = 1;
                    rmin = rnorm;
                } else {
                    *neq += 1;
                }
                if *neq > 48 {
                    return Err(AsrInput::InvalidGrid.into());
                }
                for (d, value) in tau_tmp.into_iter().enumerate() {
                    tau.set(tau.rebase([d as i32 + 1, *neq])?, value)?;
                }
            }
        }
    }
    Ok(())
}

fn basis<const D: usize>(count: usize, shape: [usize; D]) -> Result<Vec<vector<D>>> {
    let mut u = workspace::<vector<D>, _>(count, ArrayError::AllocationFailure)?;
    for column in &mut u {
        column.vec.allocate(shape, [1; D])?;
        column.vec.fill(0.0)?;
    }
    Ok(u)
}

fn mutable<const D: usize>(array: &mut FArray<f64, D>) -> Result<&mut [f64]> {
    Ok(array.defined_prefix_mut(array.len())?)
}

/// Classical Gram-Schmidt uses x, the unchanged current constraint, in
/// every scalar product. Only w is modified before the norm test.
fn project<const D: usize>(
    u: &mut [vector<D>],
    new: &mut FArray<f64, D>,
    eps: f64,
    capacity: usize,
    inner: impl Fn(&FArray<f64, D>, &FArray<f64, D>, Option<usize>) -> Result<f64>,
    symmetry: impl Fn(&FArray<f64, D>, &mut FArray<f64, D>, bool) -> Result<()>,
    long_range: Option<&FArray<f64, D>>,
) -> Result<f64> {
    let mut u_less = workspace::<bool, _>(u.len(), ArrayError::AllocationFailure)?;
    let mut n_less = 0;
    let mut w = FArray::uninitialized(new.shape(), [1; D])?;
    w.fill(0.0);
    for k in 0..u.len() {
        let x = u[k].vec.borrow()?;
        mutable(&mut w)?.copy_from_slice(x.as_defined_slice()?);
        symmetry(&x, &mut w, true)?;
        for q in 0..k {
            if !u_less[q] {
                let previous = u[q].vec.borrow()?;
                let scal = inner(&x, &previous, Some(k))?;
                for (target, &entry) in mutable(&mut w)?
                    .iter_mut()
                    .zip(previous.as_defined_slice()?)
                {
                    *target -= scal * entry;
                }
            }
        }
        drop(x);
        let norm2 = inner(&w, &w, None)?;
        if norm2 > eps {
            let mut column = u[k].vec.borrow_mut()?;
            for (target, &entry) in mutable(&mut column)?.iter_mut().zip(w.as_defined_slice()?) {
                *target = entry / norm2.sqrt();
            }
        } else {
            n_less += 1;
            if n_less > capacity {
                return Err(ArrayError::LengthMismatch {
                    expected: n_less,
                    actual: capacity,
                }
                .into());
            }
            u_less[k] = true;
        }
    }
    w.fill(0.0);
    symmetry(new, &mut w, false)?;
    for (k, column) in u.iter_mut().enumerate() {
        if !u_less[k] {
            let x = column.vec.borrow()?;
            let scal = inner(&x, new, None)?;
            for (target, &entry) in mutable(&mut w)?.iter_mut().zip(x.as_defined_slice()?) {
                *target += scal * entry;
            }
        }
        column.vec.deallocate()?;
    }
    for (target, &entry) in mutable(new)?.iter_mut().zip(w.as_defined_slice()?) {
        *target -= entry;
    }
    if let Some(frc_lr) = long_range {
        for (target, &entry) in mutable(new)?.iter_mut().zip(frc_lr.as_defined_slice()?) {
            *target -= entry;
        }
    }
    Ok(inner(&w, &w, None)?.sqrt())
}

// Fortran uses a one-based axis. The two transverse directions occur in
// the same cyclic order in the effective charge and force constraints.
fn transverse(axis: i32) -> (i32, i32) {
    (axis % 3 + 1, (axis + 1) % 3 + 1)
}

fn position(tau_blk: &FArray<f64, 2>, na: i32) -> Result<Cartesian> {
    let mut tau = [0.0; 3];
    for i in 1..=3 {
        tau[i as usize - 1] = *tau_blk.get(tau_blk.rebase([i, na])?)?;
    }
    Ok(tau)
}

// k is the zero-based column number. Translational columns precede
// the rotational columns, with the atom index changing fastest.
fn indices(k: usize, n: i32, nat: i32, axis: i32) -> (i32, i32, i32) {
    let na1 = (k as i32) % nat + 1;
    let q = k as i32 / nat;
    if n == 4 && q >= 9 {
        (q - 9 + 1, axis, na1)
    } else {
        ((q / 3) % 3 + 1, q % 3 + 1, na1)
    }
}

/// The number that stands for an acoustic sum rule: 3 translations with the
/// rotations about one or three axes, or 0 for the simple correction of the
/// diagonal elements.
pub(super) fn sum_rules(asr: &[u8]) -> Option<i32> {
    match asr {
        b"simple" => Some(0),
        b"crystal" => Some(3),
        b"one-dim" => Some(4),
        b"zero-dim" => Some(6),
        _ => None,
    }
}

/// Project the effective charges on the subspace that obeys n sum rules per
/// Cartesian direction and return the norm of the change.
pub(super) fn charges(
    zeu: &mut FArray<f64, 3>,
    tau_blk: &FArray<f64, 2>,
    nat: i32,
    n: i32,
    axis: i32,
) -> Result<f64> {
    // The 'all' branch adds rotations and Huang conditions to force
    // constants only. Its charge constraints are the nine translations.
    let p = if n == 21 { 9 } else { extent(3 * n) };
    let mut zeu_u = basis(p, zeu.shape())?;
    for k in 0..p {
        let (i, j, _) = indices(k, n, 1, axis);
        let mut column = zeu_u[k].vec.borrow_mut()?;
        for na in 1..=nat {
            if k < 9 {
                column.set([i, j, na], 1.0)?;
            } else {
                let (a, b) = transverse(j);
                let tau = position(tau_blk, na)?;
                column.set([i, a, na], -tau[b as usize - 1])?;
                column.set([i, b, na], tau[a as usize - 1])?;
            }
        }
    }
    project(
        &mut zeu_u,
        zeu,
        eps16,
        18,
        |x, y, _| {
            Ok(charge_product(
                x.as_defined_slice()?,
                y.as_defined_slice()?,
                nat,
            )?)
        },
        |_, _, _| Ok(()),
        None,
    )
}

/// Subtract the mean effective charge of the atoms from every atom.
pub(super) fn simple_charges(zeu: &mut FArray<f64, 3>, nat: i32) -> Result<()> {
    for i in 1..=3 {
        for j in 1..=3 {
            let mut sum = 0.0;
            for na in 1..=nat {
                sum += *zeu.get(zeu.rebase([i, j, na])?)?;
            }
            for na in 1..=nat {
                let entry = zeu.rebase([i, j, na])?;
                zeu.set(entry, *zeu.get(entry)? - sum / f64::from(nat))?;
            }
        }
    }
    Ok(())
}

/// The direction of periodicity of a one-dimensional system, which is its
/// rotation axis, and whether it may be wrong because the Bravais lattice
/// does not put it on a Cartesian axis. None with more than one periodic
/// direction. The original then reports an undefined axis.
pub(super) fn rotation_axis(nr1: i32, nr2: i32, nr3: i32, ibrav: i32) -> Option<(i32, bool)> {
    let axis = match (nr1, nr2, nr3) {
        (1, 1, _) => 3,
        (_, 1, 1) => 1,
        (1, _, 1) => 2,
        _ => return None,
    };
    let cartesian = matches!(ibrav, 1 | 6 | 8) || (ibrav == 4 && axis == 3);
    Some((axis, !cartesian))
}

/// The projections of set_asr for force constants of a single cell, which
/// are the real part of a dynamical matrix at the zone center. `eps` marks
/// the constraints that depend on the preceding ones. Returns the norms of
/// the changes of the effective charges and of the force constants.
pub(super) fn single_cell(
    frc: &mut ForceConstants,
    zeu: &mut FArray<f64, 3>,
    tau_blk: &FArray<f64, 2>,
    nat: i32,
    n: i32,
    axis: i32,
    eps: f64,
) -> Result<(f64, f64)> {
    let mesh = Grid {
        nr1: 1,
        nr2: 1,
        nr3: 1,
        nat,
    };
    grid(1, 1, 1, nat, frc.shape())?;
    let zeu_norm = charges(zeu, tau_blk, nat, n, axis)?;
    let mut u = basis(3 * extent(n) * extent(nat), frc.shape())?;
    mesh.translations_and_rotations(&u, tau_blk, n, axis)?;
    let frc_norm = mesh.project_forces(&mut u, frc, n, axis, eps, None)?;
    Ok((zeu_norm, frc_norm))
}

#[derive(Clone, Copy)]
struct Grid {
    nr1: i32,
    nr2: i32,
    nr3: i32,
    nat: i32,
}

impl Grid {
    fn cells(self) -> impl Iterator<Item = [i32; 4]> {
        cells(self.nr1, self.nr2, self.nr3, self.nat)
    }

    fn force_product(self, u: &ForceConstants, v: &ForceConstants) -> Result<f64> {
        Ok(sp1(u, v, self.nr1, self.nr2, self.nr3, self.nat)?)
    }

    fn simple(self, frc: &mut ForceConstants, zeu: &mut FArray<f64, 3>) -> Result<()> {
        simple_charges(zeu, self.nat)?;
        for i in 1..=3 {
            for j in 1..=3 {
                for na in 1..=self.nat {
                    let mut sum = 0.0;
                    for [nb, n1, n2, n3] in self.cells() {
                        sum += *frc.get(frc.rebase([n1, n2, n3, i, j, na, nb])?)?;
                    }
                    let index = frc.rebase([1, 1, 1, i, j, na, na])?;
                    frc.set(index, *frc.get(index)? - sum)?;
                }
            }
        }
        Ok(())
    }

    /// Generate each nontrivial pair once in the same order as the
    /// original search through previously occupied entries of ind_v.
    fn pairs(self, frc: &ForceConstants) -> Result<Vec<[[i32; 2]; 7]>> {
        let mut occupied = workspace::<bool, _>(frc.len(), ArrayError::AllocationFailure)?;
        let mut ind_v = Vec::new();
        ind_v
            .try_reserve_exact(frc.len() / 2)
            .map_err(|_| ArrayError::AllocationFailure)?;
        let reverse = |nr, n| (nr - (n - 1)) % nr + 1;
        for i in 1..=3 {
            for j in 1..=3 {
                for na in 1..=self.nat {
                    for [nb, n1, n2, n3] in self.cells() {
                        let first = [n1, n2, n3, i, j, na, nb];
                        let a = frc.offset(frc.rebase(first)?)?;
                        if occupied[a] {
                            continue;
                        }
                        let second = [
                            reverse(self.nr1, n1),
                            reverse(self.nr2, n2),
                            reverse(self.nr3, n3),
                            j,
                            i,
                            nb,
                            na,
                        ];
                        if first != second {
                            let b = frc.offset(frc.rebase(second)?)?;
                            occupied[a] = true;
                            occupied[b] = true;
                            ind_v.push(std::array::from_fn(|r| [first[r], second[r]]));
                        }
                    }
                }
            }
        }
        Ok(ind_v)
    }

    fn project_forces(
        self,
        u: &mut [vector],
        frc_new: &mut ForceConstants,
        n: i32,
        axis: i32,
        eps: f64,
        long_range: Option<&ForceConstants>,
    ) -> Result<f64> {
        let Self { nr1, nr2, nr3, nat } = self;
        let ind_v = self.pairs(frc_new)?;
        let v = [1.0 / 2.0_f64.sqrt(), -1.0 / 2.0_f64.sqrt()];
        let capacity = 18 * extent(nat);
        project(
            u,
            frc_new,
            eps,
            capacity,
            |x, y, k| {
                if let Some(k) = k.filter(|&k| k < capacity) {
                    let (i1, _, na1) = indices(k, n, nat, axis);
                    Ok(sp3(x, y, i1, na1, nr1, nr2, nr3, nat)?)
                } else {
                    self.force_product(x, y)
                }
            },
            |x, w, subtract| {
                for pair in &ind_v {
                    let scal = sp2(x, &v, pair, nr1, nr2, nr3, nat)?;
                    for r in 0..2 {
                        let index = pair.map(|component| component[r]);
                        let old = *w.get(index)?;
                        let term = scal * v[r];
                        w.set(index, if subtract { old - term } else { old + term })?;
                    }
                }
                Ok(())
            },
            long_range,
        )
    }

    fn translations_and_rotations(
        self,
        u: &[vector],
        tau_blk: &FArray<f64, 2>,
        n: i32,
        axis: i32,
    ) -> Result<()> {
        for (k, item) in u.iter().enumerate() {
            let (i, j, na) = indices(k, n, self.nat, axis);
            let mut column = item.vec.borrow_mut()?;
            for [nb, n1, n2, n3] in self.cells() {
                if k < 9 * extent(self.nat) {
                    column.set([n1, n2, n3, i, j, na, nb], 1.0)?;
                } else {
                    let (a, b) = transverse(j);
                    let tau = position(tau_blk, nb)?;
                    column.set([n1, n2, n3, i, a, na, nb], -tau[b as usize - 1])?;
                    column.set([n1, n2, n3, i, b, na, nb], tau[a as usize - 1])?;
                }
            }
        }
        Ok(())
    }

    fn image_constraints(
        self,
        u: &[vector],
        tau_blk: &FArray<f64, 2>,
        at_blk: &Tensor,
        frc_new: &ForceConstants,
        huang: bool,
        report: &mut AsrReport,
    ) -> Result<()> {
        let Self { nr1, nr2, nr3, nat } = self;
        let n = extent(nat);
        let p = 18 * n;
        // The source lists all distinct pairs of the six upper-triangle
        // components, in lexicographic order, for vanishing stress.
        let components = [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)];
        let mut huang_set = Vec::new();
        if huang {
            for (l, &(i, j)) in components.iter().enumerate() {
                for &(k, r) in &components[l + 1..] {
                    huang_set.push([i, j, k, r]);
                }
            }
        }
        let mut tau = FArray::uninitialized([3, 48], [1; 2])?;
        let mut neq = 0;
        // A cell and atom pair has one set of nearest images. Update
        // independent constraint columns together in the source ieq order.
        for na in 1..=nat {
            let origin = position(tau_blk, na)?;
            for [nb, n1, n2, n3] in self.cells() {
                let frac = [n1 - 1, n2 - 1, n3 - 1].map(f64::from);
                let target = position(tau_blk, nb)?;
                let r_ws = std::array::from_fn(|i| {
                    let rcell = cartesian_component(at_blk, &frac, i);
                    rcell - target[i] + origin[i]
                });
                ws_all(&mut tau, &mut neq, nr1, nr2, nr3, &r_ws, at_blk)?;
                for ieq in 1..=neq {
                    let image = position(&tau, ieq)?;
                    let value = |i: i32| image[i as usize - 1];
                    let weight = f64::from(neq);
                    let at = |i, j| [n1, n2, n3, i, j, na, nb];
                    for i in 1..=3 {
                        for j in 1..=3 {
                            let k = 9 * n + extent(3 * (i - 1) + j - 1) * n + extent(na - 1);
                            let mut column = u[k].vec.borrow_mut()?;
                            let (a, b) = transverse(j);
                            let change = |axis| (value(axis) - origin[axis as usize - 1]) / weight;
                            add_pair(&mut column, at(i, a), at(i, b), change(b), change(a))?;
                        }
                    }
                    for (ip, &[i, j, k, l]) in huang_set.iter().enumerate() {
                        let mut column = u[p + ip].vec.borrow_mut()?;
                        add_pair(
                            &mut column,
                            at(i, j),
                            at(k, l),
                            value(k) * value(l) / weight,
                            value(i) * value(j) / weight,
                        )?;
                    }
                }
            }
        }
        for (k, item) in u.iter().enumerate().skip(9 * n) {
            let mut column = item.vec.borrow_mut()?;
            for entry in mutable(&mut column)? {
                if entry.abs() < eps8 {
                    *entry = 0.0;
                }
            }
            if k >= p {
                let scal = self.force_product(&column, frc_new)?;
                report.huang_residuals.push((huang_set[k - p], scal));
            }
        }
        Ok(())
    }
}

fn add_pair(
    column: &mut ForceConstants,
    first: [i32; 7],
    second: [i32; 7],
    minus: f64,
    plus: f64,
) -> Result<()> {
    column.set(first, *column.get(first)? - minus)?;
    column.set(second, *column.get(second)? + plus)?;
    Ok(())
}

/// Enforce translations, optional rotations and the optional Huang
/// conditions. The caller handles matdyn's separate 'no' choice.
pub fn set_asr(
    asr: &FChar<10>,
    nr1: i32,
    nr2: i32,
    nr3: i32,
    frc: &mut ForceConstants,
    frc_lr: &ForceConstants,
    zeu: &mut FArray<f64, 3>,
    nat: i32,
    ibrav: i32,
    tau_blk: &FArray<f64, 2>,
    at_blk: &Tensor,
    huang: bool,
) -> Result<AsrReport> {
    let mut report = AsrReport::default();
    let n = match asr.trimmed_bytes() {
        b"all" => 21,
        asr_ => sum_rules(asr_).ok_or(AsrInput::InvalidRule(*asr))?,
    };
    if [nr1, nr2, nr3, nat].into_iter().any(|size| size < 1) || zeu.shape() != [3, 3, extent(nat)] {
        return Err(AsrInput::InvalidGrid.into());
    }
    grid(nr1, nr2, nr3, nat, frc.shape())?;
    let mesh = Grid { nr1, nr2, nr3, nat };
    if n == 0 {
        mesh.simple(frc, zeu)?;
        return Ok(report);
    }
    let axis = if n == 4 {
        let (axis, warning) = rotation_axis(nr1, nr2, nr3, ibrav).ok_or(AsrInput::UndefinedAxis)?;
        report.axis = Some(axis);
        report.axis_warning = warning;
        axis
    } else {
        0
    };
    if frc.len() > i32::MAX as usize {
        return Err(ArrayError::SizeOverflow.into());
    }
    report.zeu_norm = Some(charges(zeu, tau_blk, nat, n, axis)?);
    let mut u = basis(18 * extent(nat) + 15, frc.shape())?;
    let mut frc_new = frc.clone();
    let long_range = if n == 21 {
        grid(nr1, nr2, nr3, nat, frc_lr.shape())?;
        for (value, &lr) in mutable(&mut frc_new)?
            .iter_mut()
            .zip(frc_lr.as_defined_slice()?)
        {
            *value += lr;
        }
        Some(frc_lr)
    } else {
        None
    };
    let p = if n == 21 {
        18 * extent(nat) + if huang { 15 } else { 0 }
    } else {
        3 * extent(n) * extent(nat)
    };
    let base = if n == 21 { 9 * extent(nat) } else { p };
    mesh.translations_and_rotations(&u[..base], tau_blk, n, axis)?;
    if n == 21 {
        mesh.image_constraints(&u[..p], tau_blk, at_blk, &frc_new, huang, &mut report)?;
    }
    report.frc_norm =
        Some(mesh.project_forces(&mut u[..p], &mut frc_new, n, axis, eps8, long_range)?);
    *frc = frc_new;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CELL: Tensor = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    fn uniform(mesh: [i32; 3]) -> IfConstants {
        let [nr1, nr2, nr3] = mesh;
        let mut state = IfConstants::default();
        state.allocate_cell(nr1, nr2, nr3, 2, 1).unwrap();
        state.frc.as_mut().unwrap().fill(1.0);
        state.zeu.as_mut().unwrap().fill(2.0);
        state
    }

    #[test]
    fn simple_changes_only_self_blocks_and_unallocated_fields_are_distinct() {
        let mut state = IfConstants::default();
        let asr = FChar::from("simple");
        assert_eq!(
            state.enforce(&asr, 1, &CELL, false),
            Err(AsrInput::Unallocated("frc").into())
        );
        state = uniform([1, 1, 1]);
        assert!(state.frc_lr.as_ref().unwrap().as_defined_slice().is_err());
        let report = state.enforce(&asr, 1, &CELL, false).unwrap();
        assert_eq!(report, AsrReport::default());
        let frc = state.frc.as_ref().unwrap();
        assert_eq!(frc.get([1, 1, 1, 1, 2, 1, 1]), Ok(&-1.0));
        assert_eq!(frc.get([1, 1, 1, 1, 2, 1, 2]), Ok(&1.0));
        assert_eq!(state.zeu.as_ref().unwrap().data(), &[0.0; 18]);
        assert_eq!(state.atm.as_ref().unwrap().shape(), [1]);
        assert_eq!(state.m_loc.as_ref().unwrap().shape(), [3, 2]);
        assert_eq!(state.ityp_blk.as_ref().unwrap().shape(), [2]);
        assert!(matches!(
            state.allocate_cell(1, 1, 1, 2, 1),
            Err(AsrError::Input(AsrInput::AlreadyAllocated("m_loc")))
        ));
    }

    #[test]
    fn projection_removes_a_uniform_translation_and_skips_dependent_rotations() {
        for mode in ["crystal", "zero-dim", "one-dim", "all"] {
            let mut state = uniform([1, 1, 3]);
            state.tau_blk.as_mut().unwrap().fill(0.0);
            state.frc_lr.as_mut().unwrap().fill(0.0);
            let report = state.enforce(&FChar::from(mode), 4, &CELL, true).unwrap();
            assert_eq!(report.axis, (mode == "one-dim").then_some(3));
            assert!(!report.axis_warning);
            assert_eq!(
                report.huang_residuals.len(),
                if mode == "all" { 15 } else { 0 }
            );
            assert!(report.frc_norm.unwrap() > 0.0);
            for &value in state
                .frc
                .unwrap()
                .data()
                .iter()
                .chain(state.zeu.unwrap().data())
            {
                assert!(value.abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn a_single_cell_follows_the_general_projection() {
        for (mode, n) in [("crystal", 3), ("one-dim", 4), ("zero-dim", 6)] {
            let mut state = uniform([1; 3]);
            let frc = state.frc.as_mut().unwrap();
            for offset in 0..frc.len() {
                frc.set_linear(offset, (offset * offset % 7) as f64)
                    .unwrap();
            }
            let tau_blk = state.tau_blk.as_mut().unwrap();
            for (offset, value) in [0.0, 0.0, 0.0, 0.3, 0.1, 0.4].into_iter().enumerate() {
                tau_blk.set_linear(offset, value).unwrap();
            }
            let (mut frc, mut zeu) = (state.frc.clone().unwrap(), state.zeu.clone().unwrap());
            let tau_blk = state.tau_blk.clone().unwrap();
            let report = state.enforce(&FChar::from(mode), 1, &CELL, false).unwrap();
            let axis = report.axis.unwrap_or(0);
            let norms = single_cell(&mut frc, &mut zeu, &tau_blk, 2, n, axis, eps8).unwrap();
            assert_eq!(Some(norms.0), report.zeu_norm);
            assert_eq!(Some(norms.1), report.frc_norm);
            assert_eq!(frc.data(), state.frc.unwrap().data());
            assert_eq!(zeu.data(), state.zeu.unwrap().data());
        }
    }

    #[test]
    fn the_rotation_axis_is_the_only_periodic_direction() {
        assert_eq!(rotation_axis(1, 1, 1, 1), Some((3, false)));
        assert_eq!(rotation_axis(4, 1, 1, 8), Some((1, false)));
        assert_eq!(rotation_axis(1, 4, 1, 4), Some((2, true)));
        assert_eq!(rotation_axis(1, 1, 4, 4), Some((3, false)));
        assert_eq!(rotation_axis(1, 1, 4, 5), Some((3, true)));
        assert_eq!(rotation_axis(1, 4, 4, 1), None);
    }

    #[test]
    fn multiple_periodic_axes_do_not_invent_an_error_code() {
        let mut state = uniform([2, 1, 2]);
        let result = state.enforce(&FChar::from("one-dim"), 1, &CELL, false);
        assert_eq!(result, Err(AsrInput::UndefinedAxis.into()));
        assert_eq!(state.zeu.unwrap().data(), &[2.0; 18]);
    }

    #[test]
    fn corner_images_keep_the_nested_loop_order_and_previous_trial_stores() {
        let mut tau = FArray::uninitialized([3, 48], [1; 2]).unwrap();
        let mut neq = 0;
        ws_all(&mut tau, &mut neq, 1, 1, 1, &[0.5; 3], &CELL).unwrap();
        assert_eq!(neq, 8);
        assert_eq!(&tau.data()[..6], &[-0.5, -0.5, -0.5, -0.5, -0.5, 0.5]);
        assert!(tau.defined()[24..].iter().all(|flag| !flag));
        ws_all(&mut tau, &mut neq, 1, 1, 1, &[0.0; 3], &CELL).unwrap();
        assert_eq!(neq, 1);
        // Three equally distant trial images were stored before the
        // origin replaced the first one. The other two stores survive.
        assert_eq!(&tau.data()[3..9], &[0.0, -1.0, 0.0, 0.0, 0.0, -1.0]);
        assert!(tau.defined()[..9].iter().all(|&flag| flag));
        assert!(!tau.defined()[3 * 47]);
    }
}
