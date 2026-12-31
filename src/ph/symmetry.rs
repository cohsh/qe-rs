//! Serial phonon symmetry and response from QE 7.6. GPL-2.0-or-later.
//! Rust translation, 2026-12-30.
//! LR_Modules/star_q.f90, Copyright (C) 2001-2020 Quantum ESPRESSO Foundation.
//! LR_Modules/{smallgq,check_q_points_sym}.f90, Copyright (C) 2001-2018
//! Quantum ESPRESSO group. LR_Modules/sym_def.f90 and PHonon/PH/symm.f90,
//! Copyright (C) 2001 PWSCF group. PHonon/PH/set_asr_c.f90, Copyright
//! (C) 2003 PWSCF group. PHonon/PH/symdyn_munu.f90, Copyright (C)
//! 2001-2012 PWSCF group. PHonon/PH/{symdynph_gq,set_irr_nosym}.f90,
//! Copyright (C) 2001-2012 Quantum ESPRESSO group. PHonon/PH/symmorphic_or_nzb.f90,
//! Copyright (C) 2013 Quantum ESPRESSO group. PHonon/PH/generate_effective_charges_c.f90
//! and PHonon/Gamma/generate_effective_charges.f90, Copyright (C) 2003-2010
//! Quantum ESPRESSO group.
//!
//! Matrices store columns. Symmetry and atom numbers are one-based.
//! A q star retains the active images and the original column-48 scratch
//! stores. Optional formatted star listings are outside this numerical API.
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "Retain Fortran index and reduction order"
)]

use super::dynamics::transform_blocks;
use super::geometry::{
    Cartesian, Image, Result, Tensor, Translations, accumulate_tensor_entry, block, compact_dyn,
    difference, dyn_pattern_to_cart, hermitian_average, order, require, rotated_term, square_size,
    subscript, tensor_entry, translation_phase, trntnsc,
};
use crate::cell::{cartesian_component, dot};
use crate::constants::eps8;
use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, Complex64, FArray, FChar, extent, integer_conversion, workspace};
use crate::precision::{complex_product, complex_real_product, complex_sum};
use crate::pw::geometry::eqvect;

type Rotation = [[i32; 3]; 3];

/// Bravais operations and the dual pair of lattice bases.
pub struct Symmetry<'a> {
    pub at: &'a Tensor,
    pub bg: &'a Tensor,
    pub nsym: i32,
    pub s: &'a [Rotation; 48],
    pub invs: &'a Image,
    pub t_rev: &'a Image,
}

pub struct Star {
    pub nq: i32,
    pub sxq: FArray<f64, 2>,
    pub isq: Image,
    pub imq: i32,
}

pub(crate) fn rotate(s: &Rotation, aq: Cartesian, reverse: bool, from_zero: bool) -> Cartesian {
    std::array::from_fn(|i| {
        let row = s.map(|axis| f64::from(axis[i]));
        let value = if from_zero {
            (0..3).fold(0.0, |sum, j| sum + row[j] * aq[j])
        } else {
            dot(row, aq)
        };
        if reverse { -value } else { value }
    })
}

pub(crate) fn cartesian(bg: &Tensor, vector: Cartesian) -> Cartesian {
    std::array::from_fn(|i| cartesian_component(bg, &vector, i))
}

/// Whether two vectors in crystal axes differ by a lattice vector.
pub(crate) fn equivalent(a: &Cartesian, b: &Cartesian) -> Result<bool> {
    Ok(eqvect(a, b, &[0.0; 3], 1.0e-5)?)
}

/// Star without time-reversal flags.
pub fn star_q(xq: Cartesian, group: &Symmetry<'_>) -> Result<Star> {
    images(xq, group, &[0; 48])
}

pub fn star_q1(xq: Cartesian, group: &Symmetry<'_>) -> Result<Star> {
    images(xq, group, group.t_rev)
}

fn images(xq: Cartesian, group: &Symmetry<'_>, t_rev: &Image) -> Result<Star> {
    let nsym = extent(group.nsym);
    require(nsym, &[48])?;
    let aq = group.at.map(|col| dot(xq, col));
    let mut saq = [[0.0; 3]; 48];
    let mut nsq = [0; 48];
    let mut isq = [0; 48];
    let mut sxq = FArray::uninitialized([3, 48], [1; 2])?;
    let mut nq = 0;
    for isym in 0..nsym {
        let ism1 = subscript(group.invs[isym], 48)?;
        let raq = rotate(&group.s[ism1], aq, t_rev[isym] == 1, false);
        let image = cartesian(group.bg, raq);
        let mut store = |label| -> Result {
            for (i, value) in image.into_iter().enumerate() {
                sxq.set([i as i32 + 1, label], value)?;
            }
            Ok(())
        };
        store(48)?;
        for iq in 0..nq {
            if equivalent(&raq, &saq[iq])? {
                isq[isym] = iq as i32 + 1;
                nsq[iq] += 1;
            }
        }
        if isq[isym] == 0 {
            nsq[nq] = 1;
            saq[nq] = raq;
            nq += 1;
            isq[isym] = nq as i32;
            store(isq[isym])?;
        }
    }
    let raq = aq.map(|x| -x);
    let mut imq = 0;
    for iq in 0..nq {
        if equivalent(&raq, &saq[iq])? {
            imq = iq as i32 + 1;
        }
        if nsq[iq] * nq != nsym {
            return Err(QeError {
                routine: "star_q",
                message: "wrong degeneracy",
                code: iq as i32 + 1,
            }
            .into());
        }
    }
    Ok(Star {
        nq: nq as i32,
        sxq,
        isq,
        imq,
    })
}

pub fn check_q_points_sym(q: &[Cartesian], group: &Symmetry<'_>, nr: [i32; 3]) -> Result<bool> {
    let mut lq = true;
    for &vector in q {
        let Star { nq, sxq, .. } = star_q(vector, group)?;
        for jq in 1..=nq {
            for ipol in 0..3 {
                let mut xq = 0.0;
                for icar in 0..3 {
                    xq += group.at[ipol][icar]
                        * *sxq.get([icar as i32 + 1, jq])?
                        * f64::from(nr[ipol]);
                }
                let nearest = integer_conversion(xq, true).ok_or(ArrayError::SizeOverflow)?;
                lq &= (f64::from(nearest) - xq).abs() < 1.0e-5;
            }
        }
    }
    Ok(lq)
}

#[derive(Debug, PartialEq)]
pub struct QImages {
    pub irotmq: i32,
    pub gi: [Cartesian; 48],
    pub gimq: Cartesian,
}

/// Symmetry-related reciprocal shifts for q and the first operation
/// mapping it to -q. The second search does not use t_rev.
pub fn set_giq(
    xq: Cartesian,
    group: &Symmetry<'_>,
    nsymq: i32,
    minus_q: bool,
    lgamma: bool,
) -> Result<QImages> {
    let mut out = QImages {
        irotmq: 0,
        gi: [[0.0; 3]; 48],
        gimq: [0.0; 3],
    };
    if lgamma {
        out.irotmq = 1;
        return Ok(out);
    }
    let n = extent(nsymq);
    require(n.max(extent(group.nsym)), &[48])?;
    let aq = group.at.map(|col| dot(col, xq));
    for isym in 0..extent(group.nsym).max(n) {
        let inside = isym < n;
        if !inside && (!minus_q || out.irotmq != 0) {
            break;
        }
        let reverse = inside && group.t_rev[isym] == 1;
        let raq = rotate(&group.s[isym], aq, reverse, true);
        if inside {
            if !equivalent(&raq, &aq)? {
                return Err(QeError {
                    routine: "set_giq",
                    message: "problems with the input group",
                    code: 1,
                }
                .into());
            }
            let wrk = if reverse {
                difference(aq, raq)
            } else {
                difference(raq, aq)
            };
            out.gi[isym] = cartesian(group.bg, wrk);
        }
        let opposite = raq.map(|x| -x);
        if out.irotmq == 0 && equivalent(&opposite, &aq)? {
            out.irotmq = isym as i32 + 1;
            out.gimq = cartesian(group.bg, difference(aq, opposite));
        }
    }
    if minus_q && out.irotmq == 0 {
        return Err(QeError {
            routine: "set_giq",
            message: "problem with minus_q",
            code: 1,
        }
        .into());
    }
    Ok(out)
}

pub fn symmorphic_or_nzb(at: &Tensor, ft: &[Cartesian], gi: &[Cartesian]) -> Result<bool> {
    if !ft.iter().flatten().any(|x| x.abs() > eps8) {
        return Ok(true);
    }
    require(ft.len(), &[gi.len()])?;
    let mut ft_ = workspace(ft.len(), ArrayError::AllocationFailure)?;
    for (column, &shift) in ft_.iter_mut().zip(ft) {
        *column = cartesian(at, shift);
    }
    let mut result_sym = true;
    for &reciprocal in &gi[..ft.len()] {
        for &translation in &ft_ {
            result_sym &= dot(reciprocal, translation).abs() < eps8;
        }
    }
    Ok(result_sym)
}

/// Return one independent Cartesian displacement per irrep.
pub fn set_irr_nosym_new(
    u: &mut [Complex64],
    npert: &mut [i32],
    nirr: &mut i32,
    nat: i32,
    search_sym: bool,
    num_rap_mode: &mut [i32],
    name_rap_mode: &mut [FChar<15>],
) -> Result {
    let m = order(nat)?;
    *nirr = m as i32;
    require(m, &[npert.len()])?;
    npert[..m].fill(1);
    let size = square_size(m)?;
    require(size, &[u.len()])?;
    u[..size].fill(Complex64::default());
    for imode in 0..m {
        u[imode * (m + 1)] = Complex64::from_real(1.0);
    }
    if search_sym {
        require(m, &[num_rap_mode.len(), name_rap_mode.len()])?;
        for imode in 0..m {
            num_rap_mode[imode] = 1;
            name_rap_mode[imode] = FChar::from("A");
        }
    }
    Ok(())
}

/// Symmetrize a perturbation vector, averaging the -q transform first.
pub fn sym_def(
    npert: i32,
    def: &mut [Complex64],
    lgamma_gamma: bool,
    minus_q: bool,
    nsymq: i32,
    lr_npert: i32,
    upert: &[Complex64],
    upert_mq: &[Complex64],
) -> Result {
    if lgamma_gamma || (nsymq == 1 && !minus_q) {
        return Ok(());
    }
    if npert != lr_npert {
        return Err(QeError {
            routine: "sym_def",
            message: "npert and lr_npert are different",
            code: 1,
        }
        .into());
    }
    let n = extent(npert);
    require(n, &[def.len()])?;
    let size = square_size(n)?;
    let mut w_def = workspace(n, ArrayError::AllocationFailure)?;
    let mut accumulate = |matrices: &[Complex64], count: usize, reverse: bool| -> Result {
        require(
            size.checked_mul(count).ok_or(ArrayError::SizeOverflow)?,
            &[matrices.len()],
        )?;
        w_def.fill(Complex64::default());
        for ipert in 0..n {
            for isym in 0..count {
                for jpert in 0..n {
                    let coefficient = matrices[jpert + n * ipert + size * isym];
                    w_def[ipert] =
                        complex_sum(w_def[ipert], complex_product(coefficient, def[jpert]));
                }
            }
        }
        for ipert in 0..n {
            let value = w_def[ipert];
            def[ipert] = if reverse {
                hermitian_average(def[ipert], value)
            } else {
                let divisor = f64::from(nsymq);
                Complex64 {
                    re: value.re / divisor,
                    im: value.im / divisor,
                }
            };
        }
        Ok(())
    };
    if minus_q {
        accumulate(upert_mq, 1, true)?;
    }
    accumulate(upert, extent(nsymq), false)
}

pub struct ModeSymmetry<'a> {
    pub group: &'a Symmetry<'a>,
    pub xq: Cartesian,
    pub rtau: &'a [Translations],
    pub irt: &'a [Image],
    pub nat: i32,
    pub nsymq: i32,
    pub irotmq: i32,
    pub minus_q: bool,
}

impl ModeSymmetry<'_> {
    fn image(&self, na: usize, nb: usize, irot: usize) -> Result<(usize, Complex64)> {
        let n = extent(self.nat);
        require(n, &[self.irt.len(), self.rtau.len()])?;
        let sna = subscript(self.irt[na][irot], n)?;
        let snb = subscript(self.irt[nb][irot], n)?;
        let shift = difference(self.rtau[na][irot], self.rtau[nb][irot]);
        Ok((block(n, sna, snb), translation_phase(self.xq, shift, false)))
    }
}

// Accumulating directly into work preserves the order across successive
// operations. The time-reversal branch conjugates the product with fase.
fn accumulate_block(
    work: &mut [Complex64],
    source: &[Complex64],
    rotation: &Rotation,
    fase: Complex64,
    time_reversed: bool,
    inverse: bool,
) -> Result {
    for ipol in 0..3 {
        for jpol in 0..3 {
            let target = &mut work[ipol + 3 * jpol];
            *target = accumulate_tensor_entry(*target, |kpol, lpol| {
                let entry = source[kpol + 3 * lpol];
                let term = |value| rotated_term(rotation, ipol, jpol, kpol, lpol, value);
                if time_reversed {
                    term(complex_product(entry, fase).conj())
                } else {
                    Ok(complex_product(
                        term(entry)?,
                        if inverse { fase.conj() } else { fase },
                    ))
                }
            })?;
        }
    }
    Ok(())
}

/// Apply Hermiticity, then the optional -q condition and the little group.
/// The first unvisited atom pair supplies each orbit's accumulated tensor.
pub fn symdynph_gq_new(phi: &mut [Complex64], context: &ModeSymmetry<'_>) -> Result {
    let ModeSymmetry {
        group,
        nat,
        nsymq,
        irotmq,
        minus_q,
        ..
    } = *context;
    let size = square_size(order(nat)?)?;
    require(size, &[phi.len()])?;
    let phi = &mut phi[..size];
    let n = extent(nat);
    for na in 0..n {
        for nb in 0..n {
            for ipol in 0..3 {
                for jpol in 0..3 {
                    let a = block(n, na, nb) + ipol + 3 * jpol;
                    let b = block(n, nb, na) + jpol + 3 * ipol;
                    phi[a] = hermitian_average(phi[a], phi[b]);
                    phi[b] = phi[a].conj();
                }
            }
        }
    }
    if minus_q {
        let irot = subscript(irotmq, 48)?;
        let mut phip = workspace(size, ArrayError::AllocationFailure)?;
        for na in 0..n {
            for nb in 0..n {
                let (first, fase) = context.image(na, nb, irot)?;
                let mut work = [Complex64::default(); 9];
                accumulate_block(&mut work, &phi[first..], &group.s[irot], fase, false, false)?;
                for (i, value) in work.into_iter().enumerate() {
                    let j = block(n, na, nb) + i;
                    phip[j] = complex_real_product(complex_sum(phi[j], value.conj()), 0.5);
                }
            }
        }
        phi.copy_from_slice(&phip);
    }
    if nsymq == 1 {
        return Ok(());
    }
    let count = extent(nsymq);
    require(count, &[48])?;
    let mut iflb = workspace::<bool, _>(square_size(n)?, ArrayError::AllocationFailure)?;
    for na in 0..n {
        for nb in 0..n {
            if iflb[na + n * nb] {
                continue;
            }
            let mut work = [Complex64::default(); 9];
            let mut faseq = [(0, Complex64::default()); 48];
            for isymq in 0..count {
                let (first, fase) = context.image(na, nb, isymq)?;
                faseq[isymq] = (first, fase);
                accumulate_block(
                    &mut work,
                    &phi[first..],
                    &group.s[isymq],
                    fase,
                    group.t_rev[isymq] == 1,
                    false,
                )?;
            }
            for isymq in 0..count {
                let (first, fase) = faseq[isymq];
                let irot = subscript(group.invs[isymq], 48)?;
                let target = &mut phi[first..first + 9];
                target.fill(Complex64::default());
                accumulate_block(
                    target,
                    &work,
                    &group.s[irot],
                    fase,
                    group.t_rev[isymq] == 1,
                    true,
                )?;
                iflb[first / 9] = true;
            }
        }
    }
    for value in phi {
        value.re /= f64::from(nsymq);
        value.im /= f64::from(nsymq);
    }
    Ok(())
}

fn in_crystal_basis(
    r#dyn: &mut [Complex64],
    u: &[Complex64],
    context: &ModeSymmetry<'_>,
    operation: impl FnOnce(&mut [Complex64]) -> Result,
) -> Result {
    let nat = context.nat;
    let group = context.group;
    let mut phi = workspace(square_size(order(nat)?)?, ArrayError::AllocationFailure)?;
    dyn_pattern_to_cart(nat, u, r#dyn, &mut phi)?;
    transform_blocks(extent(nat), &mut phi, group.at, group.bg, -1, None)?;
    operation(&mut phi)?;
    transform_blocks(extent(nat), &mut phi, group.at, group.bg, 1, None)?;
    compact_dyn(nat, r#dyn, &phi)
}

pub fn symdyn_munu_new(
    r#dyn: &mut [Complex64],
    u: &[Complex64],
    context: &ModeSymmetry<'_>,
) -> Result {
    in_crystal_basis(r#dyn, u, context, |phi| symdynph_gq_new(phi, context))
}

/// Single symmetry on the same U*(phi*U^H) pattern transform. The
/// finite-input implementation reuses the ordered PW complex products.
pub fn symm(
    phi: &mut [Complex64],
    u: &[Complex64],
    isym: i32,
    context: &ModeSymmetry<'_>,
) -> Result {
    let irot = subscript(isym, 48)?;
    let n = extent(context.nat);
    in_crystal_basis(phi, u, context, |phi1| {
        let mut phi2 = workspace(phi1.len(), ArrayError::AllocationFailure)?;
        for na in 0..n {
            for nb in 0..n {
                let (first, fase) = context.image(na, nb, irot)?;
                accumulate_block(
                    &mut phi2[block(n, na, nb)..],
                    &phi1[first..],
                    &context.group.s[irot],
                    fase,
                    false,
                    false,
                )?;
            }
        }
        phi1.copy_from_slice(&phi2);
        Ok(())
    })
}

/// Impose the acoustic sum rule on a selected atom row of each block.
pub fn set_asr_c(nat: i32, nasr: i32, r#dyn: &mut [Complex64]) -> Result {
    if nasr <= 0 || nasr > nat {
        return Ok(());
    }
    let m = order(nat)?;
    require(square_size(m)?, &[r#dyn.len()])?;
    let selected = extent(nasr - 1);
    for j in 0..3 {
        for i in 0..3 {
            for nb in 0..extent(nat) {
                let index = |na: usize| 3 * na + i + m * (3 * nb + j);
                let mut sum = Complex64::default();
                for na in 0..extent(nat) {
                    if na != selected {
                        sum = complex_sum(sum, r#dyn[index(na)]);
                    }
                }
                r#dyn[index(selected)] = Complex64 {
                    re: -sum.re,
                    im: -sum.im,
                };
            }
        }
    }
    Ok(())
}

/// Site classes supplied by find_equiv_sites. The full PH path takes
/// crystal tensors, while the Gamma program starts with Cartesian tensors.
pub struct Sites<'a> {
    pub nat: i32,
    pub irt: &'a [Image],
    pub n_diff_sites: i32,
    pub equiv_atoms: &'a [i32],
    pub has_equivalent: &'a [i32],
}

fn transform_charge(charge: &mut Tensor, group: &Symmetry<'_>, iflg: i32) -> Result {
    let mut work = std::array::from_fn(|k| Complex64::from_real(charge[k / 3][k % 3]));
    trntnsc(&mut work, group.at, group.bg, iflg)?;
    for (entry, result) in charge.iter_mut().flatten().zip(work) {
        *entry = result.re;
    }
    Ok(())
}

fn charges(
    group: &Symmetry<'_>,
    sites: &Sites<'_>,
    zstar: &mut [Tensor],
    cartesian_input: bool,
) -> Result {
    let n = extent(sites.nat);
    require(n, &[sites.has_equivalent.len(), zstar.len()])?;
    let no_equivalent_atoms = sites.has_equivalent[..n].iter().all(|&flag| flag == 0);
    if no_equivalent_atoms && cartesian_input {
        return Ok(());
    }
    if !no_equivalent_atoms {
        let mut done = workspace(n, ArrayError::AllocationFailure)?;
        for na in 0..n {
            done[na] = sites.has_equivalent[na] == 0;
            if !done[na] {
                zstar[na] = [[0.0; 3]; 3];
            } else if cartesian_input {
                transform_charge(&mut zstar[na], group, -1)?;
            }
        }
        require(extent(group.nsym), &[48])?;
        require(extent(sites.n_diff_sites), &[sites.equiv_atoms.len(), n])?;
        require(n, &[sites.irt.len()])?;
        for isym in 0..extent(group.nsym) {
            for na in 0..extent(sites.n_diff_sites) {
                let ni = subscript(sites.equiv_atoms[na], n)?;
                let sni = subscript(sites.irt[ni][isym], n)?;
                if !done[sni] {
                    let rotation = &group.s[subscript(group.invs[isym], 48)?];
                    for i in 0..3 {
                        for j in 0..3 {
                            let sum = tensor_entry(|k, l| {
                                rotated_term(
                                    rotation,
                                    i,
                                    j,
                                    k,
                                    l,
                                    Complex64::from_real(zstar[ni][l][k]),
                                )
                            })?;
                            zstar[sni][j][i] = sum.re;
                        }
                    }
                    done[sni] = true;
                }
            }
        }
    }
    for charge in &mut zstar[..n] {
        transform_charge(charge, group, 1)?;
    }
    Ok(())
}

pub fn generate_effective_charges(
    group: &Symmetry<'_>,
    sites: &Sites<'_>,
    zstar: &mut [Tensor],
) -> Result {
    charges(group, sites, zstar, true)
}

pub fn generate_effective_charges_c(
    group: &Symmetry<'_>,
    sites: &Sites<'_>,
    asr: bool,
    nasr: i32,
    zv: &[f64],
    ityp: &[i32],
    zstar: &mut [Tensor],
) -> Result {
    charges(group, sites, zstar, false)?;
    let n = extent(sites.nat);
    require(n, &[ityp.len()])?;
    for i in 0..3 {
        for na in 0..n {
            zstar[na][i][i] += zv[subscript(ityp[na], zv.len())?];
        }
    }
    if asr && nasr > 0 {
        let selected = subscript(nasr, n)?;
        for i in 0..3 {
            for j in 0..3 {
                let mut sumz = 0.0;
                for na in 0..n {
                    if na != selected {
                        sumz += zstar[na][j][i];
                    }
                }
                zstar[selected][j][i] = -sumz;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ph::geometry::GeometryError;

    const ID: Tensor = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    #[test]
    fn time_reversal_collapses_the_pair_of_interior_images() {
        let mut s = [[[0; 3]; 3]; 48];
        let mut invs = [0; 48];
        let mut t_rev = [0; 48];
        for i in 0..3 {
            s[0][i][i] = 1;
            s[1][i][i] = -1;
        }
        invs[..2].copy_from_slice(&[1, 2]);
        t_rev[1] = 1;
        let group = Symmetry {
            at: &ID,
            bg: &ID,
            nsym: 2,
            s: &s,
            invs: &invs,
            t_rev: &t_rev,
        };
        let xq = [0.25, 0.0, 0.0];
        let star = star_q(xq, &group).unwrap();
        assert_eq!((star.nq, star.imq), (2, 2));
        assert_eq!(star.sxq.get([1, 48]), Ok(&-0.25));
        assert!(star.sxq.get([1, 3]).is_err());
        let magnetic = star_q1(xq, &group).unwrap();
        assert_eq!((magnetic.nq, magnetic.imq), (1, 0));
        assert_eq!(set_giq(xq, &group, 1, true, false).unwrap().irotmq, 2);
        assert!(matches!(
            set_giq(xq, &group, 2, true, false),
            Err(GeometryError::Qe(QeError {
                routine: "set_giq",
                message: "problem with minus_q",
                code: 1
            }))
        ));
        assert_eq!(check_q_points_sym(&[xq], &group, [4, 1, 1]), Ok(true));
        assert_eq!(check_q_points_sym(&[xq], &group, [2, 1, 1]), Ok(false));
    }

    #[test]
    fn early_return_keeps_unrequested_labels_and_perturbations() {
        let mut labels = [FChar::from("unknown"); 3];
        let mut numbers = [-1; 3];
        let mut npert = [0; 3];
        let mut nirr = 0;
        let mut u = [Complex64::default(); 9];
        set_irr_nosym_new(
            &mut u,
            &mut npert,
            &mut nirr,
            1,
            false,
            &mut numbers,
            &mut labels,
        )
        .unwrap();
        assert_eq!(nirr, 3);
        assert_eq!(npert, [1; 3]);
        assert_eq!(numbers, [-1; 3]);
        assert_eq!(labels, [FChar::from("unknown"); 3]);
        assert_eq!(sym_def(3, &mut [], false, false, 1, 2, &[], &[]), Ok(()));
    }

    #[test]
    fn selected_acoustic_row_excludes_its_own_previous_values() {
        let mut matrix = [Complex64::from_real(2.0); 36];
        matrix[0].re = f64::NAN;
        matrix[3].im = 1.0;
        set_asr_c(2, 1, &mut matrix).unwrap();
        assert_eq!(matrix[0], Complex64 { re: -2.0, im: -1.0 });
        assert_eq!(matrix[3], Complex64 { re: 2.0, im: 1.0 });
    }
}
