//! PHonon/PH from QE 7.6, GPL-2.0-or-later. Rust translation, 2026-12-30.
//! generate_dynamical_matrix_c.f90, Copyright (C) 2003-2010 Quantum ESPRESSO group.
//! check_if_partial_dyn.f90, Copyright (C) 2012 Quantum ESPRESSO group.
//! rigid.f90 and matdyn.f90, Copyright (C) 2001-2012 Quantum ESPRESSO group.
//! do_q2r.f90, Copyright (C) 2001-2024 Quantum ESPRESSO group.
//! The projected DOS in matdyn.f90 credits thermo_pw/src/generalized_phdos.f90.
//!
//! Atom labels and symmetry numbers are one-based. Tensor columns and
//! atom-pair blocks follow the storage convention in `ph::geometry`.
#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    reason = "Retain PHonon arguments and reduction order"
)]

use super::geometry::{
    Image, Result, Tensor, block, compact_dyn, order, require, rotated_term, scompact_dyn,
    square_size, subscript, tensor_entry, trntnsc,
};
use crate::constants::eps6;
use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, Complex64, FArray, extent, workspace};
use crate::precision::complex_product;
use crate::smearing::w0gauss;
use std::ops::RangeInclusive;

/// Explicit inputs from the PHonon and PW modules used by check_if_partial_dyn.
pub struct PartialCalculation<'a> {
    pub nat: i32,
    pub irt: &'a [Image],
    pub nat_todo: i32,
    pub atomo: &'a [i32],
    pub nsymq: i32,
    pub start_irr: i32,
    pub last_irr: i32,
    pub ldiag: bool,
    pub modenum: i32,
}

fn mark_atoms(
    nat: usize,
    nat_todo: i32,
    atomo: &[i32],
    nsym: i32,
    irt: &[Image],
    ifat: &mut [i32],
    include_requested: bool,
) -> Result {
    require(extent(nat_todo), &[atomo.len()])?;
    let atomo = &atomo[..extent(nat_todo)];
    let valid = |index: i32| index >= 1 && index as usize <= nat;
    if !include_requested && atomo.iter().any(|&index| !valid(index)) {
        return Err(QeError {
            routine: "set_ifat:",
            message: "internal error: atomo list is inconsistent",
            code: 1,
        }
        .into());
    }
    ifat.fill(0);
    for &na in atomo {
        if !valid(na) {
            return Err(QeError {
                routine: "phq_setup",
                message: "one of atoms to do (nat_todo) is < 0 or > nat",
                code: 1,
            }
            .into());
        }
        let atom = na as usize - 1;
        if include_requested {
            ifat[atom] = 1;
        }
        if nsym > 0 {
            require(extent(nsym), &[48])?;
            require(atom + 1, &[irt.len()])?;
            for isym in 0..extent(nsym) {
                ifat[subscript(irt[atom][isym], nat)?] = 1;
            }
        }
    }
    Ok(())
}

/// Mark only the symmetry images, as in the separate set_ifat entry.
pub fn set_ifat(
    nat: i32,
    nat_todo: i32,
    atomo: &[i32],
    nsym: i32,
    irt: &[Image],
    ifat: &mut [i32],
) -> Result {
    let nat = extent(nat);
    require(nat, &[ifat.len()])?;
    if nat_todo == 0 {
        ifat[..nat].fill(1);
        Ok(())
    } else {
        mark_atoms(nat, nat_todo, atomo, nsym, irt, &mut ifat[..nat], false)
    }
}

/// The length of the returned PACK result is nat_l.
pub fn set_local_atomo(
    nat: i32,
    nat_todo: i32,
    atomo: &[i32],
    nsym: i32,
    irt: &[Image],
) -> Result<Vec<i32>> {
    let mut ifat = workspace(extent(nat), ArrayError::AllocationFailure)?;
    set_ifat(nat, nat_todo, atomo, nsym, irt, &mut ifat)?;
    let nat_l = ifat.iter().filter(|&&flag| flag == 1).count();
    let mut atomo_l = workspace(nat_l, ArrayError::AllocationFailure)?;
    let selected = (1..=nat).filter(|&na| ifat[na as usize - 1] == 1);
    for (slot, na) in atomo_l.iter_mut().zip(selected) {
        *slot = na;
    }
    Ok(atomo_l)
}

/// comp_irr starts at zero, where PHonon records the dynmat0 contribution.
pub fn check_if_partial_dyn(
    u: &[Complex64],
    nirr: i32,
    npert: &[i32],
    comp_irr: &mut [bool],
    parameters: &PartialCalculation<'_>,
) -> Result {
    let PartialCalculation {
        nat,
        irt,
        nat_todo,
        atomo,
        nsymq,
        start_irr,
        last_irr,
        ldiag,
        modenum,
    } = *parameters;
    let m = order(nat)?;
    require(m + 1, &[comp_irr.len()])?;
    let comp_irr = &mut comp_irr[..=m];
    comp_irr.fill(false);
    comp_irr[0] = true;
    if modenum != 0 {
        comp_irr[subscript(modenum, m)? + 1] = true;
        return Ok(());
    }
    let nirr = extent(nirr);
    require(nirr, &[m])?;
    if nat_todo > 0 {
        let mut ifat = workspace(extent(nat), ArrayError::AllocationFailure)?;
        mark_atoms(extent(nat), nat_todo, atomo, nsymq, irt, &mut ifat, true)?;
        require(nirr, &[npert.len()])?;
        let mut imode0 = 0_i32;
        for irr in 1..=nirr {
            let next = imode0
                .checked_add(npert[irr - 1])
                .ok_or(ArrayError::SizeOverflow)?;
            for ipert in 1..=npert[irr - 1] {
                let mu = subscript(imode0 + ipert, m)?;
                for na in 0..extent(nat) {
                    if ifat[na] == 1 && !comp_irr[irr] {
                        for ipol in 0..3 {
                            let nu = 3 * na + ipol;
                            let offset = mu
                                .checked_mul(m)
                                .and_then(|v| v.checked_add(nu))
                                .ok_or(ArrayError::SizeOverflow)?;
                            let entry =
                                u.get(offset).ok_or(ArrayError::LinearIndexOutOfBounds {
                                    index: offset,
                                    size: u.len(),
                                })?;
                            if entry.re.hypot(entry.im) > eps6 {
                                comp_irr[irr] = true;
                            }
                        }
                    }
                }
            }
            imode0 = next;
        }
    } else {
        comp_irr.fill(true);
    }
    let last_irr_eff = if last_irr < 0 {
        nirr
    } else {
        extent(last_irr).min(nirr)
    };
    if start_irr > 1 {
        comp_irr[..=extent(start_irr - 1).min(nirr)].fill(false);
    }
    if last_irr_eff < nirr {
        comp_irr[last_irr_eff + 1..=nirr].fill(false);
    }
    if ldiag {
        comp_irr[0] = true;
    }
    Ok(())
}

/// Convert the independent sites to the crystal basis, assign each
/// destination once using the inverse operation, then return to Cartesian.
pub fn generate_dynamical_matrix(
    nat: i32,
    nsym: i32,
    s: &[[[i32; 3]; 3]; 48],
    invs: &Image,
    irt: &[Image],
    at: &Tensor,
    bg: &Tensor,
    n_diff_sites: i32,
    equiv_atoms: &[i32],
    has_equivalent: &[i32],
    r#dyn: &mut [Complex64],
) -> Result {
    let n = extent(nat);
    require(n, &[has_equivalent.len()])?;
    let no_equivalent_atoms = has_equivalent[..n].iter().all(|&flag| flag == 0);
    if no_equivalent_atoms {
        return Ok(());
    }
    let m = order(nat)?;
    let size = square_size(m)?;
    require(size, &[r#dyn.len()])?;
    let mut irreducible_dyn = workspace(size, ArrayError::AllocationFailure)?;
    scompact_dyn(nat, r#dyn, &mut irreducible_dyn)?;
    transform_blocks(n, &mut irreducible_dyn, at, bg, -1, Some(has_equivalent))?;
    let mut done = workspace::<bool, _>(size, ArrayError::AllocationFailure)?;
    r#dyn[..size].fill(Complex64::default());
    require(extent(nsym), &[48])?;
    require(extent(n_diff_sites), &[n, equiv_atoms.len()])?;
    require(n, &[irt.len()])?;
    for isym in 0..extent(nsym) {
        for na in 0..extent(n_diff_sites) {
            let ni = subscript(equiv_atoms[na], n)?;
            let sni = subscript(irt[ni][isym], n)?;
            for i in 0..3 {
                let smu_i = 3 * sni + i;
                for nj in 0..n {
                    let snj = subscript(irt[nj][isym], n)?;
                    for j in 0..3 {
                        let smu_j = 3 * snj + j;
                        let target = smu_i + m * smu_j;
                        if !done[target] {
                            let rotation = &s[subscript(invs[isym], 48)?];
                            r#dyn[target] = tensor_entry(|k, l| {
                                let entry = irreducible_dyn[block(n, ni, nj) + k + 3 * l];
                                rotated_term(rotation, i, j, k, l, entry)
                            })?;
                            done[target] = true;
                        }
                    }
                }
            }
        }
    }
    scompact_dyn(nat, r#dyn, &mut irreducible_dyn)?;
    transform_blocks(n, &mut irreducible_dyn, at, bg, 1, None)?;
    compact_dyn(nat, r#dyn, &irreducible_dyn)
}

pub(super) fn transform_blocks(
    n: usize,
    blocks: &mut [Complex64],
    at: &Tensor,
    bg: &Tensor,
    iflg: i32,
    skip: Option<&[i32]>,
) -> Result {
    for na in 0..n {
        if skip.is_some_and(|flags| flags[na] != 0) {
            continue;
        }
        for nb in 0..n {
            let first = block(n, na, nb);
            let work = (&mut blocks[first..first + 9])
                .try_into()
                .expect("complete atom block");
            trntnsc(work, at, bg, iflg)?;
        }
    }
    Ok(())
}

pub use super::rigid::{Splitting, nonanal, nonanal_ifc, remove_dyn_interaction};

/// Real scalar product of two Born effective charge tensors.
pub fn sp_zeu(zeu_u: &[Tensor], zeu_v: &[Tensor], nat: i32) -> Result<f64> {
    charge_product(
        zeu_u.as_flattened().as_flattened(),
        zeu_v.as_flattened().as_flattened(),
        nat,
    )
}

pub(super) fn charge_product(zeu_u: &[f64], zeu_v: &[f64], nat: i32) -> Result<f64> {
    let nat = extent(nat);
    require(
        nat.checked_mul(9).ok_or(ArrayError::SizeOverflow)?,
        &[zeu_u.len(), zeu_v.len()],
    )?;
    let mut scal = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            for na in 0..nat {
                let index = i + 3 * (j + 3 * na);
                scal += zeu_u[index] * zeu_v[index];
            }
        }
    }
    Ok(scal)
}

pub(super) type ForceConstants = FArray<f64, 7>;

pub(super) fn grid_shape(nr1: i32, nr2: i32, nr3: i32, nat: i32) -> [usize; 7] {
    [nr1, nr2, nr3, 3, 3, nat, nat].map(extent)
}

pub(super) fn grid(nr1: i32, nr2: i32, nr3: i32, nat: i32, actual: [usize; 7]) -> Result {
    let shape = grid_shape(nr1, nr2, nr3, nat);
    for (expected, actual) in shape.into_iter().zip(actual) {
        if actual != expected {
            return Err(ArrayError::LengthMismatch { expected, actual }.into());
        }
    }
    Ok(())
}

// The scalar products and ASR construction put n3 in the innermost loop.
pub(super) fn cells(nr1: i32, nr2: i32, nr3: i32, nat: i32) -> impl Iterator<Item = [i32; 4]> {
    (1..=nat).flat_map(move |nb| {
        (1..=nr1).flat_map(move |n1| {
            (1..=nr2).flat_map(move |n2| (1..=nr3).map(move |n3| [nb, n1, n2, n3]))
        })
    })
}

fn scalar_product(
    u: &ForceConstants,
    v: &ForceConstants,
    nr1: i32,
    nr2: i32,
    nr3: i32,
    nat: i32,
    components: RangeInclusive<i32>,
    atoms: RangeInclusive<i32>,
) -> Result<f64> {
    grid(nr1, nr2, nr3, nat, u.shape())?;
    grid(nr1, nr2, nr3, nat, v.shape())?;
    let mut scal = 0.0;
    for i in components {
        for j in 1..=3 {
            for na in atoms.clone() {
                for [nb, n1, n2, n3] in cells(nr1, nr2, nr3, nat) {
                    let index = [n1, n2, n3, i, j, na, nb];
                    scal += *u.get(u.rebase(index)?)? * *v.get(v.rebase(index)?)?;
                }
            }
        }
    }
    Ok(scal)
}

/// Dense scalar product used in the acoustic sum rule projection.
pub fn sp1(
    u: &ForceConstants,
    v: &ForceConstants,
    nr1: i32,
    nr2: i32,
    nr3: i32,
    nat: i32,
) -> Result<f64> {
    scalar_product(u, v, nr1, nr2, nr3, nat, 1..=3, 1..=nat)
}

/// V stores exactly two entries of a symmetry constraint. Each pair
/// in ind_v holds their two subscripts on the corresponding axis.
pub fn sp2(
    u: &ForceConstants,
    v: &[f64; 2],
    ind_v: &[[i32; 2]; 7],
    nr1: i32,
    nr2: i32,
    nr3: i32,
    nat: i32,
) -> Result<f64> {
    grid(nr1, nr2, nr3, nat, u.shape())?;
    let mut scal = 0.0;
    for i in 0..2 {
        let index = ind_v.map(|pair| pair[i]);
        scal += *u.get(u.rebase(index)?)? * v[i];
    }
    Ok(scal)
}

/// Only one component and atom of the first argument contribute.
pub fn sp3(
    u: &ForceConstants,
    v: &ForceConstants,
    i: i32,
    na: i32,
    nr1: i32,
    nr2: i32,
    nr3: i32,
    nat: i32,
) -> Result<f64> {
    scalar_product(u, v, nr1, nr2, nr3, nat, i..=i, na..=na)
}

/// Store the Hermitian part of one q point. INTENT(OUT) leaves every
/// other grid point undefined, even when the caller previously set it.
pub fn trasl(
    phid: &mut FArray<Complex64, 7>,
    phiq: &[Complex64],
    nq: i32,
    nr1: i32,
    nr2: i32,
    nr3: i32,
    nat: i32,
    m1: i32,
    m2: i32,
    m3: i32,
) -> Result {
    phid.undefine();
    grid(nr1, nr2, nr3, nat, phid.shape())?;
    let size = square_size(order(nat)?)?;
    let start = size
        .checked_mul(subscript(nq, 48)?)
        .ok_or(ArrayError::SizeOverflow)?;
    require(
        start.checked_add(size).ok_or(ArrayError::SizeOverflow)?,
        &[phiq.len()],
    )?;
    let n = extent(nat);
    for j1 in 0..3 {
        for j2 in 0..3 {
            for na1 in 0..n {
                for na2 in 0..n {
                    let entry = phiq[start + block(n, na1, na2) + j1 + 3 * j2];
                    let other = phiq[start + block(n, na2, na1) + j2 + 3 * j1];
                    let value = super::geometry::hermitian_average(entry, other);
                    let index = phid.rebase([
                        m1,
                        m2,
                        m3,
                        j1 as i32 + 1,
                        j2 as i32 + 1,
                        na1 as i32 + 1,
                        na2 as i32 + 1,
                    ])?;
                    phid.set(index, value)?;
                }
            }
        }
    }
    Ok(())
}

/// Atom-projected phonon density of states with Gaussian broadening.
/// The source includes the upper-triangle cross terms exactly once.
#[allow(non_snake_case, reason = "Preserve the original argument Ef")]
pub fn dos_broad(
    iatom: i32,
    nbndx: i32,
    nq: i32,
    et: &FArray<f64, 2>,
    zq: &FArray<f64, 3>,
    wq: &[f64],
    Ef: f64,
    degauss: f64,
) -> Result<f64> {
    let mut dos_broad = 0.0;
    let ngauss = 0;
    if nbndx > 0 && nq > 0 {
        require(extent(nq), &[wq.len()])?;
        let first = 3 * subscript(iatom, extent(nbndx) / 3)?;
        for ik in 1..=nq {
            for n in 1..=nbndx {
                let weight = w0gauss((Ef - *et.get(et.rebase([n, ik])?)?) / degauss, ngauss)?;
                let mode = |index| -> Result<Complex64> {
                    Ok(Complex64::from_real(*zq.get(zq.rebase([ik, index, n])?)?))
                };
                for ipol in 1..=3 {
                    let indi = first as i32 + ipol;
                    for jpol in ipol..=3 {
                        let indj = first as i32 + jpol;
                        let u1 = mode(indi)?;
                        let u2 = mode(indj)?;
                        let ufact = complex_product(u1, u2.conj()).re;
                        dos_broad += wq[ik as usize - 1] * ufact * weight;
                    }
                }
            }
        }
    }
    Ok(dos_broad / degauss)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ph::geometry::GeometryError;

    #[test]
    fn explicit_mode_precedes_invalid_atom_and_interval() {
        let mut parameters = PartialCalculation {
            nat: 1,
            irt: &[],
            nat_todo: 1,
            atomo: &[2],
            nsymq: 0,
            start_irr: 2,
            last_irr: 0,
            ldiag: false,
            modenum: 1,
        };
        let mut comp_irr = [true; 4];
        check_if_partial_dyn(&[], 1, &[], &mut comp_irr, &parameters).unwrap();
        assert_eq!(comp_irr, [true, true, false, false]);
        parameters.modenum = 0;
        assert!(matches!(
            check_if_partial_dyn(&[], 1, &[], &mut comp_irr, &parameters),
            Err(GeometryError::Qe(QeError {
                routine: "phq_setup",
                code: 1,
                ..
            }))
        ));
        assert!(matches!(
            set_local_atomo(1, 1, &[2], 0, &[]),
            Err(GeometryError::Qe(QeError {
                routine: "set_ifat:",
                code: 1,
                ..
            }))
        ));
    }

    #[test]
    fn mode_threshold_excludes_equality_and_keeps_diagonalization() {
        let parameters = PartialCalculation {
            nat: 1,
            irt: &[],
            nat_todo: 1,
            atomo: &[1],
            nsymq: 0,
            start_irr: 2,
            last_irr: -1,
            ldiag: true,
            modenum: 0,
        };
        let mut modes = [Complex64::default(); 9];
        modes[0].re = 1.0;
        modes[3].im = eps6;
        modes[6].im = f64::from_bits(eps6.to_bits() + 1);
        let mut mask = [false; 4];
        check_if_partial_dyn(&modes, 3, &[1; 3], &mut mask, &parameters).unwrap();
        assert_eq!(mask, [true, false, false, true]);
    }

    #[test]
    fn zero_direction_is_silent_only_for_ifc() {
        let epsil = [[0.0; 3]; 3];
        let q = [0.0; 3];
        let mut f_of_q = [Complex64::from_real(7.0); 9];
        let status = nonanal_ifc(
            1,
            1,
            &[],
            &epsil,
            &q,
            &[],
            1.0,
            &mut [],
            1,
            1,
            1,
            &mut f_of_q,
        )
        .unwrap();
        assert_eq!(status, Splitting::Gamma);
        assert_eq!(status.warning(), None);
        assert_eq!(
            nonanal(1, 1, &[], &epsil, &q, &[], 1.0, &mut f_of_q),
            Ok(Splitting::NoDirection)
        );
        assert_eq!(f_of_q, [Complex64::from_real(7.0); 9]);
    }

    #[test]
    fn only_the_real_part_of_the_upper_block_gets_a_factor_of_two() {
        let mut d = [Complex64::from_real(1.0); 36];
        d[..9].fill(Complex64::default());
        d[3].im = 0.75e-4;
        d[1].re = 8.0;
        remove_dyn_interaction(&mut d, 2).unwrap();
        assert_eq!(&d[..27], &[Complex64::default(); 27]);
        assert_eq!(&d[27..], &[Complex64::from_real(1.0); 9]);
    }

    #[test]
    fn trasl_undefines_every_unassigned_grid_position() {
        let mut phid = FArray::from_vec(
            [2, 1, 1, 3, 3, 1, 1],
            [0; 7],
            vec![Complex64::from_real(3.0); 18],
        )
        .unwrap();
        let mut phiq = [Complex64::default(); 9];
        phiq[1] = Complex64 { re: 4.0, im: 2.0 };
        trasl(&mut phid, &phiq, 1, 2, 1, 1, 1, 2, 1, 1).unwrap();
        assert!(!phid.defined()[0]);
        assert_eq!(phid.data()[3], Complex64 { re: 2.0, im: 1.0 });
        assert_eq!(phid.data()[7], phid.data()[3].conj());
    }
}
