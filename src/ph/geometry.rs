//! Mode geometry and dynamical matrix operations from QE 7.6 PHonon/PH.
//! find_mode_sym.f90, Copyright (C) 2006-2011 Quantum ESPRESSO group.
//! rotate_pattern_add.f90, Copyright (C) 2012 Quantum ESPRESSO group.
//! find_equiv_sites.f90, Copyright (C) 2003 PWSCF group.
//! trntnsc.f90 and rotate_and_add_dyn.f90, Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Flat slices follow Fortran storage order, with the first index fastest.
//! Fixed matrices are arrays of columns. The atom maps use one-based
//! symmetry and atom numbers, including for non-identity permutations.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    reason = "Keep QE indices, loop order and procedure arguments"
)]

use crate::blas::{VectorError, ZCOPY, ZDOTU, ZGEMM, matrix::MatrixError};
use crate::cell::dot;
use crate::constants::{eps4, tpi};
use crate::fortran::{ArrayError, Complex64, extent, workspace};
use crate::precision::{complex_product, complex_real_product, complex_sum, real_complex_product};
use std::cell::Cell;

crate::diagnostics::wrap_errors! {
/// Additional Rust errors for invalid storage, integer bounds and BLAS calls.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum GeometryError {
    Array(ArrayError),
    Matrix(MatrixError),
    Vector(VectorError),
    Qe(crate::diagnostics::QeError),
    Pw(crate::pw::PwKernelError),
}
}

impl std::fmt::Display for GeometryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PHonon geometry: {self:?}")
    }
}

impl std::error::Error for GeometryError {}

pub(super) type Result<T = ()> = std::result::Result<T, GeometryError>;
pub(super) type Cartesian = [f64; 3];
pub(super) type Tensor = [Cartesian; 3];
pub(super) type Image = [i32; 48];
pub(super) type Translations = [Cartesian; 48];

pub(super) fn require(required: usize, lengths: &[usize]) -> Result {
    if let Some(&actual) = lengths.iter().find(|&&len| len < required) {
        return Err(ArrayError::LengthMismatch {
            expected: required,
            actual,
        }
        .into());
    }
    Ok(())
}

pub(crate) fn subscript(index: i32, length: usize) -> Result<usize> {
    if index < 1 || index as usize > length {
        return Err(ArrayError::IndexOutOfBounds {
            axis: 0,
            index,
            lower: 1,
            extent: length,
        }
        .into());
    }
    Ok(index as usize - 1)
}

pub(super) fn order(nat: i32) -> Result<usize> {
    nat.checked_mul(3)
        .map(extent)
        .ok_or(ArrayError::SizeOverflow.into())
}

pub(super) fn square_size(n: usize) -> Result<usize> {
    n.checked_mul(n).ok_or(ArrayError::SizeOverflow.into())
}

pub(super) fn difference(left: Cartesian, right: Cartesian) -> Cartesian {
    std::array::from_fn(|i| left[i] - right[i])
}

pub(crate) fn translation_phase(xq: Cartesian, shift: Cartesian, conjugate: bool) -> Complex64 {
    let arg = dot(xq, shift) * tpi;
    let phase = Complex64 {
        re: arg.cos(),
        im: arg.sin(),
    };
    if conjugate { phase.conj() } else { phase }
}

/// Test collinearity relative to the first two atoms. The strict angular
/// cutoff accepts either orientation. The original division requires
/// nonzero displacements for a defined comparison.
pub fn is_linear(nat: i32, tau: &[Cartesian]) -> Result<bool> {
    if nat <= 2 {
        return Ok(true);
    }
    let nat = extent(nat);
    require(nat, &[tau.len()])?;
    let u = difference(tau[1], tau[0]);
    let umod = dot(u, u).sqrt();
    let mut is_linear = true;
    for na in 2..nat {
        let v = difference(tau[na], tau[0]);
        let vmod = dot(v, v).sqrt();
        is_linear &= (1.0 - dot(u, v).abs() / umod / vmod).abs() < eps4;
    }
    Ok(is_linear)
}

/// Form equivalence classes in the order of the first representative.
/// Only active entries of n_equiv_atoms and equiv_atoms are assigned.
pub fn find_equiv_sites(
    nat: i32,
    nsym: i32,
    irt: &[Image],
    has_equivalent: &mut [i32],
    n_diff_sites: &mut i32,
    n_equiv_atoms: &mut [i32],
    equiv_atoms: &mut [i32],
) -> Result {
    let nat = extent(nat);
    let nsym = extent(nsym);
    *n_diff_sites = 0;
    require(nat, &[has_equivalent.len(), n_equiv_atoms.len()])?;
    require(square_size(nat)?, &[equiv_atoms.len()])?;
    if nat > 1 && nsym > 0 {
        require(nat, &[irt.len()])?;
        require(nsym, &[48])?;
    }
    has_equivalent[..nat].fill(0);
    for na in 0..nat {
        if has_equivalent[na] != 0 {
            continue;
        }
        let site = *n_diff_sites as usize;
        *n_diff_sites += 1;
        n_equiv_atoms[site] = 1;
        equiv_atoms[site] = na as i32 + 1;
        for nb in na + 1..nat {
            for ns in 0..nsym {
                if irt[nb][ns] == na as i32 + 1 {
                    has_equivalent[nb] = 1;
                    let column = n_equiv_atoms[site] as usize;
                    n_equiv_atoms[site] += 1;
                    equiv_atoms[site + nat * column] = nb as i32 + 1;
                    break;
                }
            }
        }
    }
    Ok(())
}

/// Rotate each mode using the inverse symmetry index and the positive phase.
pub fn rotate_mod(
    mode: &[Complex64],
    rmode: &mut [Complex64],
    sr: &Tensor,
    irt: &[Image],
    rtau: &[Translations],
    xq: &Cartesian,
    nat: i32,
    irot: i32,
) -> Result {
    let m = order(nat)?;
    let size = square_size(m)?;
    require(size, &[mode.len(), rmode.len()])?;
    rmode[..size].fill(Complex64::default());
    let nat = extent(nat);
    if nat == 0 {
        return Ok(());
    }
    require(nat, &[irt.len(), rtau.len()])?;
    let irot = subscript(irot, 48)?;
    for na in 0..nat {
        let nb = subscript(irt[na][irot], nat)?;
        let phase = translation_phase(*xq, rtau[na][irot], false);
        for ipol in 0..3 {
            let mu_i = 3 * na + ipol;
            for jpol in 0..3 {
                let mu_j = 3 * nb + jpol;
                for col in 0..m {
                    let term = real_complex_product(sr[jpol][ipol], mode[mu_j + m * col]);
                    let entry = &mut rmode[mu_i + m * col];
                    *entry = complex_sum(*entry, complex_product(term, phase));
                }
            }
        }
    }
    Ok(())
}

// Both tensor transforms walk i, j, k, l in that order. Only the operand
// order inside each product and the destination update differ.
fn tensor_sum(
    term: impl Fn(usize, usize, usize, usize) -> Result<Complex64>,
    mut store: impl FnMut(usize, usize, Complex64),
) -> Result {
    for i in 0..3 {
        for j in 0..3 {
            let work = tensor_entry(|k, l| term(i, j, k, l))?;
            store(i, j, work);
        }
    }
    Ok(())
}

pub(super) fn tensor_entry(term: impl Fn(usize, usize) -> Result<Complex64>) -> Result<Complex64> {
    accumulate_tensor_entry(Complex64::default(), term)
}

pub(super) fn accumulate_tensor_entry(
    mut work: Complex64,
    term: impl Fn(usize, usize) -> Result<Complex64>,
) -> Result<Complex64> {
    for k in 0..3 {
        for l in 0..3 {
            work = complex_sum(work, term(k, l)?);
        }
    }
    Ok(work)
}

pub(super) fn hermitian_average(entry: Complex64, other: Complex64) -> Complex64 {
    real_complex_product(0.5, complex_sum(entry, other.conj()))
}

pub(super) fn rotated_term(
    s: &[[i32; 3]; 3],
    i: usize,
    j: usize,
    k: usize,
    l: usize,
    value: Complex64,
) -> Result<Complex64> {
    let factor = s[k][i]
        .checked_mul(s[l][j])
        .ok_or(ArrayError::SizeOverflow)?;
    Ok(real_complex_product(f64::from(factor), value))
}

/// Transform a single 3 by 3 complex tensor. Positive iflg selects the
/// reciprocal basis, other values select the direct basis.
pub fn trntnsc(phi: &mut [Complex64; 9], at: &Tensor, bg: &Tensor, iflg: i32) -> Result {
    let mut wrk = [Complex64::default(); 9];
    let copy = |from: &mut [Complex64; 9], to: &mut [Complex64; 9]| {
        ZCOPY(
            9,
            Cell::from_mut(&mut from[..]).as_slice_of_cells(),
            1,
            Cell::from_mut(&mut to[..]).as_slice_of_cells(),
            1,
        )
    };
    if iflg > 0 {
        copy(phi, &mut wrk)?;
    }
    let (source, target) = if iflg > 0 {
        (&wrk[..], &mut phi[..])
    } else {
        (&phi[..], &mut wrk[..])
    };
    let basis = |i: usize, k: usize| if iflg > 0 { bg[k][i] } else { at[i][k] };
    tensor_sum(
        |i, j, k, l| {
            let first = complex_real_product(source[k + 3 * l], basis(i, k));
            Ok(complex_real_product(first, basis(j, l)))
        },
        |i, j, value| target[i + 3 * j] = value,
    )?;
    if iflg <= 0 {
        copy(&mut wrk, phi)?;
    }
    Ok(())
}

// Column-major phi(icart,jcart,na,nb) with zero-based arguments.
pub(super) fn block(nat: usize, na: usize, nb: usize) -> usize {
    9 * (na + nat * nb)
}

/// Apply one crystal symmetry and accumulate into the permuted atom pair.
pub fn rotate_and_add_dyn(
    phi: &[Complex64],
    phi2: &mut [Complex64],
    nat: i32,
    isym: i32,
    s: &[[[i32; 3]; 3]; 48],
    invs: &Image,
    irt: &[Image],
    rtau: &[Translations],
    sxq: &Cartesian,
) -> Result {
    let size = square_size(order(nat)?)?;
    require(size, &[phi.len(), phi2.len()])?;
    let nat = extent(nat);
    require(nat, &[irt.len(), rtau.len()])?;
    let isym = subscript(isym, 48)?;
    let ism1 = subscript(invs[isym], 48)?;
    for na in 0..nat {
        for nb in 0..nat {
            let sna = subscript(irt[na][isym], nat)?;
            let snb = subscript(irt[nb][isym], nat)?;
            let shift = difference(rtau[na][isym], rtau[nb][isym]);
            let phase = translation_phase(*sxq, shift, true);
            tensor_sum(
                |i, j, k, l| {
                    let first =
                        rotated_term(&s[ism1], i, j, k, l, phi[block(nat, na, nb) + k + 3 * l])?;
                    Ok(complex_product(first, phase))
                },
                |i, j, work| {
                    let dest = &mut phi2[block(nat, sna, snb) + i + 3 * j];
                    *dest = complex_sum(*dest, work);
                },
            )?;
        }
    }
    Ok(())
}

fn transform_layout(
    nat: i32,
    source: usize,
    destination: usize,
    mut store: impl FnMut(usize, usize),
) -> Result {
    let m = order(nat)?;
    let size = square_size(m)?;
    require(size, &[source, destination])?;
    let nat = extent(nat);
    for na in 0..nat {
        for icart in 0..3 {
            let imode = 3 * na + icart;
            for nb in 0..nat {
                for jcart in 0..3 {
                    let jmode = 3 * nb + jcart;
                    store(imode + m * jmode, block(nat, na, nb) + icart + 3 * jcart);
                }
            }
        }
    }
    Ok(())
}

/// Gather the Cartesian atom-pair blocks into the mode matrix.
pub fn compact_dyn(nat: i32, r#dyn: &mut [Complex64], phi: &[Complex64]) -> Result {
    transform_layout(nat, phi.len(), r#dyn.len(), |mode, cart| {
        r#dyn[mode] = phi[cart]
    })
}

/// Scatter the mode matrix into Cartesian atom-pair blocks.
pub fn scompact_dyn(nat: i32, r#dyn: &[Complex64], phi: &mut [Complex64]) -> Result {
    transform_layout(nat, r#dyn.len(), phi.len(), |mode, cart| {
        phi[cart] = r#dyn[mode]
    })
}

/// With one column the Cartesian and compact offsets coincide.
pub fn compact_epf(nat: i32, r#dyn: &mut [Complex64], phi: &[Complex64]) -> Result {
    let m = order(nat)?;
    require(m, &[phi.len(), r#dyn.len()])?;
    r#dyn[..m].copy_from_slice(&phi[..m]);
    Ok(())
}

/// Rotate an electron-phonon column using unconjugated row products.
pub fn epf_pattern_to_cart(
    nat: i32,
    u: &[Complex64],
    r#dyn: &[Complex64],
    phi: &mut [Complex64],
) -> Result {
    let m = order(nat)?;
    require(m, &[r#dyn.len(), phi.len()])?;
    require(square_size(m)?, &[u.len()])?;
    for i in 0..m {
        phi[i] = ZDOTU(m as i32, &u[i..], m as i32, r#dyn, 1)?;
    }
    Ok(())
}

// The first product always uses beta zero, followed by a normal or
// accumulating second product. PHonon uses 3*nat and EPW uses nbnd.
pub(crate) fn pattern_products(
    m: usize,
    u: &[Complex64],
    r#dyn: &[Complex64],
    out: &mut [Complex64],
    add: bool,
) -> Result {
    let n = i32::try_from(m).map_err(|_| ArrayError::SizeOverflow)?;
    let mut work = workspace(square_size(m)?, ArrayError::AllocationFailure)?;
    let one = Complex64::from_real(1.0);
    let zero = Complex64::default();
    let (right, left, beta) = if add {
        (b'N', b'C', one)
    } else {
        (b'C', b'N', zero)
    };
    ZGEMM(
        b'N', right, n, n, n, one, r#dyn, n, u, n, zero, &mut work, n,
    )?;
    ZGEMM(left, b'N', n, n, n, one, u, n, &work, n, beta, out, n)?;
    Ok(())
}

/// Add the Cartesian dynamical matrix expressed in the pattern basis.
pub fn rotate_pattern_add(
    nat: i32,
    u: &[Complex64],
    r#dyn: &mut [Complex64],
    dynwrk: &[Complex64],
) -> Result {
    pattern_products(order(nat)?, u, dynwrk, r#dyn, true)
}

/// Return the dynamical matrix in the Cartesian atom-pair layout.
pub fn dyn_pattern_to_cart(
    nat: i32,
    u: &[Complex64],
    r#dyn: &[Complex64],
    phi: &mut [Complex64],
) -> Result {
    let m = order(nat)?;
    let mut work2 = workspace(square_size(m)?, ArrayError::AllocationFailure)?;
    pattern_products(m, u, r#dyn, &mut work2, false)?;
    scompact_dyn(nat, &work2, phi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linearity_keeps_both_orientations_and_the_strict_cutoff() {
        assert_eq!(is_linear(2, &[]), Ok(true));
        let mut tau = [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [0.0, 1.0, 1.0]];
        assert_eq!(is_linear(3, &tau), Ok(true));
        tau[2][1] += 0.014;
        assert_eq!(is_linear(3, &tau), Ok(true));
        tau[2][1] += 0.001;
        assert_eq!(is_linear(3, &tau), Ok(false));
        assert!(is_linear(4, &tau).is_err());
    }

    #[test]
    fn equivalent_atoms_are_added_only_once_and_unused_slots_survive() {
        let mut irt = [[0; 48]; 3];
        for (i, atom) in irt.iter_mut().enumerate() {
            atom[..2].fill([3, 2, 1][i]);
        }
        let (mut flags, mut count, mut lengths, mut sites) = ([-1; 3], -1, [-1; 3], [-1; 9]);
        find_equiv_sites(3, 2, &irt, &mut flags, &mut count, &mut lengths, &mut sites).unwrap();
        assert_eq!((flags, count, lengths), ([0, 0, 1], 2, [2, 1, -1]));
        assert_eq!(sites, [1, 2, -1, 3, -1, -1, -1, -1, -1]);
    }

    #[test]
    fn complex_pattern_round_trip_preserves_the_atom_pair_layout() {
        let mut phi = [Complex64::default(); 36];
        phi[9 + 1 + 3 * 2] = Complex64 { re: 1.0, im: -0.5 };
        let mut modes = [Complex64::default(); 36];
        compact_dyn(2, &mut modes, &phi).unwrap();
        assert_eq!(modes[4 + 6 * 2], phi[16]);
        let mut restored = [Complex64::default(); 36];
        scompact_dyn(2, &modes, &mut restored).unwrap();
        assert_eq!(restored, phi);
        assert!(compact_dyn(2, &mut modes, &phi[..35]).is_err());
    }

    #[test]
    fn mode_rotation_uses_the_positive_phase_and_writes_the_permuted_row() {
        let mut mode = [Complex64::default(); 36];
        mode[3] = Complex64::from_real(2.0);
        let mut rmode = [Complex64::from_real(9.0); 36];
        let mut rtau = [[[0.0; 3]; 48]; 2];
        rtau[0][1][0] = 1.0;
        let sr = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        rotate_mod(
            &mode,
            &mut rmode,
            &sr,
            &[[2; 48], [1; 48]],
            &rtau,
            &[0.25, 0.0, 0.0],
            2,
            2,
        )
        .unwrap();
        assert!(rmode[0].re.abs() < 1.0e-15);
        assert_eq!(rmode[0].im, 2.0);
        assert!(rmode[1..].iter().all(|&z| z == Complex64::default()));
    }
}
