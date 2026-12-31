//! QE 7.6 PHonon/PH/rigid.f90. Copyright (C) 2001-2012 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "Preserve QE interfaces and index order"
)]

use super::geometry::{
    Cartesian, Result, Tensor, block, compact_dyn, hermitian_average, order, require, square_size,
    subscript,
};
use crate::cell::{cartesian_component, dot};
use crate::constants::{AMU_RY, e2, eps8, fpi};
use crate::fortran::format::Format;
use crate::fortran::stream::record;
use crate::fortran::{ArrayError, Complex64, extent};
use crate::precision::{complex_difference, complex_quotient, complex_sum, square};
use crate::pw::cdiagh;
use std::io::Write;

/// A small directional dielectric response prints a warning. The IFC
/// variant returns silently for an exactly zero wave vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Splitting {
    Applied,
    Gamma,
    NoDirection,
}

impl Splitting {
    pub fn warning(self) -> Option<&'static str> {
        (self == Self::NoDirection)
            .then_some("     A direction for q was not specified:TO-LO splitting will be absent")
    }
}

fn nonanalytic(
    nat: i32,
    nat_blk: i32,
    itau_blk: &[i32],
    epsil: &Tensor,
    q: &Cartesian,
    zeu: &[Tensor],
    omega: f64,
    destination: &mut [Complex64],
    mesh: Option<[i32; 3]>,
) -> Result<Splitting> {
    if mesh.is_some() && *q == [0.0; 3] {
        return Ok(Splitting::Gamma);
    }
    let qeq = dot(
        *q,
        std::array::from_fn(|i| cartesian_component(epsil, q, i)),
    );
    if qeq < eps8 {
        return Ok(Splitting::NoDirection);
    }
    require(square_size(order(nat)?)?, &[destination.len()])?;
    let nat = extent(nat);
    let nat_blk = extent(nat_blk);
    require(nat, &[itau_blk.len()])?;
    require(nat_blk, &[zeu.len()])?;
    let count = mesh
        .map(|[nr1, nr2, nr3]| {
            nr1.checked_mul(nr2)
                .and_then(|v| v.checked_mul(nr3))
                .ok_or(ArrayError::SizeOverflow)
        })
        .transpose()?;
    for na in 0..nat {
        let na_blk = subscript(itau_blk[na], nat_blk)?;
        for nb in 0..nat {
            let nb_blk = subscript(itau_blk[nb], nat_blk)?;
            let mut zag = [0.0; 3];
            let mut zbg = [0.0; 3];
            for i in 0..3 {
                zag[i] = dot(*q, zeu[na_blk][i]);
                zbg[i] = dot(*q, zeu[nb_blk][i]);
            }
            for i in 0..3 {
                for j in 0..3 {
                    let value = fpi * e2 * zag[i] * zbg[j] / qeq / omega;
                    let entry = &mut destination[block(nat, na, nb) + i + 3 * j];
                    if let Some(divisor) = count {
                        *entry = Complex64::from_real(value / f64::from(divisor));
                    } else {
                        *entry = complex_sum(*entry, Complex64::from_real(value));
                    }
                }
            }
        }
    }
    Ok(Splitting::Applied)
}

pub fn nonanal(
    nat: i32,
    nat_blk: i32,
    itau_blk: &[i32],
    epsil: &Tensor,
    q: &Cartesian,
    zeu: &[Tensor],
    omega: f64,
    r#dyn: &mut [Complex64],
) -> Result<Splitting> {
    nonanalytic(nat, nat_blk, itau_blk, epsil, q, zeu, omega, r#dyn, None)
}

#[allow(unused_variables, reason = "The reference updates only f_of_q")]
pub fn nonanal_ifc(
    nat: i32,
    nat_blk: i32,
    itau_blk: &[i32],
    epsil: &Tensor,
    q: &Cartesian,
    zeu: &[Tensor],
    omega: f64,
    r#dyn: &mut [Complex64],
    nr1: i32,
    nr2: i32,
    nr3: i32,
    f_of_q: &mut [Complex64],
) -> Result<Splitting> {
    nonanalytic(
        nat,
        nat_blk,
        itau_blk,
        epsil,
        q,
        zeu,
        omega,
        f_of_q,
        Some([nr1, nr2, nr3]),
    )
}

/// Diagonalize the matrix dyn(3,3,nat,nat) after making it Hermitian. The
/// masses amass of the species are in atomic mass units. The result is the
/// squared frequencies w2(3*nat) in Ry^2 and the displacements
/// z(3*nat,3*nat), which are the eigenvectors divided by the square root of
/// the masses. The eigenproblem of cdiagh2 is the one solved by cdiagh.
pub fn dyndiag(
    nat: usize,
    amass: &[f64],
    ityp: &[usize],
    r#dyn: &[Complex64],
    output: &mut impl Write,
) -> crate::pw::electrons::Result<(Vec<f64>, Vec<Complex64>)> {
    if ityp.len() != nat || ityp.iter().any(|&nt| nt >= amass.len()) {
        return Err("dyndiag: an atom without a species or a mass".into());
    }
    let nat3 = 3 * nat;
    let mut dyn2 = vec![Complex64::default(); nat3 * nat3];
    compact_dyn(i32::try_from(nat)?, &mut dyn2, r#dyn)?;
    // Impose hermiticity.
    let modulus = |entry: Complex64| entry.re.hypot(entry.im);
    let (mut diff, mut difrel) = (0.0, 0.0);
    for i in 0..nat3 {
        dyn2[i + nat3 * i] = Complex64::from_real(dyn2[i + nat3 * i].re);
        for j in 0..i {
            let (ij, ji) = (i + nat3 * j, j + nat3 * i);
            let dif1 = modulus(complex_difference(dyn2[ij], dyn2[ji].conj()));
            let (first, second) = (modulus(dyn2[ij]), modulus(dyn2[ji]));
            if dif1 > diff && first.max(second) > 1.0e-6 {
                diff = dif1;
                difrel = diff / first.min(second);
            }
            dyn2[ij] = hermitian_average(dyn2[ij], dyn2[ji]);
            dyn2[ji] = dyn2[ij].conj();
        }
    }
    if diff > 1.0e-6 {
        let format = Format::parse(
            br#"(5x,"Max |d(i,j)-d*(j,i)| = ",f9.6,/,5x,"Max |d(i,j)-d*(j,i)|/|d(i,j)|: ",f8.4,"%")"#,
        )?;
        record(output, &format, &[diff, difrel * 100.0])?;
    }
    // Divide by the square root of the masses.
    let mass = |mode: usize| amass[ityp[mode / 3]];
    for (index, entry) in dyn2.iter_mut().enumerate() {
        let factor = AMU_RY * (mass(index % nat3) * mass(index / nat3)).sqrt();
        *entry = complex_quotient(*entry, Complex64::from_real(factor));
    }
    let mut w2 = vec![0.0; nat3];
    let mut z = vec![Complex64::default(); nat3 * nat3];
    cdiagh(nat3, &dyn2, nat3, &mut w2, &mut z)?;
    for (index, entry) in z.iter_mut().enumerate() {
        let factor = (AMU_RY * mass(index % nat3)).sqrt();
        *entry = complex_quotient(*entry, Complex64::from_real(factor));
    }
    Ok((w2, z))
}

pub fn remove_dyn_interaction(d: &mut [Complex64], na_: i32) -> Result {
    require(square_size(order(na_)?)?, &[d.len()])?;
    let na_ = extent(na_);
    for ia in 0..na_ {
        let mut norm = 0.0;
        let start = block(na_, ia, ia);
        let z = &d[start..start + 9];
        for ipol in 0..3 {
            let diagonal = z[4 * ipol];
            norm = norm + square(diagonal.re) + square(diagonal.im);
            for jpol in ipol + 1..3 {
                let entry = z[ipol + 3 * jpol];
                // Only the real part is doubled in the source.
                norm = norm + 2.0 * square(entry.re) + square(entry.im);
            }
        }
        if norm < eps8 {
            for start in (0..na_)
                .map(|nb| block(na_, ia, nb))
                .chain((0..na_).map(|na| block(na_, na, ia)))
            {
                d[start..start + 9].fill(Complex64::default());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::precision::complex_product;

    /// Two atoms joined along x by the force constant k.
    fn spring(k: f64) -> Vec<Complex64> {
        let mut r#dyn = vec![Complex64::default(); 36];
        for (na, nb, value) in [(0, 0, k), (1, 1, k), (0, 1, -k), (1, 0, -k)] {
            r#dyn[block(2, na, nb)] = Complex64::from_real(value);
        }
        r#dyn
    }

    #[test]
    fn displacements_are_eigenvectors_divided_by_the_root_of_the_masses() {
        let (k, amass) = (0.25, [4.0, 12.0]);
        let mut output = Vec::new();
        let (w2, z) = dyndiag(2, &amass, &[1, 0], &spring(k), &mut output).unwrap();
        assert!(output.is_empty());
        // The reduced mass of 4 and 12 is 3.
        let optical = k / (3.0 * AMU_RY);
        assert!(w2[..5].iter().all(|w2| w2.abs() < 1.0e-14 * optical));
        assert!((w2[5] - optical).abs() < 1.0e-13 * optical);
        // The atoms move against each other with the center of mass at rest,
        // and the mode is normalized with the masses. Its phase is free.
        let (first, second) = (z[30], z[33]);
        let product = complex_product(first, second.conj());
        let norms = [first, second].map(|z| square(z.re) + square(z.im));
        assert!((product.re + 3.0 * norms[0]).abs() < 1.0e-13 * norms[0]);
        assert!(product.im.abs() < 1.0e-13 * norms[0]);
        let norm = AMU_RY * (12.0 * norms[0] + 4.0 * norms[1]);
        assert!((norm - 1.0).abs() < 1.0e-13);
    }

    #[test]
    fn a_matrix_that_is_not_hermitian_is_averaged_and_reported() {
        let k = 0.25;
        let mut r#dyn = spring(k);
        r#dyn[block(2, 0, 1)].re = -k + 0.001;
        r#dyn[block(2, 1, 0)].re = -k - 0.001;
        r#dyn[block(2, 0, 0)].im = 0.5;
        let mut output = Vec::new();
        let (w2, _) = dyndiag(2, &[1.0], &[0, 0], &r#dyn, &mut output).unwrap();
        assert!((w2[5] * AMU_RY - 2.0 * k).abs() < 1.0e-13);
        assert_eq!(
            String::from_utf8(output).unwrap(),
            "     Max |d(i,j)-d*(j,i)| =  0.002000\n     \
             Max |d(i,j)-d*(j,i)|/|d(i,j)|:   0.8032%\n"
        );
    }

    #[test]
    fn every_atom_needs_a_mass() {
        let mut output = Vec::new();
        assert!(dyndiag(2, &[1.0], &[0, 1], &spring(1.0), &mut output).is_err());
        assert!(dyndiag(2, &[1.0], &[0], &spring(1.0), &mut output).is_err());
    }
}
