//! QE 7.6 PHonon/PH/rigid.f90. Copyright (C) 2001-2012 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "Preserve QE interfaces and index order"
)]

use super::geometry::{Cartesian, Result, Tensor, block, order, require, square_size, subscript};
use crate::cell::{cartesian_component, dot};
use crate::constants::{e2, eps8, fpi};
use crate::fortran::{ArrayError, Complex64, extent};
use crate::precision::{complex_sum, square};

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
