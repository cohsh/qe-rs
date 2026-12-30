//! Cartesian spin expectation values and projection onto a selected axis.
//! Wannier90 src/postw90/spin.F90 at 1d6b187374a2d50b509e5e79e2cab01a79ff7ce1.
//! Copyright (c) 1996-2020 The Wannier90 Developer Group and individual
//! contributors. GPL-2.0-or-later. Rust translation, 2026-12-30.

#![allow(non_snake_case, reason = "Retain the spin operator names")]

use crate::constants::pi;
use crate::precision::{complex_sum, real_complex_product};
use crate::w90_matrix::{Matrix, dimension};
use crate::w90_postw90_common::{RealSpace, Result, check, pw90common_fourier_R_to_k, zero_matrix};
use crate::w90_wan_ham::diagonal;

/// Reuse the eigensystem already computed at this k point.
pub struct SpinOperators<'a> {
    UU: &'a Matrix,
    SS: [Matrix; 3],
}

impl<'a> SpinOperators<'a> {
    pub fn at_k(
        mesh: &RealSpace<'_>,
        kpt: [f64; 3],
        UU: &'a Matrix,
        SS_R: [&[Matrix]; 3],
    ) -> Result<Self> {
        let transform = |i: usize| pw90common_fourier_R_to_k(mesh, kpt, SS_R[i], 0);
        let SS = [transform(0)?, transform(1)?, transform(2)?];
        check(
            SS.iter().all(|op| op.shape() == UU.shape()),
            "spin operator shape",
        )?;
        Ok(Self { UU, SS })
    }
}

pub fn spin_get_S(operators: &SpinOperators<'_>) -> Result<Vec<[f64; 3]>> {
    let n = operators.UU.shape()[0];
    let mut spin = vec![[0.; 3]; n];
    for (i, op) in operators.SS.iter().enumerate() {
        for (band, entry) in spin
            .iter_mut()
            .zip(diagonal(op, operators.UU, dimension(n)?)?)
        {
            band[i] = entry;
        }
    }
    Ok(spin)
}

pub fn spin_get_nk(
    operators: &SpinOperators<'_>,
    spin_axis_polar: f64,
    spin_axis_azimuth: f64,
) -> Result<Vec<f64>> {
    let conv = 180. / pi;
    let polar = spin_axis_polar / conv;
    let azimuth = spin_axis_azimuth / conv;
    let alpha = [
        polar.sin() * azimuth.cos(),
        polar.sin() * azimuth.sin(),
        polar.cos(),
    ];
    let mut SS_n = zero_matrix(operators.UU.shape())?;
    let values = SS_n.defined_prefix_mut(SS_n.len())?;
    for (i, value) in values.iter_mut().enumerate() {
        let scaled = |axis: usize| real_complex_product(alpha[axis], operators.SS[axis].data()[i]);
        *value = complex_sum(complex_sum(scaled(0), scaled(1)), scaled(2));
    }
    diagonal(&SS_n, operators.UU, dimension(operators.UU.shape()[0])?)
}
