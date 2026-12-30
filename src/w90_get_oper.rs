//! Operator Fourier transform and energy-window selection.
//! Wannier90 src/postw90/get_oper.F90 at 1d6b187374a2d50b509e5e79e2cab01a79ff7ce1.
//! Copyright (c) 1996-2020 The Wannier90 Developer Group and individual
//! contributors. GPL-2.0-or-later. Rust translation, 2026-12-30.

#![allow(non_snake_case, reason = "Preserve the Wannier90 Fourier convention")]

use crate::blas::rotations::divide;
use crate::fortran::FArray;
use crate::ph::geometry::translation_phase;
use crate::precision::{complex_product, complex_sum};
use crate::w90_matrix::{Matrix, dimension};
use crate::w90_operations::utility_zgemmm;
use crate::w90_postw90_common::{Result, check, operator_shape, zero_matrix};

pub fn fourier_q_to_R(
    op_q: &[Matrix],
    kpt_latt: &[[f64; 3]],
    irvec: &[[i32; 3]],
) -> Result<Vec<Matrix>> {
    fourier_sum(op_q, kpt_latt, irvec, false)
}

/// EPW normalises each phase before accumulation, while postw90 divides
/// only the final result. Preserve this rounding boundary at each call.
pub(crate) fn fourier_sum(
    op_q: &[Matrix],
    kpt_latt: &[[f64; 3]],
    irvec: &[[i32; 3]],
    normalize_phase: bool,
) -> Result<Vec<Matrix>> {
    let shape = operator_shape(op_q, kpt_latt.len())?;
    let num_kpts = f64::from(dimension(op_q.len())?);
    irvec
        .iter()
        .map(|ir| {
            let mut op_R = zero_matrix(shape)?;
            let out = op_R.defined_prefix_mut(op_R.len())?;
            for (&q, op) in kpt_latt.iter().zip(op_q) {
                let phase = translation_phase(q, ir.map(f64::from), true);
                let phase_fac = if normalize_phase {
                    divide(phase, num_kpts)
                } else {
                    phase
                };
                for (target, &entry) in out.iter_mut().zip(op.as_defined_slice()?) {
                    *target = complex_sum(*target, complex_product(phase_fac, entry));
                }
            }
            if !normalize_phase {
                for value in out {
                    *value = divide(*value, num_kpts);
                }
            }
            Ok(op_R)
        })
        .collect()
}

/// An absent window corresponds to the isolated-band case. An empty
/// disentangled window leaves win_min undefined in the original.
pub fn get_win_min(ik: i32, lwindow: Option<&FArray<bool, 2>>) -> Result<Option<i32>> {
    let Some(window) = lwindow else {
        return Ok(Some(1));
    };
    for j in 1..=dimension(window.shape()[0])? {
        if *window.get(window.rebase([j, ik])?)? {
            return Ok(Some(j));
        }
    }
    Ok(None)
}

/// The two matrix sections come from different k points and can have
/// unequal row counts. Each window starts at a one-based band index.
pub struct Gauge<'a> {
    pub ik: i32,
    pub ns: usize,
    pub v_matrix: &'a Matrix,
}

pub fn get_gauge_overlap_matrix(
    a: Gauge<'_>,
    b: Gauge<'_>,
    S_o: &Matrix,
    lwindow: Option<&FArray<bool, 2>>,
    eigval: &FArray<f64, 2>,
) -> Result<(Matrix, Matrix)> {
    use crate::w90_operations::OperationError;
    let first =
        |ik| get_win_min(ik, lwindow)?.ok_or(OperationError::Io("empty disentanglement window"));
    let (wm_a, wm_b) = (first(a.ik)?, first(b.ik)?);
    let num_wann = a.v_matrix.shape()[1];
    check(
        a.v_matrix.shape() == [a.ns, num_wann] && b.v_matrix.shape() == [b.ns, num_wann],
        "gauge dimensions",
    )?;
    let mut block = Matrix::uninitialized([a.ns, b.ns], [1; 2])?;
    let mut weights = Vec::with_capacity(a.ns);
    for i in 1..=dimension(a.ns)? {
        let row = wm_a
            .checked_add(i - 1)
            .ok_or(OperationError::Io("band index overflow"))?;
        weights.push(*eigval.get(eigval.rebase([row, a.ik])?)?);
        for j in 1..=dimension(b.ns)? {
            let col = wm_b
                .checked_add(j - 1)
                .ok_or(OperationError::Io("band index overflow"))?;
            block.set([i, j], *S_o.get(S_o.rebase([row, col])?)?)?;
        }
    }
    let mut S = Matrix::uninitialized([num_wann; 2], [1; 2])?;
    let mut H = Matrix::uninitialized([num_wann; 2], [1; 2])?;
    utility_zgemmm(
        a.v_matrix,
        b'C',
        &block,
        b'N',
        b.v_matrix,
        b'N',
        Some(&mut S),
        Some(&weights),
        Some(&mut H),
    )?;
    Ok((S, H))
}
