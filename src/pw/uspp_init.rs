//! QE 7.6 PW/src/init_us_2.f90, Copyright (C) 2001-2021 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::nonlocal::{AtomicProjectors, ProjectorError, StructureFactors, init_us_2_acc};
use crate::fortran::{Complex64, FArray};

/// One PW call's module variables for the scalar CPU dispatch.
pub struct ProjectorContext<'a> {
    pub atom: &'a AtomicProjectors,
    pub npwx: usize,
    pub g: &'a FArray<f64, 2>,
    pub phases: &'a StructureFactors,
    pub tau: [f64; 3],
    pub tpiba: f64,
}

pub fn init_us_2(
    igk_: &[i32],
    q_: [f64; 3],
    context: ProjectorContext<'_>,
) -> Result<Vec<Complex64>, ProjectorError> {
    let ProjectorContext {
        atom,
        npwx,
        g,
        phases,
        tau,
        tpiba,
    } = context;
    init_us_2_acc(atom, npwx, igk_, q_, g, phases, tau, tpiba)
}
