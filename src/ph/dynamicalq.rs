//! QE 7.6 PHonon/PH/io_dyn_mat_old.f90, Module dynamicalq, Copyright (C)
//! 2001-2004 PWSCF group. GPL-2.0-or-later. Rust translation, 2026-12-31.

use super::dynmatrix::StarMatrix;
use super::io_dyn_mat::DynMatHeader;

/// The variables read from dynamical-matrix files that need dynamical
/// allocation. The arrays tau, ityp and zeu of the original are the fields
/// tau, ityp and zstareu of the header.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DynamicalQ {
    /// Every q point of one file with its matrix phiq(3,3,nat,nat).
    pub phiq: Vec<StarMatrix>,
    pub header: DynMatHeader,
}
