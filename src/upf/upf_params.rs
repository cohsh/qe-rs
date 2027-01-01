//! QE 7.6 upflib/upf_params.f90, Copyright (C) 2001-2020 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Limits of the angular momentum in pseudopotentials.

/// max non local angular momentum (l=0 to lmaxx)
pub const lmaxx: i32 = 4;
/// max number of angular momenta of Q
pub const lqmax: i32 = 2 * lmaxx + 1;
