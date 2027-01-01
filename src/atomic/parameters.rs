//! QE 7.6 atomic/src/parameters.f90, Copyright (C) 2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The largest numbers of configurations and states of the atomic program.

/// The maximum configuration number.
pub const ncmax1: usize = 10;
/// The maximum number of pseudo wavefunctions.
pub const nwfsx: usize = 17;
/// The maximum number of wavefunctions.
pub const nwfx: usize = 38;
