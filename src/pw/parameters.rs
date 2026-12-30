//! QE 7.6 Modules/parameters.f90, Copyright (C) 2001-2020 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.
#![allow(non_upper_case_globals, reason = "Keep the Fortran parameter names")]

/// Maximum stored k points, including both blocks for LSDA.
pub const npk: i32 = 40000;
/// Maximum number of atomic species.
pub const ntypx: i32 = 10;
pub const nsx: i32 = ntypx;
/// The DFT+U+V supercell bounds do not constrain the NC solver.
pub const natx: i32 = 50;
pub const sc_size: i32 = 1;
/// Maximum number of solvents in the RISM input.
pub const nsolx: i32 = 10;
