// Derived from QE 7.6 upflib/upf_const.f90, commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2002-2006 Quantum ESPRESSO group. GNU GPL; see License.

//! Original `upf_const` declarations, retaining names, literals and order.
#![allow(
    non_upper_case_globals,
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "Retain upstream declaration spellings and reference literals"
)]

pub const pi: f64 = 3.14159265358979323846;
pub const tpi: f64 = 2.0 * pi;
pub const fpi: f64 = 4.0 * pi;
pub const sqrt2: f64 = 1.41421356237309504880;
pub const eps4: f64 = 1.0E-4;
pub const eps6: f64 = 1.0E-6;
pub const eps8: f64 = 1.0E-8;
pub const eps12: f64 = 1.0E-12;
pub const eps14: f64 = 1.0E-14;
pub const eps16: f64 = 1.0E-16;
pub const eps24: f64 = 1.0E-24;
pub const eps32: f64 = 1.0E-32;
pub const e2: f64 = 2.0;
