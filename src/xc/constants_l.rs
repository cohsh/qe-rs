// Derived from QE 7.6 XClib/qe_constants.f90, commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2020 Quantum ESPRESSO group. GNU GPL; see License.

//! The original `constants_l` declarations for XClib, with original spellings.
#![allow(
    non_upper_case_globals,
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "Retain upstream declaration spelling, literals and expression order"
)]

pub const pi: f64 = 3.14159265358979323846;
pub const tpi: f64 = 2.0 * pi;
pub const fpi: f64 = 4.0 * pi;
pub const sqrtpi: f64 = 1.77245385090551602729;
pub const sqrtpm1: f64 = 1.0 / sqrtpi;
pub const sqrt2: f64 = 1.41421356237309504880;
pub const H_PLANCK_SI: f64 = 6.62607015E-34;
pub const HARTREE_SI: f64 = 4.3597447222071E-18;
pub const BOHR_RADIUS_SI: f64 = 0.529177210903E-10;
pub const C_SI: f64 = 2.99792458E+8;
pub const AU_SEC: f64 = H_PLANCK_SI / tpi / HARTREE_SI;
pub const C_AU: f64 = C_SI / BOHR_RADIUS_SI * AU_SEC;
pub const eps4: f64 = 1.0E-4;
pub const eps6: f64 = 1.0E-6;
pub const eps8: f64 = 1.0E-8;
pub const eps12: f64 = 1.0E-12;
pub const eps14: f64 = 1.0E-14;
pub const eps16: f64 = 1.0E-16;
pub const eps24: f64 = 1.0E-24;
pub const eps32: f64 = 1.0E-32;
pub const gsmall: f64 = 1.0E-12;
pub const e2: f64 = 2.0;
