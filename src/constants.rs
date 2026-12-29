// Derived from QE 7.6 Modules/constants.f90.
// Copyright (C) 2002-2006 Quantum ESPRESSO group. See License.
// Rust translation: 2026-10-23. Source commit 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.

//! Pinned QE constants; preserve the reference literals and evaluation order.
#![allow(
    non_upper_case_globals,
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "Use QE reference literals, not replacement constants"
)]

pub const pi: f64 = 3.14159265358979323846;
pub const tpi: f64 = 2.0 * pi;
pub const fpi: f64 = 4.0 * pi;
pub const sqrtpi: f64 = 1.77245385090551602729;
pub const sqrtpm1: f64 = 1.0 / sqrtpi;
pub const sqrt2: f64 = 1.41421356237309504880;
pub const H_PLANCK_SI: f64 = 6.62607015E-34;
pub const K_BOLTZMANN_SI: f64 = 1.380649E-23;
pub const ELECTRON_SI: f64 = 1.602176634E-19;
pub const ELECTRONVOLT_SI: f64 = 1.602176634E-19;
pub const ELECTRONMASS_SI: f64 = 9.1093837015E-31;
pub const HARTREE_SI: f64 = 4.3597447222071E-18;
pub const RYDBERG_SI: f64 = HARTREE_SI / 2.0;
pub const BOHR_RADIUS_SI: f64 = 0.529177210903E-10;
pub const AMU_SI: f64 = 1.66053906660E-27;
pub const C_SI: f64 = 2.99792458E+8;
pub const MUNOUGHT_SI: f64 = fpi * 1.0E-7;
pub const EPSNOUGHT_SI: f64 = 1.0 / (MUNOUGHT_SI * (C_SI * C_SI));
pub const K_BOLTZMANN_AU: f64 = K_BOLTZMANN_SI / HARTREE_SI;
pub const K_BOLTZMANN_RY: f64 = K_BOLTZMANN_SI / RYDBERG_SI;
pub const AUTOEV: f64 = HARTREE_SI / ELECTRONVOLT_SI;
pub const RYTOEV: f64 = AUTOEV / 2.0;
pub const AMU_AU: f64 = AMU_SI / ELECTRONMASS_SI;
pub const AMU_RY: f64 = AMU_AU / 2.0;
pub const AU_SEC: f64 = H_PLANCK_SI / tpi / HARTREE_SI;
pub const AU_PS: f64 = AU_SEC * 1.0E+12;
pub const AU_GPA: f64 = HARTREE_SI / ((BOHR_RADIUS_SI * BOHR_RADIUS_SI) * BOHR_RADIUS_SI) / 1.0E+9;
pub const RY_KBAR: f64 = 10.0 * AU_GPA / 2.0;
pub const DEBYE_SI: f64 = 3.3356409519 * 1.0E-30;
pub const AU_DEBYE: f64 = ELECTRON_SI * BOHR_RADIUS_SI / DEBYE_SI;
pub const eV_to_kelvin: f64 = ELECTRONVOLT_SI / K_BOLTZMANN_SI;
pub const ry_to_kelvin: f64 = RYDBERG_SI / K_BOLTZMANN_SI;
pub const EVTONM: f64 = 1E+9 * H_PLANCK_SI * C_SI / ELECTRONVOLT_SI;
pub const RYTONM: f64 = 1E+9 * H_PLANCK_SI * C_SI / RYDBERG_SI;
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
pub const degspin: f64 = 2.0;
pub const BOHR_RADIUS_CM: f64 = BOHR_RADIUS_SI * 100.0;
pub const BOHR_RADIUS_ANGS: f64 = BOHR_RADIUS_CM * 1.0E8;
pub const ANGSTROM_AU: f64 = 1.0 / BOHR_RADIUS_ANGS;
pub const DIP_DEBYE: f64 = AU_DEBYE;
pub const AU_TERAHERTZ: f64 = AU_PS;
pub const AU_TO_OHMCMM1: f64 = 46000.0;
pub const RY_TO_THZ: f64 = 1.0 / AU_TERAHERTZ / fpi;
pub const RY_TO_GHZ: f64 = RY_TO_THZ * 1000.0;
pub const RY_TO_CMM1: f64 = 1.0E+10 * RY_TO_THZ / C_SI;
pub const AVOGADRO: f64 = 6.02214076e+23;

/// All 56 scalar constants in reference declaration order.
pub const ALL: [(&str, f64); 56] = [
    ("pi", pi),
    ("tpi", tpi),
    ("fpi", fpi),
    ("sqrtpi", sqrtpi),
    ("sqrtpm1", sqrtpm1),
    ("sqrt2", sqrt2),
    ("H_PLANCK_SI", H_PLANCK_SI),
    ("K_BOLTZMANN_SI", K_BOLTZMANN_SI),
    ("ELECTRON_SI", ELECTRON_SI),
    ("ELECTRONVOLT_SI", ELECTRONVOLT_SI),
    ("ELECTRONMASS_SI", ELECTRONMASS_SI),
    ("HARTREE_SI", HARTREE_SI),
    ("RYDBERG_SI", RYDBERG_SI),
    ("BOHR_RADIUS_SI", BOHR_RADIUS_SI),
    ("AMU_SI", AMU_SI),
    ("C_SI", C_SI),
    ("MUNOUGHT_SI", MUNOUGHT_SI),
    ("EPSNOUGHT_SI", EPSNOUGHT_SI),
    ("K_BOLTZMANN_AU", K_BOLTZMANN_AU),
    ("K_BOLTZMANN_RY", K_BOLTZMANN_RY),
    ("AUTOEV", AUTOEV),
    ("RYTOEV", RYTOEV),
    ("AMU_AU", AMU_AU),
    ("AMU_RY", AMU_RY),
    ("AU_SEC", AU_SEC),
    ("AU_PS", AU_PS),
    ("AU_GPA", AU_GPA),
    ("RY_KBAR", RY_KBAR),
    ("DEBYE_SI", DEBYE_SI),
    ("AU_DEBYE", AU_DEBYE),
    ("eV_to_kelvin", eV_to_kelvin),
    ("ry_to_kelvin", ry_to_kelvin),
    ("EVTONM", EVTONM),
    ("RYTONM", RYTONM),
    ("C_AU", C_AU),
    ("eps4", eps4),
    ("eps6", eps6),
    ("eps8", eps8),
    ("eps12", eps12),
    ("eps14", eps14),
    ("eps16", eps16),
    ("eps24", eps24),
    ("eps32", eps32),
    ("gsmall", gsmall),
    ("e2", e2),
    ("degspin", degspin),
    ("BOHR_RADIUS_CM", BOHR_RADIUS_CM),
    ("BOHR_RADIUS_ANGS", BOHR_RADIUS_ANGS),
    ("ANGSTROM_AU", ANGSTROM_AU),
    ("DIP_DEBYE", DIP_DEBYE),
    ("AU_TERAHERTZ", AU_TERAHERTZ),
    ("AU_TO_OHMCMM1", AU_TO_OHMCMM1),
    ("RY_TO_THZ", RY_TO_THZ),
    ("RY_TO_GHZ", RY_TO_GHZ),
    ("RY_TO_CMM1", RY_TO_CMM1),
    ("AVOGADRO", AVOGADRO),
];
