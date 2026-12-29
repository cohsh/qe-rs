//! Parameter conversions from QE 7.6 `Modules/latgen.f90` (GPL-2.0-or-later).
//! Copyright (C) 2001-2011 Quantum ESPRESSO group. See `License`.
//! Reference commit: `9f93ddec427d2b9a45bb72d828c6d324f62fcabd`.

use super::dot;
use crate::constants::BOHR_RADIUS_ANGS;
use crate::diagnostics::{InfoMessage, QeError};

/// Recover QE's cell parameters from vector-major lattice vectors in `alat` units.
pub fn at2celldm(ibrav: i32, alat: f64, vectors: [[f64; 3]; 3]) -> ([f64; 6], Vec<InfoMessage>) {
    let [a1, a2, a3] = vectors;
    let mut celldm = [0.0; 6];
    let mut messages = Vec::new();
    match ibrav {
        0 => celldm[0] = 1.0,
        1 => celldm[0] = dot(a1, a1).sqrt(),
        2 => celldm[0] = (dot(a1, a1) * 2.0).sqrt(),
        3 | -3 => celldm[0] = (dot(a1, a1) / 3.0).sqrt() * 2.0,
        4 | 6 => {
            celldm[0] = dot(a1, a1).sqrt();
            celldm[2] = dot(a3, a3).sqrt() / celldm[0];
        }
        5 | -5 => {
            celldm[0] = dot(a1, a1).sqrt();
            celldm[3] = dot(a1, a2) / celldm[0] / dot(a2, a2).sqrt();
        }
        7 => {
            celldm[0] = a1[0].abs() * 2.0;
            celldm[2] = (a1[2] / a1[0]).abs();
        }
        8 => {
            celldm[0] = dot(a1, a1).sqrt();
            celldm[1] = dot(a2, a2).sqrt() / celldm[0];
            celldm[2] = dot(a3, a3).sqrt() / celldm[0];
        }
        9 | -9 => {
            celldm[0] = a1[0].abs() * 2.0;
            celldm[1] = a2[1].abs() * 2.0 / celldm[0];
            celldm[2] = a3[2].abs() / celldm[0];
        }
        91 => {
            celldm[0] = dot(a1, a1).sqrt();
            celldm[1] = a2[1].abs() * 2.0 / celldm[0];
            celldm[2] = a3[2].abs() * 2.0 / celldm[0];
        }
        10 => {
            celldm[0] = a1[0].abs() * 2.0;
            celldm[1] = a2[1].abs() * 2.0 / celldm[0];
            celldm[2] = a3[2].abs() * 2.0 / celldm[0];
        }
        11 => {
            celldm[0] = a1[0].abs() * 2.0;
            celldm[1] = a1[1].abs() * 2.0 / celldm[0];
            celldm[2] = a1[2].abs() * 2.0 / celldm[0];
        }
        12 | -12 => {
            celldm[0] = dot(a1, a1).sqrt();
            celldm[1] = dot(a2, a2).sqrt() / celldm[0];
            celldm[2] = dot(a3, a3).sqrt() / celldm[0];
            if ibrav == 12 {
                celldm[3] = dot(a1, a2) / celldm[0] / dot(a2, a2).sqrt();
            } else {
                celldm[4] = dot(a1, a3) / celldm[0] / dot(a3, a3).sqrt();
            }
        }
        13 => {
            celldm[0] = a1[0].abs() * 2.0;
            celldm[1] = dot(a2, a2).sqrt() / celldm[0];
            celldm[2] = (a1[2] / a1[0]).abs();
            celldm[3] = a2[0] / a1[0] / celldm[1] / 2.0;
        }
        -13 => {
            celldm[0] = a1[0].abs() * 2.0;
            celldm[1] = (a2[1] / a2[0]).abs();
            celldm[2] = dot(a3, a3).sqrt() / celldm[0];
            celldm[4] = a3[0] / a1[0] / celldm[2] / 2.0;
        }
        14 => {
            celldm[0] = dot(a1, a1).sqrt();
            celldm[1] = dot(a2, a2).sqrt() / celldm[0];
            celldm[2] = dot(a3, a3).sqrt() / celldm[0];
            celldm[3] = dot(a3, a2) / (dot(a2, a2) * dot(a3, a3)).sqrt();
            celldm[4] = dot(a3, a1) / celldm[0] / dot(a3, a3).sqrt();
            celldm[5] = dot(a1, a2) / celldm[0] / dot(a2, a2).sqrt();
        }
        _ => messages.push(InfoMessage {
            routine: "at2celldm",
            message: "wrong ibrav?",
        }),
    }
    celldm[0] *= alat;
    (celldm, messages)
}

/// Convert lengths in angstrom and intervector cosines to QE cell parameters.
#[allow(clippy::too_many_arguments)]
pub fn abc2celldm(
    ibrav: i32,
    a: f64,
    b: f64,
    c: f64,
    cosab: f64,
    cosac: f64,
    cosbc: f64,
) -> Result<[f64; 6], QeError> {
    let error = |message| QeError {
        routine: "abc2celldm",
        message,
        code: 1,
    };
    if a <= 0.0 {
        return Err(error("incorrect lattice parameter (a)"));
    }
    if b < 0.0 {
        return Err(error("incorrect lattice parameter (b)"));
    }
    if c < 0.0 {
        return Err(error("incorrect lattice parameter (c)"));
    }
    if cosab.abs() > 1.0 {
        return Err(error("incorrect lattice parameter (cosab)"));
    }
    if cosac.abs() > 1.0 {
        return Err(error("incorrect lattice parameter (cosac)"));
    }
    if cosbc.abs() > 1.0 {
        return Err(error("incorrect lattice parameter (cosbc)"));
    }
    let mut celldm = [a / BOHR_RADIUS_ANGS, b / a, c / a, 0.0, 0.0, 0.0];
    match ibrav {
        14 | 0 => {
            celldm[3] = cosbc;
            celldm[4] = cosac;
            celldm[5] = cosab;
        }
        -12 | -13 => celldm[4] = cosac,
        -5 | 5 | 12 | 13 => celldm[3] = cosab,
        _ => {}
    }
    Ok(celldm)
}

/// Return `[a, b, c, cosab, cosac, cosbc]`, with lengths in angstrom.
pub fn celldm2abc(ibrav: i32, celldm: [f64; 6]) -> [f64; 6] {
    let a = celldm[0] * BOHR_RADIUS_ANGS;
    let b = celldm[0] * celldm[1] * BOHR_RADIUS_ANGS;
    let c = celldm[0] * celldm[2] * BOHR_RADIUS_ANGS;
    let (mut cosab, mut cosac, mut cosbc) = (0.0, 0.0, 0.0);
    match ibrav {
        14 | 0 => {
            cosbc = celldm[3];
            cosac = celldm[4];
            cosab = celldm[5];
        }
        -12 | -13 => cosac = celldm[4],
        -5 | 5 | 12 | 13 => cosab = celldm[3],
        _ => {}
    }
    [a, b, c, cosab, cosac, cosbc]
}
