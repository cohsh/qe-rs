//! QE 7.6 `EPW/src/utilities/utilities.f90`, serial functions.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2010-2016 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! GPL-2.0-or-later. Rust translation, 2026-12-29.

use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, FArray};
use crate::smearing::{w0gauss, wgauss};

/// EPW occupation for energy `e` relative to the chemical potential.
/// The temperature is in energy units. At zero temperature the level at
/// the chemical potential is half occupied.
#[allow(non_snake_case, reason = "Preserve the EPW temperature argument")]
pub fn fermi_dirac(e: f64, T: f64) -> f64 {
    if T > 0.0 {
        let x = e / T;
        wgauss(-x, -99)
    } else if e > 0.0 {
        0.0
    } else if e < 0.0 {
        1.0
    } else {
        0.5
    }
}

/// Distinguish a QE smearing diagnostic from an invalid Rust array access.
#[derive(Debug, Eq, PartialEq)]
pub enum DosError {
    Qe(QeError),
    Array(ArrayError),
}

crate::diagnostics::wrap_errors!(DosError, Qe(QeError), Array(ArrayError));

impl std::fmt::Display for DosError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "dos_ef_seq: {self:?}")
    }
}

impl std::error::Error for DosError {}

/// Density of states at `ef`, in states per Ry per unit cell.
/// The serial sum uses the given k-point weights, with bands varying fastest.
/// The energy difference has the opposite sign to the one in PW gweights_only.
pub fn dos_ef_seq(
    ngauss: i32,
    degauss: f64,
    ef: f64,
    et: &FArray<f64, 2>,
    wk: &FArray<f64, 1>,
    nks: i32,
    nbnd: i32,
) -> Result<f64, DosError> {
    let mut dos_ef_seq = 0.0;
    for ik in 1..=nks {
        for ibnd in 1..=nbnd {
            let weight = *wk.get(wk.rebase([ik])?)?;
            let energy = *et.get(et.rebase([ibnd, ik])?)?;
            dos_ef_seq += weight * w0gauss((energy - ef) / degauss, ngauss)? / degauss;
        }
    }
    Ok(dos_ef_seq)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_temperature_and_exponential_boundary() {
        for temperature in [0.0, -1.0] {
            for (energy, occupation) in [(-1.0, 1.0), (-0.0, 0.5), (0.0, 0.5), (1.0, 0.0)] {
                assert_eq!(fermi_dirac(energy, temperature), occupation);
            }
        }
        assert!(fermi_dirac(100.0, 0.5) > 0.0);
        assert_eq!(fermi_dirac(101.0, 0.5), 0.0);
    }

    #[test]
    fn density_normalization_and_first_active_smearing_error() {
        let et = FArray::from_vec([2, 1], [-1, 3], vec![1.0, 1.0]).unwrap();
        let wk = FArray::from_vec([1], [0], vec![0.75]).unwrap();
        let at_level = |order, nbnd| dos_ef_seq(order, 0.125, 1.0, &et, &wk, 1, nbnd);
        assert_eq!(at_level(-99, 2), Ok(3.0));
        assert_eq!(at_level(11, 0), Ok(0.0));
        assert!(matches!(at_level(11, 1), Err(DosError::Qe(_))));
        assert!(matches!(at_level(0, 3), Err(DosError::Array(_))));
    }
}
