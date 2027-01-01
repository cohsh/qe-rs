//! FFTXlib/src/fft_interpolate.f90, Copyright (C) 2001-2003 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Fourier interpolation between two grids of the same cell, whose lists
//! of G vectors start with the same ones.

use super::{PwKernelError, fft_wave::WaveMap};
use crate::fortran::Complex64;

/// The field v_in on the points of another grid. Fourier components that
/// belong to one grid only are omitted.
pub fn fft_interpolate_real(
    dfft_in: &WaveMap<'_>,
    v_in: &[f64],
    dfft_out: &WaveMap<'_>,
) -> Result<Vec<f64>, PwKernelError> {
    let mut aux = dfft_in.rho_r2g_1spin(v_in)?;
    aux.resize(dfft_out.positions.len(), Complex64::default());
    dfft_out.rho_g2r_1spin(&aux)
}
