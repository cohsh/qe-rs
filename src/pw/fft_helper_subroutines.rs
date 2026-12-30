//! Serial complex scatter and gather from FFTXlib/src/fft_helper_subroutines.f90.
//! Copyright (C) Quantum ESPRESSO Foundation. GPL-2.0-or-later.
//! Rust translation, 2026-12-30.

use super::{
    PwKernelError,
    fft_scalar_FFTW::{WaveFft, storage},
};
use crate::fortran::Complex64;

/// Zero-based positions computed once from dfft%nl(igk(i)).
pub struct WaveMap<'a> {
    pub(super) plan: &'a WaveFft,
    pub(super) positions: Vec<usize>,
}

impl WaveMap<'_> {
    /// One-based positions in the original FFT descriptor.
    pub fn grid_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.positions.iter().map(|&j| j + 1)
    }

    pub(super) fn fftx_c2psi_k(
        &self,
        psi: &mut [Complex64],
        c: &[Complex64],
    ) -> Result<(), PwKernelError> {
        self.fftx_oned2threed(psi, c)
    }

    pub(super) fn fftx_oned2threed(
        &self,
        psi: &mut [Complex64],
        c: &[Complex64],
    ) -> Result<(), PwKernelError> {
        storage(c.len(), self.positions.len())?;
        storage(psi.len(), self.plan.nnr())?;
        psi.fill(Complex64::default());
        for (&index, &z) in self.positions.iter().zip(c) {
            psi[index] = z;
        }
        Ok(())
    }

    pub(super) fn fftx_psi2c_k(
        &self,
        vin: &[Complex64],
        vout: &mut [Complex64],
    ) -> Result<(), PwKernelError> {
        self.fftx_threed2oned(vin, vout)
    }

    pub(super) fn fftx_threed2oned(
        &self,
        vin: &[Complex64],
        vout: &mut [Complex64],
    ) -> Result<(), PwKernelError> {
        storage(vin.len(), self.plan.nnr())?;
        storage(vout.len(), self.positions.len())?;
        for (&index, z) in self.positions.iter().zip(vout) {
            *z = vin[index];
        }
        Ok(())
    }
}
