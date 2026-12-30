//! Wave transforms from Modules/fft_wave.f90 and FFTXlib/src/fft_fwinv.f90.
//! Copyright (C) Quantum ESPRESSO group. GPL-2.0-or-later.
//! Rust translation, 2026-12-30. Serial Wave calls with howmany=1.

use super::PwKernelError;
pub use super::fft_helper_subroutines::WaveMap;
pub use super::fft_scalar_FFTW::WaveFft;
use crate::fortran::Complex64;

impl WaveFft {
    fn invfft_y(&self, f: &mut [Complex64]) -> Result<(), PwKernelError> {
        self.cfft3ds(f, 1)
    }
    fn fwfft_y(&self, f: &mut [Complex64]) -> Result<(), PwKernelError> {
        self.cfft3ds(f, -1)
    }
}

impl WaveMap<'_> {
    /// Scatter a single complex band and perform the unscaled inverse FFT.
    pub fn wave_g2r(
        &self,
        f_in: &[Complex64],
        f_out: &mut [Complex64],
    ) -> Result<(), PwKernelError> {
        self.fftx_c2psi_k(f_out, f_in)?;
        self.plan.invfft_y(f_out)
    }

    /// The forward transform overwrites the real-space work buffer.
    pub fn wave_r2g(
        &self,
        f_in: &mut [Complex64],
        f_out: &mut [Complex64],
    ) -> Result<(), PwKernelError> {
        self.plan.fwfft_y(f_in)?;
        self.fftx_psi2c_k(f_in, f_out)
    }
}
