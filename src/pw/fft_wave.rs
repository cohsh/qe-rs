//! Wave transforms from Modules/fft_wave.f90 and FFTXlib/src/fft_fwinv.f90.
//! Copyright (C) Quantum ESPRESSO group. GPL-2.0-or-later.
//! Rust translation, 2026-12-30. Serial Wave calls with howmany=1.
//! invfft_wave and fwfft_wave, 2026-12-31.

use super::PwKernelError;
pub use super::fft_helper_subroutines::WaveMap;
pub use super::fft_scalar_FFTW::WaveFft;
use super::fft_scalar_FFTW::storage;
use crate::fortran::Complex64;
use crate::precision::complex_sum;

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

    /// Scalar branch of invfft_wave. The map holds dffts%nl(igk(1:npw)).
    pub fn invfft_wave(
        &self,
        evc_g: &[Complex64],
        evc_r: &mut [Complex64],
    ) -> Result<(), PwKernelError> {
        self.wave_g2r(evc_g, evc_r)
    }

    /// Scalar branch of fwfft_wave. The transformed coefficients are added
    /// to evc_g and the real-space work buffer is overwritten.
    pub fn fwfft_wave(
        &self,
        evc_g: &mut [Complex64],
        evc_r: &mut [Complex64],
    ) -> Result<(), PwKernelError> {
        storage(evc_g.len(), self.positions.len())?;
        self.plan.fwfft_y(evc_r)?;
        for (&ik, z) in self.positions.iter().zip(evc_g) {
            *z = complex_sum(*z, evc_r[ik]);
        }
        Ok(())
    }
}
