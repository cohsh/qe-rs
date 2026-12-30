//! Single-spin density transforms from QE 7.6 Modules/fft_rho.f90.
//! Copyright (C) 2017-2026 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::{
    PwKernelError, fft_scalar_FFTW::storage, fft_wave::WaveMap, hamiltonian::PlaneWaveBasis,
};
use crate::fortran::{ArrayError, Complex64, workspace};

impl PlaneWaveBasis {
    /// The same unpadded grid serves smooth and dense fields on the NC path.
    pub fn density_grid(&self) -> Result<WaveMap<'_>, PwKernelError> {
        let mut positions = workspace(self.nl().len(), ArrayError::AllocationFailure)?;
        for (index, &nl) in positions.iter_mut().zip(self.nl()) {
            *index = nl as usize - 1;
        }
        Ok(WaveMap {
            plan: self.fft(),
            positions,
        })
    }
}

impl WaveMap<'_> {
    /// Full complex representation, first reciprocal vector at G=0.
    pub fn rho_r2g_1spin(&self, rhor: &[f64]) -> Result<Vec<Complex64>, PwKernelError> {
        storage(rhor.len(), self.plan.nnr())?;
        let mut psi = workspace::<Complex64, _>(rhor.len(), ArrayError::AllocationFailure)?;
        for (z, &rho) in psi.iter_mut().zip(rhor) {
            z.re = rho;
        }
        self.plan.cfft3d(&mut psi, -1)?;
        let mut rhog = workspace(self.positions.len(), ArrayError::AllocationFailure)?;
        self.fftx_threed2oned(&psi, &mut rhog)?;
        Ok(rhog)
    }

    pub fn rho_g2r_1spin(&self, rhog: &[Complex64]) -> Result<Vec<f64>, PwKernelError> {
        let mut psi = workspace(self.plan.nnr(), ArrayError::AllocationFailure)?;
        self.fftx_oned2threed(&mut psi, rhog)?;
        self.plan.cfft3d(&mut psi, 1)?;
        let mut rhor = workspace(psi.len(), ArrayError::AllocationFailure)?;
        for (rho, z) in rhor.iter_mut().zip(psi) {
            *rho = z.re;
        }
        Ok(rhor)
    }
}
