//! Collinear density transforms from QE 7.6 Modules/fft_rho.f90.
//! Copyright (C) 2017-2026 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::{
    PwKernelError,
    fft_scalar_FFTW::storage,
    fft_wave::{WaveFft, WaveMap},
    hamiltonian::PlaneWaveBasis,
};
use crate::fortran::{ArrayError, Complex64, workspace};

fn all_vectors<'a>(plan: &'a WaveFft, nl: &[i32]) -> Result<WaveMap<'a>, PwKernelError> {
    let mut positions = workspace(nl.len(), ArrayError::AllocationFailure)?;
    for (index, &nl) in positions.iter_mut().zip(nl) {
        *index = nl as usize - 1;
    }
    Ok(WaveMap { plan, positions })
}

impl PlaneWaveBasis {
    /// The grid of the density with all G vectors, dfftp of the original.
    pub fn density_grid(&self) -> Result<WaveMap<'_>, PwKernelError> {
        all_vectors(self.fft(), self.nl())
    }

    /// The grid of the orbitals with the first ngms vectors, dffts of the
    /// original. It is the grid of the density without a coarser one.
    pub fn smooth_grid(&self) -> Result<WaveMap<'_>, PwKernelError> {
        let (plan, nls) = self.orbital_grid();
        all_vectors(plan, nls)
    }
}

impl WaveMap<'_> {
    /// Full-complex branch, one independent transform per spin column.
    #[allow(non_snake_case)]
    pub(super) fn rho_r2g_Nspin(
        &self,
        rhor: &[f64],
        nspin: usize,
    ) -> Result<Vec<Complex64>, PwKernelError> {
        self.spin_transforms(rhor, nspin, self.plan.nnr(), |slice| {
            self.rho_r2g_1spin(slice)
        })
    }

    #[allow(non_snake_case)]
    pub(super) fn rho_g2r_Nspin(
        &self,
        rhog: &[Complex64],
        nspin: usize,
    ) -> Result<Vec<f64>, PwKernelError> {
        self.spin_transforms(rhog, nspin, self.positions.len(), |slice| {
            self.rho_g2r_1spin(slice)
        })
    }

    fn spin_transforms<T, V>(
        &self,
        input: &[T],
        nspin: usize,
        stride: usize,
        transform: impl Fn(&[T]) -> Result<Vec<V>, PwKernelError>,
    ) -> Result<Vec<V>, PwKernelError> {
        storage(input.len(), super::nonlocal::product(nspin, stride)?)?;
        if nspin == 1 {
            return transform(input);
        }
        let mut output = Vec::new();
        for channel in input.chunks_exact(stride) {
            output.extend(transform(channel)?);
        }
        Ok(output)
    }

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
