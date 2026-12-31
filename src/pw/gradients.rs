//! Scalar periodic branches of QE 7.6 Modules/gradutils.f90, Copyright
//! (C) 2018-2026 Quantum ESPRESSO Foundation, and PW/src/gradcorr.f90,
//! Copyright (C) 2001-2008 Quantum ESPRESSO group. GPL-2.0-or-later.
//! Rust translation, 2026-12-30. Complex fields with a Bloch phase
//! exp(iqr), 2026-12-31.

use super::electrons::{Result, StationaryIons};
use super::fft_scalar_FFTW::storage;
use super::fft_wave::WaveMap;
use crate::constants::{e2, tpi};
use crate::fortran::Complex64 as Z;
use crate::precision::{complex_product, complex_real_product, complex_sum};
use crate::xc::wrapper_gga::xc_gcx;

impl StationaryIons {
    /// Accumulate one Cartesian component of iG times a complex field.
    fn accumulate_derivative(&self, ipol: usize, a: &[Z], gaux: &mut [Z]) -> Result<()> {
        let g = self.basis.g().as_defined_slice()?;
        storage(a.len(), g.len() / 3)?;
        for (i, (out, z)) in gaux.iter_mut().zip(a).enumerate() {
            let term = complex_product(
                Z::from_real(g[ipol + 3 * i]),
                Z {
                    re: -z.im,
                    im: z.re,
                },
            );
            *out = complex_sum(*out, term);
        }
        Ok(())
    }
    fn derivative_to_real(&self, grid: &WaveMap<'_>, gaux: &[Z]) -> Result<Vec<f64>> {
        let tpiba = tpi / self.cell.alat;
        let mut values = grid.rho_g2r_1spin(gaux)?;
        for v in &mut values {
            *v *= tpiba;
        }
        Ok(values)
    }

    pub fn fft_gradient_g2r(&self, a: &[Z]) -> Result<Vec<[f64; 3]>> {
        let grid = self.basis.density_grid()?;
        let mut ga = vec![[0.; 3]; self.basis.nnr()];
        let mut gaux = vec![Z::default(); self.basis.gg().len()];
        for ipol in 0..3 {
            gaux.fill(Z::default());
            self.accumulate_derivative(ipol, a, &mut gaux)?;
            for (out, v) in ga.iter_mut().zip(self.derivative_to_real(&grid, &gaux)?) {
                out[ipol] = v;
            }
        }
        Ok(ga)
    }

    pub fn fft_graddot(&self, a: &[[f64; 3]]) -> Result<Vec<f64>> {
        storage(a.len(), self.basis.nnr())?;
        let grid = self.basis.density_grid()?;
        let mut gaux = vec![Z::default(); self.basis.gg().len()];
        let mut component = vec![0.; a.len()];
        for ipol in 0..3 {
            for (v, xyz) in component.iter_mut().zip(a) {
                *v = xyz[ipol];
            }
            let aux = grid.rho_r2g_1spin(&component)?;
            self.accumulate_derivative(ipol, &aux, &mut gaux)?;
        }
        self.derivative_to_real(&grid, &gaux)
    }

    /// Pass i(q+G) times the coefficient aux of every G vector, for one
    /// Cartesian component of q and G in units of 2 pi / alat, to store
    /// together with its position on the FFT grid.
    fn shifted_derivative(
        &self,
        ipol: usize,
        xq: [f64; 3],
        aux: &[Z],
        mut store: impl FnMut(usize, Z),
    ) -> Result<()> {
        let g = self.basis.g().as_defined_slice()?;
        for (n, &nl) in self.basis.nl().iter().enumerate() {
            let j = nl as usize - 1;
            let factor = Z {
                re: 0.0,
                im: xq[ipol] + g[ipol + 3 * n],
            };
            store(j, complex_product(factor, aux[j]));
        }
        Ok(())
    }

    /// Bring a derivative back to real space and add the factor
    /// 2 pi / alat missing in the units of q+G.
    fn shifted_derivative_to_real(&self, field: &mut [Z]) -> Result<()> {
        let tpiba = tpi / self.cell.alat;
        self.basis.fft().cfft3d(field, 1)?;
        for z in field {
            *z = complex_real_product(*z, tpiba);
        }
        Ok(())
    }

    /// Gradient in bohr^-1 of the complex field a(r) exp(iqr) on the
    /// real-space grid, without the phase exp(iqr). xq is in units of
    /// 2 pi / alat. Full-complex branch of the original.
    pub fn fft_qgradient(&self, a: &[Z], xq: [f64; 3]) -> Result<Vec<[Z; 3]>> {
        storage(a.len(), self.basis.nnr())?;
        let mut aux = a.to_vec();
        self.basis.fft().cfft3d(&mut aux, -1)?;
        let mut ga = vec![[Z::default(); 3]; a.len()];
        let mut gaux = vec![Z::default(); a.len()];
        for ipol in 0..3 {
            gaux.fill(Z::default());
            self.shifted_derivative(ipol, xq, &aux, |j, term| gaux[j] = term)?;
            self.shifted_derivative_to_real(&mut gaux)?;
            for (out, &z) in ga.iter_mut().zip(&gaux) {
                out[ipol] = z;
            }
        }
        Ok(ga)
    }

    /// Divergence of the complex vector field a(r) exp(iqr), without the
    /// phase, in the units of fft_qgradient.
    pub fn fft_qgraddot(&self, a: &[[Z; 3]], xq: [f64; 3]) -> Result<Vec<Z>> {
        storage(a.len(), self.basis.nnr())?;
        let mut da = vec![Z::default(); a.len()];
        let mut aux = vec![Z::default(); a.len()];
        for ipol in 0..3 {
            for (z, v) in aux.iter_mut().zip(a) {
                *z = v[ipol];
            }
            self.basis.fft().cfft3d(&mut aux, -1)?;
            self.shifted_derivative(ipol, xq, &aux, |j, term| da[j] = complex_sum(da[j], term))?;
        }
        self.shifted_derivative_to_real(&mut da)?;
        Ok(da)
    }

    /// Both potential and stress need the same total-density gradient.
    pub(super) fn gradient_terms(
        &self,
        rho: &mut [f64],
        rhog: &[Z],
    ) -> Result<(Vec<[f64; 3]>, Vec<crate::xc::qe_drivers_gga::Gradient>)> {
        let combined;
        let rhog = if let Some(core) = &self.core {
            for (v, c) in rho.iter_mut().zip(&core.of_r) {
                *v += c;
            }
            combined = rhog
                .iter()
                .zip(&core.of_g)
                .map(|(&v, &c)| complex_sum(c, v))
                .collect::<Vec<_>>();
            combined.as_slice()
        } else {
            rhog
        };
        let h = self.fft_gradient_g2r(rhog)?;
        let terms = xc_gcx(&self.dft, rho, &h)?;
        Ok((h, terms))
    }

    pub(super) fn gradcorr(
        &self,
        rho: &mut [f64],
        rhog: &[Z],
        etxc: &mut f64,
        vtxc: &mut f64,
        v: &mut [f64],
    ) -> Result<()> {
        let (mut h, terms) = self.gradient_terms(rho, rhog)?;
        let mut etxcgc = 0.;
        let mut vtxcgc = 0.;
        for (k, t) in terms.iter().enumerate() {
            let first = e2 * (t.v1x + t.v1c);
            v[k] += first;
            for component in &mut h[k] {
                *component = e2 * (t.v2x + t.v2c) * *component;
            }
            if let Some(core) = &self.core {
                rho[k] -= core.of_r[k];
            }
            vtxcgc += first * rho[k];
            etxcgc += e2 * (t.sx + t.sc);
        }
        let dh = self.fft_graddot(&h)?;
        for k in 0..rho.len() {
            v[k] -= dh[k];
            vtxcgc -= dh[k] * rho[k];
        }
        *vtxc += self.omega * vtxcgc / rho.len() as f64;
        *etxc += self.omega * etxcgc / rho.len() as f64;
        Ok(())
    }
}
