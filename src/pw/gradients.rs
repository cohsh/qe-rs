//! Periodic branches of QE 7.6 Modules/gradutils.f90, Copyright (C)
//! 2018-2026 Quantum ESPRESSO Foundation, and PW/src/gradcorr.f90 for one
//! density and for two collinear spins, Copyright (C) 2001-2008 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30. Complex
//! fields with a Bloch phase exp(iqr) and two spins, 2026-12-31.

use super::electrons::{Result, StationaryIons};
use super::fft_scalar_FFTW::storage;
use super::fft_wave::WaveMap;
use super::nonlocal::product;
use crate::constants::{e2, tpi};
use crate::fortran::Complex64 as Z;
use crate::precision::{complex_product, complex_real_product, complex_sum};
use crate::xc::qe_drivers_gga::Gradient;
use crate::xc::wrapper_gga::{SpinGradient, xc_gcx};

/// Charges of the up and of the down density on the grid, their gradients
/// and the terms of the gradient correction at every point.
pub(super) struct SpinTerms {
    pub rhoaux: Vec<[f64; 2]>,
    pub grho: Vec<[[f64; 3]; 2]>,
    pub terms: Vec<SpinGradient>,
}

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
    ) -> Result<(Vec<[f64; 3]>, Vec<Gradient>)> {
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

    /// The terms of two spins from the charge and the magnetization, the
    /// columns of rho and rhog. The function spin forms one density from the
    /// charge, the magnetization with the sign of the spin and the core
    /// charge. The potential and the stress of the original differ there.
    pub(super) fn spin_gradient_terms(
        &self,
        rho: &[f64],
        rhog: &[Z],
        spin: impl Fn(f64, f64, f64) -> f64,
    ) -> Result<SpinTerms> {
        let (n, ngm) = (self.basis.nnr(), self.basis.gg().len());
        storage(rho.len(), product(2, n)?)?;
        storage(rhog.len(), product(2, ngm)?)?;
        let core = self.core.as_ref();
        let (charge, magnetization) = rho.split_at(n);
        let rhoaux: Vec<[f64; 2]> = (0..n)
            .map(|k| {
                let core = core.map_or(0.0, |core| core.of_r[k]);
                [
                    spin(charge[k], magnetization[k], core),
                    spin(charge[k], -magnetization[k], core),
                ]
            })
            .collect();
        let (charge, magnetization) = rhog.split_at(ngm);
        let mut grho = vec![[[0.0; 3]; 2]; n];
        for (is, sgn_is) in [1.0, -1.0].into_iter().enumerate() {
            let rhogaux: Vec<Z> = (0..ngm)
                .map(|ig| {
                    let core = core.map_or(Z::default(), |core| core.of_g[ig]);
                    let (rho, m) = (charge[ig], magnetization[ig]);
                    Z {
                        re: spin(rho.re, sgn_is * m.re, core.re),
                        im: spin(rho.im, sgn_is * m.im, core.im),
                    }
                })
                .collect();
            for (out, g) in grho.iter_mut().zip(self.fft_gradient_g2r(&rhogaux)?) {
                out[is] = g;
            }
        }
        let terms = xc_gcx(&self.dft, &rhoaux, &grho)?;
        Ok(SpinTerms {
            rhoaux,
            grho,
            terms,
        })
    }

    /// Add the gradient correction to the potential v(nnr,nspin) and to the
    /// energies of the density rho(nnr,nspin) without the core charge.
    pub(super) fn gradcorr(
        &self,
        rho: &[f64],
        rhog: &[Z],
        etxc: &mut f64,
        vtxc: &mut f64,
        v: &mut [f64],
    ) -> Result<()> {
        let n = self.basis.nnr();
        storage(v.len(), product(self.nspin, n)?)?;
        let rho_core = |k: usize| self.core.as_ref().map_or(0.0, |core| core.of_r[k]);
        let mut etxcgc = 0.;
        let mut vtxcgc = 0.;
        // Every spin with its density without the core charge and the vector
        // whose divergence enters the potential.
        let mut spins = Vec::with_capacity(self.nspin);
        if self.nspin == 1 {
            let mut rhoaux = rho.to_vec();
            let (mut h, terms) = self.gradient_terms(&mut rhoaux, rhog)?;
            for (k, t) in terms.iter().enumerate() {
                let first = e2 * (t.v1x + t.v1c);
                v[k] += first;
                for component in &mut h[k] {
                    *component = e2 * (t.v2x + t.v2c) * *component;
                }
                rhoaux[k] -= rho_core(k);
                vtxcgc += first * rhoaux[k];
                etxcgc += e2 * (t.sx + t.sc);
            }
            spins.push((rhoaux, h));
        } else {
            let fac = 0.5;
            let SpinTerms {
                rhoaux,
                grho,
                terms,
            } = self.spin_gradient_terms(rho, rhog, |rho, m, core| fac * core + (rho + m) * 0.5)?;
            spins.resize(2, (vec![0.0; n], vec![[0.0; 3]; n]));
            for (k, t) in terms.iter().enumerate() {
                let first = [0, 1].map(|is| t.v1x[is] + t.v1c[is]);
                for (is, (valence, h)) in spins.iter_mut().enumerate() {
                    v[k + n * is] += e2 * first[is];
                    let v2 = t.v2x[is] + t.v2c[is];
                    h[k] = std::array::from_fn(|ipol| {
                        e2 * (v2 * grho[k][is][ipol] + t.v2c_ud * grho[k][1 - is][ipol])
                    });
                    valence[k] = rhoaux[k][is] - rho_core(k) * fac;
                }
                vtxcgc += e2 * (first[0] * spins[0].0[k] + first[1] * spins[1].0[k]);
                etxcgc += e2 * (t.ex + t.ec);
            }
        }
        for ((rhoaux, h), v) in spins.iter().zip(v.chunks_exact_mut(n)) {
            let dh = self.fft_graddot(h)?;
            for k in 0..n {
                v[k] -= dh[k];
                vtxcgc -= dh[k] * rhoaux[k];
            }
        }
        *vtxc += self.omega * vtxcgc / n as f64;
        *etxc += self.omega * etxcgc / n as f64;
        Ok(())
    }
}
