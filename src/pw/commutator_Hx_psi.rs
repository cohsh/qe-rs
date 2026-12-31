//! Commutator of the Hamiltonian with the position, QE 7.6.
//! PW/src/commutator_Hx_psi.f90, Copyright (C) 2001-2018 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spinor component and complex k points with norm-conserving
//! projectors. deff of compute_deff is then the bare coupling deeq for
//! every band. The Gamma-only algorithm, the noncollinear branch and the
//! Hubbard potential are not included.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    reason = "Keep the original argument list, indices and loop order"
)]

use super::electrons::{Result, StationaryIons};
use super::fft_scalar_FFTW::storage;
use super::nonlocal::{Projectors, dimension, product};
use crate::blas::ZGEMM;
use crate::cell::dot;
use crate::fortran::Complex64 as Z;
use crate::precision::{complex_product, complex_real_product, complex_sum, real_complex_product};

const ONE: Z = Z { re: 1.0, im: 0.0 };
const ZERO: Z = Z { re: 0.0, im: 0.0 };

impl StationaryIons {
    /// dpsi(npwx,nbnd_calc) = [H, r . vpol] |psi> for the orbitals evc of
    /// the zero-based k point ik. vpol is the polarization vector in
    /// Cartesian coordinates, a column of at for an axis of the crystal.
    /// becp1(nkb,nbnd) holds the projections <vkb|evc>. The bands above
    /// nbnd_calc are not read.
    pub(crate) fn commutator_Hx_psi(
        &self,
        ik: usize,
        nbnd_calc: usize,
        vpol: [f64; 3],
        evc: &[Z],
        becp1: &[Z],
        dpsi: &mut [Z],
    ) -> Result<()> {
        let npwx = self.basis.npwx() as usize;
        let size = product(npwx, nbnd_calc)?;
        let vkb = &self.points[ik].projectors;
        let nkb = vkb.nkb;
        let count = product(nkb, nbnd_calc)?;
        if evc.len() < size || dpsi.len() < size || becp1.len() < count {
            return Err("commutator_Hx_psi: inconsistent array extents".into());
        }
        let set = self.projector_set(dimension(ik + 1)?)?;
        let gk = set.gk()?;
        let npw = gk.len();
        // The component of k+G along the vpol vector.
        let mut gk_vpol: Vec<f64> = gk.iter().map(|&gk| dot(vpol, gk)).collect();
        dpsi.fill(ZERO);
        // This is the kinetic contribution to [H,x]: -2i (k+G)_ipol * psi.
        for ibnd in 0..nbnd_calc {
            for ig in 0..npw {
                let j = ig + ibnd * npwx;
                let factor = real_complex_product(gk_vpol[ig], Z { re: 0.0, im: -2.0 });
                dpsi[j] = complex_product(factor, evc[j]);
            }
        }
        if nkb == 0 {
            return Ok(());
        }
        // And this is the contribution from nonlocal pseudopotentials.
        let dvkb = set.gen_us_dj()?;
        let dvkb1 = set.gen_us_dy(vpol)?;
        for beta in [&dvkb, &dvkb1, &vkb.vkb] {
            storage(beta.len(), product(npwx, nkb)?)?;
        }
        for ig in 0..npw {
            let g2k = dot(gk[ig], gk[ig]);
            gk_vpol[ig] = if g2k < 1.0e-10 {
                0.0
            } else {
                gk_vpol[ig] / g2k.sqrt()
            };
        }
        // The derivative of the projectors, with their overlaps becp2.
        let mut work = Projectors {
            nkb,
            vkb: vec![ZERO; dvkb.len()],
            deeq: Vec::new(),
        };
        for jkb in 0..nkb {
            for ig in 0..npw {
                let j = ig + jkb * npwx;
                work.vkb[j] = complex_sum(dvkb1[j], complex_real_product(dvkb[j], gk_vpol[ig]));
            }
        }
        let becp2 = work.overlap_matrix(npwx, npw, nbnd_calc, evc)?;
        // Each derivative multiplies the overlaps with the other factor.
        for (beta, becp) in [(&vkb.vkb, &becp2[..]), (&work.vkb, becp1)] {
            let mut ps2 = vec![ZERO; count];
            for ibnd in 0..nbnd_calc {
                for site in &self.blocks {
                    for (ikb, jkb, deff) in site.pairs(vkb)? {
                        let term = complex_product(becp[jkb + ibnd * nkb], Z { re: 0.0, im: -1.0 });
                        let sum = &mut ps2[ikb + ibnd * nkb];
                        *sum = complex_sum(*sum, complex_real_product(term, deff));
                    }
                }
            }
            ZGEMM(
                b'N',
                b'N',
                dimension(npw)?,
                dimension(nbnd_calc)?,
                dimension(nkb)?,
                ONE,
                beta,
                dimension(npwx)?,
                &ps2,
                dimension(nkb)?,
                ONE,
                dpsi,
                dimension(npwx)?,
            )?;
        }
        Ok(())
    }
}
