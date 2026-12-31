//! Density response of one k point, QE 7.6. LR_Modules/incdrhoscf_mod.f90,
//! Copyright (C) 2001-2026 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Only incdrhoscf is translated: one spinor component and q=0, where the
//! occupations of a metal are already in dpsi. The noncollinear routine,
//! task groups and the accelerated branches are not included.

#![allow(
    clippy::needless_range_loop,
    reason = "Keep the original indices and loop order"
)]

use super::sternheimer::KOperator;
use crate::fortran::Complex64 as Z;
use crate::precision::{complex_product, complex_sum, real_complex_product};
use crate::pw::electrons::Result;
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::nonlocal::product;

const ZERO: Z = Z { re: 0.0, im: 0.0 };

impl KOperator<'_> {
    /// Add the density response of one k point to drhoscf.
    pub fn incdrhoscf(&self, drhoscf: &mut [Z], weight: f64, ik: usize, dpsi: &[Z]) -> Result<()> {
        self.bound(ik)?;
        let ground = self.ground;
        let npwx = ground.npwx();
        let nnr = ground.ions.basis.nnr();
        storage(drhoscf.len(), nnr)?;
        let wgt = 2.0 * weight / ground.ions.omega;
        let (ikk, ikq) = (ik, ik);
        let npw = ground.ngk(ikk);
        let npwq = ground.ngk(ikq);
        let evc = ground.evc_k(ikk);
        if dpsi.len() < product(npwx, ground.nbnd_occ[ikk])? {
            return Err("incdrhoscf: truncated dpsi".into());
        }
        let mut dpsic = vec![ZERO; nnr];
        let mut psi = vec![ZERO; nnr];
        for ibnd in 0..ground.nbnd_occ[ikk] {
            let column = ibnd * npwx;
            self.h
                .wave()
                .wave_g2r(&evc[column..column + npw], &mut psi)?;
            self.h
                .wave()
                .wave_g2r(&dpsi[column..column + npwq], &mut dpsic)?;
            for ir in 0..nnr {
                drhoscf[ir] = complex_sum(
                    drhoscf[ir],
                    complex_product(real_complex_product(wgt, psi[ir].conj()), dpsic[ir]),
                );
            }
        }
        Ok(())
    }
}
