//! QE 7.6 upflib/qrad_mod.f90, Copyright (C) 2024 Quantum ESPRESSO
//! Foundation. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Radial Fourier transforms of the augmentation functions of one species.

use super::beta_mod::{RadialTable, dq, with_mesh};
use super::nonlocal::{ProjectorError, ProjectorSetupError, dimension};
use crate::fortran::{FArray, extent};
use crate::upf::{
    pseudo_types::pseudo_upf,
    quadrature::simpson,
    radial_grids::radial_grid_type,
    spherical_bessel::sph_bes,
    upf_const::fpi,
    upf_to_internal::{array, need},
};

/// Matrices tab_qrad(q,ijv,l+1), with ijv the pair of radial projectors.
#[derive(Debug, Default)]
pub struct QradTable(RadialTable);

impl QradTable {
    /// Status -3 and no table for a species without augmentation charge.
    /// lmaxq is the number of angular momenta in products of projectors.
    /// Elements that do not satisfy the triangle rule remain zero.
    pub fn init_tab_qrad(
        &mut self,
        qmax_: f64,
        omega: f64,
        lmaxq: i32,
        upf: &pseudo_upf,
        rgrid: &radial_grid_type,
    ) -> Result<i32, ProjectorSetupError> {
        if lmaxq <= 0 || !need(upf.tvanp, "tvanp")? {
            return Ok(-3);
        }
        let nbeta = need(upf.nbeta, "nbeta")?;
        let pairs = nbeta * (nbeta + 1) / 2;
        self.0.init_tab(qmax_, false, [pairs, lmaxq], |tab_qrad| {
            let kkbeta = need(upf.kkbeta, "kkbeta")?;
            let lll = array(&upf.lll, "lll")?;
            let qfuncl = array(&upf.qfuncl, "qfuncl")?;
            let nqlc = need(upf.nqlc, "nqlc")?.min(lmaxq);
            with_mesh(rgrid, kkbeta, |r, rab, aux, besr| {
                for l in 0..nqlc {
                    for iq in 1..=dimension(tab_qrad.shape()[0])? {
                        let q = f64::from(iq - 1) * dq;
                        sph_bes(kkbeta, r, q, l, besr).map_err(ProjectorError::from)?;
                        for nb in 1..=nbeta {
                            for mb in nb..=nbeta {
                                let ijv = mb * (mb - 1) / 2 + nb;
                                let (ln, lm) = (*lll.get([nb])?, *lll.get([mb])?);
                                if l < (ln - lm).abs() || l > ln + lm || (l + ln + lm) % 2 != 0 {
                                    continue;
                                }
                                for ir in 1..=kkbeta {
                                    let i = extent(ir - 1);
                                    aux[i] = besr[i] * *qfuncl.get([ir, ijv, l])?;
                                }
                                let sum =
                                    simpson(kkbeta, aux, rab).map_err(ProjectorError::from)?;
                                tab_qrad.set([iq, ijv, l + 1], sum * fpi / omega)?;
                            }
                        }
                    }
                }
                Ok(())
            })
        })
    }

    pub fn deallocate_tab_qrad(&mut self) {
        self.0 = RadialTable::default();
    }

    pub fn scale_tab_qrad(&mut self, vol_ratio_m1: f64) -> Result<(), ProjectorError> {
        self.0.scale(vol_ratio_m1)
    }

    /// The table, an error for a species without augmentation charge.
    pub(super) fn tab_qrad(&self) -> Result<&FArray<f64, 3>, ProjectorError> {
        self.0
            .tab
            .as_ref()
            .ok_or(ProjectorError::Input("unallocated augmentation table"))
    }
}
