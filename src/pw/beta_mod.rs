//! QE 7.6 upflib/beta_mod.f90. Copyright (C) 2024 Quantum ESPRESSO
//! Foundation. GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Tabulated radial beta projectors for one species on one process.
//! The local and nonlocal Fourier tables share the same grid and cubic
//! value stencil. Their derivative formulas have distinct operand orders.

use super::nonlocal::{ProjectorError, ProjectorSetupError, dimension, product};
use crate::fortran::{ArrayError, FArray, extent, integer_conversion, workspace};
use crate::upf::pseudo_types::pseudo_upf;
use crate::upf::quadrature::simpson;
use crate::upf::radial_grids::radial_grid_type;
use crate::upf::spherical_bessel::sph_bes;
use crate::upf::upf_const::fpi;
use crate::upf::upf_to_internal::{array, need};

#[allow(non_upper_case_globals, reason = "Retain the grid-spacing parameter")]
pub(crate) const dq: f64 = 0.01;

/// The negative statuses distinguish a larger replacement from reuse.
pub(crate) fn table_extent(
    qmax_: f64,
    qmax: &mut f64,
    nqx: &mut i32,
    allocated: bool,
) -> Result<i32, ArrayError> {
    let ierr = if !allocated {
        *qmax = qmax_;
        0
    } else if qmax_ > *qmax {
        *qmax = qmax_ + (dq * 100.0).max(qmax_ - *qmax);
        -1
    } else {
        return Ok(-2);
    };
    *nqx = integer_conversion(*qmax / dq + 4.0, false).ok_or(ArrayError::SizeOverflow)?;
    Ok(ierr)
}

#[derive(Clone, Copy)]
pub(crate) struct Cubic {
    pub i0: i32,
    pub i1: i32,
    pub i2: i32,
    pub i3: i32,
    pub px: f64,
    pub ux: f64,
    pub vx: f64,
    pub wx: f64,
}

pub(crate) fn stencil(gx: f64, beta_derivative: bool) -> Result<Cubic, ArrayError> {
    let grid = gx / dq;
    let index = integer_conversion(grid, false).ok_or(ArrayError::SizeOverflow)?;
    let px = grid - f64::from(index);
    let ux = 1.0 - px;
    let vx = 2.0 - px;
    let wx = 3.0 - px;
    // interp_dbeta converts to INTEGER only after adding one.
    let i0 = if beta_derivative {
        integer_conversion(grid + 1.0, false)
    } else {
        index.checked_add(1)
    }
    .ok_or(ArrayError::SizeOverflow)?;
    let i3 = i0.checked_add(3).ok_or(ArrayError::SizeOverflow)?;
    Ok(Cubic {
        i0,
        i1: i0 + 1,
        i2: i0 + 2,
        i3,
        px,
        ux,
        vx,
        wx,
    })
}

impl Cubic {
    pub(crate) fn value(self, [a, b, c, d]: [f64; 4]) -> f64 {
        let Self { px, ux, vx, wx, .. } = self;
        a * ux * vx * wx / 6.0 + b * px * vx * wx / 2.0 - c * px * ux * wx / 2.0
            + d * px * ux * vx / 6.0
    }

    fn derivative(self, [a, b, c, d]: [f64; 4]) -> f64 {
        let Self { px, ux, vx, wx, .. } = self;
        (a * (-vx * wx - ux * wx - ux * vx) / 6.0 + b * (vx * wx - px * wx - px * vx) / 2.0
            - c * (ux * wx - px * wx - px * ux) / 2.0
            + d * (ux * vx - px * vx - px * ux) / 6.0)
            / dq
    }
}

#[derive(Debug, Default)]
pub struct BetaTable {
    pub nqx: i32,
    pub qmax: f64,
    pub tab_beta: Option<FArray<f64, 3>>,
}

impl BetaTable {
    pub fn init_tab_beta(
        &mut self,
        qmax_: f64,
        omega: f64,
        upf: &pseudo_upf,
        rgrid: &radial_grid_type,
    ) -> Result<i32, ProjectorSetupError> {
        let ierr = table_extent(
            qmax_,
            &mut self.qmax,
            &mut self.nqx,
            self.tab_beta.is_some(),
        )?;
        if ierr == -2 {
            return Ok(ierr);
        }
        self.deallocate_tab_beta();
        let nbeta = need(upf.nbeta, "nbeta")?;
        let ndm = need(upf.kkbeta, "kkbeta")?;
        let mut tab_beta = FArray::uninitialized([extent(self.nqx), extent(nbeta), 1], [1; 3])?;
        let mut aux = workspace(extent(ndm), ArrayError::AllocationFailure)?;
        let mut besr = workspace(extent(ndm), ArrayError::AllocationFailure)?;
        let pref = fpi / omega.sqrt();
        if need(upf.is_gth, "is_gth")? {
            return Err(ProjectorError::Input("GTH projectors").into());
        }
        let r = rgrid.r.borrow()?;
        let rab = rgrid.rab.borrow()?;
        let (r, rab) = (r.as_defined_slice()?, rab.as_defined_slice()?);
        for nb in 1..=nbeta {
            let l = *array(&upf.lll, "lll")?.get([nb])?;
            let beta = array(&upf.beta, "beta")?;
            for iq in 1..=self.nqx {
                let qi = f64::from(iq - 1) * dq;
                sph_bes(ndm, r, qi, l, &mut besr).map_err(ProjectorError::from)?;
                for ir in 0..extent(ndm) {
                    aux[ir] = *beta.get([ir as i32 + 1, nb])? * besr[ir] * r[ir];
                }
                let vqint = simpson(ndm, &aux, rab).map_err(ProjectorError::from)?;
                tab_beta.set([iq, nb, 1], vqint * pref)?;
            }
        }
        self.tab_beta = Some(tab_beta);
        Ok(ierr)
    }

    fn interpolate(
        &self,
        nt: i32,
        qg: &[f64],
        derivative: bool,
    ) -> Result<Vec<f64>, ProjectorError> {
        let tab_beta = self
            .tab_beta
            .as_ref()
            .ok_or(ProjectorError::Input("unallocated tab_beta"))?;
        let nbnt = dimension(tab_beta.shape()[1])?;
        let npw = qg.len();
        let mut vq = workspace(product(npw, extent(nbnt))?, ArrayError::AllocationFailure)?;
        for nb in 1..=nbnt {
            for (ig, &qgr) in qg.iter().enumerate() {
                let cubic = stencil(qgr, derivative)?;
                let Cubic { i0, i1, i2, i3, .. } = cubic;
                let entry = |i| tab_beta.get([i, nb, nt]).copied();
                vq[ig + npw * extent(nb - 1)] = if i3 <= self.nqx {
                    let values = [entry(i0)?, entry(i1)?, entry(i2)?, entry(i3)?];
                    if derivative {
                        cubic.derivative(values)
                    } else {
                        cubic.value(values)
                    }
                } else {
                    0.0
                };
            }
        }
        Ok(vq)
    }

    pub fn interp_beta(&self, nt: i32, qg: &[f64]) -> Result<Vec<f64>, ProjectorError> {
        self.interpolate(nt, qg, false)
    }

    pub fn interp_dbeta(&self, nt: i32, qg: &[f64]) -> Result<Vec<f64>, ProjectorError> {
        self.interpolate(nt, qg, true)
    }

    pub fn deallocate_tab_beta(&mut self) {
        self.tab_beta = None;
    }

    pub fn scale_tab_beta(&mut self, vol_ratio_m1: f64) -> Result<(), ProjectorError> {
        let tab_beta = self
            .tab_beta
            .as_mut()
            .ok_or(ProjectorError::Input("unallocated tab_beta"))?;
        let scale = vol_ratio_m1.sqrt();
        for value in tab_beta.defined_prefix_mut(tab_beta.len())? {
            *value *= scale;
        }
        Ok(())
    }
}
