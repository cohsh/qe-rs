//! QE 7.6 upflib/beta_mod.f90. Copyright (C) 2024 Quantum ESPRESSO
//! Foundation. GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Tabulated radial beta projectors for one species on one process.
//! The local and nonlocal Fourier tables share the same grid and cubic
//! value stencil. Their derivative formulas have distinct operand orders.
//! The orbitals of atwfc_mod also share the table and its transform, and
//! the augmentation functions of qrad_mod share the table.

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
fn table_extent(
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
    // interp_dbeta converts to INTEGER only after adding one.
    Cubic::at(gx / dq, beta_derivative)
}

impl Cubic {
    /// The stencil at a position in units of the grid spacing.
    pub(crate) fn at(grid: f64, after_adding_one: bool) -> Result<Self, ArrayError> {
        let index = integer_conversion(grid, false).ok_or(ArrayError::SizeOverflow)?;
        let px = grid - f64::from(index);
        let ux = 1.0 - px;
        let vx = 2.0 - px;
        let wx = 3.0 - px;
        let i0 = if after_adding_one {
            integer_conversion(grid + 1.0, false)
        } else {
            index.checked_add(1)
        }
        .ok_or(ArrayError::SizeOverflow)?;
        let i3 = i0.checked_add(3).ok_or(ArrayError::SizeOverflow)?;
        Ok(Self {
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

/// Radial transforms (q,column,species) with the extent and the largest
/// modulus of their q grid, for the projectors, the atomic orbitals, the
/// local potential and the atomic densities. The augmentation functions of
/// one species have a momentum instead of the species.
#[derive(Debug, Default)]
pub struct RadialTable {
    pub nqx: i32,
    pub qmax: f64,
    pub tab: Option<FArray<f64, 3>>,
}

impl RadialTable {
    /// Keep a table that reaches qmax_ (status -2) or replace it by one of
    /// the given shape, zero where `fill` leaves it. The extent is
    /// truncated as in init_tab_beta or rounded to the nearest integer as
    /// in init_tab_atwfc.
    pub(super) fn init_tab(
        &mut self,
        qmax_: f64,
        nearest: bool,
        [ncol, last]: [i32; 2],
        fill: impl FnOnce(&mut FArray<f64, 3>) -> Result<(), ProjectorSetupError>,
    ) -> Result<i32, ProjectorSetupError> {
        let allocated = self.tab.is_some();
        let ierr = table_extent(qmax_, &mut self.qmax, &mut self.nqx, allocated)?;
        if ierr == -2 {
            return Ok(ierr);
        }
        self.tab = None;
        if nearest {
            self.nqx =
                integer_conversion(self.qmax / dq + 4.0, true).ok_or(ArrayError::SizeOverflow)?;
        }
        let mut tab =
            FArray::uninitialized([extent(self.nqx), extent(ncol), extent(last)], [1; 3])?;
        tab.fill(0.0);
        fill(&mut tab)?;
        self.tab = Some(tab);
        Ok(ierr)
    }

    /// Keep or replace a single column as init_tab does. integral returns
    /// the transform at each q of the grid, which starts at q=0.
    pub(super) fn init_column(
        &mut self,
        qmax_: f64,
        mut integral: impl FnMut(f64) -> Result<f64, ProjectorSetupError>,
    ) -> Result<i32, ProjectorSetupError> {
        self.init_tab(qmax_, false, [1, 1], |tab| {
            for iq in 1..=dimension(tab.shape()[0])? {
                tab.set([iq, 1, 1], integral(f64::from(iq - 1) * dq)?)?;
            }
            Ok(())
        })
    }

    /// The elements of a table with a single column.
    pub(super) fn column(&self) -> Result<&[f64], ProjectorError> {
        let tab = self
            .tab
            .as_ref()
            .ok_or(ProjectorError::Input("unallocated radial table"))?;
        Ok(tab.as_defined_slice()?)
    }

    /// Values or derivatives (qg,nb) of all columns of species nt. Moduli
    /// beyond the last complete stencil give `beyond`, an error without it.
    pub(super) fn interpolate(
        &self,
        nt: i32,
        qg: &[f64],
        derivative: bool,
        beyond: Option<f64>,
    ) -> Result<Vec<f64>, ProjectorError> {
        let tab = self
            .tab
            .as_ref()
            .ok_or(ProjectorError::Input("unallocated radial table"))?;
        let ncol = dimension(tab.shape()[1])?;
        let npw = qg.len();
        let mut vq = workspace(product(npw, extent(ncol))?, ArrayError::AllocationFailure)?;
        for nb in 1..=ncol {
            for (ig, &qgr) in qg.iter().enumerate() {
                let cubic = stencil(qgr, derivative)?;
                let Cubic { i0, i1, i2, i3, .. } = cubic;
                let entry = |i| tab.get([i, nb, nt]).copied();
                vq[ig + npw * extent(nb - 1)] = if i3 <= self.nqx {
                    let values = [entry(i0)?, entry(i1)?, entry(i2)?, entry(i3)?];
                    if derivative {
                        cubic.derivative(values)
                    } else {
                        cubic.value(values)
                    }
                } else {
                    beyond.ok_or(ProjectorError::Input("modulus beyond the radial table"))?
                };
            }
        }
        Ok(vq)
    }

    pub(super) fn scale(&mut self, factor: f64) -> Result<(), ProjectorError> {
        let tab = self
            .tab
            .as_mut()
            .ok_or(ProjectorError::Input("unallocated radial table"))?;
        for value in tab.defined_prefix_mut(tab.len())? {
            *value *= factor;
        }
        Ok(())
    }
}

/// Transform of column nb of a function stored as r f(r) on every q of the
/// table, integrated over the first mesh points.
pub(super) fn tabulate_column(
    tab: &mut FArray<f64, 3>,
    nb: i32,
    l: i32,
    mesh: i32,
    omega: f64,
    radial: &FArray<f64, 2>,
    rgrid: &radial_grid_type,
) -> Result<(), ProjectorSetupError> {
    let pref = fpi / omega.sqrt();
    with_mesh(rgrid, mesh, |r, rab, aux, besr| {
        for iq in 1..=dimension(tab.shape()[0])? {
            let qi = f64::from(iq - 1) * dq;
            sph_bes(mesh, r, qi, l, besr).map_err(ProjectorError::from)?;
            for ir in 0..extent(mesh) {
                aux[ir] = *radial.get([ir as i32 + 1, nb])? * besr[ir] * r[ir];
            }
            let vqint = simpson(mesh, aux, rab).map_err(ProjectorError::from)?;
            tab.set([iq, nb, 1], vqint * pref)?;
        }
        Ok(())
    })
}

/// Call `f` with the radii and the integration weights of a grid and with
/// two work arrays for its first mesh points.
pub(super) fn with_mesh<T>(
    rgrid: &radial_grid_type,
    mesh: i32,
    f: impl FnOnce(&[f64], &[f64], &mut [f64], &mut [f64]) -> Result<T, ProjectorSetupError>,
) -> Result<T, ProjectorSetupError> {
    let r = rgrid.r.borrow()?;
    let rab = rgrid.rab.borrow()?;
    let mut aux: Vec<f64> = workspace(extent(mesh), ArrayError::AllocationFailure)?;
    let mut besr: Vec<f64> = workspace(extent(mesh), ArrayError::AllocationFailure)?;
    f(
        r.as_defined_slice()?,
        rab.as_defined_slice()?,
        &mut aux,
        &mut besr,
    )
}

/// Columns tab_beta(q,nb) of the projectors.
#[derive(Debug, Default)]
pub struct BetaTable(RadialTable);

impl BetaTable {
    pub fn init_tab_beta(
        &mut self,
        qmax_: f64,
        omega: f64,
        upf: &pseudo_upf,
        rgrid: &radial_grid_type,
    ) -> Result<i32, ProjectorSetupError> {
        let nbeta = need(upf.nbeta, "nbeta")?;
        self.0.init_tab(qmax_, false, [nbeta, 1], |tab_beta| {
            let ndm = need(upf.kkbeta, "kkbeta")?;
            if need(upf.is_gth, "is_gth")? {
                return Err(ProjectorError::Input("GTH projectors").into());
            }
            for nb in 1..=nbeta {
                let l = *array(&upf.lll, "lll")?.get([nb])?;
                let beta = array(&upf.beta, "beta")?;
                tabulate_column(tab_beta, nb, l, ndm, omega, beta, rgrid)?;
            }
            Ok(())
        })
    }

    /// The original returns zero beyond its table.
    pub fn interp_beta(&self, nt: i32, qg: &[f64]) -> Result<Vec<f64>, ProjectorError> {
        self.0.interpolate(nt, qg, false, Some(0.0))
    }

    pub fn interp_dbeta(&self, nt: i32, qg: &[f64]) -> Result<Vec<f64>, ProjectorError> {
        self.0.interpolate(nt, qg, true, Some(0.0))
    }

    pub fn deallocate_tab_beta(&mut self) {
        self.0.tab = None;
    }

    /// Rescale the transforms to another cell volume.
    pub fn scale_tab_beta(&mut self, vol_ratio_m1: f64) -> Result<(), ProjectorError> {
        self.0.scale(vol_ratio_m1.sqrt())
    }
}
