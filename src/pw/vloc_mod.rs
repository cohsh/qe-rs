//! Numerical local pseudopotential for one norm-conserving species.
//! QE 7.6 upflib/vloc_mod.f90, Copyright (C) 2023 Quantum ESPRESSO
//! Foundation. Derivative stencil also follows upflib/rhoc_mod.f90,
//! Copyright (C) 2023 Quantum ESPRESSO Foundation. Radial extent from Modules/read_pseudo.f90, Copyright (C)
//! 2001-2020 Quantum ESPRESSO group. GPL-2.0-or-later. Rust translation 2026-12-30.

use super::beta_mod::{dq, stencil, table_extent};
use super::nonlocal::{AtomicProjectors, ProjectorError, ProjectorSetupError};
use crate::fortran::{ArrayError, extent, workspace};
use crate::math::erf;
use crate::upf::quadrature::simpson;
use crate::upf::upf_const::{e2, eps8, fpi};
use crate::upf::upf_to_internal::{array, need};

pub struct LocalTable {
    tab_vloc: Vec<f64>,
    omega: f64,
    zp: f64,
}

impl LocalTable {
    /// Regular three-dimensional Coulomb boundary conditions, without ESM.
    pub fn new(
        atom: &AtomicProjectors,
        qmax: f64,
        omega: f64,
    ) -> Result<Self, ProjectorSetupError> {
        let upf = &atom.upf;
        let zp = need(upf.zp, "zp")?;
        if !omega.is_finite()
            || omega <= 0.
            || !qmax.is_finite()
            || qmax < 0.
            || need(upf.is_gth, "is_gth")?
            || need(upf.tcoulombp, "tcoulombp")?
        {
            return Err(ProjectorError::Input(
                "expected a numerical local potential and finite grid",
            )
            .into());
        }
        let r = atom.rgrid.r.borrow()?;
        let rab = atom.rgrid.rab.borrow()?;
        let r = r.as_defined_slice()?;
        let vloc = array(&upf.vloc, "vloc")?.as_defined_slice()?;
        let tab_vloc = init_tab_vloc(qmax, omega, zp, r, rab.as_defined_slice()?, vloc)?;
        Ok(Self {
            tab_vloc,
            omega,
            zp,
        })
    }

    /// Interpolate the regular part and restore the analytic Coulomb tail.
    pub fn vloc_of_g(&self, gl: &[f64], tpiba2: f64) -> Result<Vec<f64>, ProjectorError> {
        let mut vloc = self.interp_vloc(gl, tpiba2)?;
        let fac = fpi / self.omega * self.zp * e2 / tpiba2;
        for (v, &g) in vloc.iter_mut().zip(gl) {
            if g > eps8 {
                *v -= fac * (-g * tpiba2 * 0.25).exp() / g;
            }
        }
        Ok(vloc)
    }

    /// dVloc/d|G|² for a periodic cell. Restore the derivative of the
    /// Coulomb tail after differentiating the regular grid values.
    pub(super) fn dvloc_of_g(&self, gl: &[f64], tpiba2: f64) -> Result<Vec<f64>, ProjectorError> {
        let mut dvloc = self.interp_dvloc(gl, tpiba2)?;
        for (v, &g) in dvloc.iter_mut().zip(gl) {
            if g >= eps8 {
                let g2a = g * tpiba2 / 4.;
                *v += fpi / self.omega * self.zp * e2 * (-g2a).exp() * (g2a + 1.)
                    / (g * tpiba2).powi(2);
            }
        }
        Ok(dvloc)
    }

    fn interp_dvloc(&self, gl: &[f64], tpiba2: f64) -> Result<Vec<f64>, ProjectorError> {
        let mut dvloc = interp_dtab(&self.tab_vloc, gl, tpiba2)?;
        for (v, &g) in dvloc.iter_mut().zip(gl) {
            *v = if g < eps8 {
                0.
            } else {
                *v / (2. * (g * tpiba2).sqrt())
            };
        }
        Ok(dvloc)
    }

    fn interp_vloc(&self, gl: &[f64], tpiba2: f64) -> Result<Vec<f64>, ProjectorError> {
        interpolate_shells(&self.tab_vloc, gl, tpiba2, true)
    }
}

pub(super) fn radial_extent(r: &[f64]) -> Result<usize, ProjectorError> {
    // readpp includes the first point beyond rcut, then forces an odd mesh.
    let first = r.iter().position(|&ri| ri > 10.).map_or(r.len(), |i| i + 1);
    if first == 0 {
        return Err(ProjectorError::Input("empty radial grid"));
    }
    let msh = 2 * first.div_ceil(2) - 1;
    Ok(msh)
}

fn init_tab_vloc(
    qmax_: f64,
    omega: f64,
    zp: f64,
    r: &[f64],
    rab: &[f64],
    vloc: &[f64],
) -> Result<Vec<f64>, ProjectorError> {
    let msh = radial_extent(r)?;
    if vloc.len() < msh {
        return Err(ProjectorError::Input("truncated local radial grid"));
    }
    let (mut qmax, mut nqx) = (0., 0);
    table_extent(qmax_, &mut qmax, &mut nqx, false)?;
    let mut aux = workspace(msh, ArrayError::AllocationFailure)?;
    let mut tab_vloc = workspace(extent(nqx) + 1, ArrayError::AllocationFailure)?;
    let count = super::nonlocal::dimension(msh)?;
    for iq in 1..=nqx {
        let q = f64::from(iq - 1) * dq;
        for ir in 0..msh {
            let x = r[ir];
            let reg = x * vloc[ir] + zp * e2 * erf(x);
            aux[ir] = if iq > 1 {
                reg * (q * x).sin() / q
            } else {
                x * reg
            };
        }
        tab_vloc[extent(iq)] = simpson(count, &aux, rab)? * fpi / omega;
    }
    for ir in 0..msh {
        aux[ir] = r[ir] * (r[ir] * vloc[ir] + zp * e2);
    }
    tab_vloc[0] = simpson(count, &aux, rab)? * fpi / omega;
    Ok(tab_vloc)
}

/// Both QE radial transforms use the same stencil. Vloc alone has a
/// separately integrated G=0 element at index zero.
pub(super) fn interpolate_shells(
    table: &[f64],
    gl: &[f64],
    tpiba2: f64,
    special_zero: bool,
) -> Result<Vec<f64>, ProjectorError> {
    tabulated_shells(table, gl, tpiba2, special_zero, |sample, window| {
        sample.value(window)
    })
}

/// Derivative stencil shared by vloc and the NLCC transform in rhoc_mod.
/// interp_dbeta uses a different operand order.
pub(super) fn interp_dtab(
    table: &[f64],
    gl: &[f64],
    tpiba2: f64,
) -> Result<Vec<f64>, ProjectorError> {
    tabulated_shells(table, gl, tpiba2, false, |sample, [a, b, c, d]| {
        let super::beta_mod::Cubic { px, ux, vx, wx, .. } = sample;
        (-a * (ux * vx + vx * wx + ux * wx) / 6. + b * (wx * vx - px * wx - px * vx) / 2.
            - c * (wx * ux - px * wx - px * ux) / 2.
            + d * (ux * vx - px * ux - px * vx) / 6.)
            / dq
    })
}

fn tabulated_shells(
    table: &[f64],
    gl: &[f64],
    tpiba2: f64,
    special_zero: bool,
    evaluate: impl Fn(super::beta_mod::Cubic, [f64; 4]) -> f64,
) -> Result<Vec<f64>, ProjectorError> {
    if !tpiba2.is_finite() || tpiba2 <= 0. {
        return Err(ProjectorError::Input("tpiba2"));
    }
    let mut vlocg = workspace(gl.len(), ArrayError::AllocationFailure)?;
    for (value, &g) in vlocg.iter_mut().zip(gl) {
        if !g.is_finite() || g < 0. {
            return Err(ProjectorError::Input("gl"));
        }
        *value = if special_zero && g < eps8 {
            table[0]
        } else {
            let sample = stencil((g * tpiba2).sqrt(), false)?;
            let window = table
                .get(extent(sample.i0)..=extent(sample.i3))
                .ok_or(ProjectorError::Input("momentum beyond tabulated grid"))?;
            evaluate(
                sample,
                window
                    .try_into()
                    .map_err(|_| ProjectorError::Input("interpolation stencil"))?,
            )
        };
    }
    Ok(vlocg)
}
