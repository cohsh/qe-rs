//! Superposed valence densities without spin or initial charge offsets.
//! QE 7.6 upflib/rhoat_mod.f90, Copyright (C) 2023 Quantum ESPRESSO
//! Foundation. PW/src/{atomic_rho,potinit}.f90, Copyright (C) 2001-2023
//! Quantum ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::beta_mod::{dq, table_extent};
use super::electrons::{Density, Result, StationaryIons};
use super::nonlocal::{AtomicProjectors, dimension};
use super::vloc_mod::{interpolate_shells, radial_extent};
use crate::constants::eps8;
use crate::fortran::{Complex64, extent};
use crate::precision::scale_parts;
use crate::upf::quadrature::simpson;
use crate::upf::upf_to_internal::array;

fn init_tab_rhoat(atom: &AtomicProjectors, qmax_: f64, omega: f64) -> Result<Vec<f64>> {
    let r = atom.rgrid.r.borrow()?;
    let rab = atom.rgrid.rab.borrow()?;
    let r = r.as_defined_slice()?;
    let msh = radial_extent(r)?;
    let rho_at = array(&atom.upf.rho_at, "rho_at")?.as_defined_slice()?;
    let rho_at = rho_at.get(..msh).ok_or("truncated radial charge")?;
    let (mut qmax, mut nqx) = (0., 0);
    table_extent(qmax_, &mut qmax, &mut nqx, false)?;
    let mut tab_rhoat = vec![0.; extent(nqx) + 1];
    let mut aux = vec![0.; msh];
    for iq in 1..=nqx {
        let q = f64::from(iq - 1) * dq;
        for ir in 0..msh {
            aux[ir] = if iq > 1 && r[ir] > eps8 {
                let qr = q * r[ir];
                rho_at[ir] * qr.sin() / qr
            } else {
                rho_at[ir]
            };
        }
        tab_rhoat[extent(iq)] = simpson(dimension(msh)?, &aux, rab.as_defined_slice()?)
            .map_err(super::nonlocal::ProjectorError::from)?
            / omega;
    }
    Ok(tab_rhoat)
}

fn interp_rhoat(tab_rhoat: &[f64], gl: &[f64], tpiba2: f64) -> Result<Vec<f64>> {
    Ok(interpolate_shells(tab_rhoat, gl, tpiba2, false)?)
}

impl StationaryIons {
    pub(super) fn rhoatg(&self) -> Result<Vec<f64>> {
        let gl = self.basis.gg();
        let qmax = (self.tpiba2 * gl.iter().copied().fold(0., f64::max))
            .sqrt()
            .max((self.cell.gcutm * self.tpiba2).sqrt());
        let tab_rhoat = init_tab_rhoat(&self.atom, qmax, self.omega)?;
        interp_rhoat(&tab_rhoat, gl, self.tpiba2)
    }

    fn atomic_rho_g(&self) -> Result<Vec<Complex64>> {
        let rhoatg = self.rhoatg()?;
        Ok(self
            .strf
            .iter()
            .zip(rhoatg)
            .map(|(&z, r)| scale_parts(z, r))
            .collect())
    }

    /// Neutral, one-species branch of the initial atomic superposition.
    pub fn potinit(&self) -> Result<Density> {
        let mut of_g = self.atomic_rho_g()?;
        let charge = self.omega * of_g[0].re;
        if !charge.is_finite() {
            return Err("nonfinite atomic charge".into());
        }
        if (charge - self.nelec).abs() > 1.0e-7 * charge {
            if charge > 1.0e-8 {
                for z in &mut of_g {
                    z.re = z.re / charge * self.nelec;
                    z.im = z.im / charge * self.nelec;
                }
            } else {
                of_g.fill(Complex64::default());
                of_g[0].re = self.nelec / self.omega;
            }
        }
        let of_r = self.basis.density_grid()?.rho_g2r_1spin(&of_g)?;
        Ok(Density { of_r, of_g })
    }
}
