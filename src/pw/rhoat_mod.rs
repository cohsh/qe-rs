//! Superposed valence and core densities without initial charge offsets.
//! PW/src/set_rhoc.f90, Copyright (C) 2001-2007 Quantum ESPRESSO group.
//! QE 7.6 upflib/rhoat_mod.f90, Copyright (C) 2023 Quantum ESPRESSO
//! Foundation. PW/src/{atomic_rho,potinit}.f90, Copyright (C) 2001-2023
//! Quantum ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::beta_mod::{dq, table_extent};
use super::electrons::{Density, Result, Species, StationaryIons, superpose};
use super::hamiltonian::PlaneWaveBasis;
use super::nonlocal::{AtomicProjectors, dimension};
use super::rhoc_mod::{init_tab_rhc, interp_drhc, interp_rhc};
use super::vloc_mod::{interpolate_shells, radial_extent};
use crate::constants::eps8;
use crate::fortran::{Complex64, extent};
use crate::upf::quadrature::simpson;
use crate::upf::upf_to_internal::array;

/// The radial sine transform has identical grid and quadrature for the
/// valence and core tables. Only the input radial measure differs.
pub(super) fn radial_transform(
    atom: &AtomicProjectors,
    qmax_: f64,
    omega: f64,
    rho_at: &[f64],
    factor: f64,
) -> Result<Vec<f64>> {
    let r = atom.rgrid.r.borrow()?;
    let rab = atom.rgrid.rab.borrow()?;
    let r = r.as_defined_slice()?;
    let msh = radial_extent(r)?;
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
        tab_rhoat[extent(iq)] = factor
            * simpson(dimension(msh)?, &aux, rab.as_defined_slice()?)
                .map_err(super::nonlocal::ProjectorError::from)?
            / omega;
    }
    Ok(tab_rhoat)
}

fn init_tab_rhoat(atom: &AtomicProjectors, qmax_: f64, omega: f64) -> Result<Vec<f64>> {
    let rho_at = array(&atom.upf.rho_at, "rho_at")?.as_defined_slice()?;
    radial_transform(atom, qmax_, omega, rho_at, 1.)
}

fn interp_rhoat(tab_rhoat: &[f64], gl: &[f64], tpiba2: f64) -> Result<Vec<f64>> {
    Ok(interpolate_shells(tab_rhoat, gl, tpiba2, false)?)
}

pub(crate) struct CoreShells {
    pub rhocg: Vec<f64>,
    pub drhocg: Vec<f64>,
    /// Radial table shared with interpolations at shifted wave vectors.
    pub tab_rhc: Vec<f64>,
}

pub(super) fn density_shells(
    atom: &AtomicProjectors,
    qmax: f64,
    omega: f64,
    gl: &[f64],
    tpiba2: f64,
) -> Result<(Vec<f64>, Option<CoreShells>)> {
    let rhoatg = interp_rhoat(&init_tab_rhoat(atom, qmax, omega)?, gl, tpiba2)?;
    let rhocg = if atom.upf.nlcc.ok_or("missing core correction flag")? {
        let tab_rhc = init_tab_rhc(atom, qmax, omega)?;
        Some(CoreShells {
            rhocg: interp_rhc(&tab_rhc, gl, tpiba2)?,
            drhocg: interp_drhc(&tab_rhc, gl, tpiba2)?,
            tab_rhc,
        })
    } else {
        None
    };
    Ok((rhoatg, rhocg))
}

pub(super) fn set_rhoc(basis: &PlaneWaveBasis, species: &[Species]) -> Result<Option<Density>> {
    if !species.iter().any(|sp| sp.rhocg.is_some()) {
        return Ok(None);
    }
    let of_g = superpose(species, None, |sp| {
        sp.rhocg.as_ref().map(|core| core.rhocg.as_slice())
    });
    let of_r = basis.density_grid()?.rho_g2r_1spin(&of_g)?;
    Ok(Some(Density { of_r, of_g }))
}

impl StationaryIons {
    pub(super) fn atomic_rho_g(&self) -> Vec<Complex64> {
        let mut of_g = superpose(&self.species, None, |sp| Some(&sp.rhoatg));
        if let Some(mag) = &self.starting_magnetization {
            of_g.extend(superpose(&self.species, Some(mag), |sp| Some(&sp.rhoatg)));
        }
        of_g
    }

    /// Neutral initial atomic superposition.
    pub fn potinit(&self) -> Result<Density> {
        let mut of_g = self.atomic_rho_g();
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
        let of_r = self
            .basis
            .density_grid()?
            .rho_g2r_Nspin(&of_g, self.nspin)?;
        Ok(Density { of_r, of_g })
    }
}
