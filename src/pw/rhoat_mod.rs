//! Superposed valence and core densities without initial charge offsets.
//! PW/src/set_rhoc.f90, Copyright (C) 2001-2007 Quantum ESPRESSO group.
//! QE 7.6 upflib/rhoat_mod.f90, Copyright (C) 2023 Quantum ESPRESSO
//! Foundation. PW/src/{atomic_rho,potinit}.f90, Copyright (C) 2001-2023
//! Quantum ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::beta_mod::RadialTable;
use super::compute_becsum::Becsum;
use super::electrons::{Density, Result, Species, StationaryIons, superpose};
use super::hamiltonian::PlaneWaveBasis;
use super::nonlocal::{AtomicProjectors, ProjectorError, dimension};
use super::paw_init::PAW_atomic_becsum;
use super::random_numbers::RandomNumbers;
use super::rhoc_mod::{init_tab_rhc, interp_drhc, interp_rhc};
use super::vloc_mod::{interpolate_shells, radial_extent};
use crate::constants::eps8;
use crate::fortran::Complex64;
use crate::upf::quadrature::simpson;
use crate::upf::upf_to_internal::array;

/// The radial sine transform has identical grid and quadrature for the
/// valence and core tables. Only the input radial measure differs. The
/// table is filled up to qmax_, or replaced when it ends before it, with
/// the status of init_tab.
pub(super) fn radial_transform(
    table: &mut RadialTable,
    atom: &AtomicProjectors,
    qmax_: f64,
    omega: f64,
    rho_at: &[f64],
    factor: f64,
) -> Result<i32> {
    let r = atom.rgrid.r.borrow()?;
    let rab = atom.rgrid.rab.borrow()?;
    let (r, rab) = (r.as_defined_slice()?, rab.as_defined_slice()?);
    let msh = radial_extent(r)?;
    let rho_at = rho_at.get(..msh).ok_or("truncated radial charge")?;
    let count = dimension(msh)?;
    let mut aux = vec![0.; msh];
    Ok(table.init_column(qmax_, |q| {
        for ir in 0..msh {
            aux[ir] = if q > 0. && r[ir] > eps8 {
                let qr = q * r[ir];
                rho_at[ir] * qr.sin() / qr
            } else {
                rho_at[ir]
            };
        }
        Ok(factor * simpson(count, &aux, rab).map_err(ProjectorError::from)? / omega)
    })?)
}

fn init_tab_rhoat(
    table: &mut RadialTable,
    atom: &AtomicProjectors,
    qmax_: f64,
    omega: f64,
) -> Result<i32> {
    let rho_at = array(&atom.upf.rho_at, "rho_at")?.as_defined_slice()?;
    radial_transform(table, atom, qmax_, omega, rho_at, 1.)
}

fn interp_rhoat(tab_rhoat: &RadialTable, gl: &[f64], tpiba2: f64) -> Result<Vec<f64>> {
    Ok(interpolate_shells(tab_rhoat, gl, tpiba2, None)?)
}

pub(crate) struct CoreShells {
    pub rhocg: Vec<f64>,
    pub drhocg: Vec<f64>,
    /// Radial table shared with interpolations at shifted wave vectors.
    pub tab_rhc: RadialTable,
}

pub(super) fn density_shells(
    atom: &AtomicProjectors,
    qmax: f64,
    omega: f64,
    gl: &[f64],
    tpiba2: f64,
) -> Result<(Vec<f64>, Option<CoreShells>)> {
    let mut tab_rhoat = RadialTable::default();
    init_tab_rhoat(&mut tab_rhoat, atom, qmax, omega)?;
    let rhoatg = interp_rhoat(&tab_rhoat, gl, tpiba2)?;
    let rhocg = if atom.upf.nlcc.ok_or("missing core correction flag")? {
        let mut tab_rhc = RadialTable::default();
        init_tab_rhc(&mut tab_rhc, atom, qmax, omega)?;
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
    let bec = Becsum::default();
    Ok(Some(Density { of_r, of_g, bec }))
}

impl StationaryIons {
    pub(super) fn atomic_rho_g(&self) -> Vec<Complex64> {
        let mut of_g = superpose(&self.species, None, |sp| Some(&sp.rhoatg));
        if let Some(mag) = &self.starting_magnetization {
            of_g.extend(superpose(&self.species, Some(mag), |sp| Some(&sp.rhoatg)));
        }
        of_g
    }

    /// Neutral initial atomic superposition, with the atomic occupations of
    /// the PAW projectors. Their noise starts from the random sequence of
    /// the run.
    pub fn potinit(&self) -> Result<Density> {
        self.starting_density(&mut self.random.clone())
    }

    /// potinit with the random sequence of the caller, which the noise of
    /// the PAW occupations advances before the starting orbitals.
    pub(super) fn starting_density(&self, random: &mut RandomNumbers) -> Result<Density> {
        let mut of_g = self.atomic_rho_g();
        let mut bec = Becsum::default();
        let magnetization = self.starting_magnetization.as_deref().unwrap_or(&[]);
        self.with_paw(|_, atoms, symmetry| {
            let wfc = self.starting_wfc;
            PAW_atomic_becsum(atoms, symmetry, wfc, magnetization, random, &mut bec)
        })?;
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
        Ok(Density { of_r, of_g, bec })
    }
}
