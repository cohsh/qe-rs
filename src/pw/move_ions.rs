//! Fixed-cell relaxation from QE 7.6 PW/src/{run_pwscf,move_ions}.f90,
//! Copyright (C) 2013-2020 and 2002-2017
//! Quantum ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Preserve orbitals and the fixed-cell reciprocal basis between steps.
//! History for a running calculation is kept in memory.

use super::bfgs_module::{Bfgs, BfgsStep, init_bfgs};
use super::electrons::{Result, StationaryIons, Subspace};
use super::geometry::cryst_to_cart;
use super::mix::Mixer;
use super::nonlocal::dimension;
use super::read_namelists_module::RelaxControl;
use super::self_consistency::ScfControl;
use crate::fortran::FArray;

pub struct IonicStep {
    /// Energy in Ry, Cartesian positions in alat and forces in Ry/bohr.
    pub etot: f64,
    pub tau: Vec<[f64; 3]>,
    pub force: Vec<[f64; 3]>,
    pub iterations: usize,
}

pub(super) fn coordinates(
    v: Vec<f64>,
    basis: &[[f64; 3]; 3],
    iflag: i32,
) -> Result<FArray<f64, 2>> {
    let n = v.len() / 3;
    let mut vectors = FArray::from_vec([3, n], [1, 1], v)?;
    cryst_to_cart(dimension(n)?, &mut vectors, basis, iflag)?;
    Ok(vectors)
}

impl StationaryIons {
    fn move_ions(&self, optimizer: &mut Bfgs, step: &IonicStep) -> Result<BfgsStep> {
        let pos = coordinates(step.tau.concat(), &self.bg, -1)?;
        let grad = coordinates(
            step.force
                .iter()
                .flatten()
                .map(|x| -x * self.cell.alat)
                .collect(),
            &self.cell.at,
            -1,
        )?;
        optimizer.bfgs(
            pos.as_defined_slice()?.to_vec(),
            step.etot,
            grad.as_defined_slice()?.to_vec(),
        )
    }

    /// Run a fresh BFGS trajectory. Report all evaluated positions,
    /// including line-search points that did not satisfy the Wolfe test.
    pub fn relax(
        &mut self,
        mut control: ScfControl,
        mixing_ndim: usize,
        params: RelaxControl,
    ) -> Result<Vec<IonicStep>> {
        if self.nspin != 1 {
            return Err("spin-polarized relaxation is unsupported".into());
        }
        let h = self.cell.at.map(|v| v.map(|x| x * self.cell.alat));
        let mut optimizer = init_bfgs(params, h, self.cell.tau.len())?;
        let mut trace = Vec::new();
        let starting_scf_threshold = control.tr2;
        let mut scf = self.crystal_scf(control, mixing_ndim)?;
        for idone in 1..=params.nstep {
            let step = IonicStep {
                etot: scf.iterations.last().ok_or("missing energy")?.etot,
                iterations: scf.iterations.len(),
                tau: self.cell.tau.clone(),
                force: self.forces(&scf)?.force,
            };
            let update = self.move_ions(&mut optimizer, &step)?;
            trace.push(step);
            let Some(pos) = update.next else {
                return Ok(trace);
            };
            if idone == params.nstep {
                break;
            }
            if update.step_accepted {
                control.tr2 = starting_scf_threshold
                    * 1.0_f64
                        .min(update.energy_error / (params.etot_conv_thr * params.upscale))
                        .min(update.gradient_error / (params.forc_conv_thr * params.upscale));
                control.tr2 = (starting_scf_threshold / params.upscale).max(control.tr2);
            }
            let btype = self.band_types(&scf.state.wg)?;
            let state = scf.state;
            let mut rho = self.extrapolate_charge(pos, state.rho, params.atomic_extrapolation)?;
            // hinit1: the orbitals of the last step give the occupations of
            // the PAW projectors at the new positions, and these the
            // one-center coefficients, which are symmetrized.
            if self.okpaw() {
                rho.bec = self.compute_becsum(&state.evc, &state.wg, self.nbnd)?.1;
            }
            let mut potential = self.v_of_rho(&rho)?;
            self.symmetrize_ddd(&mut potential)?;
            control.ethr = 1.0e-6;
            scf = self.iterate(
                state.evc,
                control,
                (rho, potential),
                Mixer::new(mixing_ndim)?,
                Subspace::Retained,
                btype,
            )?;
        }
        Err("BFGS iteration limit reached".into())
    }
}
