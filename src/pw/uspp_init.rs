//! QE 7.6 PW/src/init_us_2.f90, Copyright (C) 2001-2021 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::PwKernelError;
use super::electrons::StationaryIons;
use super::nonlocal::{
    AtomicProjectors, ProjectorError, StructureFactors, init_us_2_acc, k_plus_g,
};
use crate::fortran::{Complex64, FArray};

/// One PW call's module variables for the scalar CPU dispatch.
pub struct ProjectorContext<'a> {
    pub atom: &'a AtomicProjectors,
    pub npwx: usize,
    pub g: &'a FArray<f64, 2>,
    pub phases: &'a StructureFactors,
    pub tau: [f64; 3],
    pub tpiba: f64,
}

pub fn init_us_2(
    igk_: &[i32],
    q_: [f64; 3],
    context: ProjectorContext<'_>,
) -> Result<Vec<Complex64>, ProjectorError> {
    let ProjectorContext {
        atom,
        npwx,
        g,
        phases,
        tau,
        tpiba,
    } = context;
    init_us_2_acc(atom, npwx, igk_, q_, g, phases, tau, tpiba)
}

/// Species-major beta columns at one k point. The instantaneous phase
/// and angular-channel expansion are shared with both derivatives.
pub(super) struct ProjectorSet<'a> {
    pub basis: &'a super::hamiltonian::PlaneWaveBasis,
    pub cell: &'a super::electrons::Crystal,
    pub species: &'a [super::electrons::Species],
    pub phases: &'a [StructureFactors],
    pub blocks: &'a [super::nonlocal::SiteBlock],
    pub igk: &'a [i32],
    pub xk: [f64; 3],
}

impl StationaryIons {
    /// The projectors of the one-based k point ik.
    pub(super) fn projector_set(&self, ik: i32) -> Result<ProjectorSet<'_>, PwKernelError> {
        let (xk, igk) = self.basis.klist().plane_waves(ik)?;
        Ok(ProjectorSet {
            basis: &self.basis,
            cell: &self.cell,
            species: &self.species,
            phases: &self.phases,
            blocks: &self.blocks,
            igk,
            xk,
        })
    }
}

impl ProjectorSet<'_> {
    fn tpiba(&self) -> f64 {
        crate::constants::tpi / self.cell.alat
    }
    /// The plane waves k+G in inverse bohr.
    pub fn gk(&self) -> Result<Vec<[f64; 3]>, ProjectorError> {
        let (mut gk, _) = k_plus_g(self.xk, self.igk, self.basis.g())?;
        for x in gk.iter_mut().flatten() {
            *x *= self.tpiba();
        }
        Ok(gk)
    }
    fn assemble(
        &self,
        generate: impl Fn(ProjectorContext<'_>) -> Result<Vec<Complex64>, ProjectorError>,
    ) -> Result<Vec<Complex64>, ProjectorError> {
        let mut columns = Vec::new();
        for site in self.blocks {
            let na = site.na;
            columns.extend(generate(ProjectorContext {
                atom: &self.species[self.cell.ityp[na]].atom,
                npwx: self.basis.npwx() as usize,
                g: self.basis.g(),
                phases: &self.phases[na],
                tau: self.cell.tau[na],
                tpiba: self.tpiba(),
            })?);
        }
        Ok(columns)
    }
    pub fn columns(&self) -> Result<Vec<Complex64>, ProjectorError> {
        self.assemble(|ctx| init_us_2(self.igk, self.xk, ctx))
    }
    pub fn gen_us_dj(&self) -> Result<Vec<Complex64>, ProjectorError> {
        self.assemble(|ctx| super::nonlocal::gen_us_dj_base(ctx, self.igk, self.xk))
    }
    pub fn gen_us_dy(&self, u: [f64; 3]) -> Result<Vec<Complex64>, ProjectorError> {
        self.assemble(|ctx| super::nonlocal::gen_us_dy_base(ctx, self.igk, self.xk, u))
    }
}
