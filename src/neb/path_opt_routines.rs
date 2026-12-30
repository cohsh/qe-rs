//! QE 7.6 NEB/src/path_opt_routines.f90, Copyright (C) 2003-2006
//! Quantum ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::{Path, difference};
use crate::basic_algebra_routines::{Result, dot_product_, norm};
use crate::constants::eps16;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Scheme {
    SteepestDescent,
    Langevin,
    QuickMin,
}

impl Path {
    /// Use caller-supplied Langevin displacements.
    pub fn langevin(&mut self, idx: usize, ds: f64) -> Result<()> {
        for j in self.span(self.index(idx)?) {
            self.pos[j] = self.pos[j] - ds * self.grad[j] + self.lang[j];
        }
        Ok(())
    }

    pub fn steepest_descent(&mut self, idx: usize, ds: f64) -> Result<()> {
        for j in self.span(self.index(idx)?) {
            self.pos[j] -= ds * ds * self.grad[j];
        }
        Ok(())
    }

    pub fn quick_min(&mut self, idx: usize, ds: f64) -> Result<()> {
        let span = self.span(self.index(idx)?);
        let mut vel = difference(&self.pos[span.clone()], &self.posold[span.clone()]);
        let grad = &self.grad[span.clone()];
        let norm_grad = norm(grad)?;
        let norm_vel = norm(&vel)?;
        if norm_grad > eps16 && norm_vel > eps16 {
            let force_versor: Vec<_> = grad.iter().map(|g| -g / norm_grad).collect();
            let projection = dot_product_(&vel, &force_versor)?;
            for (v, u) in vel.iter_mut().zip(force_versor) {
                *v = 0.0f64.max(projection) * u;
            }
        } else {
            vel.fill(0.);
        }
        let mut step = vel;
        for (s, g) in step.iter_mut().zip(grad) {
            *s -= ds * ds * g;
        }
        let norm_step = norm(&step)?;
        if norm_step == 0. {
            return Err("quick_min cannot normalize a zero step".into());
        }
        self.posold[span.clone()].copy_from_slice(&self.pos[span.clone()]);
        for (p, s) in self.pos[span].iter_mut().zip(step) {
            *p += s / norm_step * norm_step.min(0.6);
        }
        Ok(())
    }
}
