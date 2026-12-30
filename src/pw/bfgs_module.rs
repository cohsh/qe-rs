//! QE 7.6 Modules/bfgs_module.f90, Copyright (C) 2003-2020 Quantum
//! ESPRESSO group. Originally written by Carlo Sbraccia. Variable-cell
//! extensions by Javier Antonio Montoya, Lorenzo Paulatto and Stefano
//! de Gironcoli. FCP by Minoru Otani and collaborators.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Fixed lattice with all Cartesian components mobile, bfgs_ndim=1.
//! The ten extra entries for cell and charge are inactive. The history
//! that PW writes to a formatted file is retained in memory across steps.
#![allow(
    non_snake_case,
    reason = "Keep the BFGS symbols and derivative notation"
)]

use super::electrons::Result;
use super::nonlocal::{dimension, product};
use super::read_namelists_module::RelaxControl;
use crate::basic_algebra_routines::{dot_product_, matrix_times_vector, vector_times_matrix};
use crate::cell::{dot, matmul, transpose};
use crate::constants::{eps8, eps16};
use crate::lapack::cholesky::DPOSV;

type Lattice = [[f64; 3]; 3];

pub(super) struct Bfgs {
    params: RelaxControl,
    metric: Vec<f64>,
    inv_metric: Vec<f64>,
    inv_hess: Vec<f64>,
    hinv: Lattice,
    pos_p: Vec<f64>,
    grad_p: Vec<f64>,
    energy_p: f64,
    nr_step_length: f64,
    bfgs_iter: usize,
    tr_min_hit: u8,
}

/// A completed ionic minimization or the next point to evaluate.
pub(super) struct BfgsStep {
    pub next: Option<Vec<f64>>,
    pub step_accepted: bool,
    pub energy_error: f64,
    pub gradient_error: f64,
}

fn block_diagonal(n: usize, block: Lattice) -> Result<Vec<f64>> {
    let mut matrix = vec![0.; product(n, n)?];
    for k in (0..n).step_by(3) {
        for j in 0..3 {
            for i in 0..3 {
                matrix[(k + j) * n + k + i] = block[j][i];
            }
        }
    }
    Ok(matrix)
}

pub(super) fn init_bfgs(params: RelaxControl, h: Lattice, nat: usize) -> Result<Bfgs> {
    let n = product(nat, 3)?;
    let hinv = super::geometry::inverse3(h)?;
    let g = matmul(transpose(h), h);
    let ginv = super::geometry::inverse3(g)?;
    let metric = block_diagonal(n, g)?;
    let inv_metric = block_diagonal(n, ginv)?;
    Ok(Bfgs {
        params,
        metric,
        inv_hess: inv_metric.clone(),
        inv_metric,
        hinv,
        pos_p: Vec::new(),
        grad_p: Vec::new(),
        energy_p: 0.,
        nr_step_length: 0.,
        bfgs_iter: 0,
        tr_min_hit: 0,
    })
}

impl Bfgs {
    fn reset_bfgs(&mut self) {
        self.inv_hess.clone_from(&self.inv_metric);
    }

    fn scnorm(&self, vect: &[f64]) -> f64 {
        let n = vect.len();
        let mut scnorm = 0.0_f64;
        for i in (0..n).step_by(3) {
            let mut ss = 0.;
            for k in 0..3 {
                for l in 0..3 {
                    ss += vect[i + k] * self.metric[(i + l) * n + i + k] * vect[i + l];
                }
            }
            scnorm = scnorm.max(ss.sqrt());
        }
        scnorm
    }

    fn update_inverse_hessian(&mut self, s: &[f64], grad: &[f64]) -> Result<()> {
        let n = grad.len();
        let mut y: Vec<_> = grad.iter().zip(&self.grad_p).map(|(a, b)| a - b).collect();
        let sdoty = dot_product_(s, &y)?;
        if sdoty.abs() < eps16 {
            self.reset_bfgs();
            return Ok(());
        }
        let mut B = self.inv_hess.clone();
        let mut yH = s.to_vec();
        let lda = dimension(n)?;
        let info = DPOSV(b'U', lda, 1, &mut B, lda, &mut yH, lda)?;
        if info != 0 {
            eprintln!("bfgs: Hessian solve returned info={info}");
        }
        let sBs = dot_product_(s, &yH)?;
        if sdoty < 0.20 * sBs {
            let Theta = 0.8 * sBs / (sBs - sdoty);
            for (v, &b) in y.iter_mut().zip(&yH) {
                *v = Theta * *v + (1. - Theta) * b;
            }
        }
        // The original retains the initial sdoty after damping y.
        let Hy = matrix_times_vector(&self.inv_hess, &y)?;
        let yH = vector_times_matrix(&y, &self.inv_hess)?;
        let theta = (1. + dot_product_(&y, &Hy)? / sdoty) / sdoty;
        for j in 0..n {
            for i in 0..n {
                let ij = i + n * j;
                self.inv_hess[ij] =
                    self.inv_hess[ij] + theta * s[i] * s[j] - (s[i] * yH[j] + Hy[i] * s[j]) / sdoty;
            }
        }
        Ok(())
    }

    fn energy_wolfe_condition(&self, energy: f64, slope: f64, trust_radius_old: f64) -> bool {
        energy - self.energy_p < self.params.w_1 * slope * trust_radius_old
    }

    fn gradient_wolfe_condition(&self, grad: &[f64], step_old: &[f64], slope: f64) -> Result<bool> {
        Ok(dot_product_(grad, step_old)?.abs() < -self.params.w_2 * slope)
    }

    fn compute_trust_radius(
        &self,
        lwolfe: bool,
        nr_step_length_old: f64,
        trust_radius_old: f64,
    ) -> f64 {
        // Called only after the energy Wolfe test has succeeded.
        let mut a = if nr_step_length_old > trust_radius_old + eps8 {
            1.5
        } else {
            1.1
        };
        if lwolfe {
            a *= 2.;
        }
        self.params
            .trust_radius_max
            .min(a * trust_radius_old)
            .min(self.nr_step_length)
    }

    fn direction(&mut self, grad: &[f64], check_uphill: bool) -> Result<Vec<f64>> {
        let mut step = matrix_times_vector(&self.inv_hess, grad)?;
        for v in &mut step {
            *v = -*v;
        }
        if check_uphill && dot_product_(grad, &step)? > 0. {
            self.reset_bfgs();
            return self.direction(grad, false);
        }
        self.nr_step_length = self.scnorm(&step);
        if self.nr_step_length < eps16 || !self.nr_step_length.is_finite() {
            return Err("bfgs: invalid Newton step length".into());
        }
        for v in &mut step {
            *v /= self.nr_step_length;
        }
        Ok(step)
    }

    /// Minimize in fractional coordinates with the cell metric. On rejection
    /// retry the previous line from its saved point and derivative.
    pub fn bfgs(
        &mut self,
        mut pos: Vec<f64>,
        mut energy: f64,
        mut grad: Vec<f64>,
    ) -> Result<BfgsStep> {
        let first = self.bfgs_iter == 0;
        let energy_error = if first {
            let step_tmp = matrix_times_vector(&self.inv_metric, &grad)?;
            (dot_product_(&grad, &step_tmp)?
                + 0.5 * dot_product_(&step_tmp, &matrix_times_vector(&self.metric, &step_tmp)?)?)
            .abs()
        } else {
            (self.energy_p - energy).abs()
        };
        let mut gradient_error = 0.0_f64;
        for v in grad.chunks_exact(3) {
            for h in self.hinv {
                gradient_error = gradient_error.max(dot(h, [v[0], v[1], v[2]]).abs());
            }
        }
        let params = self.params;
        let mut result = BfgsStep {
            next: None,
            step_accepted: false,
            energy_error,
            gradient_error,
        };
        if energy_error < params.etot_conv_thr && gradient_error < params.forc_conv_thr {
            return Ok(result);
        }
        if self.tr_min_hit > 1 {
            return Err("bfgs: repeated minimum radius without convergence".into());
        }

        let s: Vec<f64> = pos.iter().zip(&self.pos_p).map(|(x, y)| x - y).collect();
        let trust_radius_old = if first {
            params.trust_radius_ini
        } else {
            self.scnorm(&s)
        };
        if !trust_radius_old.is_finite() || trust_radius_old <= 0. {
            return Err("bfgs: empty displacement".into());
        }
        let step_old: Vec<f64> = s.iter().map(|v| v / trust_radius_old).collect();
        let slope = if first {
            0.
        } else {
            dot_product_(&self.grad_p, &step_old)?
        };
        let rejected = !first && !self.energy_wolfe_condition(energy, slope, trust_radius_old);
        let (mut step, mut trust_radius);
        if rejected {
            if (self.scnorm(&step_old) - 1.).abs() > 1.0e-10 {
                return Err("bfgs: step_old is not normalized".into());
            }
            step = step_old;
            let dE0s = slope * trust_radius_old;
            if dE0s > 0. {
                return Err("bfgs: positive directional derivative".into());
            }
            let den = energy - self.energy_p - dE0s;
            trust_radius = -0.5 * dE0s * trust_radius_old / den;
            pos.clone_from(&self.pos_p);
            energy = self.energy_p;
            grad.clone_from(&self.grad_p);
        } else {
            self.bfgs_iter += 1;
            result.step_accepted = !first;
            let nr_step_length_old = self.nr_step_length;
            let mut lwolfe = false;
            if !first {
                lwolfe = self.gradient_wolfe_condition(&grad, &step_old, slope)?;
                self.update_inverse_hessian(&s, &grad)?;
            }
            step = self.direction(&grad, true)?;
            trust_radius = if first {
                params.trust_radius_ini.min(self.nr_step_length)
            } else {
                self.compute_trust_radius(lwolfe, nr_step_length_old, trust_radius_old)
            };
        }
        if !first && trust_radius < params.trust_radius_min {
            self.tr_min_hit += 1;
            self.reset_bfgs();
            step = self.direction(&grad, false)?;
            trust_radius = if rejected {
                params.trust_radius_ini
            } else {
                params.trust_radius_min
            }
            .min(self.nr_step_length);
        } else {
            self.tr_min_hit = 0;
        }
        if !trust_radius.is_finite() {
            return Err("bfgs: invalid trust radius".into());
        }
        self.pos_p = pos;
        self.grad_p = grad;
        self.energy_p = energy;
        result.next = Some(
            self.pos_p
                .iter()
                .zip(step)
                .map(|(p, v)| p + trust_radius * v)
                .collect(),
        );
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uphill_trial_reuses_the_previous_point_and_line() -> Result<()> {
        let params = RelaxControl {
            nstep: 6,
            etot_conv_thr: 1.0e-6,
            forc_conv_thr: 1.0e-5,
            trust_radius_ini: 0.4,
            trust_radius_min: 1.0e-7,
            trust_radius_max: 1.,
            w_1: 0.05,
            w_2: 0.75,
            upscale: 10.,
            atomic_extrapolation: false,
        };
        let mut opt = init_bfgs(params, super::super::electrons::CUBIC, 1)?;
        // A one-dimensional quadratic with its minimum at 0.1 bohr.
        let trial = |opt: &mut Bfgs, x: f64| {
            let dx = x - 0.1;
            opt.bfgs(vec![x, 0., 0.], 5. * dx * dx, vec![10. * dx, 0., 0.])
        };
        let first = trial(&mut opt, 0.)?.next.unwrap();
        assert_eq!(first, [0.4, 0., 0.]);
        let retry = trial(&mut opt, first[0])?;
        assert!(!retry.step_accepted);
        assert!((retry.next.unwrap()[0] - 0.1).abs() < 1.0e-14);
        assert_eq!(opt.bfgs_iter, 1);
        assert_eq!(opt.pos_p, [0.; 3]);
        assert_eq!(opt.grad_p, [-1., 0., 0.]);
        Ok(())
    }
}
