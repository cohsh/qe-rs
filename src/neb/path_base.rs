//! QE 7.6 NEB/src/path_base.f90, Copyright (C) 2003-2007 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.
//! Serial energy-weighted tangents and climbing-image projection.

#![allow(
    non_snake_case,
    reason = "Preserve named energies of the original algorithm"
)]
use super::{Path, Scheme, difference, separation};
use crate::basic_algebra_routines::{Result, dot_product_, norm};
use crate::constants::{AUTOEV, BOHR_RADIUS_ANGS, eps32, pi};
use crate::diagnostics::QeError;

fn active(n: usize, first_last_opt: bool) -> Result<std::ops::Range<usize>> {
    let skip = usize::from(!first_last_opt);
    if n <= 2 * skip {
        return Err("no movable images".into());
    }
    Ok(skip..n - skip)
}

impl Path {
    /// Interpolate the initial input path, including fixed-potential
    /// electron counts when supplied. Return the recomputed length in bohr.
    pub fn initial_guess(
        &mut self,
        input_images: usize,
        mut fcp_nelec: Option<&mut [f64]>,
    ) -> Result<f64> {
        self.check()?;
        let n = self.num_of_images;
        if input_images < 2 || input_images > n || fcp_nelec.as_ref().is_some_and(|e| e.len() != n)
        {
            return Err("initial path dimensions".into());
        }
        let mut dr = Vec::new();
        let mut image_spacing = Vec::new();
        for i in 0..input_images - 1 {
            let mut diff = difference(self.image(i + 1), self.image(i));
            let distance = norm(&diff)?;
            if distance < 0.01 {
                return Err(QeError {
                    routine: "initial_guess",
                    message: " something wrong: images are too close",
                    code: 1,
                }
                .into());
            }
            for x in &mut diff {
                *x /= distance;
            }
            dr.push(diff);
            image_spacing.push(distance);
        }
        let path_length = image_spacing.iter().sum::<f64>();
        let mut pos_n = self.pos.clone();
        let mut fcp_nelec_n = fcp_nelec.as_deref().map(<[f64]>::to_vec);
        let mut i = 0;
        let mut s = 0.;
        for j in 1..n - 1 {
            s += path_length / (n - 1) as f64;
            if s > image_spacing[i] {
                s -= image_spacing[i];
                i += 1;
            }
            if i >= input_images - 1 {
                return Err(QeError {
                    routine: "initialize_path",
                    message: "i >= input_images",
                    code: (i + 1) as i32,
                }
                .into());
            }
            for (d, p) in pos_n[self.span(j)].iter_mut().enumerate() {
                *p = self.image(i)[d] + s * dr[i][d];
            }
            if let (Some(out), Some(e)) = (&mut fcp_nelec_n, fcp_nelec.as_deref()) {
                out[j] = e[i] + s / image_spacing[i] * (e[i + 1] - e[i]);
            }
        }
        pos_n[self.span(n - 1)].copy_from_slice(self.image(input_images - 1));
        if let (Some(mut out), Some(e)) = (fcp_nelec_n, fcp_nelec.take()) {
            out[n - 1] = e[input_images - 1];
            e.copy_from_slice(&out);
        }
        self.pos = pos_n;
        let mut path_length = 0.;
        for i in 1..n {
            path_length += separation(self.image(i), self.image(i - 1))?;
        }
        Ok(path_length)
    }

    /// Preserve the endpoint returns before normalization.
    pub fn real_space_tangent(&self, i: usize) -> Result<Vec<f64>> {
        let at = self.index(i)?;
        let (left, right) = (at.saturating_sub(1), (at + 1).min(self.num_of_images - 1));
        let across = || difference(self.image(right), self.image(left));
        if at == left || at == right {
            return Ok(across());
        }
        let (V_previous, V_actual, V_next) = (self.pes[left], self.pes[at], self.pes[right]);
        let forward = || difference(self.image(right), self.image(at));
        let backward = || difference(self.image(at), self.image(left));
        let mut rtan = if V_next > V_actual && V_actual > V_previous {
            forward()
        } else if V_next < V_actual && V_actual < V_previous {
            backward()
        } else if V_next == V_previous {
            across()
        } else {
            let abs_next = (V_next - V_actual).abs();
            let abs_previous = (V_previous - V_actual).abs();
            let delta_V_max = abs_next.max(abs_previous);
            let delta_V_min = abs_next.min(abs_previous);
            let (a, b) = if V_next > V_previous {
                (delta_V_max, delta_V_min)
            } else {
                (delta_V_min, delta_V_max)
            };
            forward()
                .into_iter()
                .zip(backward())
                .map(|(x, y)| x * a + y * b)
                .collect()
        };
        let length = norm(&rtan)?;
        if length == 0. {
            return Err("undefined tangent at coincident images".into());
        }
        for x in &mut rtan {
            *x /= length;
        }
        Ok(rtan)
    }

    pub fn new_tangent(&mut self) -> Result<()> {
        for i in 0..self.num_of_images {
            let col = self.span(i);
            let t = self.real_space_tangent(i + 1)?;
            self.tangent[col].copy_from_slice(&t);
        }
        Ok(())
    }

    pub fn elastic_constants(
        &mut self,
        k_min: f64,
        k_max: f64,
        Emin: f64,
        Emax: f64,
    ) -> Result<()> {
        self.check()?;
        let k_sum = k_max + k_min;
        let k_diff = k_max - k_min;
        let delta_E = Emax - Emin;
        self.k.fill(k_min);
        if delta_E > eps32 {
            for (value, energy) in self.k.iter_mut().zip(&self.pes) {
                *value = 0.5 * (k_sum - k_diff * (pi * (energy - Emin) / delta_E).cos());
            }
        }
        for value in &mut self.k {
            *value *= 0.5;
        }
        Ok(())
    }

    pub fn neb_gradient(&mut self, k_min: f64, k_max: f64, Emin: f64, Emax: f64) -> Result<()> {
        self.elastic_constants(k_min, k_max, Emin, Emax)?;
        self.project(true)
    }

    /// Deterministic string dynamics, llangevin is false.
    pub fn smd_gradient(&mut self) -> Result<()> {
        self.check()?;
        self.lang.fill(0.);
        self.project(false)
    }

    fn project(&mut self, elastic: bool) -> Result<()> {
        if self.mass.iter().any(|&m| !(m > 0.)) {
            return Err("nonpositive or undefined mass".into());
        }
        for i in 0..self.num_of_images {
            let interior = i > 0 && i + 1 < self.num_of_images;
            let span = self.span(i);
            let tangent = &self.tangent[span.clone()];
            if elastic && interior {
                let a = separation(self.image(i), self.image(i - 1))?;
                let b = separation(self.image(i + 1), self.image(i))?;
                let scale = (self.k[i] + self.k[i - 1]) * a - (self.k[i] + self.k[i + 1]) * b;
                for (g, t) in self.elastic_grad.iter_mut().zip(tangent) {
                    *g = t * 0.5 * scale;
                }
            }
            let grad = &mut self.grad[span.clone()];
            for ((g, p), m) in grad.iter_mut().zip(&self.grad_pes[span]).zip(&self.mass) {
                *g = p / m.sqrt();
            }
            if self.climbing[i] || interior {
                let projection = dot_product_(grad, tangent)?;
                for (j, (g, t)) in grad.iter_mut().zip(tangent).enumerate() {
                    if self.climbing[i] {
                        *g -= 2. * t * projection;
                    } else {
                        if elastic {
                            *g = self.elastic_grad[j] + *g;
                        }
                        *g -= t * projection;
                    }
                }
            }
        }
        Ok(())
    }

    /// Return the maximum force in eV/angstrom for a single image group.
    pub fn compute_error(
        &mut self,
        first_last_opt: bool,
        use_freezing: bool,
        path_thr: f64,
        lquick_min: bool,
    ) -> Result<f64> {
        self.check()?;
        let range = active(self.num_of_images, first_last_opt)?;
        self.frozen.fill(!first_last_opt);
        self.frozen[range.clone()].fill(false);
        for i in 0..self.num_of_images {
            let g = self.grad[self.span(i)]
                .iter()
                .fold(0.0f64, |m, v| m.max(v.abs()));
            self.error[i] = g / BOHR_RADIUS_ANGS * AUTOEV;
        }
        let err_max = self.error[range.clone()]
            .iter()
            .copied()
            .fold(0.0f64, f64::max);
        if use_freezing {
            for i in range {
                self.frozen[i] = self.error[i] < (0.5 * err_max).max(path_thr);
                if self.frozen[i] && lquick_min {
                    let span = self.span(i);
                    self.posold[span.clone()].copy_from_slice(&self.pos[span]);
                }
            }
        }
        Ok(err_max)
    }

    /// Apply an uncoupled ionic step to every unfrozen image.
    pub fn optimisation_step(&mut self, scheme: Scheme, ds: f64) -> Result<()> {
        self.check()?;
        for i in 0..self.num_of_images {
            if self.frozen[i] {
                continue;
            }
            match scheme {
                Scheme::SteepestDescent => self.steepest_descent(i + 1, ds)?,
                Scheme::Langevin => self.langevin(i + 1, ds)?,
                Scheme::QuickMin => self.quick_min(i + 1, ds)?,
            }
        }
        Ok(())
    }
}

pub fn fcp_compute_error(
    fcp_mu: f64,
    fcp_ef: &[f64],
    first_last_opt: bool,
) -> Result<(Vec<f64>, f64)> {
    let range = active(fcp_ef.len(), first_last_opt)?;
    let error: Vec<_> = fcp_ef
        .iter()
        .map(|ef| (fcp_mu - ef).abs() * AUTOEV)
        .collect();
    let err = error[range].iter().copied().fold(0., f64::max);
    Ok((error, err))
}
