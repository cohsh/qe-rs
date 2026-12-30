//! NEB/src/fcp_opt_routines.f90. Copyright (C) 2003-2017 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-30.
//! Input capacitance is the unscaled result of fcp_capacitance.
use crate::basic_algebra_routines::Result;
use crate::constants::{e2, eps4, eps16};
use crate::diagnostics::QeError;

pub fn step_newton(dos: f64, force: f64, capacitance: f64) -> Result<f64> {
    let capacitance = e2 * capacitance;
    let hess = if capacitance > eps4 {
        dos.min(capacitance)
    } else {
        dos
    };
    if hess > eps4 {
        Ok(hess * force)
    } else {
        Err(QeError {
            routine: "step_newton",
            message: "capacitance is not positive",
            code: 1,
        }
        .into())
    }
}

pub fn fcp_opt_scale(fcp_max_volt: f64, capacitance: f64) -> f64 {
    0.6 / (fcp_max_volt * (e2 * capacitance))
}

/// The first-call flag is independent for each image and stays set
/// while an image is frozen.
#[derive(Default)]
pub struct ChargeHistory {
    previous: Vec<Option<(f64, f64)>>,
}

impl ChargeHistory {
    #[allow(
        clippy::too_many_arguments,
        reason = "Keep the path state and control inputs distinct"
    )]
    pub fn fcp_line_minimization(
        &mut self,
        fcp_nelec: &mut [f64],
        fcp_mu: f64,
        fcp_ef: &[f64],
        fcp_dos: &[f64],
        frozen: &[bool],
        step_max: f64,
        capacitance: f64,
    ) -> Result<()> {
        let n = fcp_nelec.len();
        if n == 0
            || [fcp_ef.len(), fcp_dos.len(), frozen.len()]
                .iter()
                .any(|&m| m != n)
            || !self.previous.is_empty() && self.previous.len() != n
        {
            return Err("charge history dimensions".into());
        }
        self.previous.resize(n, None);
        for image in 0..n {
            if frozen[image] {
                continue;
            }
            let nelec = fcp_nelec[image];
            let force = fcp_mu - fcp_ef[image];
            let (nelec0, force0) = self.previous[image].unwrap_or((nelec, force));
            let nelec_new = if (force0 - force).abs() < eps16 {
                nelec + step_newton(fcp_dos[image], force, capacitance)?
            } else {
                (nelec * force0 - nelec0 * force) / (force0 - force)
            };
            self.previous[image] = Some((nelec, force));
            let step = (nelec_new - nelec).min(step_max).max(-step_max);
            fcp_nelec[image] = nelec + step;
        }
        Ok(())
    }
}
