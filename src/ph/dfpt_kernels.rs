//! Self-consistency loop of the linear response, QE 7.6.
//! LR_Modules/dfpt_kernels.f90, Copyright (C) 2025-2026 Quantum ESPRESSO
//! Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spin channel on a single FFT grid for insulators. The Fermi-energy
//! shift of metals, PAW mixing, the noncollinear magnetic equations,
//! restart records and MPI reductions are not included.

#![allow(clippy::too_many_arguments, reason = "Keep the original argument list")]

use super::dfpt::{MixPotential, ResponseControl, psymdvscf};
use super::dfpt_type::{dfpt_data_type, dfpt_dvscfp_to_dvscfs};
use super::dv_of_drho_lr::dv_of_drho;
use super::response_kernels::{sternheimer_kernel, sternheimer_postprocess};
use super::response_operators::interleaved;
use super::sternheimer::{GroundState, ResponseBuffers};
use crate::fortran::Complex64 as Z;
use crate::pw::electrons::Result;
use crate::pw::nonlocal::{dimension, product};

const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// One printed line pair of the self-consistency loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Iteration {
    pub iter: i32,
    pub thresh: f64,
    pub alpha_mix: f64,
    pub dr2: f64,
    pub averlt: f64,
}

fn store(parts: &[f64], target: &mut [Z]) {
    for (value, pair) in target.iter_mut().zip(parts.chunks_exact(2)) {
        *value = Z {
            re: pair[0],
            im: pair[1],
        };
    }
}

/// Iterate the Sternheimer solutions and the response potential of npert
/// perturbations to self-consistency. control.convt reports convergence
/// and history receives what the original prints at every iteration.
pub fn dfpt_kernel(
    ground: &GroundState<'_>,
    control: &mut ResponseControl,
    mixer: &mut MixPotential,
    npert: usize,
    iter0: i32,
    buffers: &mut ResponseBuffers,
    dr2: &mut f64,
    dfpt_data: &mut dfpt_data_type,
    history: &mut Vec<Iteration>,
) -> Result<()> {
    let ions = ground.ions;
    let nnr = ions.basis.nnr();
    let nsolv = 1;
    let npol = 1;
    if npert == 0 || dfpt_data.npert != npert {
        return Err("dfpt_kernel: inconsistent number of perturbations".into());
    }
    if control.alpha_mix.len() < control.niter_ph {
        return Err("dfpt_kernel: truncated alpha_mix".into());
    }
    let ndim_pot = product(npert, nnr)?;
    let mut dvscftmp = vec![ZERO; ndim_pot];
    let mut thresh = 0.0;
    let mut averlt = 0.0;
    let mut all_conv = true;
    for kter in 1..=control.niter_ph {
        let iter = dimension(kter)? + iter0;
        let first_iter = iter == 1;
        dfpt_data.drhos.fill(ZERO);
        if first_iter || kter == 1 {
            thresh = 1.0e-2;
        } else {
            thresh = (1.0e-1 * dr2.sqrt()).min(thresh);
        }
        sternheimer_kernel(
            ground,
            first_iter,
            false,
            npert,
            buffers,
            thresh,
            &dfpt_data.dvscfs,
            &mut all_conv,
            &mut averlt,
            &mut dfpt_data.drhos,
        )?;
        sternheimer_postprocess(nsolv, dfpt_data)?;
        if !control.lgamma_gamma {
            psymdvscf(control, &mut dfpt_data.drhos)?;
            psymdvscf(control, &mut dfpt_data.drhop)?;
        }
        for ipert in 0..npert {
            let range = ipert * nnr..(ipert + 1) * nnr;
            dvscftmp[range.clone()].copy_from_slice(&dfpt_data.drhop[range.clone()]);
            let drhoc = dfpt_data.drhoc.as_ref().map(|drhoc| &drhoc[range.clone()]);
            dv_of_drho(ions, control, &mut dvscftmp[range], drhoc)?;
        }
        let mut vout = interleaved(&dvscftmp);
        let mut vin = interleaved(&dfpt_data.dvscfp);
        let mut convt = control.convt;
        mixer.mix_potential(
            2 * ndim_pot,
            &mut vout,
            &mut vin,
            control.alpha_mix[kter - 1],
            dr2,
            npert as f64 * control.tr2_ph / f64::from(npol),
            iter,
            control.nmix_ph,
            &mut convt,
        )?;
        control.convt = convt;
        store(&vout, &mut dvscftmp);
        store(&vin, &mut dfpt_data.dvscfp);
        dfpt_dvscfp_to_dvscfs(dfpt_data)?;
        // check_all_convt has a single process to compare.
        *dr2 /= npert as f64;
        history.push(Iteration {
            iter,
            thresh,
            alpha_mix: control.alpha_mix[kter - 1],
            dr2: *dr2,
            averlt,
        });
        if control.convt {
            break;
        }
    }
    Ok(())
}
