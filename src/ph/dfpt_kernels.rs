//! Self-consistency loop of the linear response, QE 7.6.
//! LR_Modules/dfpt_kernels.f90, Copyright (C) 2025-2026 Quantum ESPRESSO
//! Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spin channel on a single FFT grid, for insulators and for metals
//! with smeared occupations. Two chemical potentials, PAW mixing, the
//! noncollinear magnetic equations, restart records and MPI reductions are
//! not included.

#![allow(clippy::too_many_arguments, reason = "Keep the original argument list")]

use super::dfpt::{MixPotential, ResponseControl, psymdvscf};
use super::dfpt_type::{allocate_dfpt_ldos, dfpt_data_type, dfpt_dvscfp_to_dvscfs, metal_at_gamma};
use super::dv_of_drho_lr::dv_of_drho;
use super::efermi_shift::{NPERTX, ef_shift_new, ef_shift_wfc_new};
use super::localdos_mod::localdos_new;
use super::response_kernels::{sternheimer_kernel, sternheimer_postprocess};
use super::response_operators::interleaved;
use super::sternheimer::{GroundState, ResponseBuffers};
use crate::fortran::Complex64 as Z;
use crate::precision::complex_difference;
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
    /// Shift of the Fermi energy of each perturbation in Ry, printed for
    /// metals at q=0.
    pub def: Option<[Z; NPERTX]>,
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
    // For a metal at q=0 compute the local density of states at Ef.
    let lmetq0 = metal_at_gamma(ions, control.lgamma);
    let mut ldos_data = None;
    if lmetq0 {
        let mut ldos = allocate_dfpt_ldos(ions);
        localdos_new(ground, &mut ldos, ground.ef, None)?;
        ldos_data = Some(ldos);
    }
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
        // For a metal at q=0 add to the density response the effect of the
        // shift of the Fermi energy, Eq. (75) of Rev. Mod. Phys. 73, 515
        // (2001).
        if let Some(ldos_data) = &ldos_data {
            ef_shift_new(ions, control, ldos_data, dfpt_data)?;
        }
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
            def: ldos_data.as_ref().and(dfpt_data.def.as_ref()).map(|def| {
                let mut shift = [ZERO; NPERTX];
                shift[..npert].copy_from_slice(&def[..npert]);
                shift
            }),
        });
        if control.convt {
            break;
        }
    }
    if lmetq0 {
        // Update the response potential with the shift of the Fermi energy.
        let Some(def) = dfpt_data.def.clone() else {
            return Err("dfpt_kernel: the shift of the Fermi energy is not allocated".into());
        };
        for (ipert, &def) in def.iter().enumerate() {
            let range = ipert * nnr..(ipert + 1) * nnr;
            for potential in [&mut dfpt_data.dvscfp, &mut dfpt_data.dvscfs] {
                for value in &mut potential[range.clone()] {
                    *value = complex_difference(*value, def);
                }
            }
        }
        // Update the response orbitals. drhos and drhop already hold the
        // shift.
        ef_shift_wfc_new(ground, dfpt_data, buffers)?;
    }
    Ok(())
}
