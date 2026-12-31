//! Sternheimer equations of every k point and perturbation, QE 7.6.
//! LR_Modules/response_kernels.f90, Copyright (C) 2001-2018 Quantum ESPRESSO
//! group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spin channel and complex k points, with fixed or smeared
//! occupations: the bands of a metal carry their occupations through
//! orthogonalize. The time-reversed equations of the noncollinear magnetic
//! case, ultrasoft and PAW augmentation, and MPI reductions are not
//! included.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "Keep the original argument lists, indices and loop order"
)]

use super::dfpt_type::dfpt_data_type;
use super::response_operators::ResponseBands;
use super::sternheimer::{GroundState, KOperator, ResponseBuffers, cg_psi, cgsolve_all};
use crate::fortran::Complex64 as Z;
use crate::precision::complex_sum;
use crate::pw::electrons::Result;
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::nonlocal::product;

const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// Solve the Sternheimer equations of npert perturbations at every k
/// point and accumulate the density response on the wave grid.
pub fn sternheimer_kernel(
    ground: &GroundState<'_>,
    first_iter: bool,
    time_reversed: bool,
    npert: usize,
    buffers: &mut ResponseBuffers,
    thresh: f64,
    dvscfins: &[Z],
    all_conv: &mut bool,
    avg_iter: &mut f64,
    drhoout: &mut [Z],
) -> Result<()> {
    if time_reversed {
        return Err("sternheimer_kernel: time-reversed equations are not ported".into());
    }
    let ions = ground.ions;
    let npwx = ground.npwx();
    let nbnd = ground.nbnd;
    let nnr = ions.basis.nnr();
    let nksq = ground.nksq();
    let size = product(npwx, nbnd)?;
    storage(dvscfins.len(), product(nnr, npert)?)?;
    storage(drhoout.len(), product(nnr, npert)?)?;
    let records = product(nksq, npert)?;
    storage(buffers.dvpsi.len(), records)?;
    storage(buffers.dpsi.len(), records)?;
    let mut aux2 = vec![ZERO; size];
    let mut dvpsi = vec![ZERO; size];
    let mut dpsi = vec![ZERO; size];
    *all_conv = true;
    let mut tot_num_iter = 0;
    let mut tot_cg_calls = 0;
    for ik in 0..nksq {
        let (ikk, ikq) = (ground.ikks(ik), ground.ikqs(ik));
        let npwq = ground.ngk(ikq);
        let (ikmk, ikmkmq) = (ikk, ikq);
        let evc = ground.evc_k(ikmk);
        let evq = ground.evc_k(ikmkmq);
        // init_us_2 and g2_kin at k+q are held by the operator.
        let operator = KOperator::new(ground, ik)?;
        let h_diag = ResponseBands {
            npwx,
            npwq,
            npol: 1,
            nbnd,
            nbnd_occ: ground.nbnd_occ[ikk],
        }
        .h_prec(evq, operator.g2kin(), false, ions.basis.gstart())?;
        for ipert in 0..npert {
            let nrec = ipert * nksq + ik;
            storage(buffers.dvpsi[nrec].len(), size)?;
            dvpsi.copy_from_slice(&buffers.dvpsi[nrec]);
            if !first_iter {
                operator.apply_dpot_bands(
                    ik,
                    ground.nbnd_occ[ikk],
                    &dvscfins[ipert * nnr..(ipert + 1) * nnr],
                    evc,
                    &mut aux2,
                )?;
                for j in 0..size {
                    dvpsi[j] = complex_sum(dvpsi[j], aux2[j]);
                }
            }
            operator.orthogonalize(&mut dvpsi, evq, ikmk, ikmkmq, &mut dpsi, npwq, false)?;
            if first_iter {
                dpsi.fill(ZERO);
            } else {
                storage(buffers.dpsi[nrec].len(), size)?;
                dpsi.copy_from_slice(&buffers.dpsi[nrec]);
            }
            let mut conv_root = true;
            let mut num_iter = 0;
            let mut anorm = 0.0;
            cgsolve_all(
                |n, h, ah, e, ik, m| operator.ch_psi_all(n, h, ah, e, ik, m),
                cg_psi,
                ground.et_k(ikmk),
                &dvpsi,
                &mut dpsi,
                &h_diag,
                npwx,
                npwq,
                thresh,
                ik,
                &mut num_iter,
                &mut conv_root,
                &mut anorm,
                ground.nbnd_occ[ikk],
                1,
            )?;
            tot_num_iter += num_iter;
            tot_cg_calls += 1;
            if !conv_root {
                *all_conv = false;
                eprintln!(
                    "     kpoint{:4} sternheimer_kernel: root not converged, thresh < {:10.3e}",
                    ik + 1,
                    anorm
                );
            }
            buffers.dpsi[nrec].copy_from_slice(&dpsi);
            operator.incdrhoscf(
                &mut drhoout[ipert * nnr..(ipert + 1) * nnr],
                ground.wk(ikk)?,
                ik,
                &dpsi,
            )?;
        }
    }
    *avg_iter = f64::from(tot_num_iter) / f64::from(tot_cg_calls);
    Ok(())
}

/// Transfer the response density from the wave grid to the density grid.
/// The norm-conserving path uses one grid and adds no augmentation.
pub fn sternheimer_postprocess(nsolv: usize, dfpt_data: &mut dfpt_data_type) -> Result<()> {
    if nsolv != 1 {
        return Err("sternheimer_postprocess: paired linear systems are not ported".into());
    }
    storage(dfpt_data.drhop.len(), dfpt_data.drhos.len())?;
    dfpt_data.drhop.copy_from_slice(&dfpt_data.drhos);
    Ok(())
}
