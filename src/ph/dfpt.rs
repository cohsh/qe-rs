//! DFPT self-consistency for scalar norm-conserving insulators, QE 7.6.
//! LR_Modules/dfpt_kernels.f90, Copyright (C) 2025-2026 Quantum ESPRESSO
//! Foundation. LR_Modules/{dfpt_type,mix_pot}.f90, Copyright (C) 2001-2018
//! Quantum ESPRESSO group. LR_Modules/{dv_of_drho,setup_dmuxc}.f90,
//! Copyright (C) 2001-2016 Quantum ESPRESSO group. LR_Modules/psymdvscf.f90,
//! Copyright (C) 2001-2008 Quantum ESPRESSO group. LR_Modules/symdvscf.f90,
//! Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spin channel on a single FFT grid. Gradient corrections, the
//! Martyna-Tuckerman and two-dimensional cutoffs, PAW mixing, metals,
//! restart records, spatial symmetrization beyond the identity and MPI
//! reductions are not included. The mixing history that the original
//! keeps in a scratch file stays in memory with the same arithmetic.

#![allow(
    non_camel_case_types,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "Keep the original type name, argument lists and loop order"
)]

use super::response_operators::interleaved;
use super::sternheimer::{
    GroundState, ResponseBuffers, sternheimer_kernel, sternheimer_postprocess,
};
use crate::blas::{DCOPY, DDOT, DNRM2, DSCAL};
use crate::constants::{e2, fpi, tpi};
use crate::fortran::Complex64 as Z;
use crate::lapack::indefinite::{DSYTRF, DSYTRI};
use crate::precision::{complex_product, complex_quotient, complex_sum, real_complex_product};
use crate::pw::electrons::{Density, Result, StationaryIons};
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::nonlocal::{dimension, product};
use crate::pw::ruotaijk::{rotate_grid_point, scale_sym_ops};
use crate::xc::wrapper_d_lda::dmxc;

const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// Rust owner for the control_lr, lr_symm_base, qpoint and eqv module
/// variables read by the response self-consistency.
pub struct ResponseControl {
    /// Wave vector of the perturbation in units of 2 pi / alat.
    pub xq: [f64; 3],
    pub lgamma: bool,
    pub lgamma_gamma: bool,
    pub nsymq: usize,
    pub minus_q: bool,
    pub lr_npert: usize,
    /// The operations of the small group of q, read when nsymq exceeds one.
    pub symmetry: Option<ResponseSymmetry>,
    /// Derivative of the exchange-correlation potential on (nnr,1,1).
    pub dmuxc: Vec<f64>,
    pub alpha_mix: Vec<f64>,
    pub niter_ph: usize,
    pub nmix_ph: usize,
    pub tr2_ph: f64,
    pub convt: bool,
}

/// What symdvscf reads from symm_base, cell_base and lr_symm_base about
/// the nsymq operations of the small group of q. Rotations and lattice
/// vectors store Fortran columns in the outer index.
pub struct ResponseSymmetry {
    /// Rotations s(3,3,nsymq) of the crystal axes.
    pub s: Vec<[[i32; 3]; 3]>,
    /// Fractional translations ft(3,nsymq) of the crystal axes.
    pub ft: Vec<[f64; 3]>,
    pub t_rev: Vec<i32>,
    /// gi(3,nsymq): S q = q + G, Cartesian in units of 2 pi / alat.
    pub gi: Vec<[f64; 3]>,
    /// Direct lattice vectors at(3,3) in units of alat.
    pub at: [[f64; 3]; 3],
    /// FFT dimensions nr1, nr2 and nr3.
    pub nr: [i32; 3],
    /// upert(lr_npert,lr_npert,nsymq) of the current perturbations.
    pub upert: Vec<Z>,
}

/// Linear-response densities and potentials of npert perturbations,
/// each stored as (nnr, nspin_mag = 1, npert).
pub struct dfpt_data_type {
    pub npert: usize,
    pub drhos: Vec<Z>,
    pub drhop: Vec<Z>,
    pub dvscfs: Vec<Z>,
    pub dvscfp: Vec<Z>,
    /// Response of the core charge on (nnr, npert) when allocated.
    pub drhoc: Option<Vec<Z>>,
}

pub fn allocate_dfpt_data(ions: &StationaryIons, npert: usize) -> Result<dfpt_data_type> {
    let size = product(ions.basis.nnr(), npert)?;
    Ok(dfpt_data_type {
        npert,
        drhos: vec![ZERO; size],
        drhop: vec![ZERO; size],
        dvscfs: vec![ZERO; size],
        dvscfp: vec![ZERO; size],
        drhoc: None,
    })
}

/// Copy the potential response to the wave grid, which is the same grid.
pub fn dfpt_dvscfp_to_dvscfs(dfpt_data: &mut dfpt_data_type) -> Result<()> {
    storage(dfpt_data.dvscfs.len(), dfpt_data.dvscfp.len())?;
    dfpt_data.dvscfs.copy_from_slice(&dfpt_data.dvscfp);
    Ok(())
}

/// Derivative of the exchange-correlation potential at the valence plus
/// core charge of the ground state.
pub fn setup_dmuxc(ions: &StationaryIons, rho: &Density) -> Result<Vec<f64>> {
    if ions.nspin != 1 {
        return Err("setup_dmuxc: spin polarization is not ported".into());
    }
    let dfftp_nnr = ions.basis.nnr();
    storage(rho.of_r.len(), dfftp_nnr)?;
    // rho_core is zero when no species carries a core correction.
    let rho_core = ions.core.as_ref().map(|core| core.of_r.as_slice());
    let mut rho_aux = vec![0.0; dfftp_nnr];
    for ir in 0..dfftp_nnr {
        rho_aux[ir] = rho.of_r[ir] + rho_core.map_or(0.0, |core| core[ir]);
    }
    let mut dmuxc = vec![0.0; dfftp_nnr];
    let mut params = ions.dft.clone();
    dmxc(
        &mut params,
        dimension(dfftp_nnr)?,
        1,
        &rho_aux,
        &mut dmuxc,
        Some(true),
    )?;
    Ok(dmuxc)
}

/// |q+G|^2 of every G vector in units of (2 pi / alat)^2, as evaluated by
/// dv_of_drho, init_vlocq and set_drhoc.
pub(super) fn shifted_shells(ions: &StationaryIons, xq: [f64; 3]) -> Result<Vec<f64>> {
    Ok(ions
        .g_vectors()?
        .into_iter()
        .map(|gv| (gv[0] + xq[0]).powi(2) + (gv[1] + xq[1]).powi(2) + (gv[2] + xq[2]).powi(2))
        .collect())
}

/// Replace the density response in dvscf by its Hartree and
/// exchange-correlation potential, in Ry.
pub fn dv_of_drho(
    ions: &StationaryIons,
    control: &ResponseControl,
    dvscf: &mut [Z],
    drhoc: Option<&[Z]>,
) -> Result<()> {
    let nnr = ions.basis.nnr();
    storage(dvscf.len(), nnr)?;
    let mut dvaux = vec![ZERO; nnr];
    dv_of_drho_xc(ions, control, &mut dvaux, Some(dvscf), drhoc)?;
    let fft = ions.basis.fft();
    fft.cfft3d(dvscf, -1)?;
    fft.cfft3d(&mut dvaux, -1)?;
    let qg2 = shifted_shells(ions, control.xq)?;
    for (ig, &nl) in ions.basis.nl().iter().enumerate() {
        if qg2[ig] > 1.0e-8 {
            let j = nl as usize - 1;
            dvaux[j] = complex_sum(
                dvaux[j],
                complex_quotient(
                    real_complex_product(e2 * fpi, dvscf[j]),
                    Z::from_real(ions.tpiba2 * qg2[ig]),
                ),
            );
        }
    }
    fft.cfft3d(&mut dvaux, 1)?;
    dvscf.copy_from_slice(&dvaux);
    Ok(())
}

/// Add the local-density exchange-correlation response potential of
/// drho, plus the core response drhoc, to dv.
pub fn dv_of_drho_xc(
    ions: &StationaryIons,
    control: &ResponseControl,
    dv: &mut [Z],
    drho: Option<&[Z]>,
    drhoc: Option<&[Z]>,
) -> Result<()> {
    let tpnnr = ions.basis.nnr();
    storage(dv.len(), tpnnr)?;
    storage(control.dmuxc.len(), tpnnr)?;
    let mut drhotot = match drho {
        Some(drho) => {
            storage(drho.len(), tpnnr)?;
            drho.to_vec()
        }
        None => vec![ZERO; tpnnr],
    };
    if let Some(drhoc) = drhoc {
        storage(drhoc.len(), tpnnr)?;
        // nspin_lsda is one.
        let fac = 1.0 / 1.0;
        for ir in 0..tpnnr {
            drhotot[ir] = complex_sum(drhotot[ir], real_complex_product(fac, drhoc[ir]));
        }
    }
    for ir in 0..tpnnr {
        dv[ir] = complex_sum(dv[ir], real_complex_product(control.dmuxc[ir], drhotot[ir]));
    }
    if ions.dft.isgradient {
        return Err("dv_of_drho_xc: gradient corrections are not ported".into());
    }
    Ok(())
}

/// The SAVEd df and dv history of mix_potential on (ndim, n_iter).
#[derive(Default)]
pub struct MixPotential {
    df: Vec<f64>,
    dv: Vec<f64>,
}

impl MixPotential {
    /// Modified Broyden mixing of a potential stored as ndim reals. vout
    /// returns the residual vout - vin. vin returns the next input unless
    /// conv is set, in which case it is left unchanged.
    pub fn mix_potential(
        &mut self,
        ndim: usize,
        vout: &mut [f64],
        vin: &mut [f64],
        alphamix: f64,
        dr2: &mut f64,
        tr2: f64,
        iter: i32,
        n_iter: usize,
        conv: &mut bool,
    ) -> Result<()> {
        #[allow(non_upper_case_globals, reason = "Original variable names")]
        const w0: f64 = 0.01;
        #[allow(non_upper_case_globals, reason = "Original variable names")]
        const w1: f64 = 1.0;
        if iter < 1 {
            return Err("mix_potential: iter must be positive".into());
        }
        if ndim < 1 {
            return Err("mix_potential: ndim must be positive".into());
        }
        if n_iter < 1 || vout.len() < ndim || vin.len() < ndim {
            return Err("mix_potential: inconsistent array extents".into());
        }
        let size = product(ndim, n_iter)?;
        let ndim_ = dimension(ndim)?;
        let n_iter_ = dimension(n_iter)?;
        let (vout, vin) = (&mut vout[..ndim], &mut vin[..ndim]);
        for n in 0..ndim {
            vout[n] -= vin[n];
        }
        *dr2 = DNRM2(ndim_, vout, 1)?.powi(2);
        let ndimtot = ndim;
        *dr2 = (dr2.sqrt() / ndimtot as f64).powi(2);
        *conv = *dr2 < tr2;
        if iter == 1 {
            self.df = vec![0.0; size];
            self.dv = vec![0.0; size];
        }
        if *conv {
            self.dv = Vec::new();
            self.df = Vec::new();
            return Ok(());
        }
        storage(self.df.len(), size)?;
        storage(self.dv.len(), size)?;
        let mut vinsave = vec![0.0; ndim];
        let iter_used = (iter - 1).min(n_iter_) as usize;
        let ipos = iter - 1 - ((iter - 2) / n_iter_) * n_iter_;
        if iter > 1 {
            let column = (ipos - 1) as usize * ndim..ipos as usize * ndim;
            let df = &mut self.df[column.clone()];
            let dv = &mut self.dv[column];
            for n in 0..ndim {
                df[n] = vout[n] - df[n];
                dv[n] = vin[n] - dv[n];
            }
            let mut norm = DNRM2(ndim_, df, 1)?.powi(2);
            norm = norm.sqrt();
            DSCAL(ndim_, 1.0 / norm, df, 1)?;
            DSCAL(ndim_, 1.0 / norm, dv, 1)?;
        }
        DCOPY(ndim_, vin, 1, &mut vinsave, 1)?;
        let mut beta = vec![0.0; iter_used * iter_used];
        let mut work = vec![0.0; iter_used];
        let w = vec![w1; iter_used];
        if iter_used > 0 {
            let m = dimension(iter_used)?;
            let mut iwork = vec![0; iter_used];
            for i in 0..iter_used {
                for j in i + 1..iter_used {
                    beta[i + j * iter_used] = w[i]
                        * w[j]
                        * DDOT(
                            ndim_,
                            &self.df[j * ndim..(j + 1) * ndim],
                            1,
                            &self.df[i * ndim..(i + 1) * ndim],
                            1,
                        )?;
                }
                beta[i + i * iter_used] = w0.powi(2) + w[i].powi(2);
            }
            if DSYTRF(b'U', m, &mut beta, m, &mut iwork, &mut work, m)? > 0 {
                return Err("broyden: factorization".into());
            }
            if DSYTRI(b'U', m, &mut beta, m, &iwork, &mut work)? > 0 {
                return Err("broyden: DSYTRI".into());
            }
            for i in 0..iter_used {
                for j in i + 1..iter_used {
                    beta[j + i * iter_used] = beta[i + j * iter_used];
                }
            }
            for i in 0..iter_used {
                work[i] = DDOT(ndim_, &self.df[i * ndim..(i + 1) * ndim], 1, vout, 1)?;
            }
        }
        for n in 0..ndim {
            vin[n] += alphamix * vout[n];
        }
        for i in 0..iter_used {
            let mut gamma = 0.0;
            for j in 0..iter_used {
                gamma += beta[j + i * iter_used] * w[j] * work[j];
            }
            let df = &self.df[i * ndim..(i + 1) * ndim];
            let dv = &self.dv[i * ndim..(i + 1) * ndim];
            for n in 0..ndim {
                vin[n] -= w[i] * gamma * (alphamix * df[n] + dv[n]);
            }
        }
        let inext = iter - ((iter - 1) / n_iter_) * n_iter_;
        let column = (inext - 1) as usize * ndim..inext as usize * ndim;
        DCOPY(ndim_, vout, 1, &mut self.df[column.clone()], 1)?;
        DCOPY(ndim_, &vinsave, 1, &mut self.dv[column], 1)?;
        Ok(())
    }
}

/// The serial psymdvscf calls symdvscf on the whole grid.
pub fn psymdvscf(control: &ResponseControl, dvtosym: &mut [Z]) -> Result<()> {
    symdvscf(control, dvtosym)
}

/// Symmetrize lr_npert responses on (nr1,nr2,nr3,1,lr_npert) with respect
/// to the small group of q. The time-reversal image of a q point away from
/// the zone center is not translated.
pub fn symdvscf(control: &ResponseControl, dvtosym: &mut [Z]) -> Result<()> {
    let npert = control.lr_npert;
    if npert == 0 || dvtosym.len() % npert != 0 {
        return Err("symdvscf: inconsistent array extents".into());
    }
    if control.nsymq == 1 && !control.minus_q {
        return Ok(());
    }
    if control.minus_q {
        if control.lgamma {
            for value in dvtosym.iter_mut() {
                *value = Z {
                    re: value.re,
                    im: 0.0,
                };
            }
        } else {
            return Err("symdvscf: the -q+G image is not ported".into());
        }
    }
    let nsymq = control.nsymq;
    if nsymq == 1 {
        return Ok(());
    }
    let Some(group) = &control.symmetry else {
        return Err("symdvscf: missing operations of the small group of q".into());
    };
    let [nr1, nr2, nr3] = group.nr;
    let nnr = dvtosym.len() / npert;
    let lengths = [
        group.s.len(),
        group.ft.len(),
        group.t_rev.len(),
        group.gi.len(),
    ];
    if lengths != [nsymq; 4]
        || group.upert.len() != npert * npert * nsymq
        || product(
            product(usize::try_from(nr1)?, usize::try_from(nr2)?)?,
            usize::try_from(nr3)?,
        )? != nnr
    {
        return Err("symdvscf: inconsistent symmetry record".into());
    }
    let n = [
        tpi / f64::from(nr1),
        tpi / f64::from(nr2),
        tpi / f64::from(nr3),
    ];
    let (s_scaled, ftau) = scale_sym_ops(&group.s, &group.ft, nr1, nr2, nr3)?;
    let at = &group.at;
    // term(:,isym): the phase step of S q = q + G along each grid axis.
    let term: Vec<[Z; 3]> = group
        .gi
        .iter()
        .map(|gi| {
            std::array::from_fn(|axis| {
                let gf = gi[0] * at[axis][0] * n[axis]
                    + gi[1] * at[axis][1] * n[axis]
                    + gi[2] * at[axis][2] * n[axis];
                Z {
                    re: gf.cos(),
                    im: gf.sin(),
                }
            })
        })
        .collect();
    let step = |phase: &mut [Z], axis: usize| {
        for (value, term) in phase.iter_mut().zip(&term) {
            *value = complex_product(*value, term[axis]);
        }
    };
    let mut dvsym = vec![ZERO; dvtosym.len()];
    let mut add_dvsym = vec![ZERO; npert];
    let mut phase = vec![Z::from_real(1.0); nsymq];
    let mut point = 0;
    for k in 1..=nr3 {
        for j in 1..=nr2 {
            for i in 1..=nr1 {
                for isym in 0..nsymq {
                    let (ri, rj, rk) =
                        rotate_grid_point(&s_scaled[isym], &ftau[isym], i, j, k, nr1, nr2, nr3);
                    let rotated = usize::try_from((ri - 1) + nr1 * ((rj - 1) + nr2 * (rk - 1)))?;
                    add_dvsym.fill(ZERO);
                    for ipert in 0..npert {
                        for jpert in 0..npert {
                            let upert = group.upert[jpert + npert * (ipert + npert * isym)];
                            add_dvsym[ipert] = complex_sum(
                                add_dvsym[ipert],
                                complex_product(
                                    complex_product(upert, dvtosym[rotated + nnr * jpert]),
                                    phase[isym],
                                ),
                            );
                        }
                    }
                    for ipert in 0..npert {
                        let value = if group.t_rev[isym] == 0 {
                            add_dvsym[ipert]
                        } else {
                            add_dvsym[ipert].conj()
                        };
                        let sum = &mut dvsym[point + nnr * ipert];
                        *sum = complex_sum(*sum, value);
                    }
                }
                step(&mut phase, 0);
                point += 1;
            }
            step(&mut phase, 1);
        }
        step(&mut phase, 2);
    }
    let count = Z::from_real(nsymq as f64);
    for (value, sum) in dvtosym.iter_mut().zip(&dvsym) {
        *value = complex_quotient(*sum, count);
    }
    Ok(())
}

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

#[cfg(test)]
mod tests {
    use super::*;

    fn linear_response(x: &[f64]) -> Vec<f64> {
        // A contraction with a coupled pair and two independent entries.
        vec![
            0.5 * x[0] + 0.25 * x[1] + 1.0,
            0.25 * x[0] - 0.5 * x[1] - 2.0,
            -0.75 * x[2] + 0.5,
            0.125 * x[3] + 4.0,
        ]
    }

    #[test]
    fn broyden_history_reaches_the_fixed_point_and_keeps_the_input_when_converged() {
        let mut mixer = MixPotential::default();
        let mut vin = vec![0.0; 4];
        let (mut dr2, mut conv) = (0.0, false);
        // Four history columns span the four directions of the linear map.
        for iter in 1..=30 {
            let mut vout = linear_response(&vin);
            let before = vin.clone();
            mixer
                .mix_potential(
                    4, &mut vout, &mut vin, 0.7, &mut dr2, 1.0e-24, iter, 4, &mut conv,
                )
                .unwrap();
            if conv {
                assert_eq!(vin, before);
                break;
            }
        }
        assert!(conv);
        let fixed = linear_response(&vin);
        for (a, b) in fixed.iter().zip(&vin) {
            assert!((a - b).abs() < 1.0e-11);
        }
        assert!(mixer.df.is_empty() && mixer.dv.is_empty());
    }

    #[test]
    fn first_iteration_is_a_linear_step_and_reports_the_scaled_residual() {
        let mut mixer = MixPotential::default();
        let mut vout = vec![3.0, 4.0];
        let mut vin = vec![0.0, 0.0];
        let (mut dr2, mut conv) = (0.0, true);
        mixer
            .mix_potential(2, &mut vout, &mut vin, 0.5, &mut dr2, 1.0, 1, 4, &mut conv)
            .unwrap();
        // (|residual| / ndim)^2 = (5 / 2)^2.
        assert_eq!(dr2, 6.25);
        assert!(!conv);
        assert_eq!(vout, [3.0, 4.0]);
        assert_eq!(vin, [1.5, 2.0]);
        assert!(
            mixer
                .mix_potential(2, &mut vout, &mut vin, 0.5, &mut dr2, 1.0, 0, 4, &mut conv)
                .is_err()
        );
    }

    #[test]
    fn time_reversal_at_the_zone_center_keeps_the_real_part_only() {
        let mut control = ResponseControl {
            xq: [0.0; 3],
            lgamma: true,
            lgamma_gamma: false,
            nsymq: 1,
            minus_q: true,
            lr_npert: 1,
            symmetry: None,
            dmuxc: Vec::new(),
            alpha_mix: Vec::new(),
            niter_ph: 0,
            nmix_ph: 4,
            tr2_ph: 1.0e-12,
            convt: false,
        };
        let mut field = vec![Z { re: 1.0, im: 2.0 }, Z { re: -3.0, im: 4.0 }];
        psymdvscf(&control, &mut field).unwrap();
        assert_eq!(field, [Z::from_real(1.0), Z::from_real(-3.0)]);
        control.minus_q = false;
        field[0].im = 5.0;
        psymdvscf(&control, &mut field).unwrap();
        assert_eq!(field[0].im, 5.0);
        control.nsymq = 2;
        assert!(psymdvscf(&control, &mut field).is_err());
    }

    /// Identity and inversion on a line of four grid points.
    fn inversion(upert: Vec<Z>) -> ResponseSymmetry {
        let identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
        ResponseSymmetry {
            s: vec![identity, identity.map(|column| column.map(|x: i32| -x))],
            ft: vec![[0.0; 3]; 2],
            t_rev: vec![0; 2],
            gi: vec![[0.0; 3]; 2],
            at: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            nr: [4, 1, 1],
            upert,
        }
    }

    #[test]
    fn small_group_average_projects_on_the_character_of_each_perturbation() {
        let one = Z::from_real(1.0);
        let minus = Z::from_real(-1.0);
        let mut control = ResponseControl {
            xq: [0.0; 3],
            lgamma: true,
            lgamma_gamma: false,
            nsymq: 2,
            minus_q: false,
            lr_npert: 1,
            symmetry: Some(inversion(vec![one, minus])),
            dmuxc: Vec::new(),
            alpha_mix: Vec::new(),
            niter_ph: 0,
            nmix_ph: 4,
            tr2_ph: 1.0e-12,
            convt: false,
        };
        let z = |re: f64, im: f64| Z { re, im };
        let values = [z(1.0, 8.0), z(2.0, 4.0), z(3.0, 2.0), z(6.0, 1.0)];
        // An odd perturbation keeps the odd part: point i goes to -i.
        let mut field = values.to_vec();
        psymdvscf(&control, &mut field).unwrap();
        assert_eq!(
            field,
            [z(0.0, 0.0), z(-2.0, 1.5), z(0.0, 0.0), z(2.0, -1.5)]
        );
        // An even one keeps the even part.
        control.symmetry = Some(inversion(vec![one, one]));
        let mut field = values.to_vec();
        psymdvscf(&control, &mut field).unwrap();
        assert_eq!(field, [z(1.0, 8.0), z(4.0, 2.5), z(3.0, 2.0), z(4.0, 2.5)]);
        // Two perturbations that the inversion exchanges.
        control.lr_npert = 2;
        let zero = Z::default();
        control.symmetry = Some(inversion(vec![one, zero, zero, one, zero, one, one, zero]));
        let mut field = [values, [z(0.0, 0.0); 4]].concat();
        psymdvscf(&control, &mut field).unwrap();
        assert_eq!(
            field[..4],
            [z(0.5, 4.0), z(1.0, 2.0), z(1.5, 1.0), z(3.0, 0.5)]
        );
        assert_eq!(
            field[4..],
            [z(0.5, 4.0), z(3.0, 0.5), z(1.5, 1.0), z(1.0, 2.0)]
        );
        // Time reversal in the group conjugates the rotated term.
        control.lr_npert = 1;
        let mut group = inversion(vec![one, one]);
        group.t_rev[1] = 1;
        control.symmetry = Some(group);
        let mut field = values.to_vec();
        psymdvscf(&control, &mut field).unwrap();
        assert_eq!(field[1], z(4.0, 1.5));
        // A record of the wrong size and a missing record are rejected.
        control.lr_npert = 2;
        let mut field = [values, values].concat();
        assert!(psymdvscf(&control, &mut field).is_err());
        control.symmetry = None;
        assert!(psymdvscf(&control, &mut field).is_err());
    }
}
