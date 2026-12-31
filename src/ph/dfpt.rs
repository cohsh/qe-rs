//! Mixing, symmetrization and exchange-correlation kernel of the linear
//! response for scalar norm-conserving crystals, QE 7.6.
//! LR_Modules/mix_pot.f90, Copyright (C) 2001-2018 Quantum ESPRESSO group.
//! LR_Modules/setup_dmuxc.f90, Copyright (C) 2001-2016 Quantum ESPRESSO
//! group. LR_Modules/psymdvscf.f90, Copyright (C) 2001-2008 Quantum ESPRESSO
//! group. LR_Modules/symdvscf.f90, Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spin channel on a single FFT grid. PAW mixing and MPI reductions
//! are not included. The mixing history that the original keeps in a
//! scratch file stays in memory with the same arithmetic.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "Keep the original argument lists and loop order"
)]

use super::geometry::hermitian_average;
use super::setup_dgc::GradientResponse;
use crate::blas::{DCOPY, DDOT, DNRM2, DSCAL};
use crate::constants::tpi;
use crate::fortran::Complex64 as Z;
use crate::lapack::indefinite::{DSYTRF, DSYTRI};
use crate::precision::{complex_product, complex_quotient, complex_sum};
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
    /// The operations of the small group of q, read when nsymq exceeds one
    /// and when minus_q holds away from the zone center.
    pub symmetry: Option<ResponseSymmetry>,
    /// upert_mq(lr_npert,lr_npert) of the current perturbations, the matrix
    /// of the operation that sends q to -q + G. Present with minus_q.
    pub upert_mq: Option<Vec<Z>>,
    /// Derivative of the exchange-correlation potential on (nnr,1,1).
    pub dmuxc: Vec<f64>,
    /// Gradient-correction data of setup_dgc, None without a gradient
    /// correction.
    pub gc_lr: Option<GradientResponse>,
    pub alpha_mix: Vec<f64>,
    pub niter_ph: usize,
    pub nmix_ph: usize,
    pub tr2_ph: f64,
    pub convt: bool,
}

impl ResponseControl {
    /// Take the matrices upert and upert_mq of the next lr_npert
    /// perturbations.
    pub(super) fn set_upert(&mut self, lr_npert: usize, matrices: (Vec<Z>, Option<Vec<Z>>)) {
        let (upert, upert_mq) = matrices;
        self.lr_npert = lr_npert;
        if let Some(symmetry) = &mut self.symmetry {
            symmetry.upert = upert;
        }
        self.upert_mq = upert_mq;
    }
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
    /// gimq(3): S(irotmq) q = -q + G, read with minus_q.
    pub gimq: [f64; 3],
    /// The one-based operation irotmq.
    pub irotmq: i32,
    /// Direct lattice vectors at(3,3) in units of alat.
    pub at: [[f64; 3]; 3],
    /// FFT dimensions nr1, nr2 and nr3.
    pub nr: [i32; 3],
    /// upert(lr_npert,lr_npert,nsymq) of the current perturbations.
    pub upert: Vec<Z>,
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

/// Visit the points of an nr1 x nr2 x nr3 grid in storage order. Every
/// phase starts at one and is multiplied by term(:,isym) along the axes.
fn visit_grid(
    [nr1, nr2, nr3]: [i32; 3],
    term: &[[Z; 3]],
    mut visit: impl FnMut(usize, [i32; 3], &[Z]) -> Result<()>,
) -> Result<()> {
    let step = |phase: &mut [Z], axis: usize| {
        for (value, term) in phase.iter_mut().zip(term) {
            *value = complex_product(*value, term[axis]);
        }
    };
    let mut phase = vec![Z::from_real(1.0); term.len()];
    let mut point = 0;
    for k in 1..=nr3 {
        for j in 1..=nr2 {
            for i in 1..=nr1 {
                visit(point, [i, j, k], &phase)?;
                step(&mut phase, 0);
                point += 1;
            }
            step(&mut phase, 1);
        }
        step(&mut phase, 2);
    }
    Ok(())
}

/// Symmetrize lr_npert responses on (nr1,nr2,nr3,1,lr_npert) with respect
/// to the small group of q and to the operation that sends q to -q + G.
pub fn symdvscf(control: &ResponseControl, dvtosym: &mut [Z]) -> Result<()> {
    let npert = control.lr_npert;
    if npert == 0 || dvtosym.len() % npert != 0 {
        return Err("symdvscf: inconsistent array extents".into());
    }
    let nsymq = control.nsymq;
    let mut image = control.minus_q;
    if image && control.lgamma {
        // Special case: q = Gamma. S(irotmq) = I, Gi = 0.
        for value in dvtosym.iter_mut() {
            *value = Z {
                re: value.re,
                im: 0.0,
            };
        }
        image = false;
    }
    if nsymq == 1 && !image {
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
    let term = |gi: &[f64; 3]| -> [Z; 3] {
        std::array::from_fn(|axis| {
            let gf = gi[0] * at[axis][0] * n[axis]
                + gi[1] * at[axis][1] * n[axis]
                + gi[2] * at[axis][2] * n[axis];
            Z {
                re: gf.cos(),
                im: gf.sin(),
            }
        })
    };
    // sum(ipert) = sum_jpert upert(jpert,ipert) dv(ri,rj,rk,jpert) phase
    let rotated_sum = |isym: usize,
                       [i, j, k]: [i32; 3],
                       upert: &[Z],
                       dv: &[Z],
                       phase: Z,
                       sum: &mut [Z]|
     -> Result<()> {
        let (ri, rj, rk) = rotate_grid_point(&s_scaled[isym], &ftau[isym], i, j, k, nr1, nr2, nr3);
        let rotated = usize::try_from((ri - 1) + nr1 * ((rj - 1) + nr2 * (rk - 1)))?;
        sum.fill(ZERO);
        for ipert in 0..npert {
            for jpert in 0..npert {
                let factor =
                    complex_product(upert[jpert + npert * ipert], dv[rotated + nnr * jpert]);
                sum[ipert] = complex_sum(sum[ipert], complex_product(factor, phase));
            }
        }
        Ok(())
    };
    let mut dvsym = vec![ZERO; dvtosym.len()];
    let mut add_dvsym = vec![ZERO; npert];
    if image {
        // Symmetrize with respect to S(irotmq)*q = -q + Gi, time reversal
        // together with the spatial symmetry S(irotmq).
        let irotmq = usize::try_from(group.irotmq - 1)?;
        let upert_mq = control.upert_mq.as_deref().unwrap_or_default();
        if irotmq >= nsymq || upert_mq.len() != npert * npert {
            return Err("symdvscf: inconsistent image of -q+G".into());
        }
        visit_grid(group.nr, &[term(&group.gimq)], |point, r, phase| {
            rotated_sum(irotmq, r, upert_mq, dvtosym, phase[0], &mut add_dvsym)?;
            for ipert in 0..npert {
                let at_r = point + nnr * ipert;
                dvsym[at_r] = hermitian_average(dvtosym[at_r], add_dvsym[ipert]);
            }
            Ok(())
        })?;
        dvtosym.copy_from_slice(&dvsym);
    }
    // If there is no spatial symmetry other than identity, return.
    if nsymq == 1 {
        return Ok(());
    }
    // Here we symmetrize with respect to the small group of q.
    dvsym.fill(ZERO);
    let term: Vec<[Z; 3]> = group.gi.iter().map(term).collect();
    visit_grid(group.nr, &term, |point, r, phase| {
        for isym in 0..nsymq {
            let upert = &group.upert[npert * npert * isym..npert * npert * (isym + 1)];
            rotated_sum(isym, r, upert, dvtosym, phase[isym], &mut add_dvsym)?;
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
        Ok(())
    })?;
    let count = Z::from_real(nsymq as f64);
    for (value, sum) in dvtosym.iter_mut().zip(&dvsym) {
        *value = complex_quotient(*sum, count);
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

    /// One perturbation at the zone center.
    fn control(nsymq: usize, minus_q: bool, symmetry: Option<ResponseSymmetry>) -> ResponseControl {
        ResponseControl {
            xq: [0.0; 3],
            lgamma: true,
            lgamma_gamma: false,
            nsymq,
            minus_q,
            lr_npert: 1,
            symmetry,
            upert_mq: None,
            dmuxc: Vec::new(),
            gc_lr: None,
            alpha_mix: Vec::new(),
            niter_ph: 0,
            nmix_ph: 4,
            tr2_ph: 1.0e-12,
            convt: false,
        }
    }

    #[test]
    fn time_reversal_at_the_zone_center_keeps_the_real_part_only() {
        let mut control = control(1, true, None);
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
            gimq: [0.0; 3],
            irotmq: 1,
            at: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            nr: [4, 1, 1],
            upert,
        }
    }

    #[test]
    fn small_group_average_projects_on_the_character_of_each_perturbation() {
        let one = Z::from_real(1.0);
        let minus = Z::from_real(-1.0);
        let mut control = control(2, false, Some(inversion(vec![one, minus])));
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

    #[test]
    fn time_reversal_at_the_zone_boundary_relates_a_field_to_its_image() {
        let one = Z::from_real(1.0);
        let z = |re: f64, im: f64| Z { re, im };
        let mut group = inversion(vec![one]);
        group.s.truncate(1);
        group.ft.truncate(1);
        group.t_rev.truncate(1);
        group.gi.truncate(1);
        // q = -q + G: the field keeps f(r) = conjg(f(r) exp(iGr)).
        group.gimq = [1.0, 0.0, 0.0];
        let mut control = control(1, true, Some(group));
        control.xq = [0.5, 0.0, 0.0];
        control.lgamma = false;
        control.upert_mq = Some(vec![one]);
        let mut field = vec![one; 4];
        // Applying the average twice changes nothing.
        for _ in 0..2 {
            psymdvscf(&control, &mut field).unwrap();
            for (value, expected) in field
                .iter()
                .zip([one, z(0.5, -0.5), z(0.0, 0.0), z(0.5, 0.5)])
            {
                assert!((value.re - expected.re).abs() < 1.0e-15);
                assert!((value.im - expected.im).abs() < 1.0e-15);
            }
        }
        control.upert_mq = None;
        assert!(psymdvscf(&control, &mut field).is_err());
    }
}
