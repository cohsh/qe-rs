//! Wannier90 src/wannierise.F90 at 1d6b187374a2d50b509e5e79e2cab01a79ff7ce1.
//! Copyright (c) 1996-2020 The Wannier90 Developer Group and individual
//! contributors. GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Serial isolated-band localisation, with principal phases, supplied
//! overlaps, no preconditioning, no selective or site-symmetry constraints,
//! and no noise. Each link is indexed by nn + nntot*k in zero-based storage.
//! Matrices at a link have the original Fortran column order.
use crate::{
    blas::{ZDOTC, rotations::divide},
    cell::dot,
    fortran::Complex64 as Z,
    lapack::hermitian::ZHEEV,
    precision::{
        complex_difference as sub, complex_product as mul, complex_quotient as div,
        complex_sum as add, scale_parts as scale,
    },
    pw::nonlocal::phase,
    w90_matrix::{Matrix, dimension},
    w90_operations::{OperationError, utility_zgemm},
    w90_postw90_common::{Result, check, operator_shape, zero_matrix},
};

#[derive(Clone, Copy, Debug)]
pub enum Step {
    Fixed(f64),
    Parabolic(f64),
}

#[derive(Clone, Copy, Debug)]
pub struct Controls {
    pub step: Step,
    pub num_iter: usize,
    pub num_cg_steps: usize,
    pub conv_window: usize,
    pub conv_tol: f64,
}

#[derive(Clone, Debug)]
pub struct Mesh<'a> {
    pub wb: &'a [f64],
    pub bk: &'a [[f64; 3]],
    /// One-based destination indices for each directed link.
    pub nnlist: &'a [usize],
}

#[derive(Clone, Debug)]
pub struct Gauge {
    pub u_matrix: Vec<Matrix>,
    pub m_matrix: Vec<Matrix>,
}

#[allow(non_camel_case_types, reason = "Original Wannier90 type name")]
#[derive(Clone, Debug)]
pub struct localisation_vars {
    pub om_i: f64,
    pub om_d: f64,
    pub om_od: f64,
    pub om_tot: f64,
}

#[derive(Clone, Debug)]
pub struct Moments {
    pub wann_spread: localisation_vars,
    pub wannier_centres: Vec<[f64; 3]>,
    pub wannier_spreads: Vec<f64>,
}

pub struct Localisation {
    /// State at iteration zero, followed by each accepted step.
    pub history: Vec<Moments>,
    pub converged: bool,
    pub gauge: Gauge,
}

struct Links<'a> {
    mesh: Mesh<'a>,
    num_wann: usize,
    num_kpts: usize,
    nntot: usize,
    wbtot: f64,
}

impl<'a> Links<'a> {
    fn new(mesh: Mesh<'a>, gauge: &Gauge) -> Result<Self> {
        let nntot = mesh.wb.len();
        let num_kpts = gauge.u_matrix.len();
        let [num_wann, _] = operator_shape(&gauge.u_matrix, num_kpts)?;
        let nlinks = num_kpts
            .checked_mul(nntot)
            .ok_or(OperationError::Io("link count overflow"))?;
        let wbtot: f64 = mesh.wb.iter().sum();
        check(
            nntot > 0
                && wbtot.is_finite()
                && wbtot > 0.
                && mesh.bk.len() == nlinks
                && mesh.nnlist.len() == nlinks
                && mesh.nnlist.iter().all(|k| (1..=num_kpts).contains(k))
                && mesh.bk.iter().flatten().all(|x| x.is_finite())
                && operator_shape(&gauge.m_matrix, nlinks)? == [num_wann; 2],
            "invalid Wannier links",
        )?;
        for matrix in gauge.u_matrix.iter().chain(&gauge.m_matrix) {
            check(
                matrix.as_defined_slice()?.iter().all(finite),
                "nonfinite gauge",
            )?;
        }
        Ok(Self {
            mesh,
            num_wann,
            num_kpts,
            nntot,
            wbtot,
        })
    }
    fn weight(&self, p: usize) -> f64 {
        self.mesh.wb[p % self.nntot]
    }

    // wann_omega applies wb before multiplying by the logarithm. In
    // wann_domega the logarithm is already weighted before the centre sum.
    fn centres(&self, gauge: &Gauge, gradient: bool) -> Result<(Vec<[f64; 3]>, Vec<f64>)> {
        let n = self.num_wann;
        let mut rave = vec![[0.; 3]; n];
        let mut ln_tmp_loc = Vec::new();
        for (p, matrix) in gauge.m_matrix.iter().enumerate() {
            let wb = self.weight(p);
            for (iw, r) in rave.iter_mut().enumerate() {
                let mnn = matrix.data()[iw * (n + 1)];
                check(
                    finite(&mnn) && (mnn.re != 0. || mnn.im != 0.),
                    "singular diagonal overlap",
                )?;
                let z = mul(Z::from_real(1.), mnn);
                let arg = z.im.atan2(z.re);
                let log = if gradient { wb * arg } else { arg };
                ln_tmp_loc.push(log);
                for (x, &b) in r.iter_mut().zip(&self.mesh.bk[p]) {
                    *x += if gradient { b * log } else { wb * b * log };
                }
            }
        }
        for r in rave.iter_mut().flatten() {
            *r = -*r / self.num_kpts as f64;
        }
        Ok((rave, ln_tmp_loc))
    }

    fn wann_omega(&self, gauge: &Gauge, omega_invariant: Option<f64>) -> Result<Moments> {
        let n = self.num_wann;
        let nk = self.num_kpts as f64;
        let (rave, ln_tmp_loc) = self.centres(gauge, false)?;
        let mut r2ave = vec![0.; n];
        let (mut om_i, mut om_d, mut om_od) = (0., 0., 0.);
        for (p, matrix) in gauge.m_matrix.iter().enumerate() {
            let wb = self.weight(p);
            let mut summ = 0.;
            for m in 0..n {
                for i in 0..n {
                    let z = matrix.data()[i + n * m];
                    let mnn2 = mul(z, z.conj()).re;
                    summ += mnn2;
                    if m != i {
                        om_od += wb * mnn2;
                    } else {
                        let log = ln_tmp_loc[p * n + i];
                        r2ave[i] += wb * (1. - mnn2 + log.powi(2));
                        let brn = dot(self.mesh.bk[p], rave[i]);
                        om_d += wb * (log + brn).powi(2);
                    }
                }
            }
            if omega_invariant.is_none() {
                om_i += wb * (n as f64 - summ);
            }
        }
        om_i = omega_invariant.unwrap_or(om_i / nk);
        om_d /= nk;
        om_od /= nk;
        let om_tot = om_i + om_d + om_od;
        check(om_tot.is_finite(), "nonfinite spread")?;
        for (x, &r) in r2ave.iter_mut().zip(&rave) {
            *x = *x / nk - dot(r, r);
        }
        Ok(Moments {
            wann_spread: localisation_vars {
                om_i,
                om_d,
                om_od,
                om_tot,
            },
            wannier_centres: rave,
            wannier_spreads: r2ave,
        })
    }

    fn wann_domega(&self, gauge: &Gauge) -> Result<Vec<Z>> {
        let n = self.num_wann;
        let (rave, ln_tmp_loc) = self.centres(gauge, true)?;
        let mut cdodq_loc = vec![Z::default(); self.num_kpts * n * n];
        let mut cr = vec![Z::default(); n * n];
        let mut crt = cr.clone();
        let minus_half_i = Z { re: 0., im: -0.5 };
        for (p, matrix) in gauge.m_matrix.iter().enumerate() {
            let wb = self.weight(p);
            let offset = (p / self.nntot) * n * n;
            let ln = &ln_tmp_loc[p * n..][..n];
            let rnkb_loc: Vec<_> = rave.iter().map(|&r| dot(self.mesh.bk[p], r)).collect();
            for j in 0..n {
                let mnn = matrix.data()[j * (n + 1)];
                for i in j * n..(j + 1) * n {
                    let z = matrix.data()[i];
                    crt[i] = div(z, mnn);
                    cr[i] = mul(z, mnn.conj());
                }
            }
            for j in 0..n {
                for i in 0..n {
                    let (a, b) = (i + j * n, j + i * n);
                    let d = &mut cdodq_loc[offset + a];
                    let symmetric =
                        |x: &[f64]| add(scale(crt[a], x[j]), scale(crt[b], x[i]).conj());
                    *d = add(*d, scale(sub(cr[a], cr[b].conj()), wb * 0.5));
                    *d = sub(*d, mul(symmetric(ln), minus_half_i));
                    *d = sub(*d, mul(scale(symmetric(&rnkb_loc), wb), minus_half_i));
                }
            }
        }
        for z in &mut cdodq_loc {
            *z = scale(divide(*z, self.num_kpts as f64), 4.);
        }
        check(cdodq_loc.iter().all(finite), "nonfinite spread derivative")?;
        Ok(cdodq_loc)
    }

    fn internal_new_u_and_m(&self, gauge: &Gauge, direction: &[Z], alpha: f64) -> Result<Gauge> {
        let n = self.num_wann;
        let dim = dimension(n)?;
        let shape = [n; 2];
        let mut tmp = zero_matrix(shape)?;
        let mut cmtmp = zero_matrix(shape)?;
        let mut evals = vec![0.; n];
        let mut cdq = Vec::new();
        let factor = alpha / (4. * self.wbtot);
        for d in direction.chunks_exact(n * n) {
            let data = tmp.defined_prefix_mut(n * n)?;
            for (out, &z) in data.iter_mut().zip(d) {
                *out = mul(Z { re: 0., im: 1. }, scale(z, factor));
            }
            let info = ZHEEV(n, data, &mut evals)
                .map_err(|_| OperationError::Io("invalid Hermitian solve"))?;
            check(info == 0, "ZHEEV failed, Schur fallback is not supported")?;
            for (j, column) in cmtmp
                .defined_prefix_mut(n * n)?
                .chunks_exact_mut(n)
                .enumerate()
            {
                let rotation = phase(evals[j]);
                for (i, value) in column.iter_mut().enumerate() {
                    *value = mul(data[i + j * n], rotation);
                }
            }
            let mut unitary = zero_matrix(shape)?;
            utility_zgemm(&mut unitary, &cmtmp, b'N', &tmp, b'C', dim)?;
            cdq.push(unitary);
        }
        let mut next = gauge.clone();
        for ((dest, u), rotation) in next.u_matrix.iter_mut().zip(&gauge.u_matrix).zip(&cdq) {
            utility_zgemm(dest, u, b'N', rotation, b'N', dim)?;
        }
        for (p, (dest, m)) in next.m_matrix.iter_mut().zip(&gauge.m_matrix).enumerate() {
            let nkp = p / self.nntot;
            let nkp2 = self.mesh.nnlist[p] - 1;
            utility_zgemm(&mut tmp, &cdq[nkp], b'C', m, b'N', dim)?;
            utility_zgemm(dest, &tmp, b'N', &cdq[nkp2], b'N', dim)?;
        }
        Ok(next)
    }
}

fn finite(z: &Z) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

fn wann_check_unitarity(gauge: &Gauge) -> Result<()> {
    let eps5 = 1.0e-5;
    for matrix in &gauge.u_matrix {
        let n = matrix.shape()[0];
        let u = matrix.as_defined_slice()?;
        for i in 0..n {
            for j in 0..n {
                let mut ctmp1 = Z::default();
                let mut ctmp2 = ctmp1;
                for m in 0..n {
                    ctmp1 = add(ctmp1, mul(u[i + m * n], u[j + m * n].conj()));
                    ctmp2 = add(ctmp2, mul(u[m + j * n], u[m + i * n].conj()));
                }
                for c in [ctmp1, ctmp2] {
                    let residual = sub(c, Z::from_real(if i == j { 1. } else { 0. }));
                    check(
                        residual.re.hypot(residual.im) <= eps5,
                        "nonunitary Wannier gauge",
                    )?;
                }
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct ConjugateGradient {
    gcnorm0: f64,
    ncg: usize,
    cdqkeep_loc: Vec<Z>,
}
impl ConjugateGradient {
    fn internal_search_direction(
        &mut self,
        cdodq_loc: &[Z],
        num_cg_steps: usize,
        wbtot: f64,
    ) -> Result<f64> {
        let n = dimension(cdodq_loc.len())?;
        let gcnorm1 = ZDOTC(n, cdodq_loc, 1, cdodq_loc, 1)?.re;
        let mut gcfac = if self.ncg < num_cg_steps && self.gcnorm0 > f64::EPSILON {
            gcnorm1 / self.gcnorm0
        } else {
            0.
        };
        if gcfac > 3.
            || self.cdqkeep_loc.is_empty()
            || self.ncg >= num_cg_steps
            || self.gcnorm0 <= f64::EPSILON
        {
            self.ncg = 0;
            gcfac = 0.;
        } else {
            self.ncg += 1;
        }
        self.gcnorm0 = gcnorm1;
        self.cdqkeep_loc.resize(cdodq_loc.len(), Z::default());
        for (d, &g) in self.cdqkeep_loc.iter_mut().zip(cdodq_loc) {
            *d = add(g, scale(*d, gcfac));
        }
        let slope =
            |cdq: &[Z]| -> Result<f64> { Ok(-ZDOTC(n, cdodq_loc, 1, cdq, 1)?.re / (4. * wbtot)) };
        let mut doda0 = slope(&self.cdqkeep_loc)?;
        if doda0 > 0. && self.ncg > 0 {
            self.ncg = 0;
            self.cdqkeep_loc.copy_from_slice(cdodq_loc);
            doda0 = slope(&self.cdqkeep_loc)?;
        }
        if doda0 > 0. {
            for d in &mut self.cdqkeep_loc {
                *d = scale(*d, -1.);
            }
            doda0 = -doda0;
        }
        Ok(doda0)
    }
}

fn internal_optimal_step(initial: f64, trial: f64, doda0: f64, trial_step: f64) -> Option<f64> {
    let diff = trial - initial;
    let (fac, shift) = if diff.abs() > f64::MIN_POSITIVE {
        (1. / diff, 1.)
    } else {
        (1e6, 1e6 * trial - 1e6 * initial)
    };
    let eqb = fac * doda0;
    let eqa = shift - eqb * trial_step;
    if (eqa / (fac * initial)).abs() > f64::EPSILON {
        let alphamin = -0.5 * eqb / eqa * trial_step.powi(2);
        if doda0 * alphamin <= 0. {
            return Some(alphamin);
        }
    }
    None
}

fn internal_test_convergence(history: &[Moments], controls: Controls) -> bool {
    let n = controls.conv_window;
    n > 1
        && history.len() > n
        && history[history.len() - n - 1..]
            .windows(2)
            .all(|p| (p[1].wann_spread.om_tot - p[0].wann_spread.om_tot).abs() <= controls.conv_tol)
}

/// Minimise the spread on an isolated subspace, with a fixed step or
/// parabolic line search. Returned overlaps correspond to the final gauge.
pub fn wann_main(mesh: Mesh<'_>, mut gauge: Gauge, controls: Controls) -> Result<Localisation> {
    let links = Links::new(mesh, &gauge)?;
    let length = match controls.step {
        Step::Fixed(a) | Step::Parabolic(a) => a,
    };
    check(
        length.is_finite()
            && length > 0.
            && controls.conv_tol.is_finite()
            && controls.conv_tol >= 0.,
        "invalid localisation controls",
    )?;
    let initial = links.wann_omega(&gauge, None)?;
    let invariant = initial.wann_spread.om_i;
    let mut history = vec![initial];
    let mut cg = ConjugateGradient::default();
    let mut converged = false;
    for _ in 0..controls.num_iter {
        let cdodq_loc = links.wann_domega(&gauge)?;
        let doda0 = cg.internal_search_direction(&cdodq_loc, controls.num_cg_steps, links.wbtot)?;
        let take_step = |alpha| -> Result<_> {
            let next = links.internal_new_u_and_m(&gauge, &cg.cdqkeep_loc, alpha)?;
            let moments = links.wann_omega(&next, Some(invariant))?;
            Ok((next, moments))
        };
        let mut outcome = take_step(length)?;
        if let Step::Parabolic(trial_step) = controls.step {
            let current = history[history.len() - 1].wann_spread.om_tot;
            if let Some(alpha) =
                internal_optimal_step(current, outcome.1.wann_spread.om_tot, doda0, trial_step)
            {
                outcome = take_step(alpha)?;
            }
        }
        gauge = outcome.0;
        history.push(outcome.1);
        converged = internal_test_convergence(&history, controls);
        if converged {
            break;
        }
    }
    wann_check_unitarity(&gauge)?;
    Ok(Localisation {
        history,
        converged,
        gauge,
    })
}
