//! EPW/src/selfen.f90 from QE 7.6.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2016-2019 Samuel Ponce', Roxana Margine, Feliciano Giustino
//! Copyright (C) 2010-2016 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! Copyright (C) 2007-2009 Jesse Noffsinger, Brad Malone, Feliciano Giustino
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Serial numerical kernels at one q, temperature and smearing. Supply the
//! selected Fermi energy and the complete k grid. Formatted listings and
//! the outer Fermi-level search are outside this interface.

use super::interpolation::{Result, Z, require};
use super::screening::EPS10;
use super::utilities::{Bands, Point, degenerate, fermi_dirac, per_spin};
use crate::cell::dot;
use crate::constants::{eps4, eps6, eps8, pi};
use crate::fortran::{ArrayError, Complex64, FArray, workspace};
use crate::precision::{complex_product, complex_quotient, square};
use crate::smearing::{w0gauss, wgauss};

pub fn get_eps_mahan(q: f64, rs: f64, kf: f64) -> f64 {
    let alpha = (4. / (9. * pi)).powf(1. / 3.);
    let nonzero = q.abs() > EPS10;
    let x = if nonzero {
        q / (2. * kf)
    } else {
        (q + eps6) / 2. / kf
    };
    let eps0 = 1. + (1. - square(x)) / (2. * x) * ((1. + x) / (1. - x)).abs().ln();
    if nonzero {
        1. + alpha * rs * eps0 / (2. * pi * square(x))
    } else {
        1. + alpha * rs / 2. / pi / square(x) * eps0
    }
}

pub fn get_vbm_cbm(etf: &FArray<f64, 2>, ef0: f64) -> Result<(f64, f64)> {
    let mut evbm = -1.0e8_f64;
    let mut ecbm = 1.0e8_f64;
    for states in super::utilities::k_columns(etf)? {
        for &e in states {
            if e <= ef0 {
                evbm = evbm.max(e);
            } else {
                ecbm = ecbm.min(e);
            }
        }
    }
    Ok((evbm, ecbm))
}

pub struct Phonon<'a> {
    pub bands: &'a Bands<'a>,
    pub wkf: &'a FArray<f64, 1>,
    /// (final band, initial band, mode, k) for the current q.
    pub epf17: &'a Z<4>,
    pub xqf: Point,
    pub wq: &'a [f64],
    pub shortrange: bool,
    pub eps_acoustic: f64,
    pub ef: f64,
    pub fsthick: f64,
    pub ef0: f64,
    pub gtemp: f64,
    pub degaussw0: f64,
}

#[derive(Default, Clone)]
pub struct Mode {
    pub gamma: f64,
    pub gamma_v: f64,
    pub lambda: f64,
    pub lambda_v: f64,
    pub pi_0: f64,
    pub pi_r: f64,
    pub wq_dyn: f64,
    pub wq_dyn_sc: f64,
}
pub struct SelfEnergy {
    pub dosef: f64,
    pub modes: Vec<Mode>,
    pub lambda_tot: f64,
    pub lambda_tr_tot: f64,
    pub pir_all: FArray<f64, 2>,
    pub gammai_all: FArray<f64, 2>,
}

/// One transition. Reuse frozen occupations and couplings over the
/// frequency grid and over the off-shell bisection, in k,i,j order.
struct Transition {
    wk: f64,
    ekk: f64,
    ekq: f64,
    fact: f64,
    g2: f64,
    cosine: f64,
}
impl Transition {
    fn dynamic(&self, omega: f64, width: f64) -> f64 {
        let z = Complex64 {
            re: self.ekq - self.ekk - omega,
            im: -width,
        };
        let weight = self.wk * self.fact * complex_quotient(Complex64::from_real(1.), z).re;
        weight * self.g2
    }
}

fn renormalized(wq: f64, pi_r: f64, pi_0: f64) -> f64 {
    square(wq) + 2. * wq * (pi_r - pi_0)
}

fn bisection(transitions: &[Transition], wq: f64, pi_0: f64, width: f64) -> f64 {
    let mut a = wq * 0.5;
    let mut b = wq * 3.;
    let tol = 1.0e-5;
    for _ in 0..200 {
        let c = (a + b) * 0.5;
        let [ga, _gb, gc] = [a, b, c].map(|omega| {
            let pi_r = transitions
                .iter()
                .fold(0., |total, t| total + t.dynamic(omega, width));
            let g = renormalized(wq, pi_r, pi_0);
            g.abs().sqrt() * g / g.abs() - omega
        });
        if gc.abs() < tol || (b - a) * 0.5 < tol {
            return c;
        }
        if ga * gc < 0. {
            b = c;
        } else {
            a = c;
        }
    }
    0.
}

impl Phonon<'_> {
    fn transitions(&self, mode: usize) -> Result<Vec<Transition>> {
        let n = self.bands.nbndfst;
        let nmodes = self.wq.len();
        let nkqf = self.bands.etf.shape()[1];
        let nkf = nkqf / 2;
        require(
            nkqf == 2 * nkf && self.wkf.len() == nkqf && mode < nmodes,
            "k pairs and modes",
        )?;
        require(self.epf17.shape() == [n, n, nmodes, nkf], "epf17")?;
        let wq = self.wq[mode];
        let (g2_tmp, inv_wq) = if wq > self.eps_acoustic {
            (1., 1. / (2. * wq))
        } else {
            (0., 0.)
        };
        let signed = self.shortrange && self.xqf.iter().any(|q| q.abs() > eps8);
        let mut pairs = Vec::new();
        let couplings = self.epf17.as_defined_slice()?;
        let weights = self.wkf.as_defined_slice()?;
        let near = |energies: &[f64]| energies.iter().any(|&e| (e - self.ef).abs() < self.fsthick);
        let mut states = self.bands.states()?;
        for ik in 0..nkf {
            let k = states.next().expect("validated k pair");
            let kq = states.next().expect("validated k+q");
            if !near(k.energies) || !near(kq.energies) {
                continue;
            }
            pairs
                .try_reserve(n * n)
                .map_err(|_| ArrayError::AllocationFailure)?;
            for (i, &ei) in k.active.iter().enumerate() {
                let ekk = ei - self.ef0;
                let wgkk = fermi_dirac(ekk, self.gtemp);
                let v = k.velocity[i];
                let speed = dot(v, v);
                for (j, &ej) in kq.active.iter().enumerate() {
                    let ekq = ej - self.ef0;
                    let fact = fermi_dirac(ekq, self.gtemp) - wgkk;
                    let cosine = if speed.abs() > eps4 {
                        let product = |other: &Point| {
                            crate::blas::DDOT(3, &v, 1, other, 1)
                                .expect("three velocity components")
                        };
                        product(&kq.velocity[j]) / product(&v)
                    } else {
                        0.
                    };
                    let g = couplings[j + n * (i + n * (mode + nmodes * ik))];
                    let norm = if signed {
                        complex_product(g, g).re
                    } else {
                        square(g.re.hypot(g.im))
                    };
                    pairs.push(Transition {
                        wk: weights[2 * ik],
                        ekk,
                        ekq,
                        fact,
                        g2: norm * inv_wq * g2_tmp,
                        cosine,
                    });
                }
            }
        }
        Ok(pairs)
    }

    /// Mode indices into the borrowed frequency slice are zero-based.
    pub fn omega_dyn_sc(&self, imode: usize, pi_0: f64) -> Result<f64> {
        let transitions = self.transitions(imode)?;
        Ok(bisection(
            &transitions,
            self.wq[imode],
            pi_0,
            self.degaussw0,
        ))
    }

    /// Return the mode averages and, when ww is populated, the real and
    /// imaginary parts of the frequency-resolved self-energy.
    pub fn selfen_phon_q(
        &self,
        ngaussw: i32,
        degauss: f64,
        ngauss: i32,
        delta_approx: bool,
        ww: &[f64],
    ) -> Result<SelfEnergy> {
        let dosef = per_spin(ngaussw, self.degaussw0, self.ef0, self.bands.etf, self.wkf)?;
        let inv = 1. / self.degaussw0;
        let inv_scf = 1. / degauss;
        let delta = |e| w0gauss(e * inv, 0).map(|v| v * inv);
        let nmodes = self.wq.len();
        let mut modes: Vec<Mode> = workspace(nmodes, ArrayError::AllocationFailure)?;
        let mut pir_all = super::wannier2bloch::zeros([ww.len(), nmodes])?;
        let mut gammai_all = pir_all.clone();
        let pir = pir_all.defined_prefix_mut(pir_all.len())?;
        let gammai = gammai_all.defined_prefix_mut(gammai_all.len())?;
        for (mode, (&wq, out)) in self.wq.iter().zip(&mut modes).enumerate() {
            let transitions = self.transitions(mode)?;
            for t in &transitions {
                let diff = t.ekq - t.ekk;
                let weight = if delta_approx {
                    pi * wq * t.wk * delta(t.ekk)? * delta(t.ekq)?
                } else {
                    -pi * t.wk * t.fact * w0gauss((diff - wq) * inv, 0)? * inv
                };
                out.gamma += weight * t.g2;
                out.gamma_v += weight * t.g2 * (1. - t.cosine);
                let fact_scf = wgauss(-t.ekq * inv_scf, ngauss) - wgauss(-t.ekk * inv_scf, ngauss);
                let weight0 = if diff.abs() < 1.0e-5 {
                    -t.wk * inv_scf * w0gauss(t.ekk * inv_scf, ngauss)?
                } else {
                    t.wk * fact_scf / diff
                };
                out.pi_0 += weight0 * t.g2;
                out.pi_r += t.dynamic(wq, self.degaussw0);
                for (iw, &omega) in ww.iter().enumerate() {
                    let p = iw + ww.len() * mode;
                    pir[p] += t.dynamic(omega, self.degaussw0);
                    gammai[p] +=
                        pi * t.wk * t.fact * w0gauss((diff - omega) * inv, 0)? * inv * t.g2;
                }
            }
            let value = renormalized(wq, out.pi_r, out.pi_0);
            out.wq_dyn = value.abs().sqrt() * 1_f64.copysign(value);
            out.wq_dyn_sc = if (out.wq_dyn - wq).abs() > 1.0e-5 {
                bisection(&transitions, wq, out.pi_0, self.degaussw0)
            } else {
                out.wq_dyn
            };
        }
        let mut lambda_tot = 0.;
        let mut lambda_tr_tot = 0.;
        let gamma: Vec<_> = modes.iter().map(|m| [m.gamma, m.gamma_v]).collect();
        for (&wq, out) in self.wq.iter().zip(&mut modes) {
            let mut count = 0;
            let mut totals = [0.; 4];
            for j in degenerate(self.wq, wq, eps6) {
                count += 1;
                for (i, value) in gamma[j].into_iter().enumerate() {
                    if self.wq[j] > self.eps_acoustic {
                        totals[i] += value / pi / square(wq) / dosef;
                    }
                    totals[i + 2] += value;
                }
            }
            [out.lambda, out.lambda_v, out.gamma, out.gamma_v] =
                totals.map(|x| x / f64::from(count as f32));
            lambda_tot += out.lambda;
            lambda_tr_tot += out.lambda_v;
        }
        Ok(SelfEnergy {
            dosef,
            modes,
            lambda_tot,
            lambda_tr_tot,
            pir_all,
            gammai_all,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::epw::wannier2bloch::zeros;

    #[test]
    fn short_range_square_changes_sign_only_away_from_gamma() {
        let bands = Bands {
            etf: &zeros([1, 2]).unwrap(),
            vmef: &zeros([3, 1, 1, 2]).unwrap(),
            ibndmin: 1,
            nbndfst: 1,
        };
        let wkf = FArray::from_vec([2], [1], vec![1., 0.]).unwrap();
        let epf17 =
            FArray::from_vec([1, 1, 2, 1], [1; 4], vec![Complex64 { re: 0., im: 1. }; 2]).unwrap();
        let mut state = Phonon {
            bands: &bands,
            wkf: &wkf,
            epf17: &epf17,
            xqf: [0.; 3],
            wq: &[0., 0.25],
            shortrange: true,
            eps_acoustic: 1.0e-6,
            ef: 0.,
            fsthick: 1.,
            ef0: 0.,
            gtemp: 0.,
            degaussw0: 0.5,
        };
        let at_gamma = state.selfen_phon_q(0, 0.5, 0, true, &[]).unwrap();
        assert_eq!(at_gamma.modes[0].gamma, 0.);
        let linewidth = at_gamma.modes[1].gamma;
        assert!(linewidth > 0.);
        state.xqf[0] = 0.125;
        let shifted = state.selfen_phon_q(0, 0.5, 0, true, &[]).unwrap();
        assert_eq!(shifted.modes[1].gamma, -linewidth);
        assert_eq!(shifted.modes[1].gamma_v, -linewidth);
    }
}
