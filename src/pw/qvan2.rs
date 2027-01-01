//! QE 7.6 upflib/{qvan2,dqvan2}.f90, Copyright (C) 2001-2024 Quantum
//! ESPRESSO Foundation. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Fourier transform of the augmentation functions Q_ij(q) between two
//! projectors of a species, without the structure factor of the atom.

use super::beta_mod::{Cubic, dq};
use super::electrons::Result;
use super::fft_scalar_FFTW::storage;
use super::nonlocal::{AtomicProjectors, dimension, imaginary_power, product};
use super::uspp::ClebschGordan;
use crate::blas::rotations::divide;
use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, Complex64 as Z, extent, integer_conversion};
use crate::precision::{complex_sum, scale_parts};
use crate::upf::spherical::ylmr2;

const SIXTH: f64 = 1.0 / 6.0;
#[allow(non_upper_case_globals, reason = "Keep the original name")]
const dqi: f64 = 1.0 / dq;

/// Vectors q with everything that does not depend on the species: the
/// moduli qmod in 1/bohr, their positions in the radial table, and the
/// harmonics ylmk0(ngy,lmaxq**2) of the directions.
pub struct QVectors {
    pub qmod: Vec<f64>,
    pub ylmk0: Vec<f64>,
    cubic: Vec<Cubic>,
}

impl QVectors {
    /// Vectors in units of tpiba and their squared moduli.
    pub fn new(lmaxq: i32, g: &[[f64; 3]], gg: &[f64], tpiba: f64) -> Result<Self> {
        let nylm = lmaxq * lmaxq;
        let mut ylmk0 = vec![0.0; product(g.len(), extent(nylm))?];
        ylmr2(nylm, dimension(g.len())?, g, gg, &mut ylmk0)?;
        let qmod: Vec<f64> = gg.iter().map(|&q2| q2.sqrt() * tpiba).collect();
        let cubic = qmod
            .iter()
            .map(|&q| Cubic::at(q * dqi, false))
            .collect::<std::result::Result<_, _>>()?;
        Ok(Self { qmod, ylmk0, cubic })
    }

    fn harmonic(&self, lp: i32) -> &[f64] {
        let ngy = self.qmod.len();
        &self.ylmk0[ngy * extent(lp - 1)..][..ngy]
    }
}

/// One angular momentum in the expansion of Q_ij.
struct Channel<'a> {
    lp: i32,
    /// Momentum plus one, as in the third index of the table.
    l: i32,
    ap: f64,
    tab: &'a [f64],
}

fn upf_error(routine: &'static str, message: &'static str, code: i32) -> QeError {
    QeError {
        routine,
        message,
        code,
    }
}

impl AtomicProjectors {
    /// The part of init_us_1 that needs the momenta of all species: the
    /// table of the augmentation functions up to the modulus qmax and
    /// their integrals. lmaxq is the number of momenta in the products.
    pub(super) fn init_augmentation(
        &mut self,
        aa: &ClebschGordan,
        lmaxq: i32,
        qmax: f64,
        omega: f64,
    ) -> Result<()> {
        self.qrad
            .init_tab_qrad(qmax, omega, lmaxq, &self.upf, &self.rgrid)?;
        self.qq_nt = self.compute_qqr(aa, lmaxq, 1.0, [0.0; 3], omega)?;
        Ok(())
    }

    /// The harmonics in the product of the projectors ih and jh, counted
    /// from zero, with their columns of the radial table.
    fn channels<'a>(
        &'a self,
        aa: &ClebschGordan,
        ih: usize,
        jh: usize,
        failure: fn(i32) -> QeError,
    ) -> Result<Vec<Channel<'a>>> {
        let tab_qrad = self.qrad.tab_qrad()?;
        let [nqx, pairs, _] = tab_qrad.shape();
        let (nb, mb) = (self.indv[ih], self.indv[jh]);
        let ijv = if nb >= mb {
            nb * (nb - 1) / 2 + mb
        } else {
            mb * (mb - 1) / 2 + nb
        };
        let mut channels = Vec::new();
        for term in aa.product(self.nhtolm[ih], self.nhtolm[jh])? {
            let (lp, ap) = term?;
            if !(1..=49).contains(&lp) {
                return Err(failure(lp).into());
            }
            let l = (1..=7).find(|l| lp <= l * l).expect("lp is at most 49");
            let start = nqx * (extent(ijv - 1) + pairs * extent(l - 1));
            let tab = tab_qrad
                .data()
                .get(start..start + nqx)
                .ok_or("missing column of the augmentation table")?;
            channels.push(Channel { lp, l, ap, tab });
        }
        Ok(channels)
    }

    /// Real and imaginary parts qg(2,ngy) of Q_ij(q).
    pub fn qvan2(
        &self,
        aa: &ClebschGordan,
        ih: usize,
        jh: usize,
        q: &QVectors,
        qg: &mut [f64],
    ) -> Result<()> {
        storage(qg.len(), product(2, q.qmod.len())?)?;
        qg.fill(0.0);
        let failure = |lp: i32| upf_error("qvan2", " lp wrong ", lp.max(1));
        for Channel { lp, l, ap, tab } in self.channels(aa, ih, jh, failure)? {
            // The factor (-i)**(l-1) selects a part of qg and its sign.
            let (ind, sig) = [(0, 1.0), (1, -1.0), (0, -1.0), (1, 1.0)][extent(l - 1) % 4];
            let sig = sig * ap;
            let ylm = q.harmonic(lp);
            for ((pair, c), &y) in qg.chunks_exact_mut(2).zip(&q.cubic).zip(ylm) {
                pair[ind] += sig * y * c.augmentation(table_values([c.i0, c.i1, c.i2, c.i3], tab)?);
            }
        }
        Ok(())
    }

    /// Real and imaginary parts dqg(2,ngy) of the derivative of Q_ij with
    /// respect to the component ipol (0..3) of q. The derivatives dylmk0 of
    /// the harmonics are those of dylmr2.
    #[allow(clippy::too_many_arguments)]
    pub fn dqvan2(
        &self,
        aa: &ClebschGordan,
        ih: usize,
        jh: usize,
        ipol: usize,
        g: &[[f64; 3]],
        tpiba: f64,
        q: &QVectors,
        dylmk0: &[f64],
        dqg: &mut [f64],
    ) -> Result<()> {
        let ngy = q.qmod.len();
        storage(dqg.len(), product(2, ngy)?)?;
        storage(g.len(), ngy)?;
        storage(dylmk0.len(), q.ylmk0.len())?;
        dqg.fill(0.0);
        let failure = |lp| upf_error(" dqvan2 ", " lp.gt.49 ", lp);
        for Channel { lp, l, ap, tab } in self.channels(aa, ih, jh, failure)? {
            let sig = scale_parts(imaginary_power(-1.0, l - 1), ap);
            let ylm = q.harmonic(lp);
            let dylm = &dylmk0[ngy * extent(lp - 1)..][..ngy];
            for (ig, pair) in dqg.chunks_exact_mut(2).enumerate() {
                let (qmod, c) = (q.qmod[ig], &q.cubic[ig]);
                let qm = qmod * dqi;
                // The indices are truncated after each addition.
                let mut index = [0; 4];
                for (i, k) in index.iter_mut().zip([1.0, 2.0, 3.0, 4.0]) {
                    *i = integer_conversion(qm + k, false).ok_or(ArrayError::SizeOverflow)?;
                }
                let values = table_values(index, tab)?;
                let (work, work1) = (c.augmentation(values), c.augmentation_slope(values));
                let dqg_bgr = if qmod > 1.0e-9 {
                    let z = scale_parts(scale_parts(sig, ylm[ig]), work1);
                    let z = scale_parts(scale_parts(z, tpiba), g[ig][ipol]);
                    divide(z, qmod)
                } else {
                    Z::default()
                };
                let angular = scale_parts(scale_parts(sig, dylm[ig]), work);
                let sum = Z {
                    re: pair[0],
                    im: pair[1],
                };
                let sum = complex_sum(complex_sum(sum, divide(angular, tpiba)), dqg_bgr);
                pair.copy_from_slice(&[sum.re, sum.im]);
            }
        }
        Ok(())
    }

    /// Integrals omega*Q_ij(q) at one vector in units of tpiba, real and
    /// imaginary parts (2,nh,nh). The original takes the first component
    /// twice in the squared modulus and omits the third one.
    fn augmentation_integrals(
        &self,
        aa: &ClebschGordan,
        lmaxq: i32,
        tpiba: f64,
        q: [f64; 3],
        omega: f64,
    ) -> Result<Vec<f64>> {
        let nh = self.indv.len();
        let mut qq_nt = vec![0.0; product(2, product(nh, nh)?)?];
        if self.has_augmentation() {
            let q2 = q[0] * q[0] + q[1] * q[1] + q[0] * q[0];
            let vectors = QVectors::new(lmaxq, &[q], &[q2], tpiba)?;
            let mut qgm = [0.0; 2];
            for ih in 0..nh {
                for jh in ih..nh {
                    self.qvan2(aa, ih, jh, &vectors, &mut qgm)?;
                    for (part, value) in qgm.iter().enumerate() {
                        qq_nt[part + 2 * (ih + nh * jh)] = omega * value;
                        qq_nt[part + 2 * (jh + nh * ih)] = omega * value;
                    }
                }
            }
        }
        Ok(qq_nt)
    }

    /// Real part of the integrals, the matrix qq_nt(nh,nh) at q=0.
    pub fn compute_qqr(
        &self,
        aa: &ClebschGordan,
        lmaxq: i32,
        tpiba: f64,
        q: [f64; 3],
        omega: f64,
    ) -> Result<Vec<f64>> {
        let parts = self.augmentation_integrals(aa, lmaxq, tpiba, q, omega)?;
        Ok(parts.chunks_exact(2).map(|pair| pair[0]).collect())
    }

    /// The complex integrals qq_nt(nh,nh) at a vector q.
    pub fn compute_qqc(
        &self,
        aa: &ClebschGordan,
        lmaxq: i32,
        tpiba: f64,
        q: [f64; 3],
        omega: f64,
    ) -> Result<Vec<Z>> {
        let parts = self.augmentation_integrals(aa, lmaxq, tpiba, q, omega)?;
        Ok(parts
            .chunks_exact(2)
            .map(|pair| Z {
                re: pair[0],
                im: pair[1],
            })
            .collect())
    }
}

/// Elements of a column at one-based indices, which have to be inside.
fn table_values(index: [i32; 4], tab: &[f64]) -> Result<[f64; 4]> {
    let mut values = [0.0; 4];
    for (value, i) in values.iter_mut().zip(index) {
        *value = *tab
            .get(i as usize - 1)
            .ok_or("modulus beyond the augmentation table")?;
    }
    Ok(values)
}

impl Cubic {
    /// The interpolation in the operand order of qvan2 and dqvan2.
    fn augmentation(&self, [a, b, c, d]: [f64; 4]) -> f64 {
        let Self { px, ux, vx, wx, .. } = *self;
        let uvx = ux * vx * SIXTH;
        let pwx = px * wx * 0.5;
        a * uvx * wx + b * pwx * vx - c * pwx * ux + d * px * uvx
    }

    fn augmentation_slope(&self, [a, b, c, d]: [f64; 4]) -> f64 {
        let Self { px, ux, vx, wx, .. } = *self;
        (-a * (ux * vx + vx * wx + ux * wx) * SIXTH + b * (wx * vx - px * wx - px * vx) * 0.5
            - c * (wx * ux - px * wx - px * ux) * 0.5
            + d * (ux * vx - px * ux - px * vx) * SIXTH)
            * dqi
    }
}
