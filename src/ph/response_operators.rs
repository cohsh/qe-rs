//! Serial response operators from QE 7.6.
//! Modules/{pw_dot,zvscal}.f90, Copyright (C) 2003 PWSCF group.
//! Modules/rms_residual.f90, Copyright (C) 2015-2016 Satomichi Nishihara.
//! LR_Modules/{h_prec,h_prec_freq}.f90, Copyright (C) 2016 Quantum ESPRESSO Foundation.
//! LR_Modules/apply_dpot.f90 and PHonon/PH/dwfc.f90,
//! Copyright (C) 2001-2018 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::geometry::{Cartesian, require, subscript};
use crate::{
    basic_algebra_routines::{Result, dot_product_},
    fortran::Complex64 as Z,
    precision::{
        complex_difference as sub, complex_product as mul, complex_sum as add,
        real_complex_product, scale_parts,
    },
    pw::nonlocal::product,
};

pub fn rms_residual(mres: i32, vres: &[f64]) -> Result<f64> {
    if mres < 1 {
        return Ok(0.);
    }
    let rsum = if vres.is_empty() {
        0.
    } else {
        dot_product_(vres, vres)?
    };
    Ok((rsum / f64::from(mres)).sqrt())
}

/// Multiply each of m complex columns by the same real vector, retaining
/// the unreferenced padding up to lda.
pub fn zvscal(lda: usize, m: usize, v: &[f64], zin: &[Z], zout: &mut [Z]) -> Result<()> {
    require(v.len(), &[lda])?;
    require(product(lda, m)?, &[zin.len(), zout.len()])?;
    for j in 0..m {
        for (i, &value) in v.iter().enumerate() {
            let p = i + lda * j;
            zout[p] = scale_parts(zin[p], value);
        }
    }
    Ok(())
}

/// Complex storage viewed as consecutive real and imaginary parts, as
/// in the sequence association of a complex actual with a real dummy.
pub(super) fn interleaved(z: &[Z]) -> Vec<f64> {
    z.iter().flat_map(|x| [x.re, x.im]).collect()
}

pub(super) fn interleaved_dot(a: &[Z], b: &[Z]) -> Result<f64> {
    dot_product_(&interleaved(a), &interleaved(b))
}

fn gamma_dot(a: &[Z], b: &[Z], gstart: i32) -> Result<f64> {
    let mut c = 2. * interleaved_dot(a, b)?;
    if gstart == 2 {
        require(1, &[a.len(), b.len()])?;
        c -= a[0].re * b[0].re;
    }
    Ok(c)
}

pub fn pw_dot(
    n: usize,
    m: usize,
    a: &[Z],
    lda: usize,
    b: &[Z],
    ldb: usize,
    gstart: i32,
) -> Result<Vec<f64>> {
    require(n, &[lda, ldb])?;
    require(product(lda, m)?, &[a.len()])?;
    require(product(ldb, m)?, &[b.len()])?;
    (0..m)
        .map(|i| gamma_dot(&a[lda * i..lda * i + n], &b[ldb * i..ldb * i + n], gstart))
        .collect()
}

/// The caller has resolved the occupied bands at k, and the G ordering
/// at k+q. Plane waves are contiguous within each spinor component.
pub struct ResponseBands {
    pub npwx: usize,
    pub npwq: usize,
    pub npol: usize,
    pub nbnd: usize,
    pub nbnd_occ: usize,
}
impl ResponseBands {
    fn layout(&self) -> Result<(usize, usize)> {
        if !(1..=2).contains(&self.npol)
            || self.npwx < self.npwq
            || self.nbnd_occ > self.nbnd
            || self.npwx == 0
        {
            return Err("invalid response bands".into());
        }
        let lda = product(self.npwx, self.npol)?;
        Ok((lda, product(lda, self.nbnd)?))
    }

    pub fn h_prec(
        &self,
        evq: &[Z],
        g2kin: &[f64],
        gamma_only: bool,
        gstart: i32,
    ) -> Result<Vec<f64>> {
        let (lda, size) = self.layout()?;
        require(size, &[evq.len()])?;
        require(self.npwq, &[g2kin.len()])?;
        let g2kin = &g2kin[..self.npwq];
        let mut h_diag = vec![0.; size];
        let mut aux = vec![Z::default(); lda];
        for ibnd in 0..self.nbnd_occ {
            let base = ibnd * lda;
            let psi = &evq[base..base + lda];
            zvscal(self.npwx, self.npol, g2kin, psi, &mut aux)?;
            let n = if self.npol == 2 { lda } else { self.npwq };
            let eprec = 1.35
                * if gamma_only && self.npol == 1 {
                    gamma_dot(&psi[..n], &aux[..n], gstart)?
                } else {
                    interleaved_dot(&psi[..n], &aux[..n])?
                };
            if eprec == 0. && g2kin.contains(&0.) {
                return Err("undefined kinetic preconditioner".into());
            }
            for (ig, &kinetic) in g2kin.iter().enumerate() {
                let value = 1. / (1_f64.max(kinetic / eprec));
                for p in 0..self.npol {
                    h_diag[base + ig + p * self.npwx] = value;
                }
            }
        }
        Ok(h_diag)
    }

    /// The provided h_dia and s_dia are the diagonal outputs of usnldiag.
    /// The original denom is real and discards the imaginary part.
    pub fn h_prec_freq(
        &self,
        omega: Z,
        et: &[f64],
        h_dia: &[f64],
        s_dia: &[f64],
    ) -> Result<Vec<Z>> {
        let (lda, size) = self.layout()?;
        require(lda, &[h_dia.len(), s_dia.len()])?;
        require(self.nbnd_occ, &[et.len()])?;
        let mut h_diag = vec![Z::default(); size];
        for ibnd in 0..self.nbnd_occ {
            for p in 0..self.npol {
                for ig in 0..self.npwq {
                    let j = p * self.npwx + ig;
                    let mut denom = h_dia[j] - (et[ibnd] + omega.re) * s_dia[j];
                    if denom.abs() < 1. {
                        denom = 1.;
                    }
                    h_diag[j + ibnd * lda] = Z::from_real(1. / denom);
                }
            }
        }
        Ok(h_diag)
    }
}

/// Multiply a local perturbation into a real-space scalar or spinor
/// wavefunction. dv has either one, two or four contiguous spin columns.
pub fn apply_dpot(
    nrxxs: usize,
    aux1: &mut [Z],
    dv: &[Z],
    current_spin: i32,
    npol: usize,
    domag: bool,
) -> Result<()> {
    if !(1..=2).contains(&npol) {
        return Err("invalid spinor width".into());
    }
    require(product(nrxxs, npol)?, &[aux1.len()])?;
    if nrxxs == 0 {
        return Ok(());
    }
    if npol == 2 && domag {
        require(product(nrxxs, 4)?, &[dv.len()])?;
        for ir in 0..nrxxs {
            let up = aux1[ir];
            let dn = aux1[ir + nrxxs];
            let [v, x, y, z] = std::array::from_fn(|j| dv[j * nrxxs + ir]);
            let iy = mul(Z { re: 0., im: 1. }, y);
            aux1[ir] = add(mul(up, add(v, z)), mul(dn, sub(x, iy)));
            aux1[ir + nrxxs] = add(mul(dn, sub(v, z)), mul(up, add(x, iy)));
        }
    } else {
        let column = subscript(if npol == 2 { 1 } else { current_spin }, dv.len() / nrxxs)?;
        for (i, value) in aux1[..nrxxs * npol].iter_mut().enumerate() {
            *value = mul(*value, dv[column * nrxxs + i % nrxxs]);
        }
    }
    Ok(())
}

/// Reciprocal-space displacement derivatives. igk_ holds the active
/// one-based G-vector indices. The unused tail through npwx is zeroed.
pub struct WaveDerivative<'a> {
    pub g: &'a [Cartesian],
    pub igk_: &'a [i32],
    pub xk: Cartesian,
    pub tpiba: f64,
}
impl WaveDerivative<'_> {
    fn derivative(&self, icart_: i32, jcart_: Option<i32>, func: &[Z]) -> Result<Vec<Z>> {
        require(self.igk_.len(), &[func.len()])?;
        let i = subscript(icart_, 3)?;
        let j = jcart_.map(|v| subscript(v, 3)).transpose()?;
        let mut result = vec![Z::default(); func.len()];
        for (ig, &index) in self.igk_.iter().enumerate() {
            let g = self.g[subscript(index, self.g.len())?];
            let factor = |k: usize| g[k] * self.tpiba + self.xk[k] * self.tpiba;
            result[ig] = match j {
                None => mul(scale_parts(Z { re: 0., im: -1. }, factor(i)), func[ig]),
                Some(j) => real_complex_product(-factor(i) * factor(j), func[ig]),
            };
        }
        Ok(result)
    }
    pub fn dwfc(&self, icart_: i32, func: &[Z]) -> Result<Vec<Z>> {
        self.derivative(icart_, None, func)
    }
    pub fn d2wfc(&self, icart_: i32, jcart_: i32, func: &[Z]) -> Result<Vec<Z>> {
        self.derivative(icart_, Some(jcart_), func)
    }
}
