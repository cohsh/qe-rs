//! EPW/src/utilities/screening.f90 from QE 7.6.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2010-2016 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! Copyright (C) 2001-2008 Quantum-Espresso group
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Numerical screening at supplied density, cell geometry and band energies.
//! First-call informational output is outside this API.

use super::interpolation::{InterpolationError, Result, require};
use super::utilities::{Lattice, Point, k_columns};
use crate::blas::rotations::divide;
use crate::cell::{cartesian_component, dot, ws::symmetric};
use crate::constants::{AUTOEV, pi, tpi};
use crate::fortran::{Complex64 as Z, FArray};
use crate::precision::{
    complex_difference, complex_product, complex_quotient, complex_sum, real_complex_product,
    square,
};
use crate::pw::geometry::cryst_to_cart;
use crate::smearing::w0gauss;

pub(super) const EPS10: f64 = 1.0e-10;
const ONE: Z = Z { re: 1., im: 0. };

#[allow(non_snake_case, reason = "Preserve the Lindhard function name")]
pub fn H_eps(z: Z) -> Result<Z> {
    let abs = |v: Z| v.re.hypot(v.im);
    let denominator = complex_difference(z, ONE);
    // Both excluded neighbourhoods leave the Fortran result undefined.
    require(abs(denominator) > EPS10, "H_eps denominator")?;
    let ratio = complex_quotient(complex_sum(z, ONE), denominator);
    require(abs(ratio) > EPS10, "H_eps logarithm")?;
    let log = Z {
        re: abs(ratio).ln(),
        im: ratio.im.atan2(ratio.re),
    };
    let poly = complex_difference(ONE, complex_product(z, z));
    Ok(complex_sum(
        real_complex_product(2., z),
        complex_product(poly, log),
    ))
}

fn eps_ave(epsil: &Lattice) -> f64 {
    (epsil[0][0] + epsil[1][1] + epsil[2][2]) / 3.
}

pub struct Screening<'a> {
    pub at: &'a Lattice,
    pub bg: &'a Lattice,
    pub alat: f64,
    pub omega: f64,
    pub nel: f64,
    pub fermi_diff: f64,
    pub epsil: &'a Lattice,
}

impl Screening<'_> {
    fn reciprocal<T>(
        &self,
        q: &mut Point,
        operation: impl FnOnce(Point) -> Result<T>,
    ) -> Result<T> {
        let mut vec = FArray::from_vec([3, 1], [1; 2], q.to_vec())?;
        cryst_to_cart(1, &mut vec, self.bg, 1)?;
        let value = operation(std::array::from_fn(|i| vec.data()[i]))?;
        cryst_to_cart(1, &mut vec, self.at, -1)?;
        q.copy_from_slice(vec.data());
        Ok(value)
    }

    pub fn rpa_epsilon(
        &self,
        q: &mut Point,
        w: &mut [f64],
        meff: f64,
        smear_rpa: f64,
        system_2d: bool,
    ) -> Result<Vec<Z>> {
        let n = if system_2d {
            self.at[2][2] * self.alat * self.nel / self.omega
        } else {
            self.nel / self.omega
        };
        let ef = self.fermi_diff / AUTOEV;
        let kf = (3. * square(pi) * n).powf(1. / 3.);
        let rs = (3. / (4. * pi * n)).powf(1. / 3.) * meff / eps_ave(self.epsil);
        let pref = (4. / 9. / pi).powf(1. / 3.) * (rs / 8. / pi);
        let eta = smear_rpa / AUTOEV / ef / 4.;
        for omega in w.iter_mut() {
            *omega = *omega * 0.5 / ef / 4.;
        }
        let values = self.reciprocal(q, |cart| {
            let qm = dot(cart, cart).sqrt() * (tpi / self.alat) / kf / 2.;
            let mut result = vec![ONE; w.len()];
            if qm.abs() > EPS10 {
                for (&freq, eps) in w.iter().zip(&mut result) {
                    let u = divide(
                        Z {
                            re: freq,
                            im: eta.copysign(freq),
                        },
                        qm,
                    );
                    let x = Z::from_real(qm);
                    let h =
                        complex_sum(H_eps(complex_sum(x, u))?, H_eps(complex_difference(x, u))?);
                    *eps = complex_sum(ONE, divide(real_complex_product(pref, h), qm * qm * qm));
                }
            }
            Ok(result)
        });
        for omega in w.iter_mut() {
            *omega /= 0.5 / ef / 4.;
        }
        values
    }

    pub fn tf_epsilon(&self, q: &mut Point, nmodes: usize) -> Result<Vec<Z>> {
        let n = self.nel / self.omega;
        let ef = self.fermi_diff / AUTOEV;
        let qtf = (6. * pi * n / ef / eps_ave(self.epsil)).sqrt();
        let qtfc = qtf / (tpi / self.alat);
        self.reciprocal(q, |cart| {
            let q2 = dot(cart, cart);
            let eps = if q2.sqrt().abs() > EPS10 {
                1. + square(qtfc) / q2
            } else {
                1.
            };
            Ok(vec![Z::from_real(eps); nmodes])
        })
    }

    /// Accumulate one carrier species at the caller's temperature index.
    pub fn calc_qtf2_therm(
        &self,
        etemp: f64,
        ef0: f64,
        efcb: f64,
        ctype: i32,
        etf: &FArray<f64, 2>,
        wkf: &FArray<f64, 1>,
        qtf2_therm: &mut f64,
    ) -> Result {
        let avg = eps_ave(self.epsil);
        let (mu, denominator) = match ctype {
            -1 => (ef0, avg * self.omega),
            1 => (efcb, self.omega * avg),
            0 => return Ok(()),
            _ => return Err(InterpolationError::Invalid("ctype")),
        };
        require(wkf.len() == etf.shape()[1], "wkf")?;
        let inv = 1. / etemp;
        for (bands, &weight) in k_columns(etf)?.zip(wkf.as_defined_slice()?.iter().step_by(2)) {
            for &energy in bands {
                let dfnk = w0gauss((energy - mu) * inv, -99)? * inv;
                *qtf2_therm += 1. / denominator * 8. * pi * (weight * dfnk);
            }
        }
        Ok(())
    }

    pub fn calc_epstf_therm(&self, q: &mut Point, qtf2_therm: &[f64]) -> Result<Vec<f64>> {
        self.reciprocal(q, |cart| {
            let g = |m: [i32; 3]| {
                std::array::from_fn::<_, 3, _>(|i| {
                    cartesian_component(self.bg, &m.map(f64::from), i)
                })
            };
            let mut val = 1.0e24;
            let mut nearest = [0; 3];
            for m in symmetric([5; 3]) {
                let mut shifted = g(m);
                for (x, v) in shifted.iter_mut().zip(cart) {
                    *x = v + *x;
                }
                let norm = dot(shifted, shifted).sqrt();
                if norm < val {
                    val = norm;
                    nearest = m;
                }
            }
            let mut q2inv = 0.;
            for m in symmetric([1; 3]) {
                let mut shifted = g(m);
                for (i, x) in shifted.iter_mut().enumerate() {
                    *x += cart[i];
                    for (a, column) in nearest.into_iter().zip(self.bg) {
                        *x += f64::from(a) * column[i];
                    }
                }
                // eps_loc is the identity in this thermal calculation.
                let qeq = dot(shifted, shifted);
                if qeq > 0. {
                    q2inv += 1. / qeq;
                }
            }
            let q2 = if q2inv > 0. { 1. / q2inv } else { 0. };
            Ok(qtf2_therm
                .iter()
                .map(|x| {
                    if q2.sqrt().abs() > EPS10 {
                        1. + x / square(tpi / self.alat) / q2
                    } else {
                        1.
                    }
                })
                .collect())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undefined_lindhard_values_are_reported() {
        for z in [ONE, Z::from_real(-1.)] {
            assert!(H_eps(z).is_err());
        }
    }
}
