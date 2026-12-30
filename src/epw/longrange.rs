//! QE 7.6 EPW/src/longrange.f90.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2010-2016 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! Copyright (C) 2001-2008 Quantum-Espresso group
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::{
    interpolation::{Result, Z, require},
    utilities::{Lattice, Point},
    wannier2bloch::zeros,
};
use crate::{
    blas::ZGEMM,
    cell::{dot, ws::symmetric},
    constants::{eps8, eps12, pi, tpi},
    fortran::{Complex64, integer_conversion},
    math::erf,
    ph::symmetry::cartesian,
    w90_matrix::dimension,
};

/// The first vector wins a tie. The screening routine compares lengths
/// whereas the two long-range searches compare squared lengths.
pub(super) fn nearest(
    bg: &Lattice,
    bound: i32,
    mut best: f64,
    score: impl Fn(Point) -> f64,
) -> [i32; 3] {
    let mut index = [0; 3];
    for m in symmetric([bound; 3]) {
        let value = score(cartesian(bg, m.map(f64::from)));
        if best > value {
            best = value;
            index = m;
        }
    }
    index
}

fn shifted_minimum(q: Point, bg: &Lattice, sign: i32) -> Result<[i32; 3]> {
    let mut integer = [0_i32; 3];
    for (a, v) in integer.iter_mut().zip(q) {
        *a = integer_conversion(v, false).ok_or(crate::fortran::ArrayError::SizeOverflow)?;
        require(
            a.unsigned_abs() <= i32::MAX as u32 - 2,
            "reciprocal shift overflow",
        )?;
    }
    let qtmp = cartesian(bg, std::array::from_fn(|a| q[a] - f64::from(integer[a])));
    let m = nearest(bg, 2, 1e10, |g| {
        let v = std::array::from_fn(|a| {
            if sign > 0 {
                g[a] + qtmp[a]
            } else {
                g[a] - qtmp[a]
            }
        });
        dot(v, v)
    });
    Ok(std::array::from_fn(|a| m[a] - sign * integer[a]))
}

#[allow(non_snake_case, reason = "Original EPW procedure")]
pub fn find_min_qG(q: Point, bg: &Lattice) -> Result<[i32; 3]> {
    shifted_minimum(q, bg, 1)
}

pub fn find_gmin(q: Point, bg: &Lattice) -> Result<([i32; 3], f64)> {
    let igmin = shifted_minimum(q, bg, -1)?;
    let qqcut = bg.iter().fold(-1e10_f64, |c, &v| c.max(dot(v, v))) + eps8;
    Ok((igmin, qqcut))
}

pub struct Slab {
    pub at33: f64,
    pub alat: f64,
    pub thickn_2d: f64,
    pub epsi_2d: f64,
    pub tz_ref: f64,
    pub alph: f64,
}
impl Slab {
    /// Real Coulomb kernel and derivative for an isolated planar film.
    #[allow(non_snake_case, reason = "Retain EPW dielectric coefficients")]
    pub fn kernel_2d(&self, q: Point, tauz: f64) -> Result<(Complex64, Complex64)> {
        require(
            self.alat > 0. && self.epsi_2d > 0. && self.alph > 0.,
            "invalid layer parameters",
        )?;
        let Alp = 0.5 * (1. + 1. / self.epsi_2d);
        let B = 1. - Alp;
        let mut qp = q[0].hypot(q[1]);
        if qp < eps12 {
            qp = 1e-5;
        }
        let tz = (tauz - self.tz_ref) * self.alat;
        let metric = (tpi / self.alat).powi(2);
        let ap = 1. / (metric * self.alph * 4.);
        let sap = ap.sqrt();
        let d = self.thickn_2d;
        let e1 = (qp * d).exp();
        let e2 = 1. / e1;
        let e3 = e2 * e2;
        let e4 = (qp * tz).exp();
        let e5 = 1. / e4;
        let e6 = (ap * qp * qp).exp();
        let e7 = erf(sap * qp);
        let e8 = erf(-tz / 2. / sap - sap * qp);
        let e9 = erf(-tz / 2. / sap + sap * qp);
        let e10 = erf(d / 2. / sap - sap * qp);
        let e11 = erf(d / 2. / sap + sap * qp);
        let h0 = pi * e6 * (1. - e7);
        let h1 = 0.5 * pi * e6 * (e4 * (e8 + 1.) + e5 * (1. - e9));
        let h2 = 0.5 * pi * e6 * (e2 * (e10 + 1.) + e1 * (1. - e11));
        let hdr = 0.5 * pi * e6 * (e4 * (e8 + 1.) - e5 * (1. - e9));
        let factor = self.at33 * self.alat * (Alp - B) / pi;
        let correction = |sign: f64| {
            B / (Alp * Alp - B * B * e3)
                * ((Alp * e4 + sign * B * e5 * e3) * h0 + (B * e4 * e2 + sign * Alp * e5 * e2) * h2)
        };
        let kern = factor * (h1 + correction(1.));
        let dkern = factor * qp * (hdr + correction(-1.));
        Ok((Complex64::from_real(kern), Complex64::from_real(dkern)))
    }
}

pub fn compute_umn_f(cufkk: &Z<2>, cufkq: &Z<2>) -> Result<Z<2>> {
    let [n, m] = cufkk.shape();
    require(
        n > 0 && n == m && cufkq.shape() == [n, n],
        "invalid Bloch rotations",
    )?;
    let nbnd = dimension(n)?;
    let mut bmatf = zeros([n, n])?;
    ZGEMM(
        b'n',
        b'c',
        nbnd,
        nbnd,
        nbnd,
        Complex64::from_real(1.),
        cufkq.as_defined_slice()?,
        nbnd,
        cufkk.as_defined_slice()?,
        nbnd,
        Complex64::default(),
        bmatf.defined_prefix_mut(n * n)?,
        nbnd,
    )?;
    Ok(bmatf)
}
