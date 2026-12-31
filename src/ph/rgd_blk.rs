//! Rigid-ion (long-range) term of a dynamical matrix, QE 7.6
//! PHonon/PH/rigid.f90. Copyright (C) 2001-2012 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Only rgd_blk. The nonanalytic terms of the same module are in
//! `ph::rigid`. Tensors store their Fortran columns in the outer index.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    reason = "Keep the original arguments and index order"
)]

use super::geometry::{Cartesian, Result, Tensor, block, difference, order, require, square_size};
use crate::cell::{cartesian_component, dot, ws::symmetric};
use crate::constants::{e2, eps8, fpi, pi, tpi};
use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, Complex64, extent, integer_conversion};
use crate::precision::{
    complex_difference, complex_real_product, complex_sum, real_complex_product, square,
};

/// Add (sign = 1) or subtract (sign = -1) the long-range term of
/// X. Gonze et al, PRB 50. 13035 (1994), at q in units of 2 pi / alat. Only
/// the G-space sum is implemented: the Ewald parameter alph must be large
/// enough for a negligible contribution of the r-space sum. A direction
/// with a single q point is taken as not periodic.
pub fn rgd_blk(
    nr1: i32,
    nr2: i32,
    nr3: i32,
    nat: i32,
    r#dyn: &mut [Complex64],
    q: &Cartesian,
    tau: &[Cartesian],
    epsil: &Tensor,
    zeu: &[Tensor],
    alph: f64,
    bg: &Tensor,
    omega: f64,
    alat: f64,
    loto_2d: bool,
    sign: f64,
) -> Result {
    require(square_size(order(nat)?)?, &[r#dyn.len()])?;
    let nat = extent(nat);
    require(nat, &[tau.len(), zeu.len()])?;
    // A rough estimate of the G**2 where the sum has converged for this
    // alph: geg / 4 / alph > gmax.
    let gmax = 14.0;
    let geg: f64 = gmax * alph * 4.0;
    let mut bounds = [0; 3];
    for (i, nr) in [nr1, nr2, nr3].into_iter().enumerate() {
        if nr != 1 {
            let [x, y, z] = bg[i];
            let length = (square(x) + square(y) + square(z)).sqrt();
            bounds[i] = integer_conversion(geg.sqrt() / length, false)
                .and_then(|n| n.checked_add(1))
                .ok_or(ArrayError::SizeOverflow)?;
        }
    }
    if sign.abs() != 1.0 {
        return Err(QeError {
            routine: "rgd_blk",
            message: " wrong value for sign ",
            code: 1,
        }
        .into());
    }
    // The effective screening length reff = (epsil - 1) * c / 2 of a layer,
    // in units of 2 pi / alat.
    let mut reff = [[0.0; 2]; 2];
    let fac = if loto_2d {
        for i in 0..2 {
            for j in 0..2 {
                reff[i][j] = epsil[j][i] * 0.5 * tpi / bg[2][2];
            }
            reff[i][i] -= 0.5 * tpi / bg[2][2];
        }
        (sign * e2 * tpi) / (omega * bg[2][2] / alat)
    } else {
        (sign * e2 * fpi) / omega
    };
    // The prefactor of one G or q + G, unless it is zero or too long.
    let factor = |g: &Cartesian| -> Option<f64> {
        let [g1, g2, g3] = *g;
        if loto_2d {
            let area = square(g1) + square(g2);
            let geg = area + square(g3);
            let mut grg = 0.0;
            if area > eps8 {
                grg = g1 * reff[0][0] * g1
                    + g1 * reff[0][1] * g2
                    + g2 * reff[1][0] * g1
                    + g2 * reff[1][1] * g2;
                grg /= area;
            }
            (geg > 0.0 && geg / (alph * 4.0) < gmax).then(|| {
                fac * (tpi / alat) * (-geg / (alph * 4.0)).exp()
                    / (geg.sqrt() * (1.0 + grg * geg.sqrt()))
            })
        } else {
            let geg = dot(
                *g,
                std::array::from_fn(|i| cartesian_component(epsil, g, i)),
            );
            (geg > 0.0 && geg / (alph * 4.0) < gmax)
                .then(|| fac * (-geg / (alph * 4.0)).exp() / geg)
        }
    };
    let arg =
        |g: &Cartesian, na: usize, nb: usize| 2.0 * pi * dot(*g, difference(tau[na], tau[nb]));
    // The products of the effective charges of every atom with G.
    let mut zg = vec![[0.0; 3]; nat];
    for m in symmetric(bounds) {
        let m = m.map(f64::from);
        let mut g: Cartesian = std::array::from_fn(|i| cartesian_component(bg, &m, i));
        if let Some(facgd) = factor(&g) {
            for (zg, zeu) in zg.iter_mut().zip(zeu) {
                *zg = zeu.map(|column| dot(g, column));
            }
            for na in 0..nat {
                let mut fnat = [0.0; 3];
                for nb in 0..nat {
                    let cos = arg(&g, na, nb).cos();
                    for i in 0..3 {
                        fnat[i] += zg[nb][i] * cos;
                    }
                }
                // Impose hermiticity on the on-site matrix.
                let first = block(nat, na, na);
                for j in 0..3 {
                    for i in 0..3 {
                        let fmtx = (zg[na][i] * fnat[j] + zg[na][j] * fnat[i]) / 2.0;
                        let entry = &mut r#dyn[first + i + 3 * j];
                        *entry = complex_difference(*entry, Complex64::from_real(facgd * fmtx));
                    }
                }
            }
        }
        for i in 0..3 {
            g[i] += q[i];
        }
        if let Some(facgd) = factor(&g) {
            for (zg, zeu) in zg.iter_mut().zip(zeu) {
                *zg = zeu.map(|column| dot(g, column));
            }
            for nb in 0..nat {
                for na in 0..nat {
                    let (im, re) = arg(&g, na, nb).sin_cos();
                    let facg = real_complex_product(facgd, Complex64 { re, im });
                    let first = block(nat, na, nb);
                    for j in 0..3 {
                        for i in 0..3 {
                            let term = complex_real_product(
                                complex_real_product(facg, zg[na][i]),
                                zg[nb][j],
                            );
                            let entry = &mut r#dyn[first + i + 3 * j];
                            *entry = complex_sum(*entry, term);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ph::geometry::GeometryError;
    use crate::ph::rigid::nonanal;

    const CUBE: Tensor = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    const TAU: [Cartesian; 2] = [[0.0; 3], [0.5; 3]];
    const ALAT: f64 = 7.0;
    const OMEGA: f64 = ALAT * ALAT * ALAT;

    fn charges() -> [Tensor; 2] {
        [2.0, -2.0].map(|z| CUBE.map(|column| column.map(|x| z * x)))
    }

    /// The term of a CsCl crystal, or of one layer of it.
    fn term(q: Cartesian, loto_2d: bool, sign: f64, r#dyn: &mut [Complex64]) -> Result {
        let epsil = CUBE.map(|column| column.map(|x| 3.0 * x));
        let alph = square(ALAT / tpi);
        let nr3 = if loto_2d { 1 } else { 2 };
        rgd_blk(
            2,
            2,
            nr3,
            2,
            r#dyn,
            &q,
            &TAU,
            &epsil,
            &charges(),
            alph,
            &CUBE,
            OMEGA,
            ALAT,
            loto_2d,
            sign,
        )
    }

    fn at(q: Cartesian, loto_2d: bool) -> Vec<Complex64> {
        let mut r#dyn = vec![Complex64::default(); 36];
        term(q, loto_2d, 1.0, &mut r#dyn).unwrap();
        r#dyn
    }

    #[test]
    fn the_term_is_hermitian_and_its_subtraction_restores_the_matrix() {
        for loto_2d in [false, true] {
            let q = [0.2, -0.3, if loto_2d { 0.0 } else { 0.1 }];
            let mut r#dyn = at(q, loto_2d);
            assert!(r#dyn.iter().any(|z| z.re.abs() > 1.0e-3));
            for na in 0..2 {
                for nb in 0..2 {
                    for i in 0..3 {
                        for j in 0..3 {
                            let entry = r#dyn[block(2, na, nb) + i + 3 * j];
                            let other = r#dyn[block(2, nb, na) + j + 3 * i];
                            let error = complex_difference(entry, other.conj());
                            assert!(error.re.hypot(error.im) < 1.0e-14);
                        }
                    }
                }
            }
            term(q, loto_2d, -1.0, &mut r#dyn).unwrap();
            assert!(r#dyn.iter().all(|z| z.re.hypot(z.im) < 1.0e-14));
        }
    }

    #[test]
    fn a_uniform_translation_feels_no_long_range_force() {
        for loto_2d in [false, true] {
            let r#dyn = at([0.0; 3], loto_2d);
            for na in 0..2 {
                for k in 0..9 {
                    let sum = complex_sum(r#dyn[block(2, na, 0) + k], r#dyn[block(2, na, 1) + k]);
                    assert!(sum.re.hypot(sum.im) < 1.0e-13);
                }
            }
        }
    }

    #[test]
    fn the_limit_of_small_q_is_the_nonanalytic_term() {
        // The difference from the limit, 0.2 |q|, comes from the phases. The
        // limit itself depends only on the direction.
        let direction = [0.6, 0.0, 0.8];
        let near = at(direction.map(|x| 1.0e-6 * x), false);
        let zone_center = at([0.0; 3], false);
        let mut limit = vec![Complex64::default(); 36];
        let epsil = CUBE.map(|column| column.map(|x| 3.0 * x));
        nonanal(
            2,
            2,
            &[1, 2],
            &epsil,
            &direction,
            &charges(),
            OMEGA,
            &mut limit,
        )
        .unwrap();
        let mut largest = 0.0_f64;
        for ((near, center), limit) in near.iter().zip(&zone_center).zip(&limit) {
            let error = complex_difference(complex_difference(*near, *center), *limit);
            assert!(error.re.hypot(error.im) < 1.0e-6);
            largest = largest.max(limit.re.abs());
        }
        assert!(largest > 1.0e-2);
    }

    #[test]
    fn the_splitting_of_a_layer_is_linear_in_q() {
        let zone_center = at([0.0; 3], true);
        let shift = |x: f64| at([x, 0.0, 0.0], true)[0].re - zone_center[0].re;
        let (one, two) = (shift(1.0e-5), shift(2.0e-5));
        assert!(one > 0.0);
        assert!((two / one - 2.0).abs() < 1.0e-3);
    }

    #[test]
    fn other_factors_than_plus_or_minus_one_are_rejected() {
        let mut r#dyn = vec![Complex64::default(); 36];
        assert_eq!(
            term([0.0; 3], false, 0.5, &mut r#dyn),
            Err(GeometryError::Qe(QeError {
                routine: "rgd_blk",
                message: " wrong value for sign ",
                code: 1,
            }))
        );
    }
}
