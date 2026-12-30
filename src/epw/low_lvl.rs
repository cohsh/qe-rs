//! Real orbitals from QE 7.6 EPW/src/utilities/low_lvl.f90.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2016-2019 Samuel Ponce', Roxana Margine, Feliciano Giustino
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! The projection convention fixes the signs and the order of the real
//! harmonics. Each sine/cosine pair shares the same polar factor.
use crate::constants::{fpi, pi};

pub fn s() -> f64 {
    1. / fpi.sqrt()
}
pub fn p_z(cost: f64) -> f64 {
    (3. / fpi).sqrt() * cost
}
pub fn dz2(cost: f64) -> f64 {
    (1.25 / fpi).sqrt() * (3. * cost * cost - 1.)
}
pub fn fz3(cost: f64) -> f64 {
    0.25 * (7. / pi).sqrt() * (5. * cost * cost - 3.) * cost
}

fn tesseral(l: i32, m: i32, cost: f64, phi: f64) -> f64 {
    let sint = (1. - cost * cost).abs().sqrt();
    let polar = match (l, m.abs()) {
        (1, 1) => (3. / fpi).sqrt() * sint,
        (2, 1) => (15. / fpi).sqrt() * sint * cost,
        (2, 2) => (3.75 / fpi).sqrt() * sint * sint,
        (3, 1) => 0.25 * (10.5 / pi).sqrt() * (5. * cost * cost - 1.) * sint,
        (3, 2) => 0.25 * (105. / pi).sqrt() * sint * sint * cost,
        (3, 3) => 0.25 * (17.5 / pi).sqrt() * sint * sint * sint,
        _ => unreachable!("fixed orbital indices"),
    };
    let angle = f64::from(m.abs()) * phi;
    polar * if m > 0 { angle.cos() } else { angle.sin() }
}

pub fn px(cost: f64, phi: f64) -> f64 {
    tesseral(1, 1, cost, phi)
}
pub fn py(cost: f64, phi: f64) -> f64 {
    tesseral(1, -1, cost, phi)
}
pub fn dxz(cost: f64, phi: f64) -> f64 {
    tesseral(2, 1, cost, phi)
}
pub fn dyz(cost: f64, phi: f64) -> f64 {
    tesseral(2, -1, cost, phi)
}
pub fn dx2my2(cost: f64, phi: f64) -> f64 {
    tesseral(2, 2, cost, phi)
}
pub fn dxy(cost: f64, phi: f64) -> f64 {
    tesseral(2, -2, cost, phi)
}
pub fn fxz2(cost: f64, phi: f64) -> f64 {
    tesseral(3, 1, cost, phi)
}
pub fn fyz2(cost: f64, phi: f64) -> f64 {
    tesseral(3, -1, cost, phi)
}
pub fn fzx2my2(cost: f64, phi: f64) -> f64 {
    tesseral(3, 2, cost, phi)
}
pub fn fxyz(cost: f64, phi: f64) -> f64 {
    tesseral(3, -2, cost, phi)
}
pub fn fxx2m3y2(cost: f64, phi: f64) -> f64 {
    tesseral(3, 3, cost, phi)
}
pub fn fy3x2my2(cost: f64, phi: f64) -> f64 {
    tesseral(3, -3, cost, phi)
}

use super::utilities::{Lattice, Point};
use crate::constants::eps6;
use crate::ph::symmetry::{cartesian, rotate};

pub(super) type Rotation = [[i32; 3]; 3];

/// Label adjacent degenerate runs by the original relative energy criterion.
pub fn degen_sort(input_array: &[f64]) -> (bool, Vec<i32>) {
    let difference = |a: f64, b: f64| 0.5 * ((a - b).abs() / (a.abs() + b.abs() + 1.0e-20));
    let mut repeat_list = vec![0; input_array.len()];
    let mut label = 0;
    let mut output = false;
    for (i, pair) in input_array.windows(2).enumerate() {
        if difference(pair[0], pair[1]) < eps6 {
            if i == 0 || difference(pair[0], input_array[i - 1]) > eps6 {
                label += 1;
            }
            repeat_list[i..=i + 1].fill(label);
            output = true;
        }
    }
    (output, repeat_list)
}

pub fn eqvect_strict(x: Point, y: Point, accep: f64) -> bool {
    x.into_iter().zip(y).all(|(a, b)| (a - b).abs() < accep)
}

pub fn rotate_cart(x: Point, s: &Rotation, at: &Lattice, bg: &Lattice) -> Point {
    let xcrys = at.map(|column| crate::cell::dot(column, x));
    cartesian(bg, rotate(s, xcrys, false, false))
}

/// Both the matrices and the returned symmetry operator store columns.
pub fn s_crystocart(s: &Rotation, at: &Lattice, bg: &Lattice) -> Lattice {
    let sb = s.map(|column| cartesian(bg, column.map(f64::from)));
    std::array::from_fn(|j| cartesian(at, sb.map(|column| column[j])))
}

/// One-based strict minimum in input order.
pub fn find_minimum(grid: &[f64]) -> Option<usize> {
    let mut minvalore = *grid.first()?;
    let mut minpos = 1;
    for (i, &v) in grid.iter().enumerate().skip(1) {
        if v < minvalore {
            minvalore = v;
            minpos = i + 1;
        }
    }
    Some(minpos)
}

/// Translate plane-wave columns by the fractional phase of the selected
/// symmetry operation, including the spinor component where present.
pub fn fractrasl(
    npwx: usize,
    npol: usize,
    igk: &[i32],
    evc: &mut [crate::fortran::Complex64],
    eigv1: &[crate::fortran::Complex64],
    eig0v: crate::fortran::Complex64,
) -> crate::basic_algebra_routines::Result<()> {
    use crate::{ph::geometry::subscript, precision::complex_product};
    if !(1..=2).contains(&npol)
        || npwx == 0
        || igk.len() > npwx
        || evc.len() % npwx != 0
        || evc.len() / npwx % npol != 0
    {
        return Err("incompatible Bloch columns".into());
    }
    for column in evc.chunks_exact_mut(npwx) {
        for (ig, &index) in igk.iter().enumerate() {
            let z = eigv1[subscript(index, eigv1.len())?];
            column[ig] = complex_product(complex_product(column[ig], z), eig0v);
        }
    }
    Ok(())
}

/// Endpoints for the interval-assisted search in sorted electronic grids.
pub fn create_interval(
    v: &[i32],
    n_intval: usize,
) -> crate::basic_algebra_routines::Result<(Vec<i32>, Vec<usize>)> {
    if n_intval < 2 || v.is_empty() {
        return Err("invalid interval dimensions".into());
    }
    let nkl = v.len() / (n_intval - 1);
    let nkr = v.len() - nkl * (n_intval - 1);
    let mut val_intval = Vec::new();
    let mut pos_intval = Vec::new();
    for i in 1..=n_intval {
        let pos = nkl * (i - 1) + i.min(nkr) + usize::from(nkr == 0 && i < n_intval);
        val_intval.push(v[pos - 1]);
        pos_intval.push(pos);
    }
    Ok((val_intval, pos_intval))
}
