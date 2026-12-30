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
