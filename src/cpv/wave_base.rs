//! QE 7.6 CPV/src/wave_base.f90, Copyright (C) 2002 FPMD group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

use crate::fortran::Complex64;
use crate::precision::{complex_difference, complex_product, complex_sum, real_complex_product};

type Result<T> = std::result::Result<T, &'static str>;

/// An optional pair (ngw, idx) selects a one-based column of a flattened
/// gradient block. The complete vector is used otherwise.
fn gradient(grad: &[Complex64], block: Option<(usize, usize)>, n: usize) -> Result<&[Complex64]> {
    let Some((ngw, idx)) = block else {
        return if grad.len() == n {
            Ok(grad)
        } else {
            Err("gradient extent")
        };
    };
    if ngw != n || idx == 0 {
        return Err("invalid wave column");
    }
    let end = ngw.checked_mul(idx).ok_or("gradient offset")?;
    grad.get(end - ngw..end).ok_or("missing wave column")
}

fn propagate(
    out: &mut [Complex64],
    c0: &[Complex64],
    factors: Option<(f64, f64)>,
    step: &[f64],
    grad: &[Complex64],
    block: Option<(usize, usize)>,
) -> Result<()> {
    if out.len() != c0.len() || step.len() != c0.len() {
        return Err("inconsistent wave dimensions");
    }
    let grad = gradient(grad, block, c0.len())?;
    for j in 0..out.len() {
        let base = match factors {
            Some((ver1, ver2)) => complex_sum(
                real_complex_product(ver1, c0[j]),
                real_complex_product(ver2, out[j]),
            ),
            None => c0[j],
        };
        out[j] = complex_sum(base, real_complex_product(step[j], grad[j]));
    }
    Ok(())
}

#[allow(non_snake_case)]
pub fn wave_steepest(
    CP: &mut [Complex64],
    C0: &[Complex64],
    dt2m: &[f64],
    grad: &[Complex64],
    block: Option<(usize, usize)>,
) -> Result<()> {
    propagate(CP, C0, None, dt2m, grad, block)
}

pub fn wave_verlet(
    cm: &mut [Complex64],
    c0: &[Complex64],
    ver1: f64,
    ver2: f64,
    ver3: &[f64],
    grad: &[Complex64],
    block: Option<(usize, usize)>,
) -> Result<()> {
    propagate(cm, c0, Some((ver1, ver2)), ver3, grad, block)
}

pub fn wave_speed2(cp: &[Complex64], cm: &[Complex64], wmss: &[f64], fact: f64) -> Result<f64> {
    if cp.is_empty() || cm.len() < cp.len() || wmss.len() < cp.len() {
        return Err("missing wave speed data");
    }
    let mut ekinc = 0.;
    for j in 0..cp.len() {
        let speed = complex_difference(cp[j], cm[j]);
        let weight = if j == 0 { fact * wmss[j] } else { wmss[j] };
        let term = complex_product(real_complex_product(weight, speed.conj()), speed).re;
        if j == 0 {
            ekinc = term;
        } else {
            ekinc += term;
        }
    }
    Ok(ekinc)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn select_the_requested_column_and_weight_only_the_first_speed() {
        let c0 = [Complex64::default(); 2];
        let mut out = c0;
        let grad = [101., 102., 3., 4.].map(Complex64::from_real);
        wave_steepest(&mut out, &c0, &[1., 1.], &grad, Some((2, 2))).unwrap();
        assert_eq!(wave_speed2(&out, &c0, &[1., 1.], 0.5), Ok(20.5));
        assert!(wave_verlet(&mut out, &c0, 1., 0., &[1., 1.], &grad, Some((2, 3))).is_err());
    }
}
