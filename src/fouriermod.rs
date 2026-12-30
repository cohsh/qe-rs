//! QE 7.6 PP/src/fouriermod.f90, interpolation by symmetry stars.
//! Copyright (C) 2001-2022 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Use column-major symmetry matrices, the original tolerance for duplicate
//! vectors and the nonprinting path of the star function.
#![allow(non_snake_case, reason = "Retain the Fourier module identifiers")]

use crate::cell::{cartesian_component, dot};
use crate::diagnostics::QeError;
use crate::fortran::Complex64;
use crate::ph::geometry::translation_phase;
use crate::precision::{complex_quotient, complex_sum};

const EPS: f64 = 0.000010;
type Vector = [f64; 3];

pub fn applyOp(OpMat: &[Vector; 3], vec: Vector) -> Result<Vector, QeError> {
    let vecOp = std::array::from_fn(|i| cartesian_component(OpMat, &vec, i));
    let vecErr = (dot(vec, vec).sqrt() - dot(vecOp, vecOp).sqrt()).abs();
    if vecErr > EPS {
        return Err(QeError {
            routine: "applyOp ",
            message: " non-unitary symmetry operation found ",
            code: 1,
        });
    }
    Ok(vecOp)
}

pub fn star_function(p: Vector, vec: Vector, Op: &[[Vector; 3]]) -> Result<Complex64, QeError> {
    let mut cfunc = Complex64::default();
    let mut vecInq: Vec<Vector> = Vec::new();
    for matrix in Op {
        let vecOp = applyOp(matrix, vec)?;
        if vecInq.iter().any(|old| {
            let diff = std::array::from_fn(|i| vecOp[i] - old[i]);
            dot(diff, diff).sqrt() < EPS
        }) {
            continue;
        }
        vecInq.push(vecOp);
        cfunc = complex_sum(cfunc, translation_phase(vecOp, p, false));
    }
    let carg = Complex64::from_real((vecInq.len() as f64).sqrt());
    Ok(complex_quotient(cfunc, carg))
}

pub fn sqrt_rho(vec: Vector, RoughC: &[f64]) -> Option<f64> {
    let mut rho = *RoughC.first()?;
    if RoughC.len() > 1 {
        let rmod = dot(vec, vec).sqrt();
        for (i, &coefficient) in RoughC.iter().enumerate().skip(1) {
            let iexp = i32::try_from(i).ok()?.checked_mul(2)?;
            rho += coefficient * rmod.powi(iexp);
        }
    }
    Some(rho.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn duplicate_operations_do_not_change_the_weight() {
        let unit = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let value = star_function([0.; 3], unit[0], &[unit, unit]).unwrap();
        assert_eq!(value, Complex64::from_real(1.));
        assert!(applyOp(&[[0.; 3]; 3], unit[0]).is_err());
    }
}
