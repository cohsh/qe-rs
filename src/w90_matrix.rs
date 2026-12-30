//! Wannier90 `src/utility.F90`, commit 1d6b187374a2d50b509e5e79e2cab01a79ff7ce1.
//! Copyright (c) 1996-2020 The Wannier90 Developer Group and individual
//! contributors. GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Small real matrices are arrays of rows. Complex matrix arguments use
//! column-major Fortran bounds and storage.

use crate::blas::{VectorError, ZDOTU};
use crate::cell::{cross_component, dot};
use crate::constants::eps8;
use crate::fortran::{ArrayError, Complex64, FArray, extent, workspace};
use crate::precision::{complex_difference, complex_product, complex_sum};
use crate::w90_utility::Lattice;

/// Return the adjugate and signed determinant, including at singularity.
/// The inverse, when defined, is b divided by det.
pub fn utility_inv2(a: &[[f64; 2]; 2], b: &mut [[f64; 2]; 2], det: &mut f64) {
    let [first, second] = a.map(|[x, y]| [x, y, 0.0]);
    *det = cross_component(first, second, 0, 1, false);
    *b = [[a[1][1], -a[0][1]], [-a[1][0], a[0][0]]];
}

/// The determinant here uses six ordered products. The cofactor expansion
/// in `utility_det3` can give a different result near singularity.
pub fn utility_inv3(a: &Lattice, b: &mut Lattice, det: &mut f64) {
    // The original 6-by-6 work array repeats the input in each quadrant.
    let work = |kk: usize, ll: usize| a[kk % 3][ll % 3];
    *det = 0.0;
    for i in 0..3 {
        *det += work(0, i) * work(1, i + 1) * work(2, i + 2);
    }
    for i in 3..6 {
        *det -= work(0, i) * work(1, i - 1) * work(2, i - 2);
    }
    for (j, row) in b.iter_mut().enumerate() {
        for (i, value) in row.iter_mut().enumerate() {
            *value = cross_component(
                a[(i + 1) % 3],
                a[(i + 2) % 3],
                (j + 1) % 3,
                (j + 2) % 3,
                false,
            );
        }
    }
}

/// Compare vectors with either sign. Close to the origin both tests can pass.
pub fn utility_compar(a: &[f64; 3], b: &[f64; 3], ifpos: &mut i32, ifneg: &mut i32) {
    let difference = std::array::from_fn(|i| a[i] - b[i]);
    let sum = std::array::from_fn(|i| a[i] + b[i]);
    let rrp = dot(difference, difference);
    let rrm = dot(sum, sum);
    *ifpos = i32::from(rrp.abs() < eps8);
    *ifneg = i32::from(rrm.abs() < eps8);
}

/// Unconjugated SUM(a*b) for conforming vectors.
pub fn utility_zdotu(a: &[Complex64], b: &[Complex64]) -> Result<Complex64, VectorError> {
    if a.len() != b.len() {
        return Err(VectorError::InsufficientStorage {
            array: if a.len() < b.len() { "a" } else { "b" },
            required: a.len().max(b.len()),
            actual: a.len().min(b.len()),
        });
    }
    let n = i32::try_from(a.len()).map_err(|_| VectorError::IndexOverflow)?;
    ZDOTU(n, a, 1, b, 1)
}

pub(crate) type Matrix = FArray<Complex64, 2>;

fn element(a: &Matrix, i: i32, j: i32) -> Result<Complex64, ArrayError> {
    a.get(a.rebase([i, j])?).copied()
}

// Both matrix-product traces and the product diagonal traverse terms in
// this order. The trace must accumulate each term before moving to the next
// row, without rounding a separate row subtotal first.
fn products(
    a: &Matrix,
    b: &Matrix,
    n: i32,
    m: i32,
    mut add: impl FnMut(usize, Complex64),
) -> Result<(), ArrayError> {
    for i in 1..=n {
        for j in 1..=m {
            let term = complex_product(element(a, i, j)?, element(b, j, i)?);
            add((i - 1) as usize, term);
        }
    }
    Ok(())
}

pub fn utility_matmul_diag(
    mat1: &Matrix,
    mat2: &Matrix,
    dim: i32,
) -> Result<Vec<Complex64>, ArrayError> {
    if dim > 0 {
        mat1.rebase([dim, dim])?;
        mat2.rebase([dim, dim])?;
    }
    let mut utility_matmul_diag = workspace(extent(dim), ArrayError::AllocationFailure)?;
    products(mat1, mat2, dim, dim, |i, term| {
        utility_matmul_diag[i] = complex_sum(utility_matmul_diag[i], term);
    })?;
    Ok(utility_matmul_diag)
}

pub fn utility_commutator_diag(
    mat1: &Matrix,
    mat2: &Matrix,
    dim: i32,
) -> Result<Vec<Complex64>, ArrayError> {
    let mut result = utility_matmul_diag(mat1, mat2, dim)?;
    let reverse = utility_matmul_diag(mat2, mat1, dim)?;
    for (left, right) in result.iter_mut().zip(reverse) {
        *left = complex_difference(*left, right);
    }
    Ok(result)
}

pub(crate) fn dimension(size: usize) -> Result<i32, ArrayError> {
    i32::try_from(size).map_err(|_| ArrayError::SizeOverflow)
}

fn trace_product(
    a: &Matrix,
    b: &Matrix,
    component: impl Fn(Complex64) -> f64,
) -> Result<f64, ArrayError> {
    let n = dimension(a.shape()[0].min(b.shape()[1]))?;
    let m = dimension(a.shape()[1].min(b.shape()[0]))?;
    let mut s = 0.0;
    products(a, b, n, m, |_, term| s += component(term))?;
    Ok(s)
}

pub fn utility_re_tr_prod(a: &Matrix, b: &Matrix) -> Result<f64, ArrayError> {
    trace_product(a, b, |z| z.re)
}

pub fn utility_im_tr_prod(a: &Matrix, b: &Matrix) -> Result<f64, ArrayError> {
    trace_product(a, b, |z| z.im)
}

fn trace(mat: &Matrix) -> Result<Complex64, ArrayError> {
    let mydim = dimension(mat.shape()[0])?;
    let mut cdum = Complex64::default();
    for i in 1..=mydim {
        cdum = complex_sum(cdum, element(mat, i, i)?);
    }
    Ok(cdum)
}

pub fn utility_re_tr(mat: &Matrix) -> Result<f64, ArrayError> {
    // Preserve AIMAG(cmplx_i*cdum), including the zero cross term.
    let cmplx_i = Complex64 { re: 0.0, im: 1.0 };
    Ok(complex_product(cmplx_i, trace(mat)?).im)
}

pub fn utility_im_tr(mat: &Matrix) -> Result<f64, ArrayError> {
    Ok(trace(mat)?.im)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singular_and_unimodular_adjugates() {
        let mut det = f64::NAN;
        let mut b = [[f64::NAN; 2]; 2];
        utility_inv2(&[[1.0, 2.0], [3.0, 6.0]], &mut b, &mut det);
        assert_eq!(det, 0.0);
        assert_eq!(b, [[6.0, -2.0], [-3.0, 1.0]]);
        let a = [[1.0, 2.0, 3.0], [0.0, 1.0, 4.0], [5.0, 6.0, 0.0]];
        let mut b = [[f64::NAN; 3]; 3];
        utility_inv3(&a, &mut b, &mut det);
        assert_eq!(det, crate::w90_utility::utility_det3(&a));
        assert_eq!(
            b,
            [[-24.0, 18.0, 5.0], [20.0, -15.0, -4.0], [-5.0, 4.0, 1.0]]
        );
    }

    #[test]
    fn vector_sign_tests_are_independent_and_strict() {
        let (mut ifpos, mut ifneg) = (-1, -1);
        for (x, expected) in [(0.0, 1), (1.0e-4, 0)] {
            utility_compar(&[x, 0.0, 0.0], &[0.0; 3], &mut ifpos, &mut ifneg);
            assert_eq!((ifpos, ifneg), (expected, expected));
        }
    }

    #[test]
    fn trace_uses_only_the_required_entries() {
        let mut a = FArray::uninitialized([2, 2], [-2, 4]).unwrap();
        a.set([-2, 4], Complex64 { re: 1.0, im: 2.0 }).unwrap();
        a.set([-1, 5], Complex64 { re: -3.0, im: 1.0 }).unwrap();
        assert_eq!(utility_re_tr(&a), Ok(-2.0));
        assert_eq!(utility_im_tr(&a), Ok(3.0));
        let empty = FArray::uninitialized([0, 2], [1, 1]).unwrap();
        assert_eq!(utility_re_tr_prod(&a, &empty), Ok(0.0));
        assert!(matches!(
            utility_matmul_diag(&a, &a, 2),
            Err(ArrayError::UndefinedElement { .. })
        ));
    }
}
