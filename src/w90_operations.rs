//! Wannier90 `src/utility.F90`, commit 1d6b187374a2d50b509e5e79e2cab01a79ff7ce1.
//! Copyright (c) 1996-2020 The Wannier90 Developer Group and individual
//! contributors. GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Matrix products, rotations and occupation kernels. Pass conforming
//! matrices in column-major storage. Optional INTENT(OUT) arrays become
//! undefined on entry, including a product lacking its eigenvalue weights.
#![allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::too_many_arguments,
    reason = "Preserve Wannier90 constants, coefficients and interfaces"
)]

use crate::blas::matrix::MatrixError;
use crate::blas::{VectorError, ZDOTC, ZDOTU, ZGEMM};
use crate::diagnostics::wrap_errors;
use crate::fortran::{ArrayError, Complex64, extent, workspace};
use crate::precision::{real_complex_product, square};
use crate::smearing::{occupation, w0gauss};
use crate::w90_matrix::{Matrix, dimension, utility_matmul_diag};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShapeMismatch {
    pub expected: [usize; 2],
    pub actual: [usize; 2],
}

wrap_errors! {
    #[derive(Clone, Debug, Eq, PartialEq)]
    pub enum OperationError {
        Array(ArrayError),
        Matrix(MatrixError),
        Vector(VectorError),
        Shape(ShapeMismatch),
        Io(&'static str),
    }
}

impl std::fmt::Display for OperationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(text) => f.write_str(text),
            _ => write!(f, "Wannier90 utility: {self:?}"),
        }
    }
}
impl std::error::Error for OperationError {}

pub(crate) fn square_matrices(matrices: &[&Matrix], dim: i32) -> Result<(), OperationError> {
    let expected = [extent(dim); 2];
    for matrix in matrices {
        let actual = matrix.shape();
        if actual != expected {
            return Err(ShapeMismatch { expected, actual }.into());
        }
    }
    Ok(())
}

pub fn utility_zgemm(
    c: &mut Matrix,
    a: &Matrix,
    transa: u8,
    b: &Matrix,
    transb: u8,
    n: i32,
) -> Result<(), OperationError> {
    c.undefine();
    square_matrices(&[a, b, c], n)?;
    utility_zgemm_new(a, b, c, Some(transa), Some(transb))
}

/// The original SIZE branch tests uppercase N exactly, before BLAS
/// applies its own case-insensitive flag checks.
pub fn utility_zgemm_new(
    a: &Matrix,
    b: &Matrix,
    c: &mut Matrix,
    transa_opt: Option<u8>,
    transb_opt: Option<u8>,
) -> Result<(), OperationError> {
    c.undefine();
    let transa = transa_opt.unwrap_or(b'N');
    let transb = transb_opt.unwrap_or(b'N');
    let m = dimension(c.shape()[0])?;
    let n = dimension(c.shape()[1])?;
    let k = dimension(a.shape()[usize::from(transa == b'N')])?;
    let cmplx_1 = Complex64::from_real(1.0);
    let cmplx_0 = Complex64::default();
    let left = a.as_defined_slice()?;
    let right = b.as_defined_slice()?;
    let lda = dimension(a.shape()[0])?;
    let ldb = dimension(b.shape()[0])?;
    c.fill(cmplx_0);
    let out = c.defined_prefix_mut(c.len())?;
    if let Err(error) = ZGEMM(
        transa, transb, m, n, k, cmplx_1, left, lda, right, ldb, cmplx_0, out, m,
    ) {
        c.undefine();
        return Err(error.into());
    }
    Ok(())
}

/// Both products share B*C. The second inserts the diagonal weights
/// between A and B only after the unweighted product has been stored.
pub fn utility_zgemmm(
    a: &Matrix,
    transa: u8,
    b: &Matrix,
    transb: u8,
    c: &Matrix,
    transc: u8,
    mut prod1: Option<&mut Matrix>,
    eigval: Option<&[f64]>,
    mut prod2: Option<&mut Matrix>,
) -> Result<(), OperationError> {
    for product in [prod1.as_deref_mut(), prod2.as_deref_mut()]
        .into_iter()
        .flatten()
    {
        product.undefine();
    }
    let nb = b.shape()[usize::from(transb != b'N')];
    let mc = c.shape()[usize::from(transc == b'N')];
    let mut tmp = Matrix::uninitialized([nb, mc], [1; 2])?;
    utility_zgemm_new(b, c, &mut tmp, Some(transb), Some(transc))?;
    if let Some(prod1) = prod1 {
        utility_zgemm_new(a, &tmp, prod1, Some(transa), Some(b'N'))?;
    }
    if let (Some(prod2), Some(eigval)) = (prod2, eigval) {
        if eigval.len() < nb {
            return Err(ArrayError::LengthMismatch {
                expected: nb,
                actual: eigval.len(),
            }
            .into());
        }
        let values = tmp.defined_prefix_mut(tmp.len())?;
        for j in 0..mc {
            for i in 0..nb {
                let value = &mut values[i + j * nb];
                *value = real_complex_product(eigval[i], *value);
            }
        }
        utility_zgemm_new(a, &tmp, prod2, Some(transa), Some(b'N'))?;
    }
    Ok(())
}

// Intrinsic MATMUL uses dot products without the additional unit-alpha
// multiplications of ZGEMM. Preserve the nested products of utility_rotate.
pub(crate) fn matmul(
    a: &Matrix,
    b: &Matrix,
    dim: i32,
    adjoint: bool,
) -> Result<Matrix, OperationError> {
    let left = a.as_defined_slice()?;
    let right = b.as_defined_slice()?;
    let n = extent(dim);
    let rows = a.shape()[0];
    if a.shape()[1] != n || b.shape() != [n, n] || (adjoint && rows != n) {
        return Err(OperationError::Io("invalid complex matrix product"));
    }
    let lda = dimension(rows)?;
    let mut result = workspace(a.len(), ArrayError::AllocationFailure)?;
    for j in 0..n {
        let column = &right[j * n..];
        for i in 0..rows {
            result[i + j * rows] = if adjoint {
                ZDOTC(dim, &left[i * n..], 1, column, 1)?
            } else {
                ZDOTU(dim, &left[i..], lda, column, 1)?
            };
        }
    }
    Ok(Matrix::from_vec([rows, n], [1; 2], result)?)
}

pub fn utility_rotate(mat: &Matrix, rot: &Matrix, dim: i32) -> Result<Matrix, OperationError> {
    square_matrices(&[mat, rot], dim)?;
    let tmp = matmul(rot, mat, dim, true)?;
    matmul(&tmp, rot, dim, false)
}

#[allow(non_snake_case, reason = "Retain the explicit Wannier90 dimension N")]
pub fn utility_rotate_new(
    mat: &mut Matrix,
    rot: &Matrix,
    N: i32,
    reverse: Option<bool>,
) -> Result<(), OperationError> {
    square_matrices(&[mat, rot], N)?;
    let rev = reverse.unwrap_or(false);
    let mut tmp = Matrix::uninitialized(mat.shape(), [1; 2])?;
    if rev {
        utility_zgemm_new(rot, mat, &mut tmp, Some(b'N'), Some(b'C'))?;
        utility_zgemm_new(rot, &tmp, mat, Some(b'N'), Some(b'C'))
    } else {
        utility_zgemm_new(mat, rot, &mut tmp, Some(b'C'), Some(b'N'))?;
        utility_zgemm_new(&tmp, rot, mat, Some(b'C'), Some(b'N'))
    }
}

pub fn utility_rotate_diag(
    mat: &Matrix,
    rot: &Matrix,
    dim: i32,
) -> Result<Vec<Complex64>, OperationError> {
    square_matrices(&[mat, rot], dim)?;
    let mut tmp = Matrix::uninitialized(mat.shape(), [1; 2])?;
    utility_zgemm_new(rot, mat, &mut tmp, Some(b'C'), Some(b'N'))?;
    Ok(utility_matmul_diag(&tmp, rot, dim)?)
}

/// Wannier90 starts the Hermite recurrence with its own Gaussian CDF.
pub fn utility_wgauss(x: f64, n: i32) -> f64 {
    occupation(x, n, qe_erf, |x| gauss_freq(x * 2.0_f64.sqrt()))
}

const ORDER_ERROR: &str = "utility_w0gauss higher order smearing is untested and unstable";

pub fn utility_w0gauss(x: f64, n: i32) -> Result<f64, OperationError> {
    // The binary64 value of 1/sqrt(pi) agrees with QE's sqrtpm1.
    w0gauss(x, n).map_err(|_| OperationError::Io(ORDER_ERROR))
}

pub fn utility_w0gauss_vec(x: &[f64], n: i32) -> Result<Vec<f64>, OperationError> {
    let mut res = workspace(x.len(), ArrayError::AllocationFailure)?;
    match n {
        -99 => {
            return Err(OperationError::Io(
                "utility_w0gauss_vec not implemented for n == 99",
            ));
        }
        -1 => {
            return Err(OperationError::Io(
                "utility_w0gauss_vec not implemented for n == -1",
            ));
        }
        0..=10 => {}
        _ => return Err(OperationError::Io(ORDER_ERROR)),
    }
    for (&value, result) in x.iter().zip(&mut res) {
        *result = utility_w0gauss(value, 0)?;
    }
    if n == 0 {
        Ok(res)
    } else {
        Err(OperationError::Io(
            "utility_w0gauss_vec not implemented for n >0 ",
        ))
    }
}

fn polynomial(x: f64, coefficients: &[f64]) -> f64 {
    let (&last, lower) = coefficients
        .split_last()
        .expect("nonempty Wannier90 polynomial");
    lower.iter().rev().fold(last, |value, &a| a + x * value)
}

fn qe_erf(x: f64) -> f64 {
    let p1 = [
        2.426679552305318E2,
        2.197926161829415E1,
        6.996383488619136,
        -3.560984370181538E-2,
    ];
    let q1 = [
        2.150588758698612E2,
        9.116490540451490E1,
        1.508279763040779E1,
        1.000000000000000,
    ];
    if x.abs() > 6.0 {
        1.0_f64.copysign(x)
    } else if x.abs() <= 0.47 {
        let x2 = square(x);
        x * polynomial(x2, &p1) / polynomial(x2, &q1)
    } else {
        1.0 - qe_erfc(x)
    }
}

fn qe_erfc(x: f64) -> f64 {
    let p2 = [
        3.004592610201616E2,
        4.519189537118719E2,
        3.393208167343437E2,
        1.529892850469404E2,
        4.316222722205674E1,
        7.211758250883094,
        5.641955174789740E-1,
        -1.368648573827167E-7,
    ];
    let q2 = [
        3.004592609569833E2,
        7.909509253278980E2,
        9.313540948506096E2,
        6.389802644656312E2,
        2.775854447439876E2,
        7.700015293522947E1,
        1.278272731962942E1,
        1.000000000000000,
    ];
    let p3 = [
        -2.996107077035422E-3,
        -4.947309106232507E-2,
        -2.269565935396869E-1,
        -2.786613086096478E-1,
        -2.231924597341847E-2,
    ];
    let q3 = [
        1.062092305284679E-2,
        1.913089261078298E-1,
        1.051675107067932,
        1.987332018171353,
        1.000000000000000,
    ];
    let pim1 = 0.56418958354775629;
    let ax = x.abs();
    // Unordered arguments would make the two original fallback branches
    // call each other indefinitely. Return NaN outside the finite domain.
    let qe_erfc = if ax.is_nan() {
        ax
    } else if ax > 26.0 {
        0.0
    } else if ax > 4.0 {
        let x2 = square(x);
        let xm2 = square(1.0 / ax);
        (1.0 / ax) * (-x2).exp() * (pim1 + xm2 * polynomial(xm2, &p3) / polynomial(xm2, &q3))
    } else if ax > 0.47 {
        let x2 = square(x);
        (-x2).exp() * polynomial(ax, &p2) / polynomial(ax, &q2)
    } else {
        1.0 - qe_erf(ax)
    };
    if x < 0.0 { 2.0 - qe_erfc } else { qe_erfc }
}

fn gauss_freq(x: f64) -> f64 {
    let c = 0.7071067811865475;
    0.5 * qe_erfc(-x * c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn real_matrix(data: [f64; 4]) -> Matrix {
        Matrix::from_vec([2; 2], [0, -1], data.map(Complex64::from_real).to_vec()).unwrap()
    }

    #[test]
    fn weighted_product_uses_the_inner_dimension_and_preserves_absence() {
        let a = real_matrix([1.0, 3.0, 2.0, 4.0]);
        let unit = real_matrix([1.0, 0.0, 0.0, 1.0]);
        let mut prod2 = a.clone();
        for eigval in [Some([2.0, 0.0]), None] {
            utility_zgemmm(
                &a,
                b'N',
                &unit,
                b'N',
                &unit,
                b'N',
                None,
                eigval.as_ref().map(|v| v.as_slice()),
                Some(&mut prod2),
            )
            .unwrap();
            if eigval.is_some() {
                assert_eq!(prod2, real_matrix([2.0, 6.0, 0.0, 0.0]));
            } else {
                assert!(prod2.defined().iter().all(|flag| !flag));
            }
        }
    }

    #[test]
    fn rotation_direction_changes_the_sign_of_off_diagonal_phases() {
        let mat = real_matrix([1.0, 3.0, 2.0, 4.0]);
        let mut rot = real_matrix([1.0, 0.0, 0.0, 0.0]);
        rot.set_linear(3, Complex64 { re: 0.0, im: 1.0 }).unwrap();
        let product = utility_rotate(&mat, &rot, 2).unwrap();
        let mut result = mat.clone();
        utility_rotate_new(&mut result, &rot, 2, None).unwrap();
        assert_eq!(product.data(), result.data());
        assert_eq!(result.data()[1].im, -3.0);
        assert_eq!(result.data()[2].im, 2.0);
        utility_rotate_new(&mut result, &rot, 2, Some(true)).unwrap();
        assert_eq!(result, mat);
        assert_eq!(
            utility_rotate_diag(&mat, &rot, 2).unwrap(),
            [mat.data()[0], mat.data()[3]]
        );
    }

    #[test]
    fn wannier90_gaussian_tail_and_unsupported_orders() {
        assert_eq!(crate::constants::sqrtpm1, 1.0 / crate::constants::pi.sqrt());
        assert!(utility_wgauss(-15.0, 0) > 0.0);
        assert_eq!(utility_wgauss(-27.0, 0), 0.0);
        assert!(utility_wgauss(f64::NAN, 0).is_nan());
        assert_eq!(
            utility_w0gauss(0.0, 11),
            Err(OperationError::Io(ORDER_ERROR))
        );
        for order in [-99, -1, 1, 11] {
            assert!(utility_w0gauss_vec(&[], order).is_err());
        }
        assert_eq!(utility_w0gauss_vec(&[], 0), Ok(Vec::new()));
    }
}
