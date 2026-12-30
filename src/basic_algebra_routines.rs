//! QE 7.6 Modules/basic_algebra_routines.f90, Copyright (C) 2003-2025
//! Quantum ESPRESSO Foundation. GPL-2.0-or-later. Rust translation, 2026-12-30.

use crate::blas::{DDOT, DGEMV, DGER, DNRM2};
use crate::cell::cross_row;
use crate::lapack::aux_matrix::DLASET;
use crate::w90_matrix::dimension;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn dot_product_(vec1: &[f64], vec2: &[f64]) -> Result<f64> {
    Ok(DDOT(dimension(vec1.len())?, vec1, 1, vec2, 1)?)
}

pub fn external_product_(vec1: [f64; 3], vec2: [f64; 3]) -> [f64; 3] {
    cross_row(vec1, vec2, false)
}

pub fn norm(vec: &[f64]) -> Result<f64> {
    Ok(DNRM2(dimension(vec.len())?, vec, 1)?)
}

fn matvec(mat: &[f64], vec: &[f64], transpose: u8) -> Result<Vec<f64>> {
    let dim1 = dimension(vec.len())?;
    let mut aux = vec![0.; vec.len()];
    DGEMV(
        transpose, dim1, dim1, 1., mat, dim1, vec, 1, 0., &mut aux, 1,
    )?;
    Ok(aux)
}

pub fn matrix_times_vector(mat: &[f64], vec: &[f64]) -> Result<Vec<f64>> {
    matvec(mat, vec, b'N')
}

pub fn vector_times_matrix(vec: &[f64], mat: &[f64]) -> Result<Vec<f64>> {
    matvec(mat, vec, b'T')
}

pub fn matrix(vec1: &[f64], vec2: &[f64]) -> Result<Vec<f64>> {
    let (dim1, dim2) = (dimension(vec1.len())?, dimension(vec2.len())?);
    let mut matrix = vec![
        0.;
        vec1.len()
            .checked_mul(vec2.len())
            .ok_or("outer product size")?
    ];
    DGER(dim1, dim2, 1., vec1, 1, vec2, 1, &mut matrix, dim1)?;
    Ok(matrix)
}

pub fn identity(dim: usize) -> Result<Vec<f64>> {
    let n = dimension(dim)?;
    let mut identity = vec![0.; dim.checked_mul(dim).ok_or("identity size")?];
    DLASET(b'A', n, n, 0., 1., &mut identity, n.max(1))?;
    Ok(identity)
}
