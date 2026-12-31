//! QE crystallographic cell generation and conversion, with vector-major arrays.

#![allow(
    non_upper_case_globals,
    reason = "Retain original QE constant spellings"
)]

mod bravais;
pub mod cell2ibrav;
mod conversions;
mod generation;
pub mod ibrav2cell;
pub mod pwi2xsf;
mod volume;
mod wrappers;
pub(crate) mod ws;

pub use bravais::at2ibrav;
pub use conversions::{abc2celldm, at2celldm, celldm2abc};
pub use generation::{LatgenOutput, latgen_lib};
pub use volume::{VolumeOutput, volume};
pub(crate) use wrappers::write_info;
pub use wrappers::{CellOutputEvent, RemakeOutput, latgen, remake_cell};

/// Three Cartesian components in QE source order, without contraction.
pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// One component of a fractional vector in a vector-major direct lattice.
pub(crate) fn cartesian_component(real_lat: &[[f64; 3]; 3], frac: &[f64; 3], i: usize) -> f64 {
    dot(real_lat.map(|a| a[i]), *frac)
}

/// One cyclic cofactor. Wannier90 forms the second product in reverse order
/// when building reciprocal vectors, but not when expanding a determinant.
pub(crate) fn cross_component(
    a: [f64; 3],
    b: [f64; 3],
    j: usize,
    k: usize,
    reverse_second_product: bool,
) -> f64 {
    let first = a[j] * b[k];
    let second = if reverse_second_product {
        b[j] * a[k]
    } else {
        a[k] * b[j]
    };
    first - second
}

pub(crate) fn cross_row(a: [f64; 3], b: [f64; 3], reverse_second_product: bool) -> [f64; 3] {
    std::array::from_fn(|i| cross_component(a, b, (i + 1) % 3, (i + 2) % 3, reverse_second_product))
}

/// Matrix product with each outer index selecting a Fortran column.
pub(crate) fn matmul(left: [[f64; 3]; 3], right: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    right.map(|column| std::array::from_fn(|i| cartesian_component(&left, &column, i)))
}

/// Transpose a three-column lattice, rotation or metric.
pub fn transpose<T: Copy>(m: [[T; 3]; 3]) -> [[T; 3]; 3] {
    std::array::from_fn(|j| m.map(|col| col[j]))
}
