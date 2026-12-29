//! QE crystallographic cell generation and conversion, with vector-major arrays.

#![allow(
    non_upper_case_globals,
    reason = "Retain original QE constant spellings"
)]

mod bravais;
mod conversions;
mod generation;
mod volume;
mod wrappers;

pub use bravais::at2ibrav;
pub use conversions::{abc2celldm, at2celldm, celldm2abc};
pub use generation::{LatgenOutput, latgen_lib};
pub use volume::{VolumeOutput, volume};
pub use wrappers::{CellOutputEvent, RemakeOutput, latgen, remake_cell};

/// Three Cartesian components in QE source order, without contraction.
pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// One component of a fractional vector in a vector-major direct lattice.
pub(crate) fn cartesian_component(real_lat: &[[f64; 3]; 3], frac: &[f64; 3], i: usize) -> f64 {
    dot(real_lat.map(|a| a[i]), *frac)
}
