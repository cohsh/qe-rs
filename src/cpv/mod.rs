//! Selected Car-Parrinello kernels for serial CPU calculations.
pub mod cp_electronic_mass;
pub mod electrons_nose;
mod entropy;
pub mod phasefactor;
pub mod wave_base;
pub use entropy::{entropy, entropy_s};
