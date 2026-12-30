//! Selected Car-Parrinello kernels for serial CPU calculations.
pub mod cp_electronic_mass;
pub mod electrons_nose;
mod entropy;
pub mod phasefactor;
pub mod wave_base;
pub use entropy::{entropy, entropy_s};
pub mod berryion;
pub mod cell_base;
pub mod cell_nose;
pub mod fft_smallbox_type;
pub mod ions_base;
pub mod ions_nose;
pub mod ions_positions;
pub mod small_box;
pub mod smallbox_grid_dim;
pub mod smallbox_lib;
