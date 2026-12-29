//! QE 7.6 `FFTXlib/src/fft_param.f90`, serial GNU Fortran configuration.
//! Copyright (C) Quantum ESPRESSO group. GPL-2.0-or-later.
//!
//! The communicator constants are the original non-MPI branch. Real MPI
//! handles and the MPI module/include alternatives remain unimplemented.

#![allow(non_upper_case_globals, reason = "Preserve QE parameter spellings")]

pub use crate::constants::eps8;
pub use crate::fortran::serial::{MPI_COMM_NULL, MPI_COMM_SELF, MPI_COMM_WORLD, stderr, stdout};

pub const ndims: i32 = 20;
pub const nfftx: i32 = 16385;
/// GNU selected_real_kind(14,200). REAL(DP) computation uses Rust f64.
pub const DP: i32 = 8;
