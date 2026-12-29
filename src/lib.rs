//! Incomplete Rust port of Quantum ESPRESSO 7.6.
//!
//! This crate does not yet implement a QE executable or a DFT calculation.

#![forbid(unsafe_code)]

pub mod blas;
pub mod cell;
pub mod clib_wrappers;
pub mod constants;
pub mod dense;
pub mod diagnostics;
pub mod fortran;
pub mod lapack;
pub mod lattice;
pub mod math;
pub mod md5;
pub mod pw;
pub mod sort;
pub mod upf;
pub mod xc;
