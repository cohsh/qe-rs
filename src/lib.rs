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
#[doc(alias = "Electron-Phonon Wannier")]
pub mod epw;
pub mod fortran;
pub mod lapack;
pub mod lattice;
pub mod math;
pub mod md5;
#[doc(alias = "PHonon")]
pub mod ph;
mod precision;
pub mod pw;
pub mod smearing;
pub mod sort;
pub mod upf;
#[doc(alias = "Wannier90")]
pub mod w90_matrix;
pub mod w90_operations;
pub mod w90_utility;
pub mod xc;
