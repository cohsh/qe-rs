//! Incomplete Rust port of Quantum ESPRESSO 7.6.
//!
//! Includes a serial norm-conserving diagnostic and the phonon free-energy utility.

#![forbid(unsafe_code)]

pub mod atomic;
pub mod basic_algebra_routines;
pub mod blas;
pub mod cell;
pub mod clib_wrappers;
pub mod constants;
pub mod cpv;
pub mod dense;
pub mod diagnostics;
pub mod dosg;
#[doc(alias = "Electron-Phonon Wannier")]
pub mod epw;
pub mod fortran;
pub mod fouriermod;
pub mod lapack;
pub mod lattice;
pub mod math;
pub mod md5;
pub mod neb;
#[doc(alias = "PHonon")]
pub mod ph;
mod precision;
#[doc(alias = "PWscf")]
pub mod pw;
pub mod smearing;
pub mod sort;
pub mod sumpdos;
pub mod tools;
#[doc(alias = "Unified Pseudopotential Format")]
pub mod upf;
pub mod w90_boltzwann;
pub mod w90_dos;
pub mod w90_get_oper;
pub mod w90_hamiltonian;
pub mod w90_kmesh;
#[doc(alias = "Wannier90")]
pub mod w90_matrix;
pub mod w90_operations;
pub mod w90_postw90_common;
pub mod w90_spin;
pub mod w90_utility;
pub mod w90_wan_ham;
pub mod w90_wannierise;
pub mod w90_ws_distance;
pub mod xc;
