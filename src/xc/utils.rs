// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) Quantum ESPRESSO group. See License.
//! `XClib/xclib_utils_and_para.f90`, no-MPI branch only.
//! These dummy communicator constants are the original serial declarations;
//! they do not implement MPI or enable the source's MPI_ABORT branch.
#![allow(
    non_upper_case_globals,
    reason = "Preserve exact QE declaration spelling, including unused source constants"
)]

use crate::fortran::FChar;
pub use crate::fortran::serial::{MPI_COMM_NULL, MPI_COMM_SELF, MPI_COMM_WORLD, stdout};

/// Rust-owned context for original MODULE globals, not a source derived type.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct XclibUtils {
    pub nowarning: bool,
    pub error_msg: [FChar<35>; 5],
}

impl Default for XclibUtils {
    fn default() -> Self {
        Self {
            nowarning: false,
            error_msg: [
                FChar::from("Bad args. in EXPINT function       "),
                FChar::from("Series failed in EXPINT function   "),
                FChar::from("wgga_analy_erfc: not coded Wcx part"),
                FChar::from("Sorting GGA-AHs failed             "),
                FChar::from("Sorting vdW-DF-AHs failed          "),
            ],
        }
    }
}
