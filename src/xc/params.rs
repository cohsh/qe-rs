// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2020 Quantum ESPRESSO group. See License.
//! QE 7.6 `XClib/dft_setting_params.f90`, no-Libxc declarations only.
//! The conditional Libxc types/storage are not implemented in this branch.
#![allow(
    non_upper_case_globals,
    reason = "Preserve exact QE declaration spelling, including unused source constants"
)]

use crate::fortran::FChar;

pub const notset: i32 = -1;
pub const max_flags: usize = 29;

/// Rust-owned context for the original MODULE globals; no source derived type.
/// Public SAVE state. None denotes a scalar with no source-defined value;
/// declaration initialization and the partial reset routine are distinct.
#[derive(Clone, Debug, PartialEq)]
pub struct DftSettingParams {
    pub dft: FChar<32>,
    pub is_libxc: [bool; 6],
    pub libxc_initialized: [bool; 6],
    pub exx_started: bool,
    pub exx_fraction: f64,
    pub iexch: i32,
    pub icorr: i32,
    pub finite_size_cell_volume: f64,
    pub rho_threshold_lda: f64,
    pub igcx: i32,
    pub igcc: i32,
    pub rho_threshold_gga: f64,
    pub grho_threshold_gga: f64,
    pub screening_parameter: Option<f64>,
    pub gau_parameter: Option<f64>,
    pub imeta: i32,
    pub imetac: i32,
    pub rho_threshold_mgga: f64,
    pub grho2_threshold_mgga: f64,
    pub tau_threshold_mgga: f64,
    pub islda: bool,
    pub isgradient: bool,
    pub has_finite_size_correction: bool,
    pub finite_size_cell_volume_set: bool,
    pub ismeta: bool,
    pub ishybrid: bool,
    pub exx_term: i32,
    pub discard_input_dft: bool,
    pub beeftype: i32,
    pub beefvdw: i32,
}

impl Default for DftSettingParams {
    fn default() -> Self {
        Self {
            dft: FChar::from("not set"),
            is_libxc: [false; 6],
            libxc_initialized: [false; 6],
            exx_started: false,
            exx_fraction: 0.0,
            iexch: notset,
            icorr: notset,
            finite_size_cell_volume: -1.0,
            rho_threshold_lda: 1e-10,
            igcx: notset,
            igcc: notset,
            rho_threshold_gga: 1e-6,
            grho_threshold_gga: 1e-10,
            screening_parameter: None,
            gau_parameter: None,
            imeta: notset,
            imetac: notset,
            rho_threshold_mgga: 1e-12,
            grho2_threshold_mgga: 1e-24,
            tau_threshold_mgga: 1e-12,
            islda: false,
            isgradient: false,
            has_finite_size_correction: false,
            finite_size_cell_volume_set: false,
            ismeta: false,
            ishybrid: false,
            exx_term: 0,
            discard_input_dft: false,
            beeftype: -1,
            beefvdw: 0,
        }
    }
}
