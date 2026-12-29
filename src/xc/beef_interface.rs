// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2004-2013 Quantum ESPRESSO group
//! QE 7.6 Fortran MODULE beef_interface,
//! XClib/xc_beef_interface.f90 at fixed commit
//! 9f93ddec427d2b9a45bb72d828c6d324f62fcabd. See the distribution License.
//!
//! Canonical Rust namespace `beef_interface`. The eight original C BIND
//! declarations are adapters to existing Rust bodies, not new numerical
//! algorithms or a Fortran/C ABI implementation.
//!
//! The represented kind profile is default INTEGER=C_INT=i32 and
//! REAL(C_DOUBLE)=kind_l.DP=f64. No other default-kind configuration, compiler
//! argument association, descriptor/temporary handling, OpenACC/OpenMP/MPI or
//! upper caller integration is established here. Shared Cells preserve aliases
//! at this additional Rust boundary; that wider safe calling domain is not
//! proof that the same aliases are standard-conforming Fortran actual arguments.
//!
//! Enabled ensemble uses contiguous shared Cell spans for original assumed-size
//! (*) arguments. Disabled ensemble represents assumed-shape (:) arguments by
//! spans but never inspects them. General Fortran descriptors/noncontiguous
//! association remain pending. No original unit or numeric conversion is added.

#![forbid(unsafe_code)]
#![allow(
    non_snake_case,
    unused_variables,
    reason = "Preserve original Fortran procedure, argument, result and local spelling"
)]
#![allow(
    clippy::needless_bool_assign,
    clippy::needless_late_init,
    clippy::single_match,
    clippy::too_many_arguments,
    reason = "Keep original argument order and explicit result assignment branches"
)]

use std::cell::Cell;
use std::io::Write;

use super::beefleg::BeefNormrandDrawOrder;
use super::beefun::{self, BeefRngSafetyError, BeefSafetyError, BeefState};
use super::error::{XclibStop, xclib_error};
use super::glibc_random::GlibcRandomHost;

/// Additional Rust selection of the two source CPP surfaces, not an original
/// Fortran enum/build option. Callers select their build profile explicitly.
pub enum BeefInterfaceConfiguration<'a> {
    /// Borrow the existing linked BEEF settings and the one caller-shared host
    /// stream. Never construct/reset a private provider per wrapper or call.
    /// Draw order has no default: C normrand operand-role ordering is still a
    /// separate unqualified compiler/profile question.
    Enabled {
        state: &'a BeefState,
        host: &'a GlibcRandomHost,
        draw_order: BeefNormrandDrawOrder,
    },
    /// Original defined(__NOBEEF) surface, including its seven real no-ops.
    NoBeef,
}

/// Additional Rust owner for one original Fortran module/library image.
/// ionode_ is the initialized local's implicit SAVE storage, separate from
/// C beeforder/beeftype, Fortran dft_setting_params and the shared RNG host.
/// Keep this context alive across calls. It is not cloned, reset automatically,
/// recreated per thread/call, or synchronized as an OpenMP/MPI substitute.
pub struct BeefInterfaceContext<'a> {
    configuration: BeefInterfaceConfiguration<'a>,
    ionode_: Cell<i32>,
}

impl<'a> BeefInterfaceContext<'a> {
    /// Explicit construction represents a new original module instance, not a
    /// source routine that resets a preexisting module's SAVE state.
    pub fn new(configuration: BeefInterfaceConfiguration<'a>) -> Self {
        Self {
            configuration,
            ionode_: Cell::new(0),
        }
    }
}

/// Additional safe Rust boundary. Stop retains existing serial xclib_error's
/// exact formatted default-output diagnostic and STOP1 request. Callers must
/// propagate/terminate and route its stdout records, following the existing XC
/// error convention.
/// This does not implement the original MPI_ABORT branch or silently return a
/// normally completed LOGICAL from the disabled fatal function.
#[derive(Debug)]
pub enum BeefInterfaceError {
    Core(BeefSafetyError),
    Rng(BeefRngSafetyError),
    Stop(XclibStop),
    Null {
        routine: &'static str,
        argument: &'static str,
    },
    UnassignedResult {
        routine: &'static str,
    },
}

impl std::fmt::Display for BeefInterfaceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BEEF Fortran interface: {self:?}")
    }
}

impl std::error::Error for BeefInterfaceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Core(error) => Some(error),
            Self::Rng(error) => Some(error),
            Self::Stop(error) => Some(error),
            Self::Null { .. } | Self::UnassignedResult { .. } => None,
        }
    }
}

impl From<BeefSafetyError> for BeefInterfaceError {
    fn from(error: BeefSafetyError) -> Self {
        Self::Core(error)
    }
}

impl From<BeefRngSafetyError> for BeefInterfaceError {
    fn from(error: BeefRngSafetyError) -> Self {
        Self::Rng(error)
    }
}

fn interface_load<T: Copy>(
    routine: &'static str,
    argument: &'static str,
    pointer: Option<&Cell<T>>,
) -> Result<T, BeefInterfaceError> {
    pointer
        .map(Cell::get)
        .ok_or(BeefInterfaceError::Null { routine, argument })
}

/// Enabled declaration24..29 / disabled empty body104..111.
pub fn beefx(
    context: &BeefInterfaceContext<'_>,
    r: Option<&Cell<f64>>,
    g: Option<&Cell<f64>>,
    e: Option<&Cell<f64>>,
    dr: Option<&Cell<f64>>,
    dg: Option<&Cell<f64>>,
    addlda: Option<&Cell<i32>>,
) -> Result<(), BeefInterfaceError> {
    match &context.configuration {
        BeefInterfaceConfiguration::Enabled { state, .. } => {
            beefun::beefx_(state, r, g, e, dr, dg, addlda)?;
        }
        BeefInterfaceConfiguration::NoBeef => {}
    }
    Ok(())
}

/// Enabled declaration31..36 / disabled empty body113..120.
pub fn beeflocalcorr(
    context: &BeefInterfaceContext<'_>,
    r: Option<&Cell<f64>>,
    g: Option<&Cell<f64>>,
    e: Option<&Cell<f64>>,
    dr: Option<&Cell<f64>>,
    dg: Option<&Cell<f64>>,
    addlda: Option<&Cell<i32>>,
) -> Result<(), BeefInterfaceError> {
    match &context.configuration {
        BeefInterfaceConfiguration::Enabled { state, .. } => {
            beefun::beeflocalcorr_(state, r, g, e, dr, dg, addlda)?;
        }
        BeefInterfaceConfiguration::NoBeef => {}
    }
    Ok(())
}

/// Enabled declaration38..43 / disabled empty body122..128.
pub fn beeflocalcorrspin(
    context: &BeefInterfaceContext<'_>,
    r: Option<&Cell<f64>>,
    z: Option<&Cell<f64>>,
    g: Option<&Cell<f64>>,
    e: Option<&Cell<f64>>,
    drup: Option<&Cell<f64>>,
    drdown: Option<&Cell<f64>>,
    dg: Option<&Cell<f64>>,
    addlda: Option<&Cell<i32>>,
) -> Result<(), BeefInterfaceError> {
    match &context.configuration {
        BeefInterfaceConfiguration::Enabled { state, .. } => {
            beefun::beeflocalcorrspin_(state, r, z, g, e, drup, drdown, dg, addlda)?;
        }
        BeefInterfaceConfiguration::NoBeef => {}
    }
    Ok(())
}

/// Enabled declaration45..48 / disabled empty body130..138.
pub fn beefsetmode(
    context: &BeefInterfaceContext<'_>,
    mode: Option<&Cell<i32>>,
) -> Result<(), BeefInterfaceError> {
    match &context.configuration {
        BeefInterfaceConfiguration::Enabled { state, .. } => beefun::beefsetmode_(state, mode)?,
        BeefInterfaceConfiguration::NoBeef => {}
    }
    Ok(())
}

/// Enabled declaration50..53 / disabled empty body140..143.
pub fn beefrandinit(
    context: &BeefInterfaceContext<'_>,
    seed: Option<&Cell<i32>>,
) -> Result<(), BeefInterfaceError> {
    match &context.configuration {
        BeefInterfaceConfiguration::Enabled { host, .. } => {
            // Additional safe adaptation of the signed Fortran C_INT pointer
            // to the original C unsigned-int load. Preserve all32 bits once,
            // at the reached read, including negative/high-bit seeds. Original
            // core reads seed before touching host state, so this temporary
            // does not turn an original repeated/aliased read into a snapshot.
            let seed_bits = Cell::new(u32::from_ne_bytes(
                interface_load("beefrandinit", "seed", seed)?.to_ne_bytes(),
            ));
            beefun::beefrandinit_(host, Some(&seed_bits))?;
        }
        BeefInterfaceConfiguration::NoBeef => {}
    }
    Ok(())
}

/// Enabled declaration55..56 / disabled empty body145..147.
pub fn beefrandinitdef(context: &BeefInterfaceContext<'_>) -> Result<(), BeefInterfaceError> {
    match &context.configuration {
        BeefInterfaceConfiguration::Enabled { host, .. } => beefun::beefrandinitdef_(host),
        BeefInterfaceConfiguration::NoBeef => {}
    }
    Ok(())
}

/// Enabled declaration58..61 (*) / disabled empty body149..153 (:).
/// Pass shared spans straight to the canonical per-sample-alias implementation.
/// Do not pre-read elements/lengths or create an entry snapshot; the disabled
/// branch must not inspect even an unused span or advance/reset the provider.
pub fn beefensemble(
    context: &BeefInterfaceContext<'_>,
    beefxc: Option<&[Cell<f64>]>,
    ensemble: Option<&[Cell<f64>]>,
) -> Result<(), BeefInterfaceError> {
    match &context.configuration {
        BeefInterfaceConfiguration::Enabled {
            host, draw_order, ..
        } => beefun::beefensemble_(host, *draw_order, beefxc, ensemble)?,
        BeefInterfaceConfiguration::NoBeef => {}
    }
    Ok(())
}

/// Original PRIVATE enabled declaration63..68, C integer RESULT(r).
fn beef_set_type_interface<W: Write + ?Sized>(
    state: &BeefState,
    tbeef: Option<&Cell<i32>>,
    ionode: Option<&Cell<i32>>,
    stdout: &mut W,
) -> Result<i32, BeefInterfaceError> {
    let r = beefun::beef_set_type_(state, tbeef, ionode, stdout)?;
    Ok(r)
}

/// Enabled real Fortran body78..96 / disabled fatal function155..161.
/// C stdio write/flush failures keep the canonical original ignored-return
/// behavior; they are not converted into a new interface error or LOGICAL.
pub fn beef_set_type<W: Write + ?Sized>(
    context: &BeefInterfaceContext<'_>,
    tbeef: Option<&Cell<i32>>,
    ionode: Option<&Cell<bool>>,
    stdout: &mut W,
) -> Result<bool, BeefInterfaceError> {
    match &context.configuration {
        BeefInterfaceConfiguration::Enabled { state, .. } => {
            // The field backs the original implicit SAVE, while this binding
            // keeps the original local declaration spelling at its source use.
            let ionode_ = &context.ionode_;
            if interface_load("beef_set_type", "ionode", ionode)? {
                ionode_.set(1);
            }
            let r_ = beef_set_type_interface(state, tbeef, Some(ionode_), stdout)?;
            let r;
            if r_ != 0 {
                r = true;
            } else {
                r = false;
            }
            Ok(r)
        }
        BeefInterfaceConfiguration::NoBeef => {
            // No dummy or SAVE/C/provider state is read/changed here. The
            // original positive error never assigns a normal function result.
            match xclib_error(
                b"beef_set_type",
                b"no beef! support for BEEF not compiled",
                1,
            ) {
                Err(stop) => Err(BeefInterfaceError::Stop(stop)),
                Ok(()) => Err(BeefInterfaceError::UnassignedResult {
                    routine: "beef_set_type",
                }),
            }
        }
    }
}
