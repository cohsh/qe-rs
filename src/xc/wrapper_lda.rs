// Derived from QE 7.6 XClib/xc_wrapper_lda_lsda.f90, pinned commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2020 Quantum ESPRESSO group.
// GNU General Public License; see License and the reference distribution.

//! Both native CPU/no-Libxc LDA/LSDA wrapper entry points.
//!
//! Inputs use Fortran column-major `(n, srd)` storage. Spin columns contain
//! total density and signed magnetization (`srd=2`), or total density and
//! the three magnetization components (`srd=4`), in electrons/bohr³. Spin
//! potentials remain two up/down columns in Hartree. Energies are
//! Hartree/electron; this wrapper introduces no factor of two.
//!
//! The source leaves some declared OUT columns unassigned. They retain their
//! initial Rust bytes and have false definition masks. This retention is a
//! Rust safety property, not a numerical value assigned by the original.
//! The source also reads unassigned local zeta elements below its threshold.
//! Rust initializes those elements to +0 and records every affected index;
//! a containing call is not portable numerical evidence for the original.
//!
//! GPU arguments select the same CPU path here. Libxc implementations,
//! OpenACC data movement/execution, OpenMP and MPI remain separate work.

#![allow(
    clippy::too_many_arguments,
    reason = "Retain both original wrapper signatures and independent OUT arrays"
)]

use super::dft_setting_params::DftSettingParams;
use super::error::{XclibStop, xclib_error};
use super::qe_drivers_lda_lsda::{XcDriverError, xc_lda, xc_lsda};
use std::error::Error;
use std::fmt;

/// Source assignment boundaries, without allocating a boolean per OUT word.
///
/// A true element mask describes assignment by the source path. Callers must
/// separately inspect [`Self::source_execution_is_defined`]: any unassigned
/// source-local zeta read excludes the entire original call from portable
/// numerical comparisons. IEEE observations need their own classification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct XcOutputDefinition {
    pub native_evaluated: bool,
    pub assigned_potential_columns: usize,
    pub source_unassigned_zeta_indices: Vec<usize>,
    pub safe_zeta_zero_extension: bool,
    n: usize,
    potential_extent: usize,
}

impl XcOutputDefinition {
    /// Declared extent of each energy OUT array, excluding caller tails.
    pub fn energy_extent(&self) -> usize {
        self.n
    }

    /// Full declared potential extent, including source-unassigned columns.
    pub fn potential_extent(&self) -> usize {
        self.potential_extent
    }

    /// Whether either energy OUT has a source assignment at this flat index.
    pub fn energy_is_defined(&self, index: usize) -> bool {
        self.native_evaluated && index < self.n
    }

    /// Whether either potential OUT has an assignment at this flat offset.
    ///
    /// Offsets use Fortran column-major storage; true caller tails and any
    /// unassigned declared columns return false. Empty arrays have no true
    /// mask elements, even if the selected native potential arity is two.
    pub fn potential_is_defined(&self, offset: usize) -> bool {
        self.native_evaluated
            && self.n != 0
            && offset < self.potential_extent
            && offset / self.n < self.assigned_potential_columns
    }

    /// Whether this path avoids the source's unassigned local-zeta read.
    ///
    /// This does not claim that all declared OUT is assigned, that arithmetic
    /// is finite, or that any complete QE calculation has been validated.
    pub fn source_execution_is_defined(&self) -> bool {
        !self.safe_zeta_zero_extension
    }
}

/// Original STOP requests and explicit Rust shape/allocation safety errors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum XcWrapperError {
    TooShort {
        argument: &'static str,
        required: usize,
        actual: usize,
    },
    ExtentOverflow {
        argument: &'static str,
        rows: usize,
        columns: usize,
    },
    /// Source association safety boundary, not an original diagnostic.
    ///
    /// For `srd=1`, the empty scalar-column section is untested in the
    /// original; this Rust boundary does not assert an original error.
    NativePotentialDimension {
        minimum: usize,
        actual: i32,
    },
    Allocation {
        buffer: &'static str,
        elements: usize,
    },
    Stop(XclibStop),
    Driver(XcDriverError),
}

impl fmt::Display for XcWrapperError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort {
                argument,
                required,
                actual,
            } => write!(
                f,
                "Rust wrapper shape error: {argument} requires {required} elements, got {actual}"
            ),
            Self::ExtentOverflow {
                argument,
                rows,
                columns,
            } => write!(
                f,
                "Rust wrapper extent overflow for {argument}: {rows} rows times {columns} columns"
            ),
            Self::NativePotentialDimension { minimum, actual } => write!(
                f,
                "Rust wrapper association safety error: native potentials require {minimum} columns, got {actual}"
            ),
            Self::Allocation { buffer, elements } => write!(
                f,
                "Rust wrapper allocation failed for {buffer}: {elements} elements"
            ),
            Self::Stop(stop) => stop.fmt(f),
            Self::Driver(error) => error.fmt(f),
        }
    }
}

impl Error for XcWrapperError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Stop(stop) => Some(stop),
            Self::Driver(error) => Some(error),
            _ => None,
        }
    }
}

impl From<XclibStop> for XcWrapperError {
    fn from(stop: XclibStop) -> Self {
        Self::Stop(stop)
    }
}

impl From<XcDriverError> for XcWrapperError {
    fn from(error: XcDriverError) -> Self {
        Self::Driver(error)
    }
}

fn extent(argument: &'static str, rows: usize, columns: usize) -> Result<usize, XcWrapperError> {
    rows.checked_mul(columns)
        .ok_or(XcWrapperError::ExtentOverflow {
            argument,
            rows,
            columns,
        })
}

fn check_length(
    argument: &'static str,
    required: usize,
    actual: usize,
) -> Result<(), XcWrapperError> {
    if actual < required {
        return Err(XcWrapperError::TooShort {
            argument,
            required,
            actual,
        });
    }
    Ok(())
}

/// Original optional-argument wrapper, native CPU/no-Libxc configuration.
pub fn xc(
    params: &mut DftSettingParams,
    length: i32,
    srd: i32,
    svd: i32,
    rho_in: &[f64],
    ex_out: &mut [f64],
    ec_out: &mut [f64],
    vx_out: &mut [f64],
    vc_out: &mut [f64],
    gpu_args_: Option<bool>,
) -> Result<XcOutputDefinition, XcWrapperError> {
    // Both original branches call xc_ once; their data directives have no
    // effect in this CPU configuration, including when the option is true.
    let _ = gpu_args_;
    xc_(
        params, length, srd, svd, rho_in, ex_out, ec_out, vx_out, vc_out,
    )
}

/// Direct native CPU/no-Libxc wrapper in original dummy-argument order.
///
/// All full declared dummy extents are checked before settings are read,
/// outputs are modified or local arrays are allocated. Source dispatch and
/// STOP checks then precede additional native association safety checks.
pub fn xc_(
    params: &mut DftSettingParams,
    length: i32,
    srd: i32,
    svd: i32,
    rho_in: &[f64],
    ex_out: &mut [f64],
    ec_out: &mut [f64],
    vx_out: &mut [f64],
    vc_out: &mut [f64],
) -> Result<XcOutputDefinition, XcWrapperError> {
    let n = length.max(0) as usize;
    let rho_extent = extent("rho_in", n, srd.max(0) as usize)?;
    check_length("rho_in", rho_extent, rho_in.len())?;
    check_length("ex_out", n, ex_out.len())?;
    check_length("ec_out", n, ec_out.len())?;
    let potential_extent = extent("vx_out", n, svd.max(0) as usize)?;
    check_length("vx_out", potential_extent, vx_out.len())?;
    check_length("vc_out", potential_extent, vc_out.len())?;

    let mut definition = XcOutputDefinition {
        native_evaluated: false,
        assigned_potential_columns: 0,
        source_unassigned_zeta_indices: Vec::new(),
        safe_zeta_zero_extension: false,
        n,
        potential_extent,
    };
    let is_libxc1 = params.is_libxc[0];
    let is_libxc2 = params.is_libxc[1];
    if is_libxc1 && is_libxc2 {
        return Ok(definition);
    }

    match srd {
        1 => {
            if ((params.iexch == 8 && !is_libxc1) || (params.icorr == 10 && !is_libxc2))
                && !params.finite_size_cell_volume_set
            {
                xclib_error(
                    b"XC",
                    b"finite size corrected exchange used w/o initialization",
                    1,
                )?;
            }
            if svd < 1 {
                return Err(XcWrapperError::NativePotentialDimension {
                    minimum: 1,
                    actual: svd,
                });
            }
            xc_lda(
                params,
                length,
                &rho_in[..n],
                &mut ex_out[..n],
                &mut ec_out[..n],
                &mut vx_out[..n],
                &mut vc_out[..n],
            )?;
            definition.assigned_potential_columns = 1;
        }
        2 | 4 => {
            // For empty whole arrays, explicit-shape sequence association
            // requires zero elements regardless of the source svd extent.
            if n != 0 && svd < 2 {
                return Err(XcWrapperError::NativePotentialDimension {
                    minimum: 2,
                    actual: svd,
                });
            }
            let mut zeta = Vec::new();
            zeta.try_reserve_exact(n)
                .map_err(|_| XcWrapperError::Allocation {
                    buffer: "zeta",
                    elements: n,
                })?;
            zeta.resize(n, 0.0);
            for ir in 0..n {
                let arho_ir = rho_in[ir].abs();
                if arho_ir > params.rho_threshold_lda {
                    zeta[ir] = if srd == 2 {
                        rho_in[n + ir] / arho_ir
                    } else {
                        let mx = rho_in[n + ir];
                        let my = rho_in[2 * n + ir];
                        let mz = rho_in[3 * n + ir];
                        ((mx * mx + my * my) + mz * mz).sqrt() / arho_ir
                    };
                } else {
                    let holes = &mut definition.source_unassigned_zeta_indices;
                    holes
                        .try_reserve(1)
                        .map_err(|_| XcWrapperError::Allocation {
                            buffer: "source_unassigned_zeta_indices",
                            elements: holes.len() + 1,
                        })?;
                    holes.push(ir);
                }
            }
            xc_lsda(
                params,
                length,
                &rho_in[..n],
                &zeta,
                &mut ex_out[..n],
                &mut ec_out[..n],
                &mut vx_out[..potential_extent],
                &mut vc_out[..potential_extent],
            )?;
            definition.assigned_potential_columns = 2;
            definition.safe_zeta_zero_extension =
                !definition.source_unassigned_zeta_indices.is_empty();
        }
        _ => {
            xclib_error(b"xc_LDA", b"Wrong ns input", 2)?;
        }
    }
    definition.native_evaluated = true;
    Ok(definition)
}
