// Derived from QE 7.6 Modules/latgen.f90, Copyright (C) 2001-2011 QE group.
// Rust translation 2026-10-23; GPL-2.0-or-later, see License.
//! Cell reconstruction and diagnostic events. MPI termination and unit routing
//! are represented explicitly and are not performed by these numerical APIs.

use super::{LatgenOutput, at2celldm, latgen_lib};
use crate::diagnostics::{InfoMessage, QeError};

/// QE's `latgen` wrapper, retaining successful warnings and in/out mutations.
/// Fatal QE errors become `Err`; a future executable must terminate/propagate
/// them rather than continue the computation.
pub fn latgen(
    ibrav: i32,
    celldm: &mut [f64; 6],
    vectors: &mut [[f64; 3]; 3],
) -> Result<LatgenOutput, QeError> {
    let mut result = latgen_lib(ibrav, celldm, vectors);
    if result.ierr != 0 {
        return Err(QeError {
            routine: "latgen",
            message: result.errormsg,
            code: result.ierr.wrapping_abs(),
        });
    }
    if !result.errormsg.is_empty() {
        result.messages.push(InfoMessage {
            routine: "latgen",
            message: result.errormsg,
        });
    }
    Ok(result)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CellOutputEvent {
    Info(InfoMessage),
    /// A formatted WRITE to `io_global::stdout`, including its newline.
    GlobalStdout(String),
    /// The final WRITE(*) uses the process default output unit separately.
    DefaultStdout(String),
}

#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct RemakeOutput {
    /// None means the original returned without defining its INTENT(OUT) value,
    /// or terminated with an error. Do not manufacture a lattice parameter.
    pub new_alat: Option<f64>,
    pub discrepancy: Option<[f64; 3]>,
    pub events: Vec<CellOutputEvent>,
    pub error: Option<QeError>,
}

fn real_field(value: f64, width: usize, decimals: usize) -> String {
    let mut text = if value.is_nan() {
        "NaN".to_owned()
    } else if value == f64::INFINITY {
        "Infinity".to_owned()
    } else if value == f64::NEG_INFINITY {
        "-Infinity".to_owned()
    } else {
        format!("{value:.decimals$}")
    };
    // Fortran F editing can omit the leading zero to fit the field.
    if text.len() > width && text.starts_with("0.") {
        text.remove(0);
    } else if text.len() > width && text.starts_with("-0.") {
        text.remove(1);
    }
    if text.len() > width {
        "*".repeat(width)
    } else {
        format!("{text:>width$}")
    }
}

fn int_field(value: i32, width: usize) -> String {
    let text = value.to_string();
    if text.len() > width {
        "*".repeat(width)
    } else {
        format!("{text:>width$}")
    }
}

fn vector_line(vector: [f64; 3], width: usize, decimals: usize) -> String {
    let mut line: String = vector
        .into_iter()
        .map(|v| real_field(v, width, decimals))
        .collect();
    line.push('\n');
    line
}

/// Reconstruct a QE Bravais cell while recording the original WRITE order.
/// The caller owns display/routing and must propagate `error` if present.
pub fn remake_cell(ibrav: i32, alat: f64, vectors: &mut [[f64; 3]; 3]) -> RemakeOutput {
    let mut result = RemakeOutput {
        new_alat: None,
        discrepancy: None,
        events: Vec::new(),
        error: None,
    };
    if ibrav == 0 {
        result.events.push(CellOutputEvent::GlobalStdout(
            "WARNING! With ibrav=0, cell_dofree='ibrav' has no effect. \n".into(),
        ));
        return result;
    }
    let (mut celldm_internal, messages) = at2celldm(ibrav, alat, *vectors);
    result
        .events
        .extend(messages.into_iter().map(CellOutputEvent::Info));
    result.events.push(CellOutputEvent::GlobalStdout(format!(
        "ibrav = {}\n",
        int_field(ibrav, 6)
    )));
    for (i, value) in celldm_internal.iter().copied().enumerate() {
        if i == 0 || value != 0.0 {
            result.events.push(CellOutputEvent::GlobalStdout(format!(
                " celldm({}) = {}\n",
                i + 1,
                real_field(value, 15, 8)
            )));
        }
    }
    let [e1, e2, e3] = *vectors;
    let original = [e1, e2, e3];
    match latgen(ibrav, &mut celldm_internal, vectors) {
        Err(error) => {
            result.error = Some(error);
            return result;
        }
        Ok(output) => result
            .events
            .extend(output.messages.into_iter().map(CellOutputEvent::Info)),
    }
    result.events.push(CellOutputEvent::GlobalStdout(
        "Input lattice vectors:\n".into(),
    ));
    for vector in original {
        result
            .events
            .push(CellOutputEvent::GlobalStdout(vector_line(vector, 15, 8)));
    }
    result.events.push(CellOutputEvent::GlobalStdout(
        "New lattice vectors in INITIAL alat:\n".into(),
    ));
    for vector in vectors.iter() {
        result
            .events
            .push(CellOutputEvent::GlobalStdout(vector_line(
                vector.map(|x| x / alat),
                15,
                8,
            )));
    }
    result.events.push(CellOutputEvent::GlobalStdout(
        "New lattice vectors in NEW alat (for information only):\n".into(),
    ));
    for vector in vectors.iter() {
        result
            .events
            .push(CellOutputEvent::GlobalStdout(vector_line(
                vector.map(|x| x / celldm_internal[0]),
                15,
                8,
            )));
    }
    for vector in vectors.iter_mut() {
        for value in vector {
            *value /= alat;
        }
    }
    let discrepancy = std::array::from_fn(|i| {
        let mut sum = 0.0;
        for j in 0..3 {
            let delta = vectors[i][j] - original[i][j];
            sum += delta * delta;
        }
        sum.sqrt()
    });
    result.events.push(CellOutputEvent::DefaultStdout(format!(
        "Discrepancy in bohr = {}",
        vector_line(discrepancy, 12, 6)
    )));
    result.discrepancy = Some(discrepancy);
    result.new_alat = Some(celldm_internal[0]);
    result
}
