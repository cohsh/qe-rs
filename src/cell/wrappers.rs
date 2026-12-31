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

fn field(bytes: Result<Vec<u8>, crate::fortran::format::FormatError>) -> String {
    String::from_utf8(bytes.expect("fixed QE cell field width")).expect("numeric fields are ASCII")
}

pub(super) fn real_field(value: f64, width: usize, decimals: usize) -> String {
    field(crate::fortran::formatted_write::real_field(
        value, width, decimals, 0,
    ))
}

pub(super) fn vector_line(vector: [f64; 3], width: usize, decimals: usize) -> String {
    let mut line: String = vector
        .into_iter()
        .map(|v| real_field(v, width, decimals))
        .collect();
    line.push('\n');
    line
}

/// Shared cell conversion, parameter report and regeneration sequence of
/// Modules/latgen.f90 and PW/tools/cell2ibrav.f90.
pub(super) fn generate_cell(
    ibrav: i32,
    alat: f64,
    original: [[f64; 3]; 3],
    vectors: &mut [[f64; 3]; 3],
    events: &mut Vec<CellOutputEvent>,
) -> Result<[f64; 6], QeError> {
    let (mut celldm_internal, messages) = at2celldm(ibrav, alat, original);
    events.extend(messages.into_iter().map(CellOutputEvent::Info));
    events.push(CellOutputEvent::GlobalStdout(format!(
        "ibrav = {}\n",
        field(crate::fortran::formatted_write::integer_field(
            ibrav, 6, None
        ))
    )));
    for (i, value) in celldm_internal.iter().copied().enumerate() {
        if i == 0 || value != 0.0 {
            events.push(CellOutputEvent::GlobalStdout(format!(
                " celldm({}) = {}\n",
                i + 1,
                real_field(value, 15, 8)
            )));
        }
    }
    let output = latgen(ibrav, &mut celldm_internal, vectors)?;
    events.extend(output.messages.into_iter().map(CellOutputEvent::Info));
    Ok(celldm_internal)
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
    let original = *vectors;
    let celldm_internal = match generate_cell(ibrav, alat, original, vectors, &mut result.events) {
        Ok(cell) => cell,
        Err(error) => {
            result.error = Some(error);
            return result;
        }
    };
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

/// QE tools write the three primitive vectors in consecutive records.
pub(super) fn write_vectors(
    output: &mut impl std::io::Write,
    vectors: [[f64; 3]; 3],
    scale: f64,
    width: usize,
    precision: usize,
) -> std::io::Result<()> {
    for vector in vectors {
        output.write_all(vector_line(vector.map(|x| x / scale), width, precision).as_bytes())?;
    }
    Ok(())
}

/// Print the message of a cell routine in the format of infomsg.
pub(crate) fn write_info(
    output: &mut impl std::io::Write,
    message: InfoMessage,
) -> std::io::Result<()> {
    use crate::xc::error::xclib_infomsg;
    let routine = message.routine.as_bytes();
    // latgen passes its complete CHARACTER(54) diagnostic field.
    let text = if message.routine == "latgen" {
        let field = crate::fortran::FChar::<54>::from(message.message);
        xclib_infomsg(routine, field.as_bytes())
    } else {
        xclib_infomsg(routine, message.message.as_bytes())
    };
    output.write_all(&text)
}
