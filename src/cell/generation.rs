// Derived from Quantum ESPRESSO 7.6, Modules/latgen.f90: latgen_lib.
// Copyright (C) 2001-2011 Quantum ESPRESSO group. GPL-2.0-or-later; see License.
// Reference commit: 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.

use super::volume::volume;
use crate::diagnostics::InfoMessage;

/// `latgen_lib` outputs, including errors that leave the input arrays modified.
#[derive(Clone, Debug, PartialEq)]
pub struct LatgenOutput {
    pub omega: f64,
    pub ierr: i32,
    pub errormsg: &'static str,
    pub messages: Vec<InfoMessage>,
}

fn error(ierr: i32, errormsg: &'static str) -> LatgenOutput {
    LatgenOutput {
        omega: 0.0,
        ierr,
        errormsg,
        messages: Vec::new(),
    }
}

/// Generate every Bravais cell accepted by the reference `latgen_lib`.
///
/// The grouped argument binds the original `a1`, `a2`, `a3` arrays directly. For `ibrav=0`,
/// vectors are scaled by a nonzero `celldm[0]`; otherwise their units are already
/// atomic and the first vector's norm supplies `celldm[0]`. Other `celldm` entries
/// are left untouched. Early errors preserve the reference's partial mutations.
///
/// The result reproduces `latgen_lib`, including its nonempty warning string on
/// successful `ibrav=-13` and the possible zero `ierr` on erroneous `ibrav=0`.
/// The separate Fortran `latgen` wrapper's printing/MPI error handling is not
/// implemented by this function; only `volume` informational messages are
/// returned in `messages`. NaNs follow the original ordered comparisons.
pub fn latgen_lib(
    ibrav: i32,
    celldm: &mut [f64; 6],
    [a1, a2, a3]: &mut [[f64; 3]; 3],
) -> LatgenOutput {
    // Preserve these deliberately rounded upstream square-root constants.
    #[allow(clippy::approx_constant, reason = "Exact QE source constants")]
    const sr2: f64 = 1.414_213_562_373;
    #[allow(clippy::approx_constant, reason = "Exact QE source constants")]
    const sr3: f64 = 1.732_050_807_569;

    if ibrav == 0 {
        for (index, vector) in [&*a1, &*a2, &*a3].iter().enumerate() {
            let norm =
                (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
            if norm == 0.0 {
                return error(index as i32 + 1, "wrong at for ibrav=0");
            }
        }
        if celldm[0] != 0.0 {
            for vector in [&mut *a1, &mut *a2, &mut *a3] {
                for component in vector {
                    *component *= celldm[0];
                }
            }
        } else {
            celldm[0] = (a1[0] * a1[0] + a1[1] * a1[1] + a1[2] * a1[2]).sqrt();
        }
    } else {
        *a1 = [0.0; 3];
        *a2 = [0.0; 3];
        *a3 = [0.0; 3];
    }

    // Native Fortran integer ABS commonly wraps at the unrepresentable i32::MIN;
    // avoid a Rust debug-only panic for that invalid Bravais index.
    let abs_ibrav = ibrav.wrapping_abs();
    if celldm[0] <= 0.0 {
        return error(abs_ibrav, "wrong celldm(1)");
    }

    let mut errormsg = "";
    match ibrav {
        0 => {}
        1 => {
            a1[0] = celldm[0];
            a2[1] = celldm[0];
            a3[2] = celldm[0];
        }
        2 => {
            let term = celldm[0] / 2.0;
            a1[0] = -term;
            a1[2] = term;
            a2[1] = term;
            a2[2] = term;
            a3[0] = -term;
            a3[1] = term;
        }
        3 | -3 => {
            let term = celldm[0] / 2.0;
            *a1 = [term; 3];
            *a2 = [term; 3];
            *a3 = [term; 3];
            if ibrav < 0 {
                a1[0] = -a1[0];
                a2[1] = -a2[1];
                a3[2] = -a3[2];
            } else {
                a2[0] = -a2[0];
                a3[0] = -a3[0];
                a3[1] = -a3[1];
            }
        }
        4 => {
            if celldm[2] <= 0.0 {
                return error(ibrav, "wrong celldm(3)");
            }
            let cbya = celldm[2];
            a1[0] = celldm[0];
            a2[0] = -celldm[0] / 2.0;
            a2[1] = celldm[0] * sr3 / 2.0;
            a3[2] = celldm[0] * cbya;
        }
        5 | -5 => {
            if celldm[3] <= -0.5 || celldm[3] >= 1.0 {
                return error(5, "wrong celldm(4)");
            }
            let term1 = (1.0 + 2.0 * celldm[3]).sqrt();
            let term2 = (1.0 - celldm[3]).sqrt();
            if ibrav == 5 {
                a2[1] = sr2 * celldm[0] * term2 / sr3;
                a2[2] = celldm[0] * term1 / sr3;
                a1[0] = celldm[0] * term2 / sr2;
                a1[1] = -a1[0] / sr3;
                a1[2] = a2[2];
                a3[0] = -a1[0];
                a3[1] = a1[1];
                a3[2] = a2[2];
            } else {
                a1[0] = celldm[0] * (term1 - 2.0 * term2) / 3.0;
                a1[1] = celldm[0] * (term1 + term2) / 3.0;
                a1[2] = a1[1];
                a2[0] = a1[2];
                a2[1] = a1[0];
                a2[2] = a1[1];
                a3[0] = a1[1];
                a3[1] = a1[2];
                a3[2] = a1[0];
            }
        }
        6 => {
            if celldm[2] <= 0.0 {
                return error(6, "wrong celldm(3)");
            }
            let cbya = celldm[2];
            a1[0] = celldm[0];
            a2[1] = celldm[0];
            a3[2] = celldm[0] * cbya;
        }
        7 => {
            if celldm[2] <= 0.0 {
                return error(7, "wrong celldm(3)");
            }
            let cbya = celldm[2];
            a2[0] = celldm[0] / 2.0;
            a2[1] = a2[0];
            a2[2] = cbya * celldm[0] / 2.0;
            a1[0] = a2[0];
            a1[1] = -a2[0];
            a1[2] = a2[2];
            a3[0] = -a2[0];
            a3[1] = -a2[0];
            a3[2] = a2[2];
        }
        8 => {
            if celldm[1] <= 0.0 {
                return error(8, "wrong celldm(2)");
            }
            if celldm[2] <= 0.0 {
                return error(8, "wrong celldm(3)");
            }
            a1[0] = celldm[0];
            a2[1] = celldm[0] * celldm[1];
            a3[2] = celldm[0] * celldm[2];
        }
        9 | -9 => {
            if celldm[1] <= 0.0 {
                return error(9, "wrong celldm(2)");
            }
            if celldm[2] <= 0.0 {
                return error(9, "wrong celldm(3)");
            }
            if ibrav == 9 {
                a1[0] = 0.5 * celldm[0];
                a1[1] = a1[0] * celldm[1];
                a2[0] = -a1[0];
                a2[1] = a1[1];
            } else {
                a1[0] = 0.5 * celldm[0];
                a1[1] = -a1[0] * celldm[1];
                a2[0] = a1[0];
                a2[1] = -a1[1];
            }
            a3[2] = celldm[0] * celldm[2];
        }
        91 => {
            if celldm[1] <= 0.0 {
                return error(91, "wrong celldm(2)");
            }
            if celldm[2] <= 0.0 {
                return error(91, "wrong celldm(3)");
            }
            a1[0] = celldm[0];
            a2[1] = celldm[0] * celldm[1] * 0.5;
            a2[2] = -celldm[0] * celldm[2] * 0.5;
            a3[1] = a2[1];
            a3[2] = -a2[2];
        }
        10 => {
            if celldm[1] <= 0.0 {
                return error(10, "wrong celldm(2)");
            }
            if celldm[2] <= 0.0 {
                return error(10, "wrong celldm(3)");
            }
            a2[0] = 0.5 * celldm[0];
            a2[1] = a2[0] * celldm[1];
            a1[0] = a2[0];
            a1[2] = a2[0] * celldm[2];
            a3[1] = a2[0] * celldm[1];
            a3[2] = a1[2];
        }
        11 => {
            if celldm[1] <= 0.0 {
                return error(11, "wrong celldm(2)");
            }
            if celldm[2] <= 0.0 {
                return error(11, "wrong celldm(3)");
            }
            a1[0] = 0.5 * celldm[0];
            a1[1] = a1[0] * celldm[1];
            a1[2] = a1[0] * celldm[2];
            a2[0] = -a1[0];
            a2[1] = a1[1];
            a2[2] = a1[2];
            a3[0] = -a1[0];
            a3[1] = -a1[1];
            a3[2] = a1[2];
        }
        12 => {
            if celldm[1] <= 0.0 {
                return error(12, "wrong celldm(2)");
            }
            if celldm[2] <= 0.0 {
                return error(12, "wrong celldm(3)");
            }
            if celldm[3].abs() >= 1.0 {
                return error(12, "wrong celldm(4)");
            }
            let sen = (1.0 - celldm[3] * celldm[3]).sqrt();
            a1[0] = celldm[0];
            a2[0] = celldm[0] * celldm[1] * celldm[3];
            a2[1] = celldm[0] * celldm[1] * sen;
            a3[2] = celldm[0] * celldm[2];
        }
        -12 => {
            if celldm[1] <= 0.0 {
                return error(12, "wrong celldm(2)");
            }
            if celldm[2] <= 0.0 {
                return error(12, "wrong celldm(3)");
            }
            if celldm[4].abs() >= 1.0 {
                return error(12, "wrong celldm(5)");
            }
            let sen = (1.0 - celldm[4] * celldm[4]).sqrt();
            a1[0] = celldm[0];
            a2[1] = celldm[0] * celldm[1];
            a3[0] = celldm[0] * celldm[2] * celldm[4];
            a3[2] = celldm[0] * celldm[2] * sen;
        }
        13 => {
            if celldm[1] <= 0.0 {
                return error(13, "wrong celldm(2)");
            }
            if celldm[2] <= 0.0 {
                return error(13, "wrong celldm(3)");
            }
            if celldm[3].abs() >= 1.0 {
                return error(13, "wrong celldm(4)");
            }
            let sen = (1.0 - celldm[3] * celldm[3]).sqrt();
            a1[0] = 0.5 * celldm[0];
            a1[2] = -a1[0] * celldm[2];
            a2[0] = celldm[0] * celldm[1] * celldm[3];
            a2[1] = celldm[0] * celldm[1] * sen;
            a3[0] = a1[0];
            a3[2] = -a1[2];
        }
        -13 => {
            errormsg = "BEWARE: axis for ibrav=-13 changed, see documentation!";
            if celldm[1] <= 0.0 {
                return error(13, "wrong celldm(2)");
            }
            if celldm[2] <= 0.0 {
                return error(13, "wrong celldm(3)");
            }
            if celldm[4].abs() >= 1.0 {
                return error(13, "wrong celldm(5)");
            }
            let sen = (1.0 - celldm[4] * celldm[4]).sqrt();
            a1[0] = 0.5 * celldm[0];
            a1[1] = a1[0] * celldm[1];
            a2[0] = -a1[0];
            a2[1] = a1[1];
            a3[0] = celldm[0] * celldm[2] * celldm[4];
            a3[2] = celldm[0] * celldm[2] * sen;
        }
        14 => {
            if celldm[1] <= 0.0 {
                return error(14, "wrong celldm(2)");
            }
            if celldm[2] <= 0.0 {
                return error(14, "wrong celldm(3)");
            }
            if celldm[3].abs() >= 1.0 {
                return error(14, "wrong celldm(4)");
            }
            if celldm[4].abs() >= 1.0 {
                return error(14, "wrong celldm(5)");
            }
            if celldm[5].abs() >= 1.0 {
                return error(14, "wrong celldm(6)");
            }
            let singam = (1.0 - celldm[5] * celldm[5]).sqrt();
            let term = 1.0 + 2.0 * celldm[3] * celldm[4] * celldm[5]
                - celldm[3] * celldm[3]
                - celldm[4] * celldm[4]
                - celldm[5] * celldm[5];
            if term < 0.0 {
                return error(14, "celldm do not make sense, check your data");
            }
            let term = (term / (1.0 - celldm[5] * celldm[5])).sqrt();
            a1[0] = celldm[0];
            a2[0] = celldm[0] * celldm[1] * celldm[5];
            a2[1] = celldm[0] * celldm[1] * singam;
            a3[0] = celldm[0] * celldm[2] * celldm[4];
            a3[1] = celldm[0] * celldm[2] * (celldm[3] - celldm[4] * celldm[5]) / singam;
            a3[2] = celldm[0] * celldm[2] * term;
        }
        _ => return error(abs_ibrav, "nonexistent bravais lattice"),
    }
    let result = volume(1.0, [*a1, *a2, *a3]);
    LatgenOutput {
        omega: result.omega,
        ierr: 0,
        errormsg,
        messages: result.messages,
    }
}
