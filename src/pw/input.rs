//! QE 7.6 `PW/src/input.f90`, set_cutoff.
//! Copyright (C) 2002-2023 Quantum ESPRESSO group. GPL-2.0-or-later.

use crate::constants::eps8;
use crate::diagnostics::{InfoMessage, QeError};

/// Rust view of the three FFT descriptor fields written by set_cutoff.
/// Their source declaration initializers are all zero (fft_types.f90).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FftDimensions {
    pub nr1: i32,
    pub nr2: i32,
    pub nr3: i32,
}

/// The caller keeps these five module variables across invocations.
/// This additional Rust context does not represent the entire FFT descriptor.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SetCutoffContext {
    pub ecutwfc: f64,
    pub ecutrho: f64,
    pub dual: f64,
    pub dfftp: FftDimensions,
    pub dffts: FftDimensions,
}

/// Resolve wavefunction/density cutoffs in Ry and propagate the FFT grids.
/// The original two INOUT parameters are separate from the module state.
#[allow(clippy::too_many_arguments, reason = "Preserve the QE argument list")]
pub fn set_cutoff(
    ecutwfc_in: &mut f64,
    ecutrho_in: &mut f64,
    ecutwfc_pp: f64,
    ecutrho_pp: f64,
    nr1: i32,
    nr2: i32,
    nr3: i32,
    nr1s: i32,
    nr2s: i32,
    nr3s: i32,
    context: &mut SetCutoffContext,
) -> Result<Option<InfoMessage>, QeError> {
    let SetCutoffContext {
        ecutwfc,
        ecutrho,
        dual,
        dfftp,
        dffts,
    } = context;
    if *ecutwfc_in <= 0.0 {
        if ecutwfc_pp <= 0.0 {
            return Err(QeError {
                routine: "set_cutoff",
                message: " ecutwfc not set ",
                code: 1,
            });
        } else {
            *ecutwfc = ecutwfc_pp;
        }
    } else {
        *ecutwfc = *ecutwfc_in;
    }
    if *ecutrho_in <= 0.0 {
        if *ecutwfc_in > 0.0 {
            *ecutrho = 4.0 * *ecutwfc_in;
        } else if ecutrho_pp > 0.0 {
            *ecutrho = ecutrho_pp;
        } else if ecutwfc_pp > 0.0 {
            *ecutrho = 4.0 * ecutwfc_pp;
        }
    } else {
        *ecutrho = *ecutrho_in;
    }
    *ecutwfc_in = *ecutwfc;
    *ecutrho_in = *ecutrho;
    *dual = *ecutrho / *ecutwfc;
    if *dual <= 1.0 {
        return Err(QeError {
            routine: "set_cutoff",
            message: "ecutrho <= ecutwfc?!?",
            code: 1,
        });
    }
    let message = (*dual < 4.0 - eps8).then_some(InfoMessage {
        routine: "set_cutoff",
        message: "ecutrho < 4*ecutwfc, are you sure?",
    });
    *dfftp = FftDimensions { nr1, nr2, nr3 };
    *dffts = if nr1 != 0
        && nr2 != 0
        && nr3 != 0
        && nr1s == 0
        && nr2s == 0
        && nr3s == 0
        && (*dual - 4.0).abs() < eps8
    {
        *dfftp
    } else {
        FftDimensions {
            nr1: nr1s,
            nr2: nr2s,
            nr3: nr3s,
        }
    };
    Ok(message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_wavefunction_and_pseudo_cutoff_precedence() {
        for (mut wfc, mut rho, pp_rho, expected) in [
            (12.0, 0.0, 125.0, (12.0, 48.0)),
            (0.0, 0.0, 125.0, (25.0, 125.0)),
            (-1.0, -2.0, 0.0, (25.0, 100.0)),
            (0.0, 150.0, 125.0, (25.0, 150.0)),
        ] {
            let mut state = SetCutoffContext::default();
            let message = set_cutoff(
                &mut wfc, &mut rho, 25.0, pp_rho, 8, 10, 12, 0, 0, 0, &mut state,
            )
            .unwrap();
            assert_eq!(message, None);
            assert_eq!((wfc, rho), expected);
            assert_eq!((state.ecutwfc, state.ecutrho), expected);
            assert_eq!(state.dffts == state.dfftp, state.dual == 4.0);
        }
    }

    #[test]
    fn errors_precede_all_writes_or_follow_dual_before_grid_updates() {
        let mut state = SetCutoffContext {
            ecutwfc: 30.0,
            ecutrho: 120.0,
            dual: 4.0,
            dfftp: FftDimensions {
                nr1: 4,
                nr2: 6,
                nr3: 8,
            },
            dffts: FftDimensions {
                nr1: 2,
                nr2: 4,
                nr3: 6,
            },
        };
        let old = state;
        let mut wfc = 0.0;
        let mut rho = 0.0;
        let missing = set_cutoff(&mut wfc, &mut rho, -1.0, 16.0, 1, 2, 3, 4, 5, 6, &mut state);
        assert_eq!(missing.unwrap_err().message, " ecutwfc not set ");
        assert_eq!(state, old);
        assert_eq!((wfc, rho), (0.0, 0.0));
        let ratio = set_cutoff(&mut wfc, &mut rho, 20.0, 20.0, 1, 2, 3, 4, 5, 6, &mut state);
        assert_eq!(ratio.unwrap_err().message, "ecutrho <= ecutwfc?!?");
        assert_eq!((wfc, rho), (20.0, 20.0));
        assert_eq!(
            (state.ecutwfc, state.ecutrho, state.dual),
            (20.0, 20.0, 1.0)
        );
        assert_eq!((state.dfftp, state.dffts), (old.dfftp, old.dffts));
    }

    #[test]
    fn warning_and_fft_copy_use_distinct_strict_tests() {
        let mut state = SetCutoffContext::default();
        for (mut rho, warning, copy) in [
            (3.5, true, false),
            (4.0 - eps8, false, true),
            (4.0 + 0.5 * eps8, false, true),
            (4.0 + 2.0 * eps8, false, false),
        ] {
            let mut wfc = 1.0;
            let message =
                set_cutoff(&mut wfc, &mut rho, 0.0, 0.0, 8, 10, 12, 0, 0, 0, &mut state).unwrap();
            assert_eq!(message.is_some(), warning);
            assert_eq!(state.dfftp == state.dffts, copy);
        }
    }

    #[test]
    fn partial_real_or_smooth_grids_are_never_filled_in() {
        for (nr1, nr2s) in [(0, 0), (8, 1)] {
            let mut state = SetCutoffContext::default();
            let (mut wfc, mut rho) = (12.0, 48.0);
            set_cutoff(
                &mut wfc, &mut rho, 0.0, 0.0, nr1, 10, 12, 0, nr2s, 0, &mut state,
            )
            .unwrap();
            assert_eq!(
                state.dfftp,
                FftDimensions {
                    nr1,
                    nr2: 10,
                    nr3: 12
                }
            );
            assert_eq!(
                state.dffts,
                FftDimensions {
                    nr1: 0,
                    nr2: nr2s,
                    nr3: 0
                }
            );
        }
    }

    #[test]
    fn unordered_pseudo_cutoff_leaves_old_density_cutoff_in_place() {
        let mut state = SetCutoffContext {
            ecutrho: 91.0,
            ..SetCutoffContext::default()
        };
        let (mut wfc, mut rho) = (0.0, 0.0);
        let message = set_cutoff(
            &mut wfc,
            &mut rho,
            f64::NAN,
            0.0,
            1,
            2,
            3,
            0,
            0,
            0,
            &mut state,
        )
        .unwrap();
        assert!(wfc.is_nan() && state.dual.is_nan());
        assert_eq!(rho, 91.0);
        assert_eq!(message, None);
        assert_eq!(state.dffts, FftDimensions::default());
    }
}
