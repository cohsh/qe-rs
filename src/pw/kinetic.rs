//! QE 7.6 `PW/src/g2_kin.f90`.
//! Copyright (C) 2007 Quantum ESPRESSO group. GPL-2.0-or-later.
//!
//! The original scalar argument and all six local declaration names are kept.
//! `G2KinContext` borrows the nine original module variables, retaining their
//! names. It is additional Rust state plumbing, not a new original type/module.
//! The two complete passes, including the variable-cell correction, retain
//! source operation order. OpenACC device execution is not implemented here.

use super::gk_sort::k_plus_g_squared;
use super::nonlocal::ProjectorError;
use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, FArray, PointerError};
use crate::sort::SortBoundsError;

/// Additional Rust borrowing context for the module variables used by g2_kin.
pub struct G2KinContext<'a> {
    pub tpiba2: f64,
    pub ecfixed: f64,
    pub qcutz: f64,
    pub q2sigma: f64,
    pub xk: &'a FArray<f64, 2>,
    pub ngk: &'a FArray<i32, 1>,
    pub igk_k: &'a FArray<i32, 2>,
    pub g: &'a FArray<f64, 2>,
    pub g2kin: &'a mut FArray<f64, 1>,
}

/// The original QE fatal diagnostic and additional safe-Rust failures.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PwKernelError {
    Qe(QeError),
    Projector(ProjectorError),
    Array(ArrayError),
    Sort(SortBoundsError),
    AlreadyAllocated(&'static str),
    InvalidDeallocation(&'static str),
    Unallocated(&'static str),
    ZeroDivisor(&'static str),
    Pointer(PointerError),
    UnsupportedMpi,
    /// The local complex-band operator requires an unpadded grid with factors 2, 3 and 5.
    UnsupportedWaveGrid,
    /// The final bisection left its output undefined.
    UndefinedFermiEnergy,
    IntegerOverflow,
}

impl std::fmt::Display for PwKernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PW kernel calling precondition: {self:?}")
    }
}

impl std::error::Error for PwKernelError {}

crate::diagnostics::wrap_errors!(
    PwKernelError,
    Pointer(PointerError),
    Array(ArrayError),
    Projector(ProjectorError)
);

/// Compute the source g2kin prefix, in Ry, including the qcutz > 0 correction.
///
/// The module arrays remain disjoint where the source writes g2kin. Array
/// access failures and reached INTEGER overflow return an additional safe
/// error, preserving prior stores. Undefined upstream accesses are not treated
/// as numerically compatible results. No scalar parameter is clamped.
pub fn g2_kin(ik: i32, context: G2KinContext<'_>) -> Result<(), PwKernelError> {
    let G2KinContext {
        tpiba2,
        ecfixed,
        qcutz,
        q2sigma,
        xk,
        ngk,
        igk_k,
        g,
        g2kin,
    } = context;

    let npw = *ngk.get([ik])?;
    let xk1 = *xk.get([1, ik])?;
    let xk2 = *xk.get([2, ik])?;
    let xk3 = *xk.get([3, ik])?;

    let mut i = 1_i32;
    while i <= npw {
        // This extra Rust temporary delays the checked store until the
        // complete source RHS has been evaluated; it is not an original local.
        let kinetic_value =
            k_plus_g_squared::<true>(&[xk1, xk2, xk3], g, || igk_k.get([i, ik]).copied())? * tpiba2;
        g2kin.set([i], kinetic_value)?;
        i = i.checked_add(1).ok_or(PwKernelError::IntegerOverflow)?;
    }

    if qcutz > 0.0 {
        let mut ig = 1_i32;
        while ig <= npw {
            let corrected_value = *g2kin.get([ig])?
                + qcutz * (1.0 + crate::math::erf((*g2kin.get([ig])? - ecfixed) / q2sigma));
            g2kin.set([ig], corrected_value)?;
            ig = ig.checked_add(1).ok_or(PwKernelError::IntegerOverflow)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CANARY: u64 = 0x7ff8_0123_4567_89ab;

    struct Fixture {
        tpiba2: f64,
        ecfixed: f64,
        qcutz: f64,
        q2sigma: f64,
        xk: FArray<f64, 2>,
        ngk: FArray<i32, 1>,
        igk_k: FArray<i32, 2>,
        g: FArray<f64, 2>,
        g2kin: FArray<f64, 1>,
    }

    impl Fixture {
        fn new() -> Self {
            Self {
                tpiba2: 1.0,
                ecfixed: 0.0,
                qcutz: 0.0,
                q2sigma: 1.0,
                xk: FArray::from_vec([3, 1], [1, 1], vec![0.0; 3]).unwrap(),
                ngk: FArray::from_vec([1], [1], vec![3]).unwrap(),
                igk_k: FArray::from_vec([3, 1], [1, 1], vec![1, 2, 3]).unwrap(),
                g: FArray::from_vec(
                    [3, 3],
                    [1, 1],
                    vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0],
                )
                .unwrap(),
                g2kin: FArray::from_vec([4], [1], vec![f64::from_bits(CANARY); 4]).unwrap(),
            }
        }

        fn run(&mut self, ik: i32) -> Result<(), PwKernelError> {
            g2_kin(
                ik,
                G2KinContext {
                    tpiba2: self.tpiba2,
                    ecfixed: self.ecfixed,
                    qcutz: self.qcutz,
                    q2sigma: self.q2sigma,
                    xk: &self.xk,
                    ngk: &self.ngk,
                    igk_k: &self.igk_k,
                    g: &self.g,
                    g2kin: &mut self.g2kin,
                },
            )
        }
    }

    #[test]
    fn kpoint_column_gather_units_and_output_tail() {
        let mut state = Fixture::new();
        state.tpiba2 = 2.0;
        state.xk =
            FArray::from_vec([3, 2], [1, 1], vec![99.0, 99.0, 99.0, 0.5, -1.0, 1.5]).unwrap();
        state.ngk = FArray::from_vec([2], [1], vec![0, 3]).unwrap();
        state.igk_k = FArray::from_vec([3, 2], [1, 1], vec![99, 99, 99, 3, 1, 2]).unwrap();
        state.run(2).unwrap();
        assert_eq!(&state.g2kin.data()[..3], &[43.0, 11.0, 7.0]);
        assert_eq!(state.g2kin.data()[3].to_bits(), CANARY);
    }

    #[test]
    fn correction_at_threshold_uses_erf_zero_without_clamping() {
        let mut state = Fixture::new();
        state.qcutz = 2.0;
        state.ecfixed = 4.0;
        state.run(1).unwrap();
        assert_eq!(state.g2kin.data()[1], 6.0);
        assert_eq!(state.g2kin.data()[3].to_bits(), CANARY);
    }

    #[test]
    fn zero_width_correction_retains_infinities_and_nan() {
        let mut state = Fixture::new();
        state.qcutz = 2.0;
        state.ecfixed = 4.0;
        state.q2sigma = 0.0;
        state.run(1).unwrap();
        assert_eq!(state.g2kin.data()[0], 1.0);
        assert!(state.g2kin.data()[1].is_nan());
        assert_eq!(state.g2kin.data()[2], 13.0);
    }

    #[test]
    fn nonpositive_and_nan_qcutz_skip_unused_correction_parameters() {
        for qcutz in [-1.0, -0.0, 0.0, f64::NAN] {
            let mut state = Fixture::new();
            state.qcutz = qcutz;
            state.ecfixed = f64::NAN;
            state.q2sigma = f64::NAN;
            state.run(1).unwrap();
            assert_eq!(&state.g2kin.data()[..3], &[1.0, 4.0, 9.0]);
        }
    }

    #[test]
    fn empty_plane_wave_loop_still_reads_all_kpoint_components() {
        for npw in [0, -2] {
            let mut state = Fixture::new();
            state.ngk.set([1], npw).unwrap();
            state.g = FArray::from_vec([3, 0], [1, 1], vec![]).unwrap();
            state.igk_k = FArray::from_vec([0, 1], [1, 1], vec![]).unwrap();
            state.qcutz = 2.0;
            state.run(1).unwrap();
            assert!(state.g2kin.data().iter().all(|v| v.to_bits() == CANARY));
            state.xk.set_undefined([3, 1]).unwrap();
            assert!(matches!(
                state.run(1),
                Err(PwKernelError::Array(ArrayError::UndefinedElement { .. }))
            ));
            assert!(state.g2kin.data().iter().all(|v| v.to_bits() == CANARY));
        }
    }

    #[test]
    fn bad_later_gather_preserves_uncorrected_first_pass_prefix() {
        let mut state = Fixture::new();
        state.igk_k.set([2, 1], 99).unwrap();
        state.qcutz = 2.0;
        assert!(matches!(
            state.run(1),
            Err(PwKernelError::Array(ArrayError::IndexOutOfBounds { .. }))
        ));
        assert_eq!(state.g2kin.data()[0], 1.0);
        assert!(
            state.g2kin.data()[1..]
                .iter()
                .all(|v| v.to_bits() == CANARY)
        );
    }

    #[test]
    fn squared_components_keep_source_left_association() {
        let mut state = Fixture::new();
        state.ngk.set([1], 1).unwrap();
        state.xk = FArray::from_vec([3, 1], [1, 1], vec![1.0e8, 1.0, 1.0]).unwrap();
        state.g = FArray::from_vec([3, 1], [1, 1], vec![0.0; 3]).unwrap();
        state.run(1).unwrap();
        assert_eq!(state.g2kin.data()[0].to_bits(), 1.0e16_f64.to_bits());
    }
}
