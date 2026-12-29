//! CPU body of QE 7.6 `FFTXlib/src/fft_ggen.f90`.
//! Copyright (C) 2011 Quantum ESPRESSO group. GPL-2.0-or-later.
//! Supports both supplied FFT layouts. MPI distribution and OpenACC/CUDA
//! device copies are separate, unimplemented operations.

use super::PwKernelError;
use super::fft_types::fft_type_descriptor;
use super::gk_sort::cartesian_column;
use crate::cell::dot;
use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, FArray, allocate, extent, integer_conversion};

/// The original SUM spans the entire conforming first dimension. PW passes
/// three Cartesian components. The assumed-shape interface also admits
/// other extents, with default dummy lower bounds of one.
fn miller_component(
    g: &FArray<f64, 2>,
    at: &FArray<f64, 2>,
    ng: i32,
    axis: i32,
) -> Result<i32, PwKernelError> {
    let rows = g.shape()[0];
    if rows != at.shape()[0] {
        return Err(ArrayError::LengthMismatch {
            expected: rows,
            actual: at.shape()[0],
        }
        .into());
    }
    let sum = if rows == 3 {
        dot(cartesian_column(g, ng)?, cartesian_column(at, axis)?)
    } else {
        let mut sum = 0.0;
        for row in 1..=i32::try_from(rows).map_err(|_| PwKernelError::IntegerOverflow)? {
            sum += *g.get(g.rebase([row, ng])?)? * *at.get(at.rebase([row, axis])?)?;
        }
        sum
    };
    integer_conversion(sum, true).ok_or(PwKernelError::IntegerOverflow)
}

/// Single wrap in fft_set_nl. A Miller index more negative than -nr
/// deliberately stays negative after this correction.
fn wrap_once(n: i32, nr: i32) -> Result<i32, PwKernelError> {
    if n < 0 {
        n.checked_add(nr).ok_or(PwKernelError::IntegerOverflow)
    } else {
        Ok(n)
    }
}

fn grid_position(
    dfft: &fft_type_descriptor,
    n1: i32,
    n2: i32,
    n3: i32,
) -> Result<i32, PwKernelError> {
    let plane = || {
        dfft.plane_index(
            1_i32
                .checked_add(n1)
                .ok_or(PwKernelError::IntegerOverflow)?,
            n2,
        )
    };
    if dfft.lpara {
        let first = 1_i32
            .checked_add(n3)
            .ok_or(PwKernelError::IntegerOverflow)?;
        dfft.stick_at(plane()?)?
            .checked_sub(1)
            .and_then(|offset| offset.checked_mul(dfft.nr3x))
            .and_then(|offset| first.checked_add(offset))
            .ok_or(PwKernelError::IntegerOverflow)
    } else {
        let plane = plane()?;
        n3.checked_mul(dfft.nr1x)
            .and_then(|offset| offset.checked_mul(dfft.nr2x))
            .and_then(|offset| plane.checked_add(offset))
            .ok_or(PwKernelError::IntegerOverflow)
    }
}

/// Map the supplied G list and, for Gamma symmetry, its negatives. The
/// optional OUT mill records signed, unwrapped indices in each direction.
pub fn fft_set_nl(
    dfft: &mut fft_type_descriptor,
    at: &FArray<f64, 2>,
    g: &FArray<f64, 2>,
    mut mill: Option<&mut FArray<i32, 2>>,
) -> Result<(), PwKernelError> {
    if let Some(mill) = mill.as_deref_mut() {
        mill.undefine();
    }
    if dfft.nl.is_some() {
        dfft.nl = None;
    }
    allocate(
        &mut dfft.nl,
        [extent(dfft.ngm)],
        [1],
        "nl",
        PwKernelError::AlreadyAllocated,
    )?;
    if dfft.lgamma {
        if dfft.nlm.is_some() {
            dfft.nlm = None;
        }
        allocate(
            &mut dfft.nlm,
            [extent(dfft.ngm)],
            [1],
            "nlm",
            PwKernelError::AlreadyAllocated,
        )?;
    }

    for ng in 1..=dfft.ngm {
        let mut component = |axis, nr| {
            let value = miller_component(g, at, ng, axis)?;
            if let Some(mill) = mill.as_deref_mut() {
                mill.set(mill.rebase([axis, ng])?, value)?;
            }
            wrap_once(value, nr)
        };
        let mut n1 = component(1, dfft.nr1)?;
        let mut n2 = component(2, dfft.nr2)?;
        let mut n3 = component(3, dfft.nr3)?;

        if n1 >= dfft.nr1 || n2 >= dfft.nr2 || n3 >= dfft.nr3 {
            return Err(PwKernelError::Qe(QeError {
                routine: "ggen",
                message: "Mesh too small?",
                code: ng,
            }));
        }
        let position = grid_position(dfft, n1, n2, n3)?;
        dfft.nl
            .as_mut()
            .expect("nl allocated above")
            .set([ng], position)?;
        if dfft.lgamma {
            let opposite =
                |n: i32, nr| wrap_once(n.checked_neg().ok_or(PwKernelError::IntegerOverflow)?, nr);
            n1 = opposite(n1, dfft.nr1)?;
            n2 = opposite(n2, dfft.nr2)?;
            n3 = opposite(n3, dfft.nr3)?;
            let position = grid_position(dfft, n1, n2, n3)?;
            dfft.nlm
                .as_mut()
                .expect("nlm allocated above")
                .set([ng], position)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pw::FftDimensions;
    use crate::pw::fft_types::identity;

    fn grid(ngm: i32) -> fft_type_descriptor {
        fft_type_descriptor {
            nr1x: 6,
            nr2x: 4,
            nr3x: 7,
            lgamma: true,
            ..fft_type_descriptor::new(
                FftDimensions {
                    nr1: 4,
                    nr2: 3,
                    nr3: 5,
                },
                ngm,
            )
        }
    }

    #[test]
    fn signed_miller_half_ties_and_gamma_partner_use_effective_grid_and_padded_strides() {
        let mut dfft = grid(2);
        let g = FArray::from_vec([3, 2], [-1, 0], vec![-1.5, 0.5, -0.5, 0.0, 0.0, 0.0]).unwrap();
        let mut mill = FArray::from_vec([3, 3], [0, -2], vec![101; 9]).unwrap();
        fft_set_nl(&mut dfft, &identity(), &g, Some(&mut mill)).unwrap();
        assert_eq!(&mill.data()[..6], &[-2, 1, -1, 0, 0, 0]);
        assert_eq!(&mill.defined()[6..], &[false; 3]);
        assert_eq!(
            dfft.nl.as_ref().unwrap().as_defined_slice().unwrap(),
            &[105, 1]
        );
        assert_eq!(
            dfft.nlm.as_ref().unwrap().as_defined_slice().unwrap(),
            &[39, 1]
        );

        dfft.ngm = 0;
        dfft.lgamma = false;
        fft_set_nl(&mut dfft, &identity(), &g, None).unwrap();
        assert!(dfft.nl.unwrap().is_empty());
        assert_eq!(dfft.nlm.unwrap().as_defined_slice().unwrap(), &[39, 1]);
    }

    #[test]
    fn parallel_layout_indexes_both_sticks_and_preserves_a_store_before_missing_partner() {
        let mut dfft = grid(1);
        dfft.lpara = true;
        let mut isind = FArray::uninitialized([24], [1]).unwrap();
        isind.set([9], 3).unwrap();
        dfft.isind = Some(isind);
        let g = FArray::from_vec([3, 1], [1, 1], vec![-2.0, 1.0, -1.0]).unwrap();
        assert_eq!(
            fft_set_nl(&mut dfft, &identity(), &g, None),
            Err(PwKernelError::Array(ArrayError::UndefinedElement {
                offset: 14
            }))
        );
        assert_eq!(dfft.nl.as_ref().unwrap().as_defined_slice().unwrap(), &[19]);
        assert_eq!(dfft.nlm.as_ref().unwrap().defined(), &[false]);
        dfft.isind.as_mut().unwrap().set([15], 1).unwrap();
        fft_set_nl(&mut dfft, &identity(), &g, None).unwrap();
        assert_eq!(dfft.nlm.unwrap().as_defined_slice().unwrap(), &[2]);
    }

    #[test]
    fn mesh_error_preserves_all_three_current_miller_indices_and_only_prior_grid_stores() {
        let mut dfft = grid(3);
        let g = FArray::from_vec(
            [3, 3],
            [1, 1],
            vec![-5.0, 0.0, 0.0, 4.0, -1.0, 2.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        let mut mill = FArray::from_vec([3, 3], [1, 1], vec![-2; 9]).unwrap();
        assert_eq!(
            fft_set_nl(&mut dfft, &identity(), &g, Some(&mut mill)),
            Err(PwKernelError::Qe(QeError {
                routine: "ggen",
                message: "Mesh too small?",
                code: 2,
            }))
        );
        // No second wrap or negative bound check for the first G in QE.
        let nl = dfft.nl.unwrap();
        assert_eq!(*nl.get([1]).unwrap(), 0);
        assert_eq!(nl.defined(), &[true, false, false]);
        assert_eq!(dfft.nlm.unwrap().defined(), &[true, false, false]);
        assert_eq!(&mill.data()[..6], &[-5, 0, 0, 4, -1, 2]);
        assert_eq!(&mill.defined()[6..], &[false; 3]);
    }

    #[test]
    fn assumed_shape_sum_uses_all_rows_and_nint_failure_keeps_written_components() {
        let mut dfft = grid(1);
        dfft.lgamma = false;
        let g = FArray::from_vec([4, 1], [1, 1], vec![0.0, 0.0, 0.0, 1.0]).unwrap();
        let mut at = FArray::from_vec([4, 3], [1, 1], vec![0.0; 12]).unwrap();
        at.set([4, 1], 1.5).unwrap();
        at.set([4, 2], f64::INFINITY).unwrap();
        let mut mill = FArray::from_vec([3, 1], [1, 1], vec![10; 3]).unwrap();
        assert_eq!(
            fft_set_nl(&mut dfft, &at, &g, Some(&mut mill)),
            Err(PwKernelError::IntegerOverflow)
        );
        assert_eq!(mill.defined(), &[true, false, false]);
        assert_eq!(*mill.get([1, 1]).unwrap(), 2);
        assert_eq!(dfft.nl.unwrap().defined(), &[false]);
        assert!(dfft.nlm.is_none());
    }
}
