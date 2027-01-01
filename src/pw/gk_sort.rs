//! QE 7.6 `PW/src/gk_sort.f90` and `PW/src/n_plane_waves.f90`.
//! Copyright (C) 2001-2016 Quantum ESPRESSO group. GPL-2.0-or-later.

use super::PwKernelError;
use crate::cell::dot;
use crate::constants::eps8;
use crate::diagnostics::{InfoMessage, QeError};
use crate::fortran::{ArrayError, FArray};
use crate::sort::hpsort_eps;

/// A Cartesian column using the one-based dummy subscripts of QE.
pub(crate) fn cartesian_column(
    vectors: &FArray<f64, 2>,
    column: i32,
) -> Result<[f64; 3], ArrayError> {
    Ok([
        *vectors.get(vectors.rebase([1, column])?)?,
        *vectors.get(vectors.rebase([2, column])?)?,
        *vectors.get(vectors.rebase([3, column])?)?,
    ])
}

/// All columns of a matrix of Cartesian vectors.
pub(crate) fn cartesian_columns(vectors: &FArray<f64, 2>) -> Result<Vec<[f64; 3]>, PwKernelError> {
    let count = i32::try_from(vectors.shape()[1]).map_err(|_| PwKernelError::IntegerOverflow)?;
    (1..=count)
        .map(|column| Ok(cartesian_column(vectors, column)?))
        .collect()
}

/// The common left-associated three-term sum. The source g2_kin gathers
/// each operand independently, whereas gk_sort and n_plane_waves square
/// one expression per component. Keep those reads in source order.
pub(super) fn k_plus_g_squared<const READ_TWICE: bool>(
    k: &[f64; 3],
    g: &FArray<f64, 2>,
    column: impl Fn() -> Result<i32, ArrayError>,
) -> Result<f64, ArrayError> {
    let square = |axis: i32| -> Result<f64, ArrayError> {
        let component = || -> Result<f64, ArrayError> {
            let indices = [axis, column()?];
            Ok(k[(axis - 1) as usize] + *g.get(g.rebase(indices)?)?)
        };
        let first = component()?;
        Ok(first * if READ_TWICE { component()? } else { first })
    };
    Ok(square(1)? + square(2)? + square(3)?)
}

/// Select and order the shifted reciprocal vectors inside the cutoff.
///
/// `gk` is the explicit `npwx`-element dummy view, with `igk` at least
/// as long. The given G list is already ordered, including any symmetry
/// reduction applied by its producer. Never discard additional G vectors
/// here: the order and each original index are observable by the caller.
/// The optional result records QE's diagnostic on normal DO exhaustion.
pub fn gk_sort(
    k: &[f64; 3],
    ngm: i32,
    g: &FArray<f64, 2>,
    ecut: f64,
    ngk: &mut i32,
    igk: &mut [i32],
    gk: &mut [f64],
) -> Result<Option<InfoMessage>, PwKernelError> {
    let npwx = i32::try_from(gk.len()).map_err(|_| PwKernelError::IntegerOverflow)?;
    let actual = igk.len();
    let igk = igk.get_mut(..gk.len()).ok_or(ArrayError::LengthMismatch {
        expected: gk.len(),
        actual,
    })?;
    let q2x = (dot(*k, *k).sqrt() + ecut.sqrt()).powi(2);
    *ngk = 0;
    igk.fill(0);
    gk.fill(0.0);

    let mut ng = 1_i32;
    while ng <= ngm {
        let mut q = k_plus_g_squared::<false>(k, g, || Ok(ng))?;
        if q <= eps8 {
            q = 0.0;
        }
        if q <= ecut {
            *ngk = ngk.checked_add(1).ok_or(PwKernelError::IntegerOverflow)?;
            if *ngk > npwx {
                return Err(PwKernelError::Qe(QeError {
                    routine: "gk_sort",
                    message: "array gk out-of-bounds",
                    code: 1,
                }));
            }
            gk[(*ngk - 1) as usize] = q;
            igk[(*ngk - 1) as usize] = ng;
        } else {
            let vector = cartesian_column(g, ng)?;
            if dot(vector, vector) > q2x + eps8 {
                break;
            }
        }
        ng = ng.checked_add(1).ok_or(PwKernelError::IntegerOverflow)?;
    }
    let message = (ng > ngm).then_some(InfoMessage {
        routine: "gk_sort",
        message: "unexpected exit from do-loop",
    });
    if dot(*k, *k) > eps8 {
        hpsort_eps(*ngk, gk, igk, eps8).map_err(PwKernelError::Sort)?;
        for nk in 1..=*ngk {
            let index = (nk - 1) as usize;
            gk[index] = k_plus_g_squared::<false>(k, g, || Ok(igk[index]))?;
        }
    }
    Ok(message)
}

/// Maximum local plane-wave count over the supplied k points (serial QE).
///
/// Unlike gk_sort, this counts the unrounded q2 and uses the original
/// square-root comparison on the rejected-vector branch. In particular,
/// gk_sort may report a capacity error for a sufficiently small cutoff.
pub fn n_plane_waves(
    gcutw: f64,
    nks: i32,
    xk: &FArray<f64, 2>,
    g: &FArray<f64, 2>,
    ngm: i32,
) -> Result<i32, PwKernelError> {
    let mut npwx = 0;
    for nk in 1..=nks {
        let mut npw = 0_i32;
        for ng in 1..=ngm {
            let k = cartesian_column(xk, nk)?;
            let q2 = k_plus_g_squared::<false>(&k, g, || Ok(ng))?;
            if q2 <= gcutw {
                npw = npw.checked_add(1).ok_or(PwKernelError::IntegerOverflow)?;
            } else {
                let vector = cartesian_column(g, ng)?;
                if dot(vector, vector).sqrt() > dot(k, k).sqrt() + gcutw.sqrt() {
                    break;
                }
            }
        }
        npwx = npwx.max(npw);
    }
    let npw = npwx;
    // UtilXlib/mp.f90: mp_min_i and mp_max_i have empty non-MPI bodies.
    // The intra-band minimum is before errore, the inter-pool maximum after.
    if npw == 0 && nks > 0 {
        return Err(PwKernelError::Qe(QeError {
            routine: "n_plane_waves",
            message: "Some processors have no plane waves! Wrong input  or too many processors for this job?",
            code: 1,
        }));
    }
    Ok(npwx)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis_vectors(values: &[f64]) -> FArray<f64, 2> {
        let data = values.iter().flat_map(|&x| [x, 0.0, 0.0]).collect();
        FArray::from_vec([3, values.len()], [1, 1], data).unwrap()
    }

    #[test]
    fn near_gamma_keeps_input_order_and_the_clamped_zero() {
        let g = axis_vectors(&[0.0, 1.0, -1.0, 2.0]);
        let mut ngk = -1;
        let mut igk = [-1; 5];
        let mut gk = [f64::NAN; 4];
        let message = gk_sort(
            &[0.00005, 0.0, 0.0],
            4,
            &g,
            2.0,
            &mut ngk,
            &mut igk,
            &mut gk,
        )
        .unwrap();
        assert_eq!(message, None);
        assert_eq!(ngk, 3);
        assert_eq!(igk, [1, 2, 3, 0, -1]);
        assert_eq!(gk[0].to_bits(), 0);
        assert!(gk[1] > gk[2]);
        assert_eq!(gk[3].to_bits(), 0);
    }

    #[test]
    fn nonzero_k_sorts_epsilon_ties_by_original_g_index() {
        let g = axis_vectors(&[0.0, 1.0, -1.0, -2.0]);
        let mut ngk = -1;
        let mut igk = [-1; 4];
        let mut gk = [0.0; 4];
        let k = [0.5 + 2.0_f64.powi(-30), 0.0, 0.0];
        let message = gk_sort(&k, 4, &g, 3.0, &mut ngk, &mut igk, &mut gk).unwrap();
        assert_eq!(
            message,
            Some(InfoMessage {
                routine: "gk_sort",
                message: "unexpected exit from do-loop",
            })
        );
        assert_eq!(ngk, 4);
        assert_eq!(igk, [1, 3, 2, 4]);
        assert!(gk[0] > gk[1] && gk[1] < gk[2] && gk[2] > gk[3]);
    }

    #[test]
    fn shifted_vector_is_recomputed_after_cutoff_rounding() {
        let g = axis_vectors(&[0.0, -1.0]);
        let k = [1.0 + 2.0_f64.powi(-20), 0.0, 0.0];
        let mut ngk = -1;
        let mut igk = [-1];
        let mut gk = [0.0];
        gk_sort(&k, 2, &g, 0.0, &mut ngk, &mut igk, &mut gk).unwrap();
        assert_eq!((ngk, igk), (1, [2]));
        assert_eq!(gk, [2.0_f64.powi(-40)]);

        // n_plane_waves counts unrounded values, even for this tiny cutoff.
        let xk = axis_vectors(&[k[0]]);
        assert_eq!(
            n_plane_waves(0.0, 1, &xk, &g, 2),
            Err(PwKernelError::Qe(QeError {
                routine: "n_plane_waves",
                message: "Some processors have no plane waves! Wrong input  or too many processors for this job?",
                code: 1,
            }))
        );
    }

    #[test]
    fn both_searches_exit_before_an_undefined_g_column() {
        let xk = axis_vectors(&[0.5]);
        let mut g = axis_vectors(&[0.0, -1.0, 2.0, 3.0]);
        g.set_undefined([1, 4]).unwrap();
        assert_eq!(n_plane_waves(0.25, 1, &xk, &g, 4), Ok(2));
        let mut ngk = 0;
        let mut igk = [0; 2];
        let mut gk = [0.0; 2];
        assert_eq!(
            gk_sort(&[0.5, 0.0, 0.0], 4, &g, 0.25, &mut ngk, &mut igk, &mut gk),
            Ok(None)
        );
        assert_eq!((ngk, igk, gk), (2, [1, 2], [0.25; 2]));
    }

    #[test]
    fn rejection_just_above_upper_bound_exhausts_within_eps8() {
        let g = axis_vectors(&[2.0 + 2.0_f64.powi(-31)]);
        let mut ngk = -1;
        let mut igk = [-1];
        let mut gk = [-1.0];
        let message = gk_sort(&[1.0, 0.0, 0.0], 1, &g, 1.0, &mut ngk, &mut igk, &mut gk).unwrap();
        assert!(message.is_some());
        assert_eq!((ngk, igk, gk), (0, [0], [0.0]));
    }

    #[test]
    fn capacity_failure_preserves_the_unsorted_prefix_and_overflow_count() {
        let g = axis_vectors(&[0.0, 1.0, -1.0, 2.0]);
        let mut ngk = -1;
        let mut igk = [-1; 2];
        let mut gk = [-1.0; 2];
        let failure = gk_sort(&[0.75, 0.0, 0.0], 4, &g, 4.0, &mut ngk, &mut igk, &mut gk);
        assert_eq!(
            failure,
            Err(PwKernelError::Qe(QeError {
                routine: "gk_sort",
                message: "array gk out-of-bounds",
                code: 1,
            }))
        );
        assert_eq!((ngk, igk, gk), (3, [1, 2], [0.5625, 3.0625]));
    }
}
