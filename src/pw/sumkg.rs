//! QE 7.6 `PW/src/sumkg.f90` in a serial build.
//! Copyright (C) 2001-2003 PWSCF group. GPL-2.0-or-later.
//! Rust translation, 2026-12-30.
//!
//! Supply all k points with their symmetry weights. Only MPI builds of QE
//! reduce the resulting scalar across pools.

use super::PwKernelError;
use crate::fortran::FArray;
use crate::smearing::{w0gauss, w2gauss, wgauss};

/// Group the six QE arguments shared by the Fermi search and band sums.
/// The explicit extents select the active region of the original arrays.
#[derive(Clone, Copy, Debug)]
pub struct BandGrid<'a> {
    /// Band energies in Ry, with the band index varying fastest.
    pub et: &'a FArray<f64, 2>,
    pub nbnd: i32,
    pub nks: i32,
    pub wk: &'a FArray<f64, 1>,
    /// Zero selects all k points without reading the spin labels.
    pub is: i32,
    pub isk: &'a FArray<i32, 1>,
}

pub(super) fn selected_spin(ik: i32, is: i32, isk: &FArray<i32, 1>) -> Result<bool, PwKernelError> {
    Ok(is == 0 || *isk.get(isk.rebase([ik])?)? == is)
}

pub(super) fn smearing_argument(
    e: f64,
    et: &FArray<f64, 2>,
    ibnd: i32,
    ik: i32,
    degauss: f64,
) -> Result<f64, PwKernelError> {
    Ok((e - *et.get(et.rebase([ibnd, ik])?)?) / degauss)
}

// ORDER selects both the smearing function and the final energy scaling.
// QE completes the unweighted band sum before reading wk, including when
// the band loop is empty. The chain rule applies after the k-point sum.
fn band_sum<const ORDER: usize>(
    bands: &BandGrid<'_>,
    degauss: f64,
    ngauss: i32,
    e: f64,
) -> Result<f64, PwKernelError> {
    const { assert!(ORDER <= 2) };
    let BandGrid {
        et,
        nbnd,
        nks,
        wk,
        is,
        isk,
    } = *bands;
    let mut sumkg = 0.0;
    for ik in 1..=nks {
        let mut sum1 = 0.0;
        if !selected_spin(ik, is, isk)? {
            continue;
        }
        for ibnd in 1..=nbnd {
            let x = smearing_argument(e, et, ibnd, ik, degauss)?;
            sum1 += match ORDER {
                0 => wgauss(x, ngauss),
                1 => w0gauss(x, ngauss).map_err(PwKernelError::Qe)?,
                _ => w2gauss(x, ngauss).map_err(PwKernelError::Qe)?,
            };
        }
        sumkg += *wk.get(wk.rebase([ik])?)? * sum1;
    }
    Ok(match ORDER {
        0 => sumkg,
        1 => sumkg * (1.0 / degauss),
        _ => sumkg * (1.0 / degauss).powi(2),
    })
}

/// Electron count at the trial energy `e` in Ry.
pub fn sumkg(
    bands: &BandGrid<'_>,
    degauss: f64,
    ngauss: i32,
    e: f64,
) -> Result<f64, PwKernelError> {
    band_sum::<0>(bands, degauss, ngauss, e)
}

/// First energy derivative of the electron count, in inverse Ry.
pub fn sumkg1(
    bands: &BandGrid<'_>,
    degauss: f64,
    ngauss: i32,
    e: f64,
) -> Result<f64, PwKernelError> {
    band_sum::<1>(bands, degauss, ngauss, e)
}

/// Second energy derivative of the electron count, in inverse Ry squared.
pub fn sumkg2(
    bands: &BandGrid<'_>,
    degauss: f64,
    ngauss: i32,
    e: f64,
) -> Result<f64, PwKernelError> {
    band_sum::<2>(bands, degauss, ngauss, e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::QeError;
    use crate::fortran::ArrayError;

    #[test]
    fn inactive_spin_never_reads_its_energies_or_weight() {
        let isk = FArray::from_vec([2], [-1], vec![1, 2]).unwrap();
        let mut wk = FArray::uninitialized([2], [0]).unwrap();
        let mut et = FArray::uninitialized([2, 2], [1, 0]).unwrap();
        wk.set([0], 0.25).unwrap();
        et.set([1, 0], 1.0).unwrap();
        et.set([2, 0], -100.0).unwrap();
        let bands = BandGrid {
            et: &et,
            nbnd: 2,
            nks: 2,
            wk: &wk,
            is: 1,
            isk: &isk,
        };
        assert_eq!(sumkg(&bands, 0.125, -99, 1.0), Ok(0.375));
        assert_eq!(sumkg1(&bands, 0.125, -99, 1.0), Ok(0.5));
        let slope = sumkg2(&bands, 0.125, -99, 1.125).unwrap();
        assert_eq!(slope, 16.0 * w2gauss(1.0, -99).unwrap());
        assert!(slope < 0.0);
    }

    #[test]
    fn derivatives_report_the_first_reached_error() {
        let isk = FArray::uninitialized([1], [1]).unwrap();
        let wk = FArray::uninitialized([1], [1]).unwrap();
        let et = FArray::from_vec([1, 1], [1, 1], vec![0.0]).unwrap();
        let bands = BandGrid {
            et: &et,
            nbnd: 1,
            nks: 1,
            wk: &wk,
            is: 0,
            isk: &isk,
        };
        for evaluate in [sumkg1, sumkg2] {
            let run = |nbnd| evaluate(&BandGrid { nbnd, ..bands }, 0.5, 11, 0.0);
            assert!(matches!(
                run(1),
                Err(PwKernelError::Qe(QeError { code: 11, .. }))
            ));
            assert_eq!(
                run(0),
                Err(PwKernelError::Array(ArrayError::UndefinedElement {
                    offset: 0
                }))
            );
        }
    }
}
