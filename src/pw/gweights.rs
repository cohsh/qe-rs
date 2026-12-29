//! `gweights_only` from QE 7.6 `PW/src/gweights.f90`.
//! Copyright (C) 2001-2014 Quantum ESPRESSO group. GPL-2.0-or-later.
//! Rust translation, 2026-12-29.

use super::PwKernelError;
use crate::fortran::FArray;
use crate::smearing::{w1gauss, wgauss};

/// Compute band weights and the variational energy correction at a given
/// Fermi energy. The supplied k points already carry their symmetry weights.
/// The energies and smearing width use Ry. The first matrix index is the band.
/// Selecting one spin leaves every other column of `wg` unchanged.
#[allow(clippy::too_many_arguments, reason = "Preserve the QE argument list")]
pub fn gweights_only(
    nks: i32,
    wk: &FArray<f64, 1>,
    is: i32,
    isk: &FArray<i32, 1>,
    nbnd: i32,
    nelec: f64,
    degauss: f64,
    ngauss: i32,
    et: &FArray<f64, 2>,
    ef: f64,
    demet: &mut f64,
    wg: &mut FArray<f64, 2>,
) -> Result<(), PwKernelError> {
    // QE retains nelec in the interface even when ef is supplied.
    let _ = nelec;
    *demet = 0.0;
    for kpoint in 1..=nks {
        if is != 0 && *isk.get(isk.rebase([kpoint])?)? != is {
            continue;
        }
        for ibnd in 1..=nbnd {
            let weight = *wk.get(wk.rebase([kpoint])?)?;
            let x = (ef - *et.get(et.rebase([ibnd, kpoint])?)?) / degauss;
            wg.set(wg.rebase([ibnd, kpoint])?, weight * wgauss(x, ngauss))?;
            *demet += weight * degauss * w1gauss(x, ngauss);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fortran::ArrayError;

    #[test]
    fn spin_passes_preserve_other_columns_and_reset_the_correction() {
        let wk = FArray::from_vec([2], [0], vec![0.25, 0.75]).unwrap();
        let isk = FArray::from_vec([2], [-2], vec![1, 2]).unwrap();
        let mut et = FArray::uninitialized([2, 2], [0, 1]).unwrap();
        let mut wg = FArray::from_vec([2, 2], [1, 0], vec![9.0, 8.0, 7.0, 6.0]).unwrap();
        let mut demet = 11.0;
        let run = |is, et: &FArray<_, 2>, demet: &mut f64, wg: &mut FArray<_, 2>| {
            gweights_only(2, &wk, is, &isk, 2, 1.0, 0.5, -99, et, 1.0, demet, wg).unwrap();
        };
        // The second spin's energies are still undefined on the first call.
        et.set([0, 1], 1.0).unwrap();
        et.set([1, 1], -100.0).unwrap();
        run(1, &et, &mut demet, &mut wg);
        assert_eq!(wg.as_defined_slice().unwrap(), &[0.125, 0.25, 7.0, 6.0]);
        assert_eq!(demet, -0.125 * std::f64::consts::LN_2);

        et.set([0, 2], 102.0).unwrap();
        et.set([1, 2], 1.0).unwrap();
        run(2, &et, &mut demet, &mut wg);
        assert_eq!(wg.as_defined_slice().unwrap(), &[0.125, 0.25, 0.0, 0.375]);
        assert_eq!(demet, -0.375 * std::f64::consts::LN_2);
    }

    #[test]
    fn all_spins_skip_labels_and_keep_stores_before_an_undefined_energy() {
        let wk = FArray::from_vec([1], [1], vec![2.0]).unwrap();
        let isk = FArray::uninitialized([1], [1]).unwrap();
        let mut et = FArray::uninitialized([2, 1], [1, 1]).unwrap();
        et.set([1, 1], 0.0).unwrap();
        let mut wg = FArray::uninitialized([2, 1], [1, 1]).unwrap();
        let mut demet = 100.0;
        let result = gweights_only(
            1, &wk, 0, &isk, 2, 1.0, 0.5, -99, &et, 0.0, &mut demet, &mut wg,
        );
        assert_eq!(
            result,
            Err(PwKernelError::Array(ArrayError::UndefinedElement {
                offset: 1
            }))
        );
        assert_eq!(wg.get([1, 1]), Ok(&1.0));
        assert_eq!(
            wg.get([2, 1]),
            Err(ArrayError::UndefinedElement { offset: 1 })
        );
        assert_eq!(demet, -std::f64::consts::LN_2);
    }
}
