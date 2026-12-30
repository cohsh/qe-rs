//! Integer occupations from QE 7.6 `PW/src/iweights.f90` and the insulator
//! branches of `PW/src/weights.f90`. Rust translation, 2026-12-30.
//! Copyright (C) 2001 PWSCF group and (C) 2001-2016 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later.
//!
//! The serial caller supplies all k points. The inter-pool maximum and
//! recovery need no communication. Fixed input occupations, tetrahedra
//! and metallic smearing use other branches of the original driver.

use super::nint;
use super::sumkg::selected_spin;
use super::{BandGrid, PwKernelError};
use crate::fortran::FArray;

/// Fill the selected spin in band-major order. Preserve the other columns
/// for a second spin pass, as required by the enclosing QE routines.
/// No energy is read when constructing integer occupations.
pub fn iweights_only(
    bands: &BandGrid<'_>,
    nelec: f64,
    noncolin: bool,
    wg: &mut FArray<f64, 2>,
) -> Result<(), PwKernelError> {
    let BandGrid {
        nks,
        wk,
        is,
        isk,
        nbnd,
        ..
    } = *bands;
    let degspin = if noncolin || is != 0 { 1.0 } else { 2.0 };
    for kpoint in 1..=nks {
        if !selected_spin(kpoint, is, isk)? {
            continue;
        }
        for ibnd in 1..=nbnd {
            // NINT precedes the division by the spin degeneracy. Even an
            // invalid electron count is immaterial if no band is reached.
            let count = nint(nelec)?;
            let weight = if f64::from(ibnd) <= f64::from(count) / degspin {
                *wk.get(wk.rebase([kpoint])?)?
            } else {
                0.0
            };
            wg.set(wg.rebase([ibnd, kpoint])?, weight)?;
        }
    }
    Ok(())
}

/// Compute integer occupations, then find the highest occupied energy
/// in Ry. The reference sentinel survives when no positive weight exists.
#[allow(non_snake_case, reason = "Keep the QE output argument Ef")]
pub fn iweights(
    bands: &BandGrid<'_>,
    nelec: f64,
    noncolin: bool,
    Ef: &mut f64,
    wg: &mut FArray<f64, 2>,
) -> Result<(), PwKernelError> {
    iweights_only(bands, nelec, noncolin, wg)?;
    let BandGrid {
        nks,
        is,
        isk,
        et,
        nbnd,
        ..
    } = *bands;
    *Ef = -1.0e20;
    for kpoint in 1..=nks {
        if !selected_spin(kpoint, is, isk)? {
            continue;
        }
        for ibnd in 1..=nbnd {
            let index = [ibnd, kpoint];
            if *wg.get(wg.rebase(index)?)? > 0.0 {
                *Ef = (*Ef).max(*et.get(et.rebase(index)?)?);
            }
        }
    }
    Ok(())
}

/// The integer-occupation branch of the serial PW driver. A pair of
/// populations selects the separate up and down Fermi-energy path.
/// The global driver sets the spin labels itself, overriding `BandGrid.is`.
#[derive(Clone, Copy, Debug)]
pub struct IntegerWeights {
    pub noncolin: bool,
    pub nelec: f64,
    pub two_fermi_energies: Option<(f64, f64)>,
    pub ef: f64,
    pub ef_up: f64,
    pub ef_dw: f64,
    pub demet: f64,
}

impl IntegerWeights {
    /// Update the occupations and the active Fermi energies.
    pub fn weights(
        &mut self,
        bands: &BandGrid<'_>,
        wg: &mut FArray<f64, 2>,
    ) -> Result<(), PwKernelError> {
        self.fill(bands, wg, true)
    }

    /// Update the occupations without reading or replacing Fermi energies.
    pub fn weights_only(
        &mut self,
        bands: &BandGrid<'_>,
        wg: &mut FArray<f64, 2>,
    ) -> Result<(), PwKernelError> {
        self.fill(bands, wg, false)
    }

    fn fill(
        &mut self,
        bands: &BandGrid<'_>,
        wg: &mut FArray<f64, 2>,
        solve: bool,
    ) -> Result<(), PwKernelError> {
        self.demet = 0.0;
        let mut pass = |is, nelec, ef: &mut f64| {
            let selected = BandGrid { is, ..*bands };
            if solve {
                iweights(&selected, nelec, self.noncolin, ef, wg)
            } else {
                iweights_only(&selected, nelec, self.noncolin, wg)
            }
        };
        if let Some((nelup, neldw)) = self.two_fermi_energies {
            pass(1, nelup, &mut self.ef_up)?;
            pass(2, neldw, &mut self.ef_dw)?;
            if solve {
                self.ef = (self.ef_up + self.ef_dw) / 2.0;
            }
        } else {
            pass(0, self.nelec, &mut self.ef)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fortran::ArrayError;

    #[test]
    fn half_tie_rounds_before_degeneracy_and_skips_zero_weight_energies() {
        let wk = FArray::from_vec([2], [0], vec![2.0, -0.0]).unwrap();
        let isk = FArray::uninitialized([2], [1]).unwrap();
        let mut et = FArray::uninitialized([3, 2], [-1, 0]).unwrap();
        et.set([-1, 0], -4.0).unwrap();
        let bands = BandGrid {
            et: &et,
            nbnd: 3,
            nks: 2,
            wk: &wk,
            is: 0,
            isk: &isk,
        };
        let mut wg = FArray::uninitialized([3, 2], [0, -1]).unwrap();
        let mut ef = 9.0;
        iweights(&bands, 1.5, false, &mut ef, &mut wg).unwrap();
        assert_eq!(ef, -4.0);
        assert_eq!(wg.get([0, -1]), Ok(&2.0));
        assert_eq!(wg.get([0, 0]).unwrap().to_bits(), (-0.0_f64).to_bits());
        // The first pass fills all columns before an energy read can fail.
        assert_eq!(
            iweights(&bands, 1.5, true, &mut ef, &mut wg),
            Err(PwKernelError::Array(ArrayError::UndefinedElement {
                offset: 1
            }))
        );
        assert_eq!(wg.get([1, -1]), Ok(&2.0));
        assert_eq!(wg.get([1, 0]).unwrap().to_bits(), (-0.0_f64).to_bits());
        assert_eq!(ef, -4.0);
    }

    #[test]
    fn spin_passes_preserve_unselected_columns_and_unreached_inputs() {
        let wk = FArray::uninitialized([2], [1]).unwrap();
        let isk = FArray::from_vec([2], [1], vec![2, 1]).unwrap();
        let et = FArray::uninitialized([1, 2], [1, 1]).unwrap();
        let mut bands = BandGrid {
            et: &et,
            nbnd: 1,
            nks: 2,
            wk: &wk,
            is: 1,
            isk: &isk,
        };
        let mut wg = FArray::from_vec([1, 2], [1, 1], vec![7.0, 5.0]).unwrap();
        let mut ef = 3.0;
        iweights(&bands, 0.0, false, &mut ef, &mut wg).unwrap();
        assert_eq!(ef, -1.0e20);
        assert_eq!(wg.as_defined_slice().unwrap(), &[7.0, 0.0]);
        bands.is = 3;
        iweights_only(&bands, f64::NAN, false, &mut wg).unwrap();
        bands.is = 2;
        assert_eq!(
            iweights_only(&bands, f64::NAN, false, &mut wg),
            Err(PwKernelError::IntegerOverflow)
        );
        assert_eq!(wg.as_defined_slice().unwrap(), &[7.0, 0.0]);
    }
}
