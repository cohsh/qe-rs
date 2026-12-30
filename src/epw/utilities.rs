//! QE 7.6 `EPW/src/utilities/utilities.f90`, serial functions.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2010-2016 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! GPL-2.0-or-later. Rust translation, 2026-12-29.
//! Linear mixing, Padé continuation and degenerate-band averages added 2026-12-30.

use super::interpolation::{InterpolationError, Z, require};
use crate::blas::rotations::divide;
use crate::constants::eps6;
use crate::diagnostics::{InfoMessage, QeError};
use crate::fortran::{ArrayError, Complex64, FArray, extent, workspace};
use crate::precision::{complex_difference, complex_product, complex_quotient, complex_sum};
use crate::smearing::{w0gauss, wgauss};

#[derive(Debug, Eq, PartialEq)]
pub enum MixError {
    Array(ArrayError),
    BroydenRequired,
}

crate::diagnostics::wrap_errors!(MixError, Array(ArrayError));

impl std::fmt::Display for MixError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "mix_wrap: {self:?}")
    }
}

impl std::error::Error for MixError {}

/// Linear branch of the superconducting gap mixer. The caller supplies
/// icoulomb from the input module. The Broyden branch and its history
/// arguments require the symmetric factorization and inverse.
pub fn mix_wrap(
    ndim: i32,
    deltaout: &FArray<f64, 1>,
    deltain: &mut FArray<f64, 1>,
    alphamix: f64,
    iter: i32,
    icoulomb: i32,
) -> Result<(), MixError> {
    if alphamix < 0.0 {
        let early = (icoulomb == 1 && iter <= 5) || iter <= 3;
        let mixf = if early && alphamix < -0.2 {
            -0.2
        } else {
            alphamix
        };
        mix_linear(ndim, deltaout, deltain, mixf)?;
        Ok(())
    } else {
        Err(MixError::BroydenRequired)
    }
}

/// Update the previous iterate, leaving the new data and any suffix unchanged.
pub fn mix_linear(
    ndim: i32,
    arout: &FArray<f64, 1>,
    arin: &mut FArray<f64, 1>,
    mixf: f64,
) -> Result<(), ArrayError> {
    for i in 1..=ndim {
        let index = arin.rebase([i])?;
        let mixed =
            (1.0 - mixf.abs()) * *arin.get(index)? + mixf.abs() * *arout.get(arout.rebase([i])?)?;
        arin.set(index, mixed)?;
    }
    Ok(())
}

/// Vidberg–Serene continued-fraction coefficients. Return one diagnostic
/// for each NaN coefficient in the original WRITE order and keep fitting.
#[allow(non_snake_case, reason = "Retain the EPW order argument")]
pub fn pade_coeff(
    N: i32,
    z: &FArray<Complex64, 1>,
    u: &FArray<Complex64, 1>,
    a: &mut FArray<Complex64, 1>,
) -> Result<Vec<InfoMessage>, ArrayError> {
    let mut warnings = Vec::new();
    for i in 0..extent(N) {
        a.set_linear_undefined(i)?;
    }
    let mut g = FArray::uninitialized([extent(N), extent(N)], [1, 1])?;
    for p in 1..=N {
        if p == 1 {
            for i in 1..=N {
                g.set([p, i], *u.get(u.rebase([i])?)?)?;
            }
        } else {
            for i in p..=N {
                let previous = *g.get([p - 1, i])?;
                let tmp1 = complex_quotient(*g.get([p - 1, p - 1])?, previous);
                // The original self-division is observable at zero and under rounding.
                let tmp2 = complex_quotient(previous, previous);
                let difference =
                    complex_difference(*z.get(z.rebase([i])?)?, *z.get(z.rebase([p - 1])?)?);
                g.set(
                    [p, i],
                    complex_quotient(complex_difference(tmp1, tmp2), difference),
                )?;
            }
        }
        let coefficient = *g.get([p, p])?;
        a.set(a.rebase([p])?, coefficient)?;
        let (ar, ai) = (coefficient.re, coefficient.im);
        if ar.is_nan() || ai.is_nan() {
            warnings.push(InfoMessage {
                routine: "pade_coeff",
                message: "One or more Pade coefficients are NaN",
            });
        }
    }
    Ok(warnings)
}

/// Evaluate the fitted fraction at w, preserving the two previous
/// numerator and denominator values at their zero-based EPW indices.
#[allow(non_snake_case, reason = "Retain the EPW order argument")]
pub fn pade_eval(
    N: i32,
    z: &FArray<Complex64, 1>,
    a: &FArray<Complex64, 1>,
    w: Complex64,
) -> Result<Complex64, ArrayError> {
    let mut acap = FArray::uninitialized([extent(N) + 1], [0])?;
    let mut bcap = FArray::uninitialized([extent(N) + 1], [0])?;
    acap.set([0], Complex64::default())?;
    acap.set([1], *a.get(a.rebase([1])?)?)?;
    bcap.set([0], Complex64::from_real(1.0))?;
    bcap.set([1], Complex64::from_real(1.0))?;
    for i in 2..=N {
        let difference = complex_difference(w, *z.get(z.rebase([i - 1])?)?);
        let factor = complex_product(difference, *a.get(a.rebase([i])?)?);
        for values in [&mut acap, &mut bcap] {
            let term = complex_product(factor, *values.get([i - 2])?);
            values.set([i], complex_sum(*values.get([i - 1])?, term))?;
        }
    }
    let padapp = complex_quotient(*acap.get([N])?, *bcap.get([N])?);
    Ok(padapp)
}

/// EPW occupation for energy `e` relative to the chemical potential.
/// The temperature is in energy units. At zero temperature the level at
/// the chemical potential is half occupied.
#[allow(non_snake_case, reason = "Preserve the EPW temperature argument")]
pub fn fermi_dirac(e: f64, T: f64) -> f64 {
    if T > 0.0 {
        let x = e / T;
        wgauss(-x, -99)
    } else if e > 0.0 {
        0.0
    } else if e < 0.0 {
        1.0
    } else {
        0.5
    }
}

/// Distinguish a QE smearing diagnostic from an invalid Rust array access.
#[derive(Debug, Eq, PartialEq)]
pub enum DosError {
    Qe(QeError),
    Array(ArrayError),
}

crate::diagnostics::wrap_errors!(DosError, Qe(QeError), Array(ArrayError));

impl std::fmt::Display for DosError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "dos_ef_seq: {self:?}")
    }
}

impl std::error::Error for DosError {}

/// Density of states at `ef`, in states per Ry per unit cell.
/// The serial sum uses the given k-point weights, with bands varying fastest.
/// The energy difference has the opposite sign to the one in PW gweights_only.
pub fn dos_ef_seq(
    ngauss: i32,
    degauss: f64,
    ef: f64,
    et: &FArray<f64, 2>,
    wk: &FArray<f64, 1>,
    nks: i32,
    nbnd: i32,
) -> Result<f64, DosError> {
    let mut dos_ef_seq = 0.0;
    for ik in 1..=nks {
        for ibnd in 1..=nbnd {
            let weight = *wk.get(wk.rebase([ik])?)?;
            let energy = *et.get(et.rebase([ibnd, ik])?)?;
            dos_ef_seq += weight * w0gauss((energy - ef) / degauss, ngauss)? / degauss;
        }
    }
    Ok(dos_ef_seq)
}

// Each band sees the same unmodified input column. Equality at eps6 is
// excluded, and a chain of near neighbours is not a single energy block.
fn average<T: Copy + Default>(
    array: &mut FArray<T, 3>,
    etf_all: &FArray<f64, 2>,
    ibndmin: i32,
    add: impl Fn(T, T) -> T,
    quotient: impl Fn(T, f64) -> T,
) -> Result<(), InterpolationError> {
    let [nbndfst, nktotf, nstemp] = array.shape();
    let [nbndsub, nkqtotf] = etf_all.shape();
    if array.is_empty() {
        return Ok(());
    }
    let first = usize::try_from(ibndmin)
        .ok()
        .and_then(|i| i.checked_sub(1))
        .ok_or(InterpolationError::Invalid("ibndmin"))?;
    require(
        first <= nbndsub && nbndfst <= nbndsub - first && nktotf <= nkqtotf.div_ceil(2),
        "etf_all",
    )?;
    let energies = etf_all.as_defined_slice()?;
    let mut array_tmp = workspace(nbndfst, ArrayError::AllocationFailure)?;
    let values = array.defined_prefix_mut(array.len())?;
    for itemp in 0..nstemp {
        for ik in 0..nktotf {
            let ikk = 2 * ik;
            let energy = &energies[first + ikk * nbndsub..][..nbndfst];
            let column = &mut values[(ik + itemp * nktotf) * nbndfst..][..nbndfst];
            for (ibnd, &ekk) in energy.iter().enumerate() {
                let mut tmp = T::default();
                let mut n = 0_i32;
                for (&ekk1, &value) in energy.iter().zip(column.iter()) {
                    if (ekk1 - ekk).abs() < eps6 {
                        n += 1;
                        tmp = add(tmp, value);
                    }
                }
                array_tmp[ibnd] = quotient(tmp, f64::from(n));
            }
            column.copy_from_slice(&array_tmp);
        }
    }
    Ok(())
}

pub fn degenerate_average_cmplx(
    array: &mut Z<3>,
    etf_all: &FArray<f64, 2>,
    ibndmin: i32,
) -> Result<(), InterpolationError> {
    average(array, etf_all, ibndmin, complex_sum, divide)
}
pub fn degenerate_average_real(
    array: &mut FArray<f64, 3>,
    etf_all: &FArray<f64, 2>,
    ibndmin: i32,
) -> Result<(), InterpolationError> {
    average(array, etf_all, ibndmin, |x, y| x + y, |x, y| x / y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_mix_uses_the_coulomb_iteration_boundary() {
        let deltaout = FArray::from_vec([2], [-2], vec![10., -1.]).unwrap();
        for (icoulomb, iter, expected) in [(0, 3, 2.), (0, 4, 5.), (1, 5, 2.), (1, 6, 5.)] {
            let mut deltain = FArray::from_vec([2], [3], vec![0., 9.]).unwrap();
            mix_wrap(1, &deltaout, &mut deltain, -0.5, iter, icoulomb).unwrap();
            assert_eq!(deltain.as_defined_slice().unwrap(), &[expected, 9.]);
            assert_eq!(
                mix_wrap(1, &deltaout, &mut deltain, -0., iter, icoulomb),
                Err(MixError::BroydenRequired)
            );
            assert_eq!(deltain.as_defined_slice().unwrap(), &[expected, 9.]);
        }
    }

    #[test]
    fn two_point_fraction_reproduces_a_simple_pole() {
        let real = Complex64::from_real;
        let z = FArray::from_vec([2], [0], vec![real(0.), real(1.)]).unwrap();
        let u = FArray::from_vec([2], [1], vec![real(2.), real(1.)]).unwrap();
        let mut a = FArray::uninitialized([2], [-1]).unwrap();
        assert!(pade_coeff(2, &z, &u, &mut a).unwrap().is_empty());
        assert_eq!(pade_eval(2, &z, &a, real(3.)), Ok(real(0.5)));
        assert!(pade_eval(0, &z, &a, real(1.)).is_err());
    }

    #[test]
    fn zero_sample_warns_and_continues() {
        let z = FArray::from_vec([3], [1], vec![Complex64::default(); 3]).unwrap();
        let mut a = FArray::uninitialized([3], [1]).unwrap();
        let warnings = pade_coeff(3, &z, &z, &mut a).unwrap();
        assert_eq!(warnings.len(), 2);
        assert!(a.get([3]).unwrap().re.is_nan());
    }

    #[test]
    fn zero_temperature_and_exponential_boundary() {
        for temperature in [0.0, -1.0] {
            for (energy, occupation) in [(-1.0, 1.0), (-0.0, 0.5), (0.0, 0.5), (1.0, 0.0)] {
                assert_eq!(fermi_dirac(energy, temperature), occupation);
            }
        }
        assert!(fermi_dirac(100.0, 0.5) > 0.0);
        assert_eq!(fermi_dirac(101.0, 0.5), 0.0);
    }

    #[test]
    fn density_normalization_and_first_active_smearing_error() {
        let et = FArray::from_vec([2, 1], [-1, 3], vec![1.0, 1.0]).unwrap();
        let wk = FArray::from_vec([1], [0], vec![0.75]).unwrap();
        let at_level = |order, nbnd| dos_ef_seq(order, 0.125, 1.0, &et, &wk, 1, nbnd);
        assert_eq!(at_level(-99, 2), Ok(3.0));
        assert_eq!(at_level(11, 0), Ok(0.0));
        assert!(matches!(at_level(11, 1), Err(DosError::Qe(_))));
        assert!(matches!(at_level(0, 3), Err(DosError::Array(_))));
    }
}
