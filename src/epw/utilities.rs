//! QE 7.6 `EPW/src/utilities/utilities.f90`, serial functions.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2010-2016 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! GPL-2.0-or-later. Rust translation, 2026-12-29.
//! Mixing, Padé continuation, degeneracy and velocity broadening added 2026-12-30.

use super::interpolation::{InterpolationError, Z, require};
use crate::blas::rotations::divide;
use crate::cell::dot;
use crate::constants::{RYTOEV, eps4, eps6, eps16, tpi};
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

pub(super) fn degenerate(
    levels: &[f64],
    level: f64,
    tolerance: f64,
) -> impl Iterator<Item = usize> + '_ {
    levels
        .iter()
        .enumerate()
        .filter_map(move |(j, &e)| ((e - level).abs() < tolerance).then_some(j))
}

fn window(ibndmin: i32, nbndfst: usize, nbndsub: usize) -> Result<usize, InterpolationError> {
    let first = usize::try_from(ibndmin)
        .ok()
        .and_then(|i| i.checked_sub(1))
        .ok_or(InterpolationError::Invalid("ibndmin"))?;
    require(first <= nbndsub && nbndfst <= nbndsub - first, "etf_all")?;
    Ok(first)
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
    let first = window(ibndmin, nbndfst, nbndsub)?;
    require(nktotf <= nkqtotf.div_ceil(2), "etf_all")?;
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
                for j in degenerate(energy, ekk, eps6) {
                    n += 1;
                    tmp = add(tmp, column[j]);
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

const RYD2MEV: f64 = RYTOEV * 1.0e3;
const MINIMUM_WIDTH: f64 = 1. / RYD2MEV;
pub(super) type Point = [f64; 3];
pub(super) type Lattice = [Point; 3];

impl From<DosError> for InterpolationError {
    fn from(value: DosError) -> Self {
        match value {
            DosError::Array(e) => e.into(),
            DosError::Qe(e) => e.into(),
        }
    }
}

pub(super) fn per_spin(
    ngaussw: i32,
    degaussw: f64,
    ef0: f64,
    etf: &FArray<f64, 2>,
    wkf: &FArray<f64, 1>,
) -> Result<f64, InterpolationError> {
    let [nbndsub, nkqf] = etf.shape();
    require(wkf.len() == nkqf, "wkf")?;
    let n = crate::w90_matrix::dimension;
    Ok(crate::ph::dos_ef(ngaussw, degaussw, ef0, etf, wkf, n(nkqf)?, n(nbndsub)?)? / 2.)
}

/// DOS at the requested temperature's Fermi energy, in states per spin per Ry.
pub fn compute_dos(
    ngaussw: i32,
    degaussw: f64,
    ef0: f64,
    etf: &FArray<f64, 2>,
    wkf: &FArray<f64, 1>,
) -> Result<f64, InterpolationError> {
    let width = if degaussw.abs() < eps16 {
        MINIMUM_WIDTH
    } else {
        degaussw
    };
    per_spin(ngaussw, width, ef0, etf, wkf)
}

/// Active bands in the interleaved k and k+q arrays. The first band is one-based.
pub struct Bands<'a> {
    pub etf: &'a FArray<f64, 2>,
    pub vmef: &'a Z<4>,
    pub ibndmin: i32,
    pub nbndfst: usize,
}

pub(super) struct BandState<'a> {
    pub energies: &'a [f64],
    pub active: &'a [f64],
    pub velocity: Vec<Point>,
}

pub(super) fn k_columns(
    etf: &FArray<f64, 2>,
) -> Result<impl Iterator<Item = &[f64]>, InterpolationError> {
    let [n, nkqf] = etf.shape();
    require(n > 0 && nkqf % 2 == 0, "etf")?;
    Ok(etf.as_defined_slice()?.chunks_exact(n).step_by(2))
}

fn diagonal(data: &[Complex64], n: usize, first: usize, count: usize) -> Vec<Point> {
    (first..first + count)
        .map(|j| {
            let offset = 3 * (j + n * j);
            std::array::from_fn(|axis| data[offset + axis].re)
        })
        .collect()
}

impl Bands<'_> {
    pub(super) fn states(&self) -> Result<impl Iterator<Item = BandState<'_>>, InterpolationError> {
        let [n, nkqf] = self.etf.shape();
        require(
            n > 0 && nkqf > 0 && nkqf % 2 == 0 && self.vmef.shape() == [3, n, n, nkqf],
            "vmef",
        )?;
        let first = window(self.ibndmin, self.nbndfst, n)?;
        let states = self.etf.as_defined_slice()?.chunks_exact(n);
        let velocities = self.vmef.as_defined_slice()?.chunks_exact(3 * n * n);
        Ok(states
            .zip(velocities)
            .map(move |(energies, data)| BandState {
                energies,
                active: &energies[first..][..self.nbndfst],
                velocity: diagonal(data, n, first, self.nbndfst),
            }))
    }

    fn vmek(&self, ik: usize) -> Result<Vec<Point>, InterpolationError> {
        let ikk = ik.checked_mul(2).ok_or(ArrayError::SizeOverflow)?;
        let mut states = self.states()?;
        let k = states.nth(ikk).ok_or(InterpolationError::Invalid("ik"))?;
        // The source groups bands using k energies and reads k+q velocities.
        Ok(mean_velocity(
            k.active,
            &states.next().expect("paired state").velocity,
            eps4,
        ))
    }
}

fn mean_velocity(levels: &[f64], data: &[Point], tolerance: f64) -> Vec<Point> {
    levels
        .iter()
        .map(|&level| {
            let mut total = [0.; 3];
            let mut count = 0;
            for j in degenerate(levels, level, tolerance) {
                count += 1;
                for (s, x) in total.iter_mut().zip(data[j]) {
                    *s += x;
                }
            }
            total.map(|x| x / f64::from(count as f32))
        })
        .collect()
}

pub struct Broadening<'a> {
    pub alat: f64,
    pub bg: &'a Lattice,
    pub mesh: [i32; 3],
}
impl Broadening<'_> {
    fn width(&self, velocity: Point, impurity: bool) -> f64 {
        if dot(velocity, velocity).sqrt() < 1.0e-40 {
            return MINIMUM_WIDTH;
        }
        let eta_tmp = std::array::from_fn::<_, 3, _>(|i| {
            (tpi / self.alat) * (dot(velocity, self.bg[i]) / f64::from(self.mesh[i])).abs()
        });
        let eta = if impurity {
            1. / 12_f64.sqrt() * (1. / 3.) * (eta_tmp[0] + eta_tmp[1] + eta_tmp[2])
        } else {
            0.5 * dot(eta_tmp, eta_tmp).sqrt() / 12_f64.sqrt()
        };
        if eta * RYD2MEV < 1. {
            MINIMUM_WIDTH
        } else {
            eta
        }
    }
    /// One zero-based k pair. EPW defines only this slice of the output.
    pub fn broadening(
        &self,
        bands: &Bands<'_>,
        ik: usize,
        w: &[f64],
        vmefp: &Z<3>,
    ) -> Result<FArray<f64, 2>, InterpolationError> {
        let n = w.len();
        require(vmefp.shape() == [3, n, n], "vmefp")?;
        let vmeq = mean_velocity(w, &diagonal(vmefp.as_defined_slice()?, n, 0, n), eps6);
        let mut eta = FArray::uninitialized([n, bands.nbndfst], [1; 2])?;
        for (ibnd, vmek) in bands.vmek(ik)?.into_iter().enumerate() {
            for (imode, &freq) in w.iter().enumerate() {
                let width = if freq > 0. {
                    let diff = std::array::from_fn(|i| vmeq[imode][i] / (2. * freq) - vmek[i]);
                    self.width(diff, false)
                } else {
                    MINIMUM_WIDTH
                };
                eta.set_linear(imode + n * ibnd, width)?;
            }
        }
        Ok(eta)
    }
    pub fn broadening_imp(
        &self,
        bands: &Bands<'_>,
        ik: usize,
    ) -> Result<Vec<f64>, InterpolationError> {
        Ok(bands
            .vmek(ik)?
            .into_iter()
            .map(|v| self.width(v, true))
            .collect())
    }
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
