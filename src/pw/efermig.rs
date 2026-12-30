//! Serial Fermi energy search from QE 7.6 `PW/src/efermig.f90`.
//! Copyright (C) 2001-2025 Quantum ESPRESSO Foundation. GPL-2.0-or-later.
//! Rust translation, 2026-12-30.

#![allow(
    non_snake_case,
    non_upper_case_globals,
    reason = "Preserve the QE procedure, dummy, local and parameter names"
)]

use super::{BandGrid, PwKernelError, sumkg, sumkg1, sumkg2};
use crate::constants::RYTOEV as rytoev;
use crate::diagnostics::QeError;

/// Values in QE's warning records, in emission order. A zero spin label
/// suppresses the separate spin component line.
#[derive(Clone, Debug, PartialEq)]
pub enum FermiWarning {
    BisectionLimit {
        is: i32,
        ef_ev: f64,
        electrons: f64,
    },
    NewtonLimit {
        is: i32,
        ef_ev: f64,
        electrons: f64,
        steps: i32,
    },
    RevertedToBisection {
        is: i32,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct FermiOutput {
    /// Fermi energy in Ry.
    pub ef: f64,
    pub warnings: Vec<FermiWarning>,
}

/// Find the chemical potential for the supplied number of electrons.
/// All k points must be present. The bounds use **both** spins even when
/// the occupation sums select a single spin. The serial build of QE has
/// no inter-pool min, max or sum operations.
pub fn efermig(
    bands: &BandGrid<'_>,
    nelec: f64,
    Degauss: f64,
    Ngauss: i32,
) -> Result<FermiOutput, PwKernelError> {
    const eps: f64 = 1.0e-10;
    const eps_cold_MP: f64 = 1.0e-2;
    const maxiter: i32 = 300;

    let BandGrid {
        et, nbnd, nks, is, ..
    } = *bands;
    let mut Elw: f64 = 1.0e8;
    let mut Eup: f64 = -1.0e8;
    for kpoint in 1..=nks {
        Elw = Elw.min(*et.get(et.rebase([1, kpoint])?)?);
        Eup = Eup.max(*et.get(et.rebase([nbnd, kpoint])?)?);
    }
    Eup += 10.0 * Degauss;
    Elw -= 10.0 * Degauss;

    let Ngauss_ = if Ngauss != -99 { 0 } else { Ngauss };
    let mut state = Occupations {
        bands,
        nelec,
        Degauss,
        Ngauss_,
    };
    let mut warnings = Vec::new();
    let mut maxiter_aux = maxiter;
    let mut Ef = f64::NAN;
    let mut info = state.bisection_find_efermi(Elw, Eup, &mut Ef, eps, &mut maxiter_aux)?;
    if info == 1 {
        warnings.push(FermiWarning::BisectionLimit {
            is,
            ef_ev: Ef * rytoev,
            electrons: state.num_electrons(Ef)?,
        });
    } else if info == 2 {
        return Err(PwKernelError::Qe(QeError {
            routine: "efermig",
            message: "internal error, cannot bracket Ef",
            code: 1,
        }));
    }

    state.Ngauss_ = Ngauss;
    if state.abs_num_electrons_minus_nelec(Ef)? < eps || Ngauss == 0 || Ngauss == -99 {
        return Ok(FermiOutput { ef: Ef, warnings });
    }

    maxiter_aux = maxiter;
    let refine = state.Ngauss_ > 0 || state.Ngauss_ == -1;
    if refine {
        info = state.newton_minimization(&mut Ef, eps, &mut maxiter_aux)?;
    }
    if info == 1 {
        warnings.push(FermiWarning::NewtonLimit {
            is,
            ef_ev: Ef * rytoev,
            electrons: state.num_electrons(Ef)?,
            steps: maxiter,
        });
    }

    // The final test is on the occupation residual, even when Newton
    // stopped with a vanishing derivative or reached the iteration limit.
    if !(refine && state.abs_num_electrons_minus_nelec(Ef)? < eps_cold_MP) {
        maxiter_aux = maxiter;
        info = state.bisection_find_efermi(Elw, Eup, &mut Ef, eps, &mut maxiter_aux)?;
        // This final call has no bracket-error check in QE. A failed
        // bracket leaves x undefined, so Rust cannot return the prior Ef.
        if info == 2 {
            return Err(PwKernelError::UndefinedFermiEnergy);
        }
        warnings.push(FermiWarning::RevertedToBisection { is });
    }
    Ok(FermiOutput { ef: Ef, warnings })
}

// Host association for the internal procedures. Ngauss_ changes after
// the preliminary bisection. No state survives the call to efermig.
struct Occupations<'a> {
    bands: &'a BandGrid<'a>,
    nelec: f64,
    Degauss: f64,
    Ngauss_: i32,
}

type CountResult = Result<f64, PwKernelError>;

impl Occupations<'_> {
    fn evaluate(
        &self,
        ef: f64,
        sum: fn(&BandGrid<'_>, f64, i32, f64) -> CountResult,
    ) -> CountResult {
        sum(self.bands, self.Degauss, self.Ngauss_, ef)
    }

    fn num_electrons_minus_nelec(&self, x: f64) -> CountResult {
        Ok(self.num_electrons(x)? - self.nelec)
    }

    fn num_electrons(&self, ef: f64) -> CountResult {
        self.evaluate(ef, sumkg)
    }

    fn abs_num_electrons_minus_nelec(&self, ef: f64) -> CountResult {
        Ok(self.num_electrons_minus_nelec(ef)?.abs())
    }

    #[allow(
        dead_code,
        reason = "QE declares the objective but evaluates its derivatives directly"
    )]
    fn sq_num_electrons_minus_nelec(&self, ef: f64) -> CountResult {
        Ok(self.num_electrons_minus_nelec(ef)?.powi(2))
    }

    fn dev1_num_electrons(&self, ef: f64) -> CountResult {
        self.evaluate(ef, sumkg1)
    }

    fn dev2_num_electrons(&self, ef: f64) -> CountResult {
        self.evaluate(ef, sumkg2)
    }

    fn dev1_sq_num_electrons(&self, ef: f64) -> CountResult {
        Ok(2.0 * self.num_electrons_minus_nelec(ef)? * self.dev1_num_electrons(ef)?)
    }

    fn dev2_sq_num_electrons(&self, ef: f64) -> CountResult {
        Ok(2.0
            * (self.dev1_num_electrons(ef)?.powi(2)
                + self.num_electrons_minus_nelec(ef)? * self.dev2_num_electrons(ef)?))
    }

    fn newton_minimization(
        &self,
        x: &mut f64,
        tol: f64,
        Nmax: &mut i32,
    ) -> Result<i32, PwKernelError> {
        let abstol = tol.abs();
        let mut x0 = *x;
        let factor = 1.0;
        for i in 1..=*Nmax {
            let numerator = self.dev1_sq_num_electrons(*x)?;
            let denominator = self.dev2_sq_num_electrons(*x)?.abs();
            if denominator > abstol {
                *x = x0 - factor * numerator / denominator;
                if (x0 - *x).abs() < abstol || self.abs_num_electrons_minus_nelec(*x)? < abstol {
                    *Nmax = i;
                    return Ok(0);
                }
                x0 = *x;
            } else {
                return Ok(2);
            }
        }
        Ok(1)
    }

    fn bisection_find_efermi(
        &self,
        energy_lower_bound: f64,
        energy_upper_bound: f64,
        x: &mut f64,
        tol: f64,
        Nmax: &mut i32,
    ) -> Result<i32, PwKernelError> {
        let abs_tol = tol.abs();
        let mut Elw_local = energy_lower_bound;
        let mut Eup_local = energy_upper_bound;
        if self.num_electrons_minus_nelec(Elw_local)? > abs_tol
            || self.num_electrons_minus_nelec(Eup_local)? < -abs_tol
        {
            return Ok(2);
        }
        for i in 1..=*Nmax {
            *x = (Eup_local + Elw_local) * 0.5;
            let fx = self.num_electrons_minus_nelec(*x)?;
            if fx.abs() < abs_tol {
                *Nmax = i;
                return Ok(0);
            }
            if fx < -abs_tol {
                Elw_local = *x;
            } else {
                Eup_local = *x;
            }
        }
        Ok(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fortran::FArray;

    struct SingleLevel {
        et: FArray<f64, 2>,
        wk: FArray<f64, 1>,
        isk: FArray<i32, 1>,
    }

    impl SingleLevel {
        fn at(energy: f64) -> Self {
            Self {
                et: FArray::from_vec([1, 1], [-1, 4], vec![energy]).unwrap(),
                wk: FArray::from_vec([1], [0], vec![1.0]).unwrap(),
                isk: FArray::from_vec([1], [-2], vec![1]).unwrap(),
            }
        }

        fn bands(&self, is: i32) -> BandGrid<'_> {
            BandGrid {
                et: &self.et,
                nbnd: 1,
                nks: 1,
                wk: &self.wk,
                is,
                isk: &self.isk,
            }
        }
    }

    #[test]
    fn midpoint_and_bracket_diagnostic() {
        let level = SingleLevel::at(1.25);
        for Ngauss in [0, -99, 1] {
            let output = efermig(&level.bands(1), 0.5, 0.125, Ngauss).unwrap();
            assert_eq!(output.ef, 1.25);
            assert!(output.warnings.is_empty());
        }
        assert_eq!(
            efermig(&level.bands(0), 2.0, 0.125, 0),
            Err(PwKernelError::Qe(QeError {
                routine: "efermig",
                message: "internal error, cannot bracket Ef",
                code: 1,
            }))
        );
    }

    #[test]
    fn objective_strict_bisection_boundary_and_flat_newton_step() {
        let level = SingleLevel::at(0.0);
        let bands = level.bands(0);
        let state = Occupations {
            bands: &bands,
            nelec: 0.625,
            Degauss: 1.0,
            Ngauss_: -99,
        };
        // At x=0 the level is half occupied and the residual equals -|tol|.
        assert_eq!(state.sq_num_electrons_minus_nelec(0.0), Ok(0.015625));
        let mut x = f64::NAN;
        let mut Nmax = 2;
        assert_eq!(
            state.bisection_find_efermi(-2.0, 2.0, &mut x, -0.125, &mut Nmax),
            Ok(1)
        );
        assert_eq!(x, -1.0);
        assert_eq!(Nmax, 2);

        x = 100.0;
        assert_eq!(state.newton_minimization(&mut x, 1.0e-10, &mut Nmax), Ok(2));
        assert_eq!(x, 100.0);
    }

    #[test]
    fn newton_refinement_uses_the_requested_smearing() {
        let level = SingleLevel::at(0.0);
        let bands = level.bands(0);
        for Ngauss in [-1, 1] {
            let output = efermig(&bands, 0.3, 0.125, Ngauss).unwrap();
            let count = sumkg(&bands, 0.125, Ngauss, output.ef).unwrap();
            assert!((count - 0.3).abs() < 1.0e-10);
            assert!(output.warnings.is_empty());
        }
    }

    #[test]
    fn unresolved_occupation_reverts_even_after_a_stationary_step() {
        // The next representable energy above the level lies four widths
        // away. No representable trial energy can give occupation 0.7.
        let level = SingleLevel::at(1.0);
        let width = f64::EPSILON / 4.0;
        let output = efermig(&level.bands(1), 0.7, width, 1).unwrap();
        assert_eq!(output.ef, 1.0);
        assert_eq!(
            output.warnings,
            [
                FermiWarning::BisectionLimit {
                    is: 1,
                    ef_ev: rytoev,
                    electrons: 0.5,
                },
                FermiWarning::RevertedToBisection { is: 1 },
            ]
        );
    }
}
