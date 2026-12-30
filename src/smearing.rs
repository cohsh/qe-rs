//! QE 7.6 `Modules/wgauss.f90`, `w0gauss.f90` and `w1gauss.f90`.
//! Copyright (C) 2001 PWSCF group. GPL-2.0-or-later.
//! Rust translation, 2026-12-29.
//!
//! The four routines share the Hermite recurrence. Their initial values,
//! coefficient updates and the point at which each term is added follow QE.

use crate::constants::{pi, sqrt2, sqrtpm1};
use crate::diagnostics::QeError;
use crate::math::{erf, erfc};

#[allow(non_upper_case_globals, reason = "Preserve the QE cutoff name")]
const maxarg: f64 = 200.0;

fn gaussian_argument(x: f64) -> f64 {
    maxarg.min(x * x)
}

fn cold_shift(x: f64) -> f64 {
    x - 1.0 / 2.0_f64.sqrt()
}

fn fermi_window(x: f64, evaluate: impl FnOnce() -> f64) -> f64 {
    if x.abs() <= 36.0 { evaluate() } else { 0.0 }
}

fn fermi_denominator(x: f64) -> f64 {
    2.0 + (-x).exp() + x.exp()
}

fn derivative_order(n: i32) -> Result<(), QeError> {
    if (0..=10).contains(&n) {
        Ok(())
    } else {
        // Both QE derivatives report w0gauss. ABS of the most negative
        // INTEGER is unrepresentable, so saturate that diagnostic code.
        Err(QeError {
            routine: "w0gauss",
            message: "higher order smearing is untested and unstable",
            code: n.saturating_abs(),
        })
    }
}

enum Term {
    Odd,
    Even,
    FirstMoment,
}

struct Hermite {
    hd: f64,
    hp: f64,
    // The nonnegative counter can reach twice the input order.
    ni: u32,
    a: f64,
}

impl Hermite {
    fn gaussian(arg: f64, a: f64) -> Self {
        Self {
            hd: 0.0,
            hp: (-arg).exp(),
            ni: 0,
            a,
        }
    }

    fn sum(self, x: f64, n: i32, mut value: f64, term: Term) -> f64 {
        let Self {
            mut hd,
            mut hp,
            mut ni,
            mut a,
        } = self;
        for i in 1..=n {
            hd = 2.0 * x * hp - 2.0 * f64::from(ni) * hd;
            ni += 1;
            let coefficient = |a: f64| -a / (f64::from(i) * 4.0);
            if !matches!(term, Term::FirstMoment) {
                a = coefficient(a);
                if matches!(term, Term::Odd) {
                    value -= a * hd;
                }
            }
            let hpm1 = hp;
            hp = 2.0 * x * hd - 2.0 * f64::from(ni) * hp;
            ni += 1;
            match term {
                Term::Even => value += a * hp,
                Term::FirstMoment => {
                    a = coefficient(a);
                    value -= a * (0.5 * hp + f64::from(ni) * hpm1);
                }
                Term::Odd => {}
            }
        }
        value
    }
}

/// Occupation at dimensionless energy `x` for a QE smearing order `n`.
pub fn wgauss(x: f64, n: i32) -> f64 {
    occupation(x, n, erf, |x| {
        let arg = -x;
        if arg < maxarg.sqrt() {
            0.5 * erfc(arg)
        } else {
            0.0
        }
    })
}

// QE and Wannier90 use the same coefficients and recurrence but differ
// in the error function, initial Gaussian and cutoff. Shared 2026-12-30.
pub(crate) fn occupation(
    x: f64,
    n: i32,
    erf: impl FnOnce(f64) -> f64,
    gaussian: impl FnOnce(f64) -> f64,
) -> f64 {
    if n == -99 {
        if x < -maxarg {
            return 0.0;
        }
        if x > maxarg {
            return 1.0;
        }
        return 1.0 / (1.0 + (-x).exp());
    }
    if n == -1 {
        let xp = cold_shift(x);
        let arg = gaussian_argument(xp);
        return 0.5 * erf(xp) + 1.0 / (2.0 * pi).sqrt() * (-arg).exp() + 0.5;
    }
    let wgauss = gaussian(x);
    if n == 0 {
        return wgauss;
    }
    let arg = gaussian_argument(x);
    Hermite::gaussian(arg, 1.0 / pi.sqrt()).sum(x, n, wgauss, Term::Odd)
}

/// First derivative of the occupation with respect to `x`.
pub fn w0gauss(x: f64, n: i32) -> Result<f64, QeError> {
    if n == -99 {
        return Ok(fermi_window(x, || 1.0 / fermi_denominator(x)));
    }
    if n == -1 {
        let arg = gaussian_argument(cold_shift(x));
        return Ok(sqrtpm1 * (-arg).exp() * (2.0 - 2.0_f64.sqrt() * x));
    }
    derivative_order(n)?;
    let arg = gaussian_argument(x);
    let w0gauss = (-arg).exp() * sqrtpm1;
    if n == 0 {
        return Ok(w0gauss);
    }
    Ok(Hermite::gaussian(arg, sqrtpm1).sum(x, n, w0gauss, Term::Even))
}

/// Second derivative of the occupation, from the same file as `w0gauss`.
pub fn w2gauss(x: f64, n: i32) -> Result<f64, QeError> {
    if n == -99 {
        return Ok(fermi_window(x, || {
            -(x.exp() - (-x).exp()) / fermi_denominator(x).powi(2)
        }));
    }
    if n == -1 {
        let arg = gaussian_argument(x - 1.0 / sqrt2);
        return Ok(sqrtpm1 * (-arg).exp() * (2.0 * sqrt2 * x * x - 6.0 * x + sqrt2));
    }
    derivative_order(n)?;
    let arg = gaussian_argument(x);
    let a = sqrtpm1 * (-arg).exp();
    let w2gauss = -a * 2.0 * x;
    if n == 0 {
        return Ok(w2gauss);
    }
    // QE starts at H1 and H2 here, with the Gaussian already in a.
    let hd = 2.0 * x;
    let hp = 2.0 * x * hd - 2.0;
    let series = Hermite { hd, hp, ni: 2, a };
    Ok(series.sum(x, n, w2gauss, Term::Odd))
}

/// Integrated first moment of the broadened delta function.
/// For Fermi-Dirac smearing this is the negative electronic entropy.
pub fn w1gauss(x: f64, n: i32) -> f64 {
    if n == -99 {
        return fermi_window(x, || {
            let f = wgauss(x, n);
            let onemf = 1.0 - f;
            f * f.ln() + onemf * onemf.ln()
        });
    }
    if n == -1 {
        let xp = cold_shift(x);
        let arg = gaussian_argument(xp);
        return 1.0 / (2.0 * pi).sqrt() * xp * (-arg).exp();
    }
    let arg = gaussian_argument(x);
    let w1gauss = -0.5 * (-arg).exp() / pi.sqrt();
    if n == 0 {
        return w1gauss;
    }
    Hermite::gaussian(arg, 1.0 / pi.sqrt()).sum(x, n, w1gauss, Term::FirstMoment)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_gaussian_cutoff_and_fermi_windows() {
        let edge = maxarg.sqrt();
        assert_eq!(wgauss(-edge, 0), 0.0);
        assert!(wgauss(-f64::from_bits(edge.to_bits() - 1), 0) > 0.0);
        assert!(wgauss(-maxarg, -99) > 0.0);
        assert_eq!(wgauss(-201.0, -99), 0.0);
        assert_eq!(wgauss(201.0, -99), 1.0);
        for sign in [-1.0, 1.0] {
            let edge = sign * 36.0;
            let outside = sign * f64::from_bits(36.0_f64.to_bits() + 1);
            assert!(w0gauss(edge, -99).unwrap() > 0.0);
            assert!(w1gauss(edge, -99) < 0.0);
            assert!(sign * w2gauss(edge, -99).unwrap() < 0.0);
            assert_eq!(w0gauss(outside, -99), Ok(0.0));
            assert_eq!(w1gauss(outside, -99), 0.0);
            assert_eq!(w2gauss(outside, -99), Ok(0.0));
        }
    }

    #[test]
    fn derivative_order_limits_and_original_diagnostic() {
        for derivative in [w0gauss, w2gauss] {
            assert!(derivative(0.25, 10).is_ok());
            for (n, code) in [(-2, 2), (11, 11), (i32::MIN, i32::MAX)] {
                let error = derivative(0.25, n).unwrap_err();
                assert_eq!((error.routine, error.code), ("w0gauss", code));
            }
        }
        assert!(wgauss(0.25, 11).is_finite());
        assert!(w1gauss(0.25, 11).is_finite());
    }

    #[test]
    fn occupations_and_integrated_moment_have_consistent_derivatives() {
        let h = 2.0_f64.powi(-17);
        for n in [-99, -1, 0, 1, 2, 10] {
            for x in [-1.5, 0.0, 0.75] {
                let central = |f: &dyn Fn(f64) -> f64| (f(x + h) - f(x - h)) / (2.0 * h);
                let delta = w0gauss(x, n).unwrap();
                let slope = central(&|y| w0gauss(y, n).unwrap());
                assert!((central(&|y| wgauss(y, n)) - delta).abs() < 1.0e-8);
                assert!((central(&|y| w1gauss(y, n)) - x * delta).abs() < 1.0e-8);
                assert!((slope - w2gauss(x, n).unwrap()).abs() < 1.0e-8);
            }
        }
    }
}
