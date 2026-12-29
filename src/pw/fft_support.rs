//! QE 7.6 `FFTXlib/src/fft_support.f90`.
//! Copyright (C) Quantum ESPRESSO group. GPL-2.0-or-later.
//!
//! The source selects dimension rules at preprocessing time. FftBackend
//! carries that choice for one grid. It does not implement an FFT transform.
//! Invalid LOG/NINT conversions and undefined INTEGER overflow are safe Rust
//! errors. Source fftx_error__ calls preserve their arguments as QeError.

use super::PwKernelError;
use super::fft_param::{eps8, nfftx};
use crate::diagnostics::QeError;
use crate::fortran::integer_conversion;

/// Dimension and order rules for the reference default, __LINUX_ESSL and __SX6.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FftBackend {
    #[default]
    Fftw,
    LinuxEssl,
    Sx6,
}

fn nint(value: f64) -> Result<i32, PwKernelError> {
    integer_conversion(value, true).ok_or(PwKernelError::IntegerOverflow)
}

impl FftBackend {
    /// Leading storage dimension, with the machine-specific padding rule.
    pub fn good_fft_dimension(self, n: i32) -> Result<i32, PwKernelError> {
        let mut nx = n;
        let pad = match self {
            Self::LinuxEssl => {
                let log2n = f64::from(n).ln() / 2.0_f64.ln();
                (f64::from(nint(log2n)?) - log2n).abs() < eps8
            }
            Self::Sx6 => n % 2 == 0,
            Self::Fftw => false,
        };
        if pad {
            nx = n.checked_add(1).ok_or(PwKernelError::IntegerOverflow)?;
        }
        Ok(nx)
    }

    /// Retain the source's logarithmic loop bound and reconstruction check.
    pub fn allowed(self, nr: i32) -> Result<bool, PwKernelError> {
        // The declaration-initialized factors are never modified by QE.
        let factors: [i32; 5] = [2, 3, 5, 7, 11];
        let mut mr = nr;
        let mut pwr = [0_i32; 5];
        'factors_loop: for i in 1_i32..=5 {
            let index = (i - 1) as usize;
            let fac = factors[index];
            let maxpwr = nint(f64::from(mr).ln() / f64::from(fac).ln())? + 1;
            let mut p = 1;
            while p <= maxpwr {
                if mr == 1 {
                    break 'factors_loop;
                }
                if mr % fac == 0 {
                    mr /= fac;
                    pwr[index] += 1;
                }
                p += 1;
            }
        }
        // All factors are positive and each product is bounded by nr.
        let reconstructed = factors
            .iter()
            .zip(pwr)
            .fold(mr, |product, (fac, power)| product * fac.pow(power as u32));
        if nr != reconstructed {
            return Err(PwKernelError::Qe(QeError {
                routine: " allowed ",
                message: " what ?!? ",
                code: 1,
            }));
        }

        let allowed = if mr != 1 {
            false
        } else if self == Self::LinuxEssl {
            let high_powers = pwr[2] + pwr[3] + pwr[4];
            pwr[0] >= 1
                && pwr[1] <= 2
                && pwr[2] <= 1
                && pwr[3] <= 1
                && pwr[4] <= 1
                && ((pwr[1] == 0 && high_powers <= 2) || (pwr[1] != 0 && high_powers <= 1))
        } else {
            pwr[3] == 0 && pwr[4] == 0
        };
        Ok(allowed)
    }

    /// Find the first allowed integer order, optionally divisible by np.
    pub fn good_fft_order(self, nr: i32, np: Option<i32>) -> Result<i32, PwKernelError> {
        let mut new = nr;
        if np.is_some_and(|np| np <= 0 || np > nr) {
            return Err(PwKernelError::Qe(QeError {
                routine: " good_fft_order ",
                message: " invalid np ",
                code: 1,
            }));
        }
        while (!self.allowed(new)? || np.is_some_and(|np| new % np != 0)) && new <= nfftx {
            new += 1;
        }
        if new > nfftx {
            return Err(PwKernelError::Qe(QeError {
                routine: " good_fft_order ",
                message: " fft order too large ",
                code: new,
            }));
        }
        Ok(new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_and_sx6_admit_only_smooth_orders() {
        for backend in [FftBackend::default(), FftBackend::Sx6] {
            for nr in [1, 2, 3, 5, 64, 135, 150, 16384] {
                assert!(backend.allowed(nr).unwrap(), "{backend:?} {nr}");
            }
            for nr in [7, 11, 13, 42, 121, 143] {
                assert!(!backend.allowed(nr).unwrap(), "{backend:?} {nr}");
            }
        }
    }

    #[test]
    fn essl_restricts_powers_and_combined_large_factors() {
        let backend = FftBackend::LinuxEssl;
        for nr in [2, 18, 70, 110, 154, 198] {
            assert!(backend.allowed(nr).unwrap(), "{nr}");
        }
        for nr in [1, 3, 26, 50, 54, 98, 210, 242, 770] {
            assert!(!backend.allowed(nr).unwrap(), "{nr}");
        }
    }

    #[test]
    fn machine_padding_preserves_log_threshold_and_even_order_distinction() {
        use FftBackend::*;
        for (n, expected) in [(1, [1, 2, 1]), (6, [6, 6, 7]), (8, [8, 9, 9])] {
            assert_eq!(
                [Fftw, LinuxEssl, Sx6].map(|backend| backend.good_fft_dimension(n).unwrap()),
                expected
            );
        }
        // Close enough to a power of two by QE's logarithmic tolerance.
        assert_eq!(LinuxEssl.good_fft_dimension((1 << 30) - 1), Ok(1 << 30));
        assert_eq!(
            LinuxEssl.good_fft_dimension(i32::MAX),
            Err(PwKernelError::IntegerOverflow)
        );
    }

    #[test]
    fn order_search_respects_divisibility_and_error_priority() {
        let backend = FftBackend::default();
        assert_eq!(backend.good_fft_order(13, None), Ok(15));
        assert_eq!(backend.good_fft_order(13, Some(4)), Ok(16));
        assert_eq!(backend.good_fft_order(15, Some(15)), Ok(15));
        assert_eq!(FftBackend::LinuxEssl.good_fft_order(13, None), Ok(14));
        for (nr, np) in [(0, 0), (10, -1), (12, 13), (nfftx + 1, 0)] {
            let Err(PwKernelError::Qe(error)) = backend.good_fft_order(nr, Some(np)) else {
                panic!("expected a QE diagnostic");
            };
            assert_eq!(
                (error.routine, error.message, error.code),
                (" good_fft_order ", " invalid np ", 1)
            );
        }
        assert_eq!(
            backend.good_fft_order(0, None),
            Err(PwKernelError::IntegerOverflow)
        );
    }

    #[test]
    fn search_limit_reports_the_reached_order() {
        let backend = FftBackend::default();
        assert_eq!(backend.good_fft_order(nfftx - 1, None), Ok(nfftx - 1));
        for (nr, np, code) in [
            (nfftx, None, nfftx + 1),
            (nfftx - 1, Some(7), nfftx + 1),
            (nfftx + 4, None, nfftx + 4),
        ] {
            let Err(PwKernelError::Qe(error)) = backend.good_fft_order(nr, np) else {
                panic!("expected an order limit error");
            };
            assert_eq!((error.message, error.code), (" fft order too large ", code));
        }
    }
}
