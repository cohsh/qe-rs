// Derived from Quantum ESPRESSO 7.6, upflib/ylmr2.f90.
// Copyright (C) 2001-2024 Quantum ESPRESSO Foundation.
// GPL-2.0-or-later; see License.
// Reference commit: 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.

//! Serial CPU real spherical harmonics in the reference's order and convention.
//! The CUDA and OpenMP execution paths and QE integration are not implemented.

//! `ylm`, `eps`, and `maxl` retain the original declarations.
//! `YlmError`, `YlmBoundsError`, checked extents `count`/`needed`, and
//! the column-major index closure `at` are Rust safety/storage additions.

use crate::diagnostics::QeError;
use crate::upf::upf_const::{fpi, pi};
use std::error::Error;
use std::fmt;

/// Safe slice checks, separate from QE's invalid angular-momentum diagnostic.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct YlmBoundsError {
    pub ng: i32,
    pub lmax2: i32,
    pub vectors_len: usize,
    pub norms_len: usize,
    pub output_len: usize,
    pub required_output: Option<usize>,
}

/// An invalid QE request or a Rust caller's insufficient array storage.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum YlmError {
    Upf(QeError),
    Bounds(YlmBoundsError),
}

impl fmt::Display for YlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Upf(error) => write!(f, "{}: {} ({})", error.routine, error.message, error.code),
            Self::Bounds(error) => write!(
                f,
                "ylmr2 ng={}, lmax2={}: insufficient slices: vectors={}, norms={}, output={}, required output={:?}",
                error.ng,
                error.lmax2,
                error.vectors_len,
                error.norms_len,
                error.output_len,
                error.required_output
            ),
        }
    }
}

impl Error for YlmError {}

/// Evaluate QE's real spherical harmonics up to `lmax <= 20`.
///
/// `lmax2` must be `(lmax+1)^2`. Each `g` entry is one Cartesian vector;
/// `gg` contains its supplied squared norm. Norms are used verbatim, including
/// zero, negative, inconsistent, or non-finite values, as in the reference.
/// `ylm[ig + ng * harmonic]` is Fortran `ylm(ig+1,harmonic+1)`.
/// The ordering within each `l` is `m=0, cos(phi), sin(phi), cos(2phi), ...`.
///
/// If either dimension is below one, return without touching any array or
/// inspecting lengths. Otherwise invalid `lmax2` returns the reference
/// `upf_error` diagnostic before accessing arrays. For valid dimensions the
/// Rust API requires at least `ng` vectors/norms and `ng*lmax2` output entries;
/// shorter slices are outside the Fortran calling preconditions. Bounds errors
/// leave all output unchanged. Output after that prefix is preserved.
///
/// The angular threshold, `atan` plus pi branch, recurrence, operation order,
/// and IEEE sign-bit transfer for Fortran `SIGN` are retained. This API does
/// not reproduce exception flags, trapping modes, or termination through MPI.
pub fn ylmr2(
    lmax2: i32,
    ng: i32,
    g: &[[f64; 3]],
    gg: &[f64],
    ylm: &mut [f64],
) -> Result<(), YlmError> {
    const eps: f64 = 1.0e-9;
    const maxl: usize = 20;
    if ng < 1 || lmax2 < 1 {
        return Ok(());
    }
    let Some(lmax) = (0_usize..=maxl).find(|l| (l + 1) * (l + 1) == lmax2 as usize) else {
        return Err(YlmError::Upf(QeError {
            routine: " ylmr2",
            message: "l too large, or wrong number of Ylm required",
            code: 21,
        }));
    };
    let count = ng as usize;
    let needed = count.checked_mul(lmax2 as usize);
    if g.len() < count || gg.len() < count || needed.is_none_or(|len| ylm.len() < len) {
        return Err(YlmError::Bounds(YlmBoundsError {
            ng,
            lmax2,
            vectors_len: g.len(),
            norms_len: gg.len(),
            output_len: ylm.len(),
            required_output: needed,
        }));
    }
    if lmax == 0 {
        ylm[..count].fill((1.0 / fpi).sqrt());
        return Ok(());
    }
    for ig in 0..count {
        let at = |lm: usize| ig + count * (lm - 1);
        let gmod = gg[ig].sqrt();
        let cost = if gmod < eps { 0.0 } else { g[ig][2] / gmod };
        // Fortran MAX(0, x) in the measured CPU compilers ignores a NaN x.
        // Rust max likewise returns the non-NaN operand in that case.
        let sent = 0.0_f64.max(1.0 - cost * cost).sqrt();
        ylm[at(1)] = 1.0;
        ylm[at(2)] = cost;
        ylm[at(4)] = -sent / 2.0_f64.sqrt();
        for l in 2..=lmax {
            for m in 0..=l - 2 {
                let lm = l * l + 1 + 2 * m;
                let lm1 = (l - 1) * (l - 1) + 1 + 2 * m;
                let lm2 = (l - 2) * (l - 2) + 1 + 2 * m;
                ylm[at(lm)] = cost * (2 * l - 1) as f64 / ((l * l - m * m) as f64).sqrt()
                    * ylm[at(lm1)]
                    - (((l - 1) * (l - 1) - m * m) as f64).sqrt() / ((l * l - m * m) as f64).sqrt()
                        * ylm[at(lm2)];
            }
            let lm = l * l + 1 + 2 * l;
            let lm1 = l * l + 1 + 2 * (l - 1);
            let lm2 = (l - 1) * (l - 1) + 1 + 2 * (l - 1);
            ylm[at(lm1)] = cost * ((2 * l - 1) as f64).sqrt() * ylm[at(lm2)];
            ylm[at(lm)] =
                -((2 * l - 1) as f64).sqrt() / ((2 * l) as f64).sqrt() * sent * ylm[at(lm2)];
        }
        let phi = if g[ig][0] > eps {
            (g[ig][1] / g[ig][0]).atan()
        } else if g[ig][0] < -eps {
            (g[ig][1] / g[ig][0]).atan() + pi
        } else {
            (pi / 2.0).copysign(g[ig][1])
        };
        let mut lm = 1;
        ylm[at(1)] /= fpi.sqrt();
        for l in 1..=lmax {
            let c = ((2 * l + 1) as f64 / fpi).sqrt();
            lm += 1;
            ylm[at(lm)] = c * ylm[at(lm)];
            for m in 1..=l {
                lm += 2;
                ylm[at(lm - 1)] = c * 2.0_f64.sqrt() * ylm[at(lm)] * (m as f64 * phi).cos();
                ylm[at(lm)] = c * 2.0_f64.sqrt() * ylm[at(lm)] * (m as f64 * phi).sin();
            }
        }
    }
    Ok(())
}
