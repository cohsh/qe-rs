// Derived from QE 7.6 upflib/sph_bes.f90, pinned commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2001-2007 Quantum ESPRESSO group. GPL-2.0-or-later; see License.

//! Direct scalar CPU ports of `sph_bes`, `semifact`, and `sph_dbes`.
//!
//! The original small-argument series and cancellation-prone closed forms are
//! preserved. These routines do not substitute a more accurate Bessel method.
//! OpenACC and the optional MASS vector math path remain unimplemented.

//! `semifact` is both the original function result and the local product
//! in sph_bes; the latter retains the existing extracted Rust helper call.
//! The original initialized xseries is immutable in the source. Error types,
//! reference_sin/reference_cos, checked extents, and borrowed `radius` are
//! Rust additions. CPU array-expression loops in sph_dbes use Rust indices;
//! optional MASS qr/sin_qr/cos_qr arrays remain outside this scalar CPU port.

use crate::diagnostics::QeError;
use crate::upf::upf_const::{eps8, eps14};
use std::error::Error;
use std::fmt;

/// An unlabelled Fortran STOP, identified by its original branch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BesselStop {
    ZeroMomentumMinusOne,
    ZeroFirstArgumentMinusOne,
    UnsupportedAngularMomentum,
}

/// Rust memory-safety errors are separate from original STOP/UPF diagnostics.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BesselError {
    Bounds {
        routine: &'static str,
        required: usize,
        r_len: usize,
        jl_len: usize,
        output_len: usize,
    },
    Stop(BesselStop),
    Upf(QeError),
}

impl fmt::Display for BesselError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bounds {
                routine,
                required,
                r_len,
                jl_len,
                output_len,
            } => write!(
                f,
                "{routine}: need {required} entries, got r={r_len}, jl={jl_len}, output={output_len}"
            ),
            Self::Stop(reason) => write!(f, "reference Fortran STOP: {reason:?}"),
            Self::Upf(error) => write!(f, "{}: {} ({})", error.routine, error.message, error.code),
        }
    }
}

impl Error for BesselError {}

// Keep these scalar calls separate. LLVM may otherwise combine adjacent sin
// and cos calls into sincos, whose last bit can differ and be amplified by the
// original closed forms. This constrains evaluation, without changing them.
#[inline(never)]
fn reference_sin(x: f64) -> f64 {
    x.sin()
}

#[inline(never)]
fn reference_cos(x: f64) -> f64 {
    x.cos()
}

/// Double factorial, with the original descending product and 32-bit storage.
///
/// `n <= 0` returns one. Values whose product fits i32 have ordinary Fortran
/// integer semantics. Overflow wraps here to match the measured compiler's
/// default-integer representation, but overflow is not a portable Fortran
/// guarantee and is not counted as validated numerical behavior.
#[must_use]
pub fn semifact(n: i32) -> i32 {
    let mut semifact = 1_i32;
    let mut i = n;
    while i >= 1 {
        semifact = i.wrapping_mul(semifact);
        i -= 2;
    }
    semifact
}

/// Evaluate the original `j_l(q*r)` implementation, for documented `-1<=l<=6`.
///
/// Branch order is retained even outside that documented range: a small q
/// returns constants before validating l; an entirely small-argument mesh
/// returns its series before reaching the unsupported-l STOP. The switch is
/// the first `abs(q*r)>0.05`, so later small or zero arguments on an unsorted
/// mesh still enter the closed form, exactly as in the original.
///
/// Nonpositive msh means an empty prefix. The l=-1 nonzero-q branch still
/// accesses r(1), which is invalid in the original for an empty mesh and gives
/// a Rust Bounds error here. Otherwise slices require at least max(msh,0)
/// entries; suffixes are unchanged. Bounds checks precede writes, but a STOP
/// reached after the series can leave the already-written prefix in place.
/// Floating-point flags are not reproduced; process termination is represented
/// as an error rather than executed.
pub fn sph_bes(msh: i32, r: &[f64], q: f64, l: i32, jl: &mut [f64]) -> Result<(), BesselError> {
    let xseries = 0.05_f64;
    let count = crate::fortran::extent(msh);
    let small_q = q.abs() < eps14;
    if small_q && l == -1 {
        return Err(BesselError::Stop(BesselStop::ZeroMomentumMinusOne));
    }
    let needed = if l == -1 && !small_q {
        count.max(1)
    } else {
        count
    };
    if r.len() < needed || jl.len() < count {
        return Err(BesselError::Bounds {
            routine: "sph_bes",
            required: needed,
            r_len: r.len(),
            jl_len: jl.len(),
            output_len: jl.len(),
        });
    }
    if small_q {
        jl[..count].fill(if l == 0 { 1.0 } else { 0.0 });
        return Ok(());
    }
    if l == -1 {
        if (q * r[0]).abs() < eps14 {
            return Err(BesselError::Stop(BesselStop::ZeroFirstArgumentMinusOne));
        }
        for ir in 0..count {
            jl[ir] = reference_cos(q * r[ir]) / (q * r[ir]);
        }
        return Ok(());
    }
    let mut ir0 = count;
    for (ir, radius) in r[..count].iter().enumerate() {
        if (q * radius).abs() > xseries {
            ir0 = ir;
            break;
        }
    }
    for ir in 0..ir0 {
        let x = q * r[ir];
        let xl = if l == 0 { 1.0 } else { x.powi(l) };
        let semifact = semifact(l.wrapping_mul(2).wrapping_add(1));
        jl[ir] = xl / f64::from(semifact)
            * (1.0
                - x.powi(2) / 1.0 / 2.0 / f64::from(l.wrapping_mul(2).wrapping_add(3))
                    * (1.0
                        - x.powi(2) / 2.0 / 2.0 / f64::from(l.wrapping_mul(2).wrapping_add(5))
                            * (1.0
                                - x.powi(2)
                                    / 3.0
                                    / 2.0
                                    / f64::from(l.wrapping_mul(2).wrapping_add(7))
                                    * (1.0
                                        - x.powi(2)
                                            / 4.0
                                            / 2.0
                                            / f64::from(l.wrapping_mul(2).wrapping_add(9))))));
    }
    if ir0 == count {
        return Ok(());
    }
    if !(0..=6).contains(&l) {
        return Err(BesselError::Stop(BesselStop::UnsupportedAngularMomentum));
    }
    for ir in ir0..count {
        let x = q * r[ir];
        jl[ir] = match l {
            0 => reference_sin(x) / x,
            1 => (reference_sin(x) / x - reference_cos(x)) / x,
            2 => ((3.0 / x - x) * reference_sin(x) - 3.0 * reference_cos(x)) / x.powi(2),
            3 => {
                (reference_sin(x) * (15.0 / x - 6.0 * x) + reference_cos(x) * (x.powi(2) - 15.0))
                    / x.powi(3)
            }
            4 => {
                (reference_sin(x) * (105.0 - 45.0 * x.powi(2) + x.powi(4))
                    + reference_cos(x) * (10.0 * x.powi(3) - 105.0 * x))
                    / x.powi(5)
            }
            5 => {
                (-reference_cos(x) - 945.0 * reference_cos(x) / x.powi(4)
                    + 105.0 * reference_cos(x) / x.powi(2)
                    + 945.0 * reference_sin(x) / x.powi(5)
                    - 420.0 * reference_sin(x) / x.powi(3)
                    + 15.0 * reference_sin(x) / x)
                    / x
            }
            6 => {
                (-10395.0 * reference_cos(x) / x.powi(5) + 1260.0 * reference_cos(x) / x.powi(3)
                    - 21.0 * reference_cos(x) / x
                    - reference_sin(x)
                    + 10395.0 * reference_sin(x) / x.powi(6)
                    - 4725.0 * reference_sin(x) / x.powi(4)
                    + 210.0 * reference_sin(x) / x.powi(2))
                    / x
            }
            _ => unreachable!("angular momentum range checked before the loop"),
        };
    }
    Ok(())
}

/// Evaluate the original derivative output `x*dj_l(x)/dx`, given input jl.
///
/// The first branch is `xg < eps8`, without abs: all negative xg return zero,
/// including for negative l. Otherwise l<0 returns the original UPF diagnostic.
/// Supplied jl values are not recomputed or checked for consistency.
pub fn sph_dbes(
    nr: i32,
    r: &[f64],
    xg: f64,
    l: i32,
    jl: &[f64],
    djl: &mut [f64],
) -> Result<(), BesselError> {
    let small_xg = xg < eps8;
    if !small_xg && l < 0 {
        return Err(BesselError::Upf(QeError {
            routine: "sph_dbes",
            message: "l < 0 not implemented",
            code: l.wrapping_abs(),
        }));
    }
    let count = crate::fortran::extent(nr);
    if r.len() < count || jl.len() < count || djl.len() < count {
        return Err(BesselError::Bounds {
            routine: "sph_dbes",
            required: count,
            r_len: r.len(),
            jl_len: jl.len(),
            output_len: djl.len(),
        });
    }
    if small_xg {
        djl[..count].fill(0.0);
    } else if l > 0 {
        sph_bes(nr, r, xg, l - 1, djl)?;
        for ir in 0..count {
            djl[ir] = djl[ir] * (xg * r[ir]) - f64::from(l.wrapping_add(1)) * jl[ir];
        }
    } else {
        sph_bes(nr, r, xg, l + 1, djl)?;
        for ir in 0..count {
            djl[ir] = -djl[ir] * (xg * r[ir]);
        }
    }
    Ok(())
}
