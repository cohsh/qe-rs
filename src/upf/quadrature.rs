//! QE 7.6 `upflib/simpsn.f90`, translated without changing operation order.
//! Copyright (C) 2001-2012 Quantum ESPRESSO group. See `License`.
//! Reference commit: `9f93ddec427d2b9a45bb72d828c6d324f62fcabd`.

//! `asum` remains the original OUT binding returned by Rust.
//! `QuadratureError`, `check_lengths`, and the checked `usize` extent `n`
//! are Rust additions; they have no original declarations. Unused original
//! declarations f1/f2/f3 have no executable binding in simpson.

use crate::diagnostics::QeError;

/// Checked Rust boundaries, distinguished from an upstream fatal diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuadratureError {
    InvalidMesh {
        routine: &'static str,
        mesh: i32,
        reason: &'static str,
    },
    SliceTooShort {
        routine: &'static str,
        slice: &'static str,
        required: usize,
        actual: usize,
    },
    Qe(QeError),
}
impl std::fmt::Display for QuadratureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "radial integration: {self:?}")
    }
}
impl std::error::Error for QuadratureError {}

fn check_lengths(
    routine: &'static str,
    mesh: i32,
    func: &[f64],
    rab: &[f64],
) -> Result<usize, QuadratureError> {
    let n = usize::try_from(mesh).map_err(|_| QuadratureError::InvalidMesh {
        routine,
        mesh,
        reason: "mesh must be positive",
    })?;
    for (slice, actual) in [("func", func.len()), ("rab", rab.len())] {
        if actual < n {
            return Err(QuadratureError::SliceTooShort {
                routine,
                slice,
                required: n,
                actual,
            });
        }
    }
    Ok(n)
}

/// Simpson integration, including QE's even-mesh endpoint correction.
///
/// `mesh=1` retains QE's double-counted endpoint. Nonpositive meshes and
/// `mesh=2` access outside the original Fortran arrays and are rejected here.
pub fn simpson(mesh: i32, func: &[f64], rab: &[f64]) -> Result<f64, QuadratureError> {
    if mesh <= 0 || mesh == 2 {
        return Err(QuadratureError::InvalidMesh {
            routine: "simpson",
            mesh,
            reason: "the reference accesses outside its arrays for this mesh",
        });
    }
    let n = check_lengths("simpson", mesh, func, rab)?;
    let mut asum = 0.0;
    let r12 = 1.0 / 3.0;
    for i in 2..n {
        let fct = ((i % 2).abs_diff(2) * 2) as f64;
        asum += fct * func[i - 1] * rab[i - 1];
    }
    if mesh % 2 == 1 {
        asum = (asum + func[0] * rab[0] + func[n - 1] * rab[n - 1]) * r12;
    } else {
        asum = (asum + func[0] * rab[0] - func[n - 3] * rab[n - 3] * 0.25
            + func[n - 2] * rab[n - 2]
            + func[n - 1] * rab[n - 1] * 1.25)
            * r12;
    }
    Ok(asum)
}

/// Open Simpson integration. Fewer than eight points returns QE's diagnostic.
pub fn simpson_cp90(mesh: i32, func: &[f64], rab: &[f64]) -> Result<f64, QuadratureError> {
    if mesh < 8 {
        return Err(QuadratureError::Qe(QeError {
            routine: "simpson_cp90",
            message: "few mesh points",
            code: 8,
        }));
    }
    let n = check_lengths("simpson_cp90", mesh, func, rab)?;
    let c = [109.0 / 48.0, -5.0 / 48.0, 63.0 / 48.0, 49.0 / 48.0];
    let mut asum = (func[0] * rab[0] + func[n - 1] * rab[n - 1]) * c[0]
        + (func[1] * rab[1] + func[n - 2] * rab[n - 2]) * c[1]
        + (func[2] * rab[2] + func[n - 3] * rab[n - 3]) * c[2]
        + (func[3] * rab[3] + func[n - 4] * rab[n - 4]) * c[3];
    for i in 5..=n - 4 {
        asum += func[i - 1] * rab[i - 1];
    }
    Ok(asum)
}

/// Obsolescent Herman–Skillman integration, overwriting cumulative values.
///
/// Only the first `1 + 40 * (mesh / 40)` elements are touched; tails and slice
/// suffixes retain their input bits. Positive multiples of 40 would access
/// `func(mesh+1)` in QE and are rejected before mutation. Below 40 points, QE
/// zeros only `func(1)` and returns zero.
#[allow(
    unused_variables,
    reason = "Retain the original j and k loop-variable names"
)]
pub fn herman_skillman_int(
    mesh: i32,
    func: &mut [f64],
    rab: &[f64],
) -> Result<f64, QuadratureError> {
    if mesh <= 0 || mesh % 40 == 0 {
        return Err(QuadratureError::InvalidMesh {
            routine: "herman_skillman_int",
            mesh,
            reason: "the reference accesses outside its arrays for this mesh",
        });
    }
    let n = check_lengths("herman_skillman_int", mesh, func, rab)?;
    let mut a1 = 0.0;
    let mut a2e = 0.0;
    let mut asum = 0.0;
    let nblock = n / 40;
    let mut i = 0;
    func[0] = 0.0;
    for j in 0..nblock {
        for k in 0..20 {
            i += 2;
            let i1 = i - 1;
            let a2es = a2e;
            let a2o = func[i1] / 12.0;
            a2e = func[i] / 12.0;
            a1 = a1 + 5.0 * a2es + 8.0 * a2o - a2e;
            func[i1] = asum + a1 * rab[i1];
            a1 = a1 - a2es + 8.0 * a2o + 5.0 * a2e;
            func[i] = asum + a1 * rab[i];
        }
        asum = func[i];
        a1 = 0.0;
    }
    Ok(asum)
}
