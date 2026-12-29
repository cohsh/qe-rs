//! Direct port of QE 7.6 `upflib/splinelib.f90`.
//! Copyright (C) 2004-2006 Quantum ESPRESSO group; GPL-2.0-or-later, see `License`.
//! Reference commit: `9f93ddec427d2b9a45bb72d828c6d324f62fcabd`.

//! Original declarations keep their spelling, including dosplineint_1D/2D,
//! `ydim`, `klo`/`khi`, OUT `s`, and scalar function-result bindings.
//! `SplineError`, need/undefined/interval/dimension_error, explicit shape
//! arguments, preflight `intervals`/`integer`, and borrowed row/output iterator
//! values are Rust safety/storage additions. `interval` factors the original
//! splint/splint_deriv interval search; zero-based klo/khi keep that mapping.
//! Original old_dim/new_dim/xdim/n size values may remain inline `.len()`
//! expressions; original i/j/ig accesses may remain Rust iterator traversal.

use crate::diagnostics::QeError;
use std::error::Error;
use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SplineError {
    Upf(QeError),
    Bounds {
        routine: &'static str,
        array: &'static str,
        required: usize,
        actual: usize,
    },
    UndefinedReferenceDomain {
        routine: &'static str,
        reason: &'static str,
    },
}

impl fmt::Display for SplineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl Error for SplineError {}

fn need(
    routine: &'static str,
    array: &'static str,
    actual: usize,
    required: usize,
) -> Result<(), SplineError> {
    if actual < required {
        Err(SplineError::Bounds {
            routine,
            array,
            required,
            actual,
        })
    } else {
        Ok(())
    }
}

fn undefined(routine: &'static str, reason: &'static str) -> SplineError {
    SplineError::UndefinedReferenceDomain { routine, reason }
}

/// Build second derivatives, with the original `startu`/`startd` initialization.
///
/// The last derivative is always zero. A one-point input therefore returns zero,
/// while two points give `d2y[0] = startd * 0 + startu`. No ordering, uniqueness,
/// or finite-value validation is added. Output suffixes are untouched by Rust;
/// unwritten `INTENT(OUT)` suffixes are not treated as defined Fortran evidence.
pub fn spline(
    xdata: &[f64],
    ydata: &[f64],
    startu: f64,
    startd: f64,
    d2y: &mut [f64],
) -> Result<(), SplineError> {
    let ydim = ydata.len();
    if ydim == 0 {
        return Err(undefined(
            "spline",
            "zero ydata size indexes u(1) outside its allocation",
        ));
    }
    need(
        "spline",
        "xdata",
        xdata.len(),
        if ydim >= 3 { ydim } else { 0 },
    )?;
    need("spline", "d2y", d2y.len(), ydim)?;
    let mut u = vec![0.0; ydim];
    u[0] = startu;
    d2y[0] = startd;
    for i in 1..ydim - 1 {
        let sig = (xdata[i] - xdata[i - 1]) / (xdata[i + 1] - xdata[i - 1]);
        let p = sig * d2y[i - 1] + 2.0;
        d2y[i] = (sig - 1.0) / p;
        u[i] = (6.0
            * ((ydata[i + 1] - ydata[i]) / (xdata[i + 1] - xdata[i])
                - (ydata[i] - ydata[i - 1]) / (xdata[i] - xdata[i - 1]))
            / (xdata[i + 1] - xdata[i - 1])
            - sig * u[i - 1])
            / p;
    }
    d2y[ydim - 1] = 0.0;
    for k in (0..ydim - 1).rev() {
        d2y[k] = d2y[k] * d2y[k + 1] + u[k];
    }
    Ok(())
}

// Return the original one-based location. The ascending equivalence test is
// deliberately retained for descending, unordered, duplicate and NaN grids.
#[allow(
    clippy::let_and_return,
    reason = "Retain the original scalar function-result binding"
)]
fn locate(xx: &[f64], x: f64) -> usize {
    let n = xx.len();
    let ascnd = xx[n - 1] >= xx[0];
    let mut jl = 0;
    let mut ju = n + 1;
    while ju - jl > 1 {
        let jm = (ju + jl) / 2;
        if ascnd == (x >= xx[jm - 1]) {
            jl = jm;
        } else {
            ju = jm;
        }
    }
    let locate = if x == xx[0] {
        1
    } else if x == xx[n - 1] {
        n - 1
    } else {
        jl
    };
    locate
}

fn interval(
    routine: &'static str,
    xdata: &[f64],
    ydata: &[f64],
    d2y: &[f64],
    x: f64,
) -> Result<(usize, usize), SplineError> {
    if xdata.len() < 2 {
        return Err(undefined(
            routine,
            "interpolation needs two xdata points in the reference",
        ));
    }
    let klo = locate(xdata, x).min(xdata.len() - 1).max(1) - 1;
    let khi = klo + 1;
    need(routine, "ydata", ydata.len(), khi + 1)?;
    need(routine, "d2y", d2y.len(), khi + 1)?;
    Ok((klo, khi))
}

/// Interpolate or extrapolate using the reference binary search and cubic rule.
#[allow(
    clippy::let_and_return,
    reason = "Retain the original scalar function-result binding"
)]
pub fn splint(xdata: &[f64], ydata: &[f64], d2y: &[f64], x: f64) -> Result<f64, SplineError> {
    let (klo, khi) = interval("splint", xdata, ydata, d2y, x)?;
    let h = xdata[khi] - xdata[klo];
    let a = (xdata[khi] - x) / h;
    let b = (x - xdata[klo]) / h;
    let splint = a * ydata[klo]
        + b * ydata[khi]
        + ((a * a * a - a) * d2y[klo] + (b * b * b - b) * d2y[khi]) * (h * h) / 6.0;
    Ok(splint)
}

/// First derivative with the reference search, extrapolation and operation order.
#[allow(
    clippy::let_and_return,
    reason = "Retain the original scalar function-result binding"
)]
pub fn splint_deriv(xdata: &[f64], ydata: &[f64], d2y: &[f64], x: f64) -> Result<f64, SplineError> {
    let (klo, khi) = interval("splint_deriv", xdata, ydata, d2y, x)?;
    let h = xdata[khi] - xdata[klo];
    let a = (xdata[khi] - x) / h;
    let b = (x - xdata[klo]) / h;
    let da = -1.0 / h;
    let db = 1.0 / h;
    let splint_deriv = da * ydata[klo]
        + db * ydata[khi]
        + ((3.0 * (a * a) - 1.0) * da * d2y[klo] + (3.0 * (b * b) - 1.0) * db * d2y[khi]) * (h * h)
            / 6.0;
    Ok(splint_deriv)
}

fn dimension_error(message: &'static str) -> SplineError {
    SplineError::Upf(QeError {
        routine: "dosplineint",
        message,
        code: 1,
    })
}

/// Rank-one branch of Fortran's generic `dosplineint`.
pub fn dosplineint_1D(
    old_mesh: &[f64],
    old_vec: &[f64],
    new_mesh: &[f64],
    new_vec: &mut [f64],
) -> Result<(), SplineError> {
    if old_vec.len() != old_mesh.len() {
        return Err(dimension_error(
            "dimensions of old_mesh and old_vec do not match",
        ));
    }
    if new_vec.len() != new_mesh.len() {
        return Err(dimension_error(
            "dimensions of new_mesh and new_vec do not match",
        ));
    }
    if !new_vec.is_empty() && old_mesh.len() < 2 {
        return Err(undefined(
            "dosplineint_1D",
            "splint would access beyond a grid of fewer than two points",
        ));
    }
    let mut d2y = vec![0.0; old_vec.len()];
    spline(old_mesh, old_vec, 0.0, 0.0, &mut d2y)?;
    for (output, &x) in new_vec.iter_mut().zip(new_mesh) {
        *output = splint(old_mesh, old_vec, &d2y, x)?;
    }
    Ok(())
}

/// Rank-two generic branch. Shapes are `[components, mesh_points]` and flat
/// storage uses Fortran column-major indexing `component + components * point`.
/// Dimension diagnostics precede Rust storage checks, in the original order.
pub fn dosplineint_2D(
    old_mesh: &[f64],
    old_vec: &[f64],
    old_shape: [usize; 2],
    new_mesh: &[f64],
    new_vec: &mut [f64],
    new_shape: [usize; 2],
) -> Result<(), SplineError> {
    let [dim, old_dim] = old_shape;
    let [new_rows, new_dim] = new_shape;
    if dim != new_rows {
        return Err(dimension_error(
            "dimensions of old_vec and new_vec do not match",
        ));
    }
    if old_dim != old_mesh.len() {
        return Err(dimension_error(
            "dimensions of old_mesh and old_vec do not match",
        ));
    }
    if new_dim != new_mesh.len() {
        return Err(dimension_error(
            "dimensions of new_mesh and new_vec do not match",
        ));
    }
    let old_size = dim
        .checked_mul(old_dim)
        .ok_or_else(|| undefined("dosplineint_2D", "old shape size overflow"))?;
    let new_size = dim
        .checked_mul(new_dim)
        .ok_or_else(|| undefined("dosplineint_2D", "new shape size overflow"))?;
    need("dosplineint_2D", "old_vec", old_vec.len(), old_size)?;
    need("dosplineint_2D", "new_vec", new_vec.len(), new_size)?;
    if dim == 0 {
        return Ok(());
    }
    if new_dim != 0 && old_dim < 2 {
        return Err(undefined(
            "dosplineint_2D",
            "splint would access beyond a grid of fewer than two points",
        ));
    }
    let mut d2y = vec![0.0; old_dim];
    for i in 0..dim {
        d2y.fill(0.0);
        let row: Vec<_> = (0..old_dim).map(|j| old_vec[i + dim * j]).collect();
        spline(old_mesh, &row, 0.0, 0.0, &mut d2y)?;
        for j in 0..new_dim {
            new_vec[i + dim * j] = splint(old_mesh, &row, &d2y, new_mesh[j])?;
        }
    }
    Ok(())
}

/// Uniform-grid interpolation. Fortran `INT(x/dq)` truncates toward zero.
///
/// Nonfinite or unrepresentable INT results and overflow of its following `+1`
/// are outside the reference's defined domain and return a safe Rust error.
/// All checks happen before writes. Unwritten Rust output suffixes are preserved.
pub fn splint_eq(
    dq: f64,
    ydata: &[f64],
    d2y: &[f64],
    xlist: &[f64],
    s: &mut [f64],
) -> Result<(), SplineError> {
    if xlist.is_empty() {
        return Ok(());
    }
    if ydata.len() < 2 {
        return Err(undefined(
            "splint_eq",
            "interpolation needs two ydata points in the reference",
        ));
    }
    if ydata.len() > i32::MAX as usize {
        return Err(undefined(
            "splint_eq",
            "SIZE(ydata) is outside the reference integer32 range",
        ));
    }
    need("splint_eq", "s", s.len(), xlist.len())?;
    let mut intervals = Vec::with_capacity(xlist.len());
    for &x in xlist {
        let integer = crate::fortran::integer_conversion(x / dq, false)
            .and_then(|index| index.checked_add(1))
            .ok_or_else(|| {
                undefined(
                    "splint_eq",
                    "INT(x/dq) or its +1 is outside the defined integer32 range",
                )
            })?;
        let klo = integer.min((ydata.len() - 1) as i32).max(1) as usize - 1;
        need("splint_eq", "d2y", d2y.len(), klo + 2)?;
        intervals.push(klo);
    }
    for ((&x, value), klo) in xlist.iter().zip(s).zip(intervals) {
        let khi = klo + 1;
        let xlo = klo as f64 * dq;
        let xhi = khi as f64 * dq;
        let h = xhi - xlo;
        let a = (xhi - x) / h;
        let b = (x - xlo) / h;
        *value = a * ydata[klo]
            + b * ydata[khi]
            + ((a * a * a - a) * d2y[klo] + (b * b * b - b) * d2y[khi]) * (h * h) / 6.0;
    }
    Ok(())
}
