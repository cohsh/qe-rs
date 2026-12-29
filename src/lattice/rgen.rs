// Derived from QE 7.6 Modules/rgen.f90.
// Copyright (C) 2001-2010 Quantum ESPRESSO group. GPL-2.0-or-later; see License.
// Reference commit: 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.

use crate::blas::DNRM2;
use crate::diagnostics::QeError;
use crate::sort::hpsort;
use std::error::Error;
use std::fmt;

/// Reference fatal errors and separately identified invalid calling domains.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RgenError {
    Qe(QeError),
    Bounds {
        mxr: i32,
        vectors_len: usize,
        squared_norms_len: usize,
    },
    /// A nonfinite or oversized index estimate cannot be converted to the
    /// reference default integer, incremented, or used in its DO bounds.
    IntegerRange {
        axis: usize,
    },
    NeighborCountOverflow,
}

impl fmt::Display for RgenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rgen: {self:?}")
    }
}

impl Error for RgenError {}

/// Generate neighbor shells using the reference enumeration and swap cycles.
///
/// `at` and `bg` contain `[a1,a2,a3]` and `[b1,b2,b3]`, respectively, each in
/// Cartesian coordinates. Outputs use the same vector-major layout. Distances
/// satisfy `r² <= rmax²` and `abs(r²) > 1e-10`; equal distances retain the
/// enumeration order through QE's index tie-breaker. Fortran `ANINT` half-ties
/// round away from zero, as does Rust `round`.
///
/// On success only the first returned count entries are defined by QE. On a
/// QE capacity error, already enumerated entries remain written and unsorted;
/// the error code is the first overflowing neighbor count. Output tails are
/// never initialized here. A zero radius returns before all other checks, as
/// upstream. Otherwise `mxr >= 1` is required because upstream writes `irr(1)`
/// even for no neighbors. Safe bounds and reference integer-range checks are
/// Rust API errors, not emulated outcomes for invalid Fortran inputs. The API
/// does not impose a work limit on the potentially large enumeration loops.
#[allow(
    clippy::too_many_arguments,
    reason = "Preserve reference in/out arguments"
)]
pub fn rgen(
    dtau: [f64; 3],
    rmax: f64,
    mxr: i32,
    at: [[f64; 3]; 3],
    bg: [[f64; 3]; 3],
    r: &mut [[f64; 3]],
    r2: &mut [f64],
) -> Result<usize, RgenError> {
    if rmax == 0.0 {
        return Ok(0);
    }
    let capacity = usize::try_from(mxr).ok().filter(|&count| count >= 1);
    let Some(capacity) = capacity.filter(|&count| r.len() >= count && r2.len() >= count) else {
        return Err(RgenError::Bounds {
            mxr,
            vectors_len: r.len(),
            squared_norms_len: r2.len(),
        });
    };

    // MATMUL(dtau,bg): dot dtau with each reciprocal column. Preserve the
    // product/addition order; do not introduce a hypot or fused operation.
    let ds = bg.map(|b| {
        let value = crate::cell::dot(dtau, b);
        value - value.round()
    });
    let dtau0: [f64; 3] =
        std::array::from_fn(|ipol| crate::cell::cartesian_component(&at, &ds, ipol));
    let mut bounds = [0_i32; 3];
    for (axis, b) in bg.iter().enumerate() {
        let estimate = DNRM2(3, b, 1).expect("fixed three-element BLAS input") * rmax;
        let bound = crate::fortran::integer_conversion(estimate, false)
            .and_then(|truncated| truncated.checked_add(2))
            .ok_or(RgenError::IntegerRange { axis: axis + 1 })?;
        // The reference DO iteration count and unary negation must fit i32.
        if bound.checked_neg().is_none()
            || (bound >= 0
                && bound
                    .checked_mul(2)
                    .and_then(|n| n.checked_add(1))
                    .is_none())
        {
            return Err(RgenError::IntegerRange { axis: axis + 1 });
        }
        bounds[axis] = bound;
    }

    let [nm1, nm2, nm3] = bounds;
    let mut nrm = 0_usize;
    for i in -nm1..=nm1 {
        for j in -nm2..=nm2 {
            for k in -nm3..=nm3 {
                let mut t = [0.0; 3];
                let mut tt = 0.0;
                for ipol in 0..3 {
                    t[ipol] = f64::from(i) * at[0][ipol]
                        + f64::from(j) * at[1][ipol]
                        + f64::from(k) * at[2][ipol]
                        - dtau0[ipol];
                    tt += t[ipol] * t[ipol];
                }
                if tt <= rmax * rmax && tt.abs() > 1.0e-10 {
                    if nrm == i32::MAX as usize {
                        return Err(RgenError::NeighborCountOverflow);
                    }
                    nrm += 1;
                    if nrm > capacity {
                        return Err(RgenError::Qe(QeError {
                            routine: "rgen",
                            message: "too many r-vectors",
                            code: i32::try_from(nrm)
                                .expect("the allocated capacity plus one fits reference integer"),
                        }));
                    }
                    r[nrm - 1] = t;
                    r2[nrm - 1] = tt;
                }
            }
        }
    }

    let mut irr = vec![0; capacity];
    if nrm > 1 {
        hpsort(
            i32::try_from(nrm).expect("count is bounded by mxr"),
            r2,
            &mut irr,
        )
        .expect("checked output lengths and allocated index buffer");
    }
    for ir in 0..nrm.saturating_sub(1) {
        loop {
            let indsw = usize::try_from(irr[ir] - 1).expect("initialized sort index");
            if indsw == ir {
                break;
            }
            let target = usize::try_from(irr[indsw] - 1).expect("initialized sort index");
            #[allow(
                clippy::needless_range_loop,
                reason = "Preserve the reference's componentwise permutation-cycle swaps"
            )]
            for ipol in 0..3 {
                let swap = r[indsw][ipol];
                r[indsw][ipol] = r[target][ipol];
                r[target][ipol] = swap;
            }
            irr.swap(ir, indsw);
        }
    }
    Ok(nrm)
}
