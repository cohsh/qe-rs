// Derived from Quantum ESPRESSO 7.6, Modules/sort.f90.
// Copyright (C) 2001-2022 Quantum ESPRESSO Foundation.
// GPL-2.0-or-later; see License.
// Reference commit: 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.

//! The reference heapsort routines, including their comparison semantics.
//!
//! Values and indices move together. Only the first `n` entries are changed;
//! an input `indices[0] == 0` initializes those indices to `1..=n`. Otherwise
//! supplied indices, including duplicates and negative integers, are preserved.
//! Even for `n <= 0`, the Fortran routines inspect `ind(1)` before returning.
//!
//! The safe Rust API requires `values.len() >= max(n, 0)` and
//! `indices.len() >= max(n, 1)`. These checks protect Rust callers; insufficient
//! arrays are outside the reference routine's valid calling preconditions.
//! Checks run before initialization, so an error leaves both arrays unchanged.
//! Floating-point exception flags and trapping behavior are not reproduced.

use std::error::Error;
use std::fmt;

/// Array lengths do not meet a reference routine's calling preconditions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SortBoundsError {
    pub n: i32,
    pub values_len: usize,
    pub indices_len: usize,
    pub required_values: usize,
    pub required_indices: usize,
}

impl fmt::Display for SortBoundsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "sort n={}: need at least {} values and {} indices, got {} and {}",
            self.n, self.required_values, self.required_indices, self.values_len, self.indices_len
        )
    }
}

impl Error for SortBoundsError {}

fn initialize<T>(n: i32, values: &[T], indices: &mut [i32]) -> Result<usize, SortBoundsError> {
    let count = crate::fortran::extent(n);
    let required_indices = count.max(1);
    if values.len() < count || indices.len() < required_indices {
        return Err(SortBoundsError {
            n,
            values_len: values.len(),
            indices_len: indices.len(),
            required_values: count,
            required_indices,
        });
    }
    if indices[0] == 0 {
        for (position, index) in indices[..count].iter_mut().enumerate() {
            // count originates in a nonnegative i32, so this conversion fits.
            *index = i32::try_from(position + 1).expect("index is bounded by n");
        }
    }
    Ok(count)
}

/// The shared hiring/retirement and demotion steps of the three routines.
/// `before` retains each routine's original, potentially non-total comparison.
fn heapsort<T: Copy>(
    n: usize,
    values: &mut [T],
    indices: &mut [i32],
    before: impl Fn(T, i32, T, i32) -> bool,
) {
    if n < 2 {
        return;
    }
    // Keep heap positions one-based, as in the original Fortran.
    let mut l = n / 2 + 1;
    let mut ir = n;
    loop {
        let (rra, iind);
        if l > 1 {
            l -= 1;
            rra = values[l - 1];
            iind = indices[l - 1];
        } else {
            rra = values[ir - 1];
            iind = indices[ir - 1];
            values[ir - 1] = values[0];
            indices[ir - 1] = indices[0];
            ir -= 1;
            if ir == 1 {
                values[0] = rra;
                indices[0] = iind;
                return;
            }
        }
        let mut i = l;
        let mut j = l + l;
        while j <= ir {
            if j < ir && before(values[j - 1], indices[j - 1], values[j], indices[j]) {
                j += 1;
            }
            if before(rra, iind, values[j - 1], indices[j - 1]) {
                values[i - 1] = values[j - 1];
                indices[i - 1] = indices[j - 1];
                i = j;
                j += j;
            } else {
                j = ir + 1;
            }
        }
        values[i - 1] = rra;
        indices[i - 1] = iind;
    }
}

/// Port of `hpsort_eps`, preserving the reference's epsilon comparison.
///
/// When `abs(a-b) >= eps`, only `a < b` decides their order. Otherwise their
/// indices decide it. This intentionally retains the upstream non-transitive
/// epsilon ordering bug, NaN comparisons, and the behavior of negative, zero,
/// infinite, or NaN epsilon. In particular, `eps == 0` does not apply the
/// index tie-breaker to equal finite values; it is not equivalent to `hpsort`.
pub fn hpsort_eps(
    n: i32,
    ra: &mut [f64],
    ind: &mut [i32],
    eps: f64,
) -> Result<(), SortBoundsError> {
    let count = initialize(n, ra, ind)?;
    heapsort(count, ra, ind, |a, ia, b, ib| {
        if (a - b).abs() >= eps { a < b } else { ia < ib }
    });
    Ok(())
}

/// Port of `hpsort`; equal values are ordered by their supplied indices.
///
/// NaNs follow Fortran's ordered `<` and `==` branches, without imposing a
/// total order. Signed zeros compare equal and retain their individual bits.
pub fn hpsort(n: i32, ra: &mut [f64], ind: &mut [i32]) -> Result<(), SortBoundsError> {
    let count = initialize(n, ra, ind)?;
    heapsort(count, ra, ind, |a, ia, b, ib| a < b || (a == b && ia < ib));
    Ok(())
}

/// Port of `ihpsort` for the reference's 32-bit default integers.
pub fn ihpsort(n: i32, ia: &mut [i32], ind: &mut [i32]) -> Result<(), SortBoundsError> {
    let count = initialize(n, ia, ind)?;
    heapsort(count, ia, ind, |a, ia, b, ib| a < b || (a == b && ia < ib));
    Ok(())
}
