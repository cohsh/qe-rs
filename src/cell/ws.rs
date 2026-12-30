//! Lattice enumeration shared by the EPW and Wannier90 Wigner-Seitz routines.
//! Quantum ESPRESSO 7.6 and Wannier90 1d6b187374a2d50b509e5e79e2cab01a79ff7ce1.
//! Copyright (C) EPW-Collaboration and the Wannier90 Developer Group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

use crate::fortran::ArrayError;

pub(crate) fn triples(first: [i32; 3], last: [i32; 3]) -> impl Iterator<Item = [i32; 3]> {
    (first[0]..=last[0]).flat_map(move |i| {
        (first[1]..=last[1]).flat_map(move |j| (first[2]..=last[2]).map(move |k| [i, j, k]))
    })
}

pub(crate) fn symmetric(bounds: [i32; 3]) -> impl Iterator<Item = [i32; 3]> {
    triples(bounds.map(|v| -v), bounds)
}

/// The extra cell on each side bounds the distance search in Wannier90.
/// EPW supplies its own search extent. Verify the entire index difference
/// fits the default integer before constructing any displacement.
pub(crate) fn translations(grid: [i32; 3], limit: [i32; 3]) -> Result<Vec<[i32; 3]>, ArrayError> {
    let mut count = 1i32;
    for (n, r) in grid.into_iter().zip(limit) {
        if n <= 0 || r < 0 {
            return Err(ArrayError::SizeOverflow);
        }
        let span = r
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or(ArrayError::SizeOverflow)?;
        n.checked_mul(span).ok_or(ArrayError::SizeOverflow)?;
        count = count.checked_mul(span).ok_or(ArrayError::SizeOverflow)?;
    }
    let mut shifts = Vec::new();
    shifts
        .try_reserve_exact(count as usize)
        .map_err(|_| ArrayError::AllocationFailure)?;
    shifts.extend(symmetric(limit).map(|v| std::array::from_fn(|i| v[i] * grid[i])));
    Ok(shifts)
}

/// Both codes accumulate the nine products in row-then-column order.
pub(crate) fn length_squared(metric: &[[f64; 3]; 3], v: [f64; 3]) -> f64 {
    let mut value = 0.;
    for (i, &x) in v.iter().enumerate() {
        for (j, &y) in v.iter().enumerate() {
            value += x * metric[i][j] * y;
        }
    }
    value
}
