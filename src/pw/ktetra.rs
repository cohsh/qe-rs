//! QE 7.6 PW/src/tetra.f90, MODULE ktetra. Copyright (C) 2016 Quantum
//! ESPRESSO Foundation. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Tetrahedra of a uniform grid of k points. Only tetra_init is translated.
//! The optimized tetrahedra and the weights of the occupations are not
//! included.

use super::electrons::Result;
use super::geometry::{position, residual};
use super::symm_base::Symmetry;
use crate::cell::{cartesian_component, dot, ws::triples};
use crate::diagnostics::QeError;
use crate::ph::symmetry::rotate;
use crate::precision::square;

/// The corners of the six tetrahedra of a cube. The bits of a number tell
/// in which directions the corner is displaced from the first one.
const CORNERS: [[usize; 4]; 6] = [
    [0, 1, 2, 5],
    [1, 2, 3, 5],
    [0, 2, 4, 5],
    [2, 3, 5, 7],
    [2, 5, 6, 7],
    [2, 4, 5, 6],
];

/// Whether two points in crystal axes differ by a reciprocal lattice
/// vector, or one of them from the opposite of the other.
fn equivalent(xkr: [f64; 3], xkg: [f64; 3], time_reversal: bool) -> Result<bool> {
    let distance = |sign: f64| -> Result<f64> {
        let mut delta = 0.0;
        for (xkr, xkg) in xkr.into_iter().zip(xkg) {
            delta += square(residual(xkr - sign * xkg)?);
        }
        Ok(delta.sqrt())
    };
    let eps = 1.0e-5;
    Ok(distance(1.0)? < eps || (time_reversal && distance(-1.0)? < eps))
}

/// Tetrahedron method according to P. E. Bloechl et al, PRB49, 16223
/// (1994). `xk` lists the irreducible points of the grid nk1, nk2, nk3 with
/// the offsets k1, k2, k3, in units of 2 pi / alat. The first nsym
/// operations of the crystal, and time reversal if the crystal has it,
/// generate the others. The points pass to crystal axes and back. Returns
/// the positions in this list of the four corners of each tetrahedron.
pub fn tetra_init(
    nsym: usize,
    symmetry: &Symmetry,
    [k1, k2, k3]: [i32; 3],
    [nk1, nk2, nk3]: [i32; 3],
    xk: &mut [[f64; 3]],
) -> Result<Vec<[usize; 4]>> {
    let failure = |message, index: usize| QeError {
        routine: "tetra_init",
        message,
        code: index as i32 + 1,
    };
    let mesh = [nk1, nk2, nk3];
    let grid = || triples([0; 3], mesh.map(|nk| nk - 1));
    for xk in xk.iter_mut() {
        *xk = symmetry.at.map(|at| dot(at, *xk));
    }
    // Every irreducible point rotated by every operation.
    let rotated = |xk: &[f64; 3]| -> Vec<[f64; 3]> {
        (0..nsym)
            .map(|ns| rotate(&symmetry.s[ns], *xk, symmetry.t_rev[ns] == 1, false))
            .collect()
    };
    let images: Vec<_> = xk.iter().map(rotated).collect();

    // Locate the points of the uniform grid in the list of irreducible
    // points. The first equivalent one is taken.
    let mut equiv = Vec::new();
    for [i, j, k] in grid() {
        let component = |n: i32, k: i32, nk: i32| {
            f64::from(n) / f64::from(nk) + f64::from(k) / 2.0 / f64::from(nk)
        };
        let xkg = [
            component(i, k1, nk1),
            component(j, k2, nk2),
            component(k, k3, nk3),
        ];
        let mut found = None;
        'list: for (n, images) in images.iter().enumerate() {
            for &xkr in images {
                if equivalent(xkr, xkg, symmetry.time_reversal)? {
                    found = Some(n);
                    break 'list;
                }
            }
        }
        let nk = equiv.len();
        equiv.push(found.ok_or_else(|| failure("cannot locate  k point", nk))?);
    }
    // A displaced grid may not have the full symmetry of the lattice.
    if let Some(n) = (0..xk.len()).find(|n| !equiv.contains(n)) {
        return Err(failure("cannot remap grid on k-point list", n).into());
    }
    for xk in xk.iter_mut() {
        *xk = std::array::from_fn(|i| cartesian_component(&symmetry.bg, xk, i));
    }

    let mut tetra = Vec::with_capacity(6 * equiv.len());
    for first in grid() {
        let cube: [usize; 8] = std::array::from_fn(|corner| {
            let point = std::array::from_fn(|axis| {
                (first[axis] + i32::from(corner >> axis & 1 == 1)) % mesh[axis]
            });
            equiv[position(point, mesh)]
        });
        tetra.extend(CORNERS.map(|corners| corners.map(|corner| cube[corner])));
    }
    Ok(tetra)
}

#[cfg(test)]
mod tests {
    use super::super::cartesian_column;
    use super::super::symm_base::tests::reduced;
    use super::*;

    /// The irreducible points of a grid and their weights.
    fn irreducible(group: &Symmetry, nk: [i32; 3], k: [i32; 3]) -> (Vec<[f64; 3]>, Vec<f64>) {
        let list = reduced(group, nk, k).unwrap();
        let xk = (1..=list.nks).map(|ik| cartesian_column(&list.xk, ik).unwrap());
        (xk.collect(), list.wk.unwrap().data().to_vec())
    }

    #[test]
    fn every_point_belongs_to_24_tetrahedra() {
        // A tetragonal cell. The grid has the symmetry of its lattice.
        let at = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
        let bg = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.5]];
        for (tau, k) in [
            (vec![[0.0; 3]], [0; 3]),
            (vec![[0.0; 3]], [1; 3]),
            // An atom at a general position removes every rotation.
            (vec![[0.0; 3], [0.1, 0.2, 0.35]], [0; 3]),
        ] {
            let nk = [4, 4, 2];
            let species: Vec<usize> = (0..tau.len()).collect();
            let group = Symmetry::crystal(at, bg, &tau, &species, false).unwrap();
            let (mut xk, wk) = irreducible(&group, nk, k);
            let given = xk.clone();
            let tetra = tetra_init(group.nsym, &group, k, nk, &mut xk).unwrap();
            assert_eq!(tetra.len(), 6 * 32);
            // The number of corners is the weight of an irreducible point.
            let mut corners = vec![0; xk.len()];
            for &corner in tetra.as_flattened() {
                corners[corner] += 1;
            }
            for (&corners, wk) in corners.iter().zip(wk) {
                assert!((f64::from(corners) / (24.0 * 32.0) - wk).abs() < 1.0e-14);
            }
            for (xk, given) in xk.as_flattened().iter().zip(given.as_flattened()) {
                assert!((xk - given).abs() < 1.0e-15);
            }
        }
    }

    #[test]
    fn the_tetrahedra_fill_the_cube() {
        let point = |corner: usize| [0, 1, 2].map(|axis| (corner >> axis & 1) as f64);
        let mut total = 0.0;
        for corners in CORNERS {
            let [a, b, c, d] = corners.map(point);
            let edge = |p: [f64; 3]| [0, 1, 2].map(|i| p[i] - a[i]);
            total += crate::cell::volume(1.0, [edge(b), edge(c), edge(d)]).omega / 6.0;
        }
        assert!((total - 1.0).abs() < 1.0e-15);
    }

    #[test]
    fn a_list_that_does_not_match_the_grid_is_refused() {
        let group = Symmetry::cubic(&[[0.0; 3]]).unwrap();
        let (list, _) = irreducible(&group, [4; 3], [0; 3]);
        let failed = |mut xk: Vec<[f64; 3]>| {
            let error = tetra_init(group.nsym, &group, [0; 3], [4; 3], &mut xk).unwrap_err();
            let error = error.downcast::<QeError>().unwrap();
            (error.message, error.code)
        };
        // The second point of the full grid is the first multiple of b3.
        let first = list[..1].to_vec();
        assert_eq!(failed(first), ("cannot locate  k point", 2));
        let mut more = list.clone();
        more.push([0.1, 0.0, 0.0]);
        let last = more.len() as i32;
        assert_eq!(failed(more), ("cannot remap grid on k-point list", last));
    }
}
