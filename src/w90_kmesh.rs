//! Reciprocal supercell ordering and finite-difference neighbour shells.
//! Wannier90 src/kmesh.F90 at 1d6b187374a2d50b509e5e79e2cab01a79ff7ce1.
//! Copyright (c) 1996-2020 The Wannier90 Developer Group and individual
//! contributors. GPL-2.0-or-later. Rust translation, 2026-12-30.

use crate::cell::dot;
use crate::constants::eps8;
use crate::w90_operations::OperationError;
use crate::w90_utility::{Lattice, utility_frac_to_cart};

const NSUPCELL: i32 = 5;
type Index = [i32; 3];

/// Return the first one-based index within eps8 of the exact maximum.
pub fn internal_maxloc(dist: &[f64]) -> Option<usize> {
    let (&first, tail) = dist.split_first()?;
    let mut guess = 0;
    let mut maximum = first;
    for (i, &value) in tail.iter().enumerate() {
        if value > maximum {
            maximum = value;
            guess = i + 1;
        }
    }
    Some(
        dist[..guess]
            .iter()
            .position(|&x| (x - maximum).abs() < eps8)
            .unwrap_or(guess)
            + 1,
    )
}

fn shift(lmn: Index, lattice: &Lattice) -> [f64; 3] {
    let mut pos = [0.; 3];
    utility_frac_to_cart(&lmn.map(f64::from), &mut pos, lattice);
    pos
}

pub fn kmesh_supercell_sort(recip_lattice: &Lattice) -> Vec<Index> {
    let mut lmn = vec![[0; 3]];
    let mut dist = vec![0.];
    for l in -NSUPCELL..=NSUPCELL {
        for m in -NSUPCELL..=NSUPCELL {
            for n in -NSUPCELL..=NSUPCELL {
                let index = [l, m, n];
                if index == [0; 3] {
                    continue;
                }
                let pos = shift(index, recip_lattice);
                lmn.push(index);
                dist.push(dot(pos, pos).sqrt());
            }
        }
    }
    let mut lmn_cp = vec![[0; 3]; lmn.len()];
    for item in lmn_cp.iter_mut().rev() {
        let index = internal_maxloc(&dist).expect("nonempty supercell") - 1;
        *item = lmn[index];
        dist[index] = -1.;
    }
    lmn_cp
}

pub fn kmesh_get_bvectors(
    multi: usize,
    kpt: usize,
    shell_dist: f64,
    lmn: &[Index],
    recip_lattice: &Lattice,
    kpt_cart: &[[f64; 3]],
    kmesh_tol: f64,
) -> Result<Vec<[f64; 3]>, OperationError> {
    if !(1..=kpt_cart.len()).contains(&kpt) || multi == 0 {
        return Err(OperationError::Io("invalid k-point or multiplicity"));
    }
    let mut bvector = Vec::new();
    let center = kpt_cart[kpt - 1];
    for &index in lmn {
        let vkpp2 = shift(index, recip_lattice);
        for point in kpt_cart {
            let vkpp: [f64; 3] = std::array::from_fn(|i| vkpp2[i] + point[i]);
            let diff = std::array::from_fn(|i| center[i] - vkpp[i]);
            let dist = dot(diff, diff).sqrt();
            if dist >= shell_dist * (1. - kmesh_tol) && dist <= shell_dist * (1. + kmesh_tol) {
                if bvector.len() == multi {
                    return Err(OperationError::Io("too many b-vectors"));
                }
                bvector.push(std::array::from_fn(|i| vkpp[i] - center[i]));
            }
            if bvector.len() == multi {
                break;
            }
        }
    }
    if bvector.len() < multi {
        return Err(OperationError::Io(
            "kmesh_get_bvector: Not enough bvectors found",
        ));
    }
    Ok(bvector)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ties_use_the_first_near_maximum() {
        assert_eq!(internal_maxloc(&[1. - eps8 / 2., 1., 1.]), Some(1));
        assert_eq!(internal_maxloc(&[0., eps8]), Some(2));
    }
}
