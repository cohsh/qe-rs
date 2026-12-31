//! Symmetry operations on the points of the FFT grid, QE 7.6
//! PW/src/ruotaijk.f90. Copyright (C) 2001-2020 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Rotations store Fortran columns in the outer index: s(i,j) is
//! s[j-1][i-1]. The older ruotaijk entry point is not translated.

#![allow(
    non_upper_case_globals,
    clippy::too_many_arguments,
    reason = "Keep the original names and argument lists"
)]

use super::electrons::Result;

type Rotation = [[i32; 3]; 3];

/// Scale the rotations s(3,3,nsym) and the fractional translations
/// ft(3,nsym) of the crystal axes to the nr1 x nr2 x nr3 grid. Returns
/// s_scaled(3,3,nsym) and ftau(3,nsym).
pub fn scale_sym_ops(
    s: &[Rotation],
    ft: &[[f64; 3]],
    nr1: i32,
    nr2: i32,
    nr3: i32,
) -> Result<(Vec<Rotation>, Vec<[i32; 3]>)> {
    const eps2: f64 = 1.0e-5;
    if s.len() != ft.len() || nr1 < 1 || nr2 < 1 || nr3 < 1 {
        return Err("scale_sym_ops: inconsistent arguments".into());
    }
    let nr = [nr1, nr2, nr3];
    let mut bad = 0;
    let mut s_scaled = Vec::with_capacity(s.len());
    let mut ftau = Vec::with_capacity(s.len());
    for (s, ft) in s.iter().zip(ft) {
        let mut compatible = true;
        let mut scaled = [[0; 3]; 3];
        for j in 0..3 {
            for i in 0..3 {
                // s_scaled(i,j) = s(i,j) * nr_j / nr_i
                compatible &= (s[j][i] * nr[j]) % nr[i] == 0;
                scaled[j][i] = s[j][i] * nr[j] / nr[i];
            }
        }
        if !compatible {
            // found rotation not compatible with FFT grid
            bad += 1;
        }
        s_scaled.push(scaled);
        let ft_: [f64; 3] = std::array::from_fn(|i| ft[i] * f64::from(nr[i]));
        if (0..3).any(|i| (ft_[i] - ft_[i].round()).abs() / f64::from(nr[i]) > eps2) {
            // found fractional translation not compatible with FFT grid
            bad += 1;
        }
        // NINT rounds halves away from zero, like round.
        ftau.push(ft_.map(|x| x.round() as i32));
    }
    if bad > 0 {
        return Err(format!("scale_sym_ops: incompatible FFT grid ({bad})").into());
    }
    Ok((s_scaled, ftau))
}

/// The grid point (ri,rj,rk) that a scaled operation associates with the
/// point (i,j,k). All indices are one-based.
pub fn rotate_grid_point(
    s_scaled: &Rotation,
    ftau: &[i32; 3],
    i: i32,
    j: i32,
    k: i32,
    nr1: i32,
    nr2: i32,
    nr3: i32,
) -> (i32, i32, i32) {
    let point = [i - 1, j - 1, k - 1];
    let nr = [nr1, nr2, nr3];
    let r: [i32; 3] = std::array::from_fn(|c| {
        let column = &s_scaled[c];
        let mut r = column[0] * point[0] + column[1] * point[1] + column[2] * point[2] - ftau[c];
        // MOD keeps the sign of its first argument.
        r = r % nr[c] + 1;
        if r < 1 {
            r += nr[c];
        }
        r
    });
    (r[0], r[1], r[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDENTITY: Rotation = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    // s(1,2) = -1 and s(2,1) = 1: a quarter turn in the first two axes.
    const TURN: Rotation = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]];

    #[test]
    fn scaled_operations_permute_the_grid_and_apply_the_translation() {
        let (s, ftau) =
            scale_sym_ops(&[IDENTITY, TURN], &[[0.5, 0.0, 0.25], [0.0; 3]], 4, 4, 8).unwrap();
        assert_eq!(s, [IDENTITY, TURN]);
        assert_eq!(ftau, [[2, 0, 2], [0, 0, 0]]);
        // The translation shifts the first index by two and the third by two.
        assert_eq!(
            rotate_grid_point(&s[0], &ftau[0], 1, 3, 2, 4, 4, 8),
            (3, 3, 8)
        );
        // ri = j-1 and rj = -(i-1), folded into the grid.
        assert_eq!(
            rotate_grid_point(&s[1], &ftau[1], 2, 4, 5, 4, 4, 8),
            (4, 4, 5)
        );
        let mut seen = [false; 16];
        for i in 1..=4 {
            for j in 1..=4 {
                let (ri, rj, rk) = rotate_grid_point(&s[1], &ftau[1], i, j, 1, 4, 4, 8);
                assert_eq!(rk, 1);
                seen[((ri - 1) + 4 * (rj - 1)) as usize] = true;
            }
        }
        assert!(seen.iter().all(|&point| point));
    }

    #[test]
    fn unequal_grids_scale_the_rotation_and_reject_incompatible_cases() {
        // s_scaled(2,1) = s(2,1) * nr1 / nr2.
        let shear: Rotation = [[1, 2, 0], [0, 1, 0], [0, 0, 1]];
        let (s, ftau) = scale_sym_ops(&[shear], &[[0.0, 0.25, 0.0]], 4, 8, 2).unwrap();
        assert_eq!(s, [[[1, 1, 0], [0, 1, 0], [0, 0, 1]]]);
        assert_eq!(ftau, [[0, 2, 0]]);
        // A quarter turn needs equal grids along its two axes.
        assert!(scale_sym_ops(&[TURN], &[[0.0; 3]], 4, 8, 2).is_err());
        // A third of the cell is not a point of a grid of four.
        assert!(scale_sym_ops(&[IDENTITY], &[[1.0 / 3.0, 0.0, 0.0]], 4, 4, 4).is_err());
        assert!(scale_sym_ops(&[IDENTITY], &[], 4, 4, 4).is_err());
    }
}
