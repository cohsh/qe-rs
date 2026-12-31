//! k points of a run before the reduction by symmetry, QE 7.6.
//! PW/src/start_k.f90, Copyright (C) 2011 Quantum ESPRESSO group. The choice
//! between the input list and the automatic grid follows PW/src/setup.f90,
//! Copyright (C) 2001-2020 Quantum ESPRESSO group, and
//! LR_Modules/setup_nscf.f90, Copyright (C) 2001-2018 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.

#![allow(
    clippy::too_many_arguments,
    reason = "Keep the original argument lists"
)]

use super::electrons::Result;
use super::geometry::{cryst_to_cart, kpoint_grid};
use super::klist::KlistState;
use super::nonlocal::dimension;
use super::symm_base::Symmetry;
use crate::diagnostics::QeError;
use crate::fortran::FArray;

/// Rust owner of the SAVE variables of one run: the automatic grid nk1, nk2,
/// nk3 with its offsets k1, k2, k3 and the nks_start points of the input
/// list with their weights. The points are in units of 2 pi / alat.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StartK {
    pub nk1: i32,
    pub nk2: i32,
    pub nk3: i32,
    pub k1: i32,
    pub k2: i32,
    pub k3: i32,
    pub nks_start: usize,
    pub wk_start: Vec<f64>,
    pub xk_start: Vec<[f64; 3]>,
}

impl StartK {
    /// Store the grid of the input and its list of points. k_points is the
    /// convention of the K_POINTS card. The reciprocal axes bg convert a
    /// list in crystal axes.
    pub fn init_start_k(
        nk1_: i32,
        nk2_: i32,
        nk3_: i32,
        k1_: i32,
        k2_: i32,
        k3_: i32,
        k_points: &str,
        xk_: &[[f64; 3]],
        wk_: &[f64],
        bg: &[[f64; 3]; 3],
    ) -> Result<Self> {
        let mut start = Self::default();
        let done = start.reset_grid(nk1_, nk2_, nk3_, k1_, k2_, k3_);
        if k_points == "automatic" && !done {
            return Err(QeError {
                routine: "init_start_k",
                message: "automatic k-points and nk*=0?",
                code: 1,
            }
            .into());
        }
        if k_points == "gamma" {
            start.xk_start = vec![[0.0; 3]];
            start.wk_start = vec![1.0];
        } else {
            if xk_.len() != wk_.len() {
                return Err("init_start_k: expected one weight per k point".into());
            }
            let mut xk = FArray::from_vec([3, xk_.len()], [1, 1], xk_.concat())?;
            if k_points == "crystal" {
                cryst_to_cart(dimension(xk_.len())?, &mut xk, bg, 1)?;
            }
            start.xk_start = xk
                .as_defined_slice()?
                .chunks_exact(3)
                .map(|x| [x[0], x[1], x[2]])
                .collect();
            start.wk_start = wk_.to_vec();
        }
        start.nks_start = start.xk_start.len();
        Ok(start)
    }

    /// Reset the automatic grid to new values if these are > 0. The original
    /// tests the product, which also accepts two negative values.
    pub fn reset_grid(
        &mut self,
        nk1_: i32,
        nk2_: i32,
        nk3_: i32,
        k1_: i32,
        k2_: i32,
        k3_: i32,
    ) -> bool {
        let reset_grid = nk1_ > 0 && nk2_ > 0 && nk3_ > 0;
        if !reset_grid {
            return false;
        }
        self.nk1 = nk1_;
        self.nk2 = nk2_;
        self.nk3 = nk3_;
        self.k1 = k1_;
        self.k2 = k2_;
        self.k3 = k3_;
        true
    }

    /// The points that setup and setup_nscf pass to irreducible_BZ: the
    /// input list as it is, or the automatic grid reduced by the first nrot
    /// rotations of the lattice and by time reversal. With newgrid the grid
    /// replaces the list.
    pub fn starting_points(
        &self,
        nrot: usize,
        symmetry: &Symmetry,
        newgrid: bool,
    ) -> Result<KlistState> {
        if self.nks_start > 0 && !newgrid {
            let nkstot = dimension(self.nks_start)?;
            let xk = FArray::from_vec([3, self.nks_start], [1, 1], self.xk_start.concat())?;
            let mut list = KlistState::new(nkstot, xk);
            list.wk = Some(FArray::from_vec(
                [self.nks_start],
                [1],
                self.wk_start.clone(),
            )?);
            list.nkstot = Some(nkstot);
            return Ok(list);
        }
        let (nk1, nk2, nk3) = (self.nk1, self.nk2, self.nk3);
        let nkr = nk1
            .checked_mul(nk2)
            .and_then(|n| n.checked_mul(nk3))
            .ok_or("mesh overflow")?;
        let nrot = dimension(nrot)?;
        let time_reversal = symmetry.time_reversal;
        // A large full mesh is allowed if the reduced list fits in npk.
        // Reject impossible grids before allocating the unreduced arrays.
        let npk = super::parameters::npk;
        if nkr > npk * nrot * if time_reversal { 2 } else { 1 } {
            return Err("too many k points".into());
        }
        Ok(kpoint_grid(
            nrot,
            time_reversal,
            false,
            &symmetry.s,
            &symmetry.t_rev,
            &symmetry.bg,
            npk.min(nkr),
            self.k1,
            self.k2,
            self.k3,
            nk1,
            nk2,
            nk3,
            0,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pw::electrons::CUBIC;

    #[test]
    fn a_crystal_list_becomes_cartesian_and_keeps_its_weights() {
        let bg = [[0.0, 2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 4.0]];
        let (xk, wk) = ([[0.5, 0.25, 0.0], [0.0, 0.0, 0.125]], [3.0, 1.0]);
        let list = |mode: &str| StartK::init_start_k(0, 0, 0, 0, 0, 0, mode, &xk, &wk, &bg);
        let start = list("crystal").unwrap();
        assert_eq!(start.xk_start, [[0.25, 1.0, 0.0], [0.0, 0.0, 0.5]]);
        assert_eq!((start.nks_start, start.wk_start), (2, wk.to_vec()));
        assert_eq!(list("tpiba").unwrap().xk_start, xk);
        let gamma = list("gamma").unwrap();
        assert_eq!(
            (gamma.xk_start, gamma.wk_start),
            (vec![[0.0; 3]], vec![1.0])
        );
        assert!(list("automatic").is_err());
        assert!(StartK::init_start_k(0, 0, 0, 0, 0, 0, "", &xk, &wk[..1], &bg).is_err());
    }

    #[test]
    fn the_grid_is_reduced_only_by_the_rotations_that_are_passed() {
        let mut start = StartK::default();
        assert!(!start.reset_grid(2, 0, 2, 1, 1, 1));
        assert_eq!(start, StartK::default());
        assert!(start.reset_grid(2, 2, 2, 1, 1, 1));
        let mut group = Symmetry::cubic(&[[0.0; 3]]).unwrap();
        for (nrot, time_reversal, nks) in [(1, false, 8), (1, true, 4), (48, false, 1)] {
            group.time_reversal = time_reversal;
            let list = start.starting_points(nrot, &group, false).unwrap();
            assert_eq!(list.nks, nks);
            let mut wk = list.wk.unwrap();
            let wk = wk.defined_prefix_mut(nks as usize).unwrap();
            assert!((wk.iter().sum::<f64>() - 1.0).abs() < 1.0e-15);
        }
        // The input list is not reduced.
        let xk = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]];
        let start = StartK::init_start_k(4, 4, 4, 0, 0, 0, "", &xk, &[1.0; 2], &CUBIC).unwrap();
        let list = start.starting_points(48, &group, false).unwrap();
        assert_eq!((list.nks, list.nkstot), (2, Some(2)));
        assert_eq!(list.xk.as_defined_slice().unwrap(), xk.concat());
        // A new grid takes precedence over the list.
        let list = start.starting_points(48, &group, true).unwrap();
        assert_eq!(list.nks, 10);
        // More points than npk even after the reduction.
        let mut start = StartK::default();
        assert!(start.reset_grid(1000, 1000, 1000, 0, 0, 0));
        assert!(start.starting_points(48, &group, false).is_err());
    }
}
