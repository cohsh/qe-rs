//! Response potential applied to the orbitals of one k point, QE 7.6.
//! LR_Modules/apply_dpot_mod.f90, Copyright (C) 2001-2020 Quantum ESPRESSO
//! group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Only apply_dpot_bands is translated, for one spinor component without
//! task groups. The work arrays of apply_dpot_allocate live in the routine.

use super::response_operators::apply_dpot;
use super::sternheimer::KOperator;
use crate::fortran::Complex64 as Z;
use crate::pw::electrons::Result;
use crate::pw::nonlocal::product;

const ZERO: Z = Z { re: 0.0, im: 0.0 };

impl KOperator<'_> {
    /// dvpsi = dv psi for the first nbnd columns, through real space.
    pub fn apply_dpot_bands(
        &self,
        ik: usize,
        nbnd: usize,
        dv: &[Z],
        psi: &[Z],
        dvpsi: &mut [Z],
    ) -> Result<()> {
        let ground = self.ground;
        let npwx = ground.npwx();
        let nnr = ground.ions.basis.nnr();
        let size = product(npwx, nbnd)?;
        if psi.len() < size || dvpsi.len() < size {
            return Err("apply_dpot_bands: inconsistent array extents".into());
        }
        let mut psi_r = vec![ZERO; nnr];
        let mut column = vec![ZERO; npwx];
        dvpsi[..size].fill(ZERO);
        for ibnd in 0..nbnd {
            let range = ibnd * npwx..(ibnd + 1) * npwx;
            column.copy_from_slice(&psi[range.clone()]);
            self.cft_wave(ik, &mut column, &mut psi_r, 1)?;
            apply_dpot(nnr, &mut psi_r, dv, 1, 1, false)?;
            self.cft_wave(ik, &mut dvpsi[range], &mut psi_r, -1)?;
        }
        Ok(())
    }
}
