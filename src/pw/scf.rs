//! QE 7.6 PW/src/scf_mod.f90, Copyright (C) 2001-2025 Quantum ESPRESSO
//! Foundation. GPL-2.0-or-later. Rust translation, 2026-12-30.

pub use super::electrons::scf_type;
use crate::precision::{complex_difference, complex_sum, scale_parts};

impl scf_type {
    /// Convert the two collinear spin columns to total and longitudinal
    /// density. Use the just-written sum in the second update, as in QE.
    pub(super) fn rhoz_or_updw(&mut self) {
        let nnr = self.of_r.len() / 2;
        let ngm = self.of_g.len() / 2;
        let (up, down) = self.of_r.split_at_mut(nnr);
        for (u, d) in up.iter_mut().zip(down) {
            *u += *d;
            *d = *u - *d * 2.;
        }
        let (up, down) = self.of_g.split_at_mut(ngm);
        for (u, d) in up.iter_mut().zip(down) {
            *u = complex_sum(*u, *d);
            *d = complex_difference(*u, scale_parts(*d, 2.));
        }
    }
}
