//! QE 7.6 atomic/src/elsd_highv.f90, Copyright (C) 2007 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The energies of the core and of the valence states. The calculation
//! itself with its routines set_rc_rv and v_of_rho_at belongs to the
//! pseudopotential part and is not translated yet.

use super::ld1inc::Ld1inc;
use crate::fortran::stream::Result;

/// additional information on the atomic total energy. The valence
/// and core contributions to the different terms are calculated
pub fn elsd_highv(_nc: i32, ld1: &mut Ld1inc) -> Result<()> {
    //
    //  when iswitch=1 this routine cannot work because the code does not
    //  know which are the core and valence states.
    //
    if ld1.iswitch == 1 {
        return Ok(());
    }
    Err("elsd_highv: only all-electron calculations (iswitch=1) are supported".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_pseudopotentials_need_the_separate_energies() {
        for (iswitch, supported) in [(1, true), (3, false)] {
            let mut ld1 = Ld1inc {
                iswitch,
                ..Ld1inc::default()
            };
            assert_eq!(elsd_highv(1, &mut ld1).is_ok(), supported);
        }
    }
}
