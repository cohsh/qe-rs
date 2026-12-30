//! QE 7.6 CPV/src/smallbox.f90, Copyright (C) 2002-2011 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::cell_base::{Matrix, elements};
use crate::{constants::pi, diagnostics::QeError, lattice::recips};

pub struct SmallBox {
    pub alatb: f64,
    pub tpibab: f64,
    pub omegab: f64,
    pub atb: Matrix,
    pub bgb: Matrix,
}

/// Construct the augmentation cell without requesting the optional listing.
pub fn small_box_set(
    alat: f64,
    omega: f64,
    at: &Matrix,
    rat: [f64; 3],
) -> Result<SmallBox, QeError> {
    let alatb = alat * rat[0];
    if alatb <= 0. {
        return Err(QeError {
            routine: " small_box_set ",
            message: " alatb <= 0 ",
            code: 1,
        });
    }
    let tpibab = 2. * pi / alatb;
    let atb = elements(|i, j| at[j][i] * alat * rat[j] / alatb);
    let omegab = omega * rat[0] * rat[1] * rat[2];
    let bgb = recips(atb[0], atb[1], atb[2]);
    Ok(SmallBox {
        alatb,
        tpibab,
        omegab,
        atb,
        bgb,
    })
}
