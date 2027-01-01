//! QE 7.6 atomic/src/starting_potential.f90, Copyright (C) 2004 PWSCF
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The first eigenvalues and the first potential. The original takes
//! frozen_core and noscf from the module ld1inc. The point i of the grid has
//! the index i-1, the state n the index n-1 and the spin is an index, too.

use super::vext::vext;
use crate::constants::e2;

/// Starting potential: generalized thomas-fermi atomic potential
/// it is assumed that the effective charge seen by the reference
/// electron cannot be smaller than 1 (far from the core)
pub fn starting_potential(
    mesh: usize,
    zval: f64,
    zed: f64,
    nwf: usize,
    oc: &[f64],
    nn: &[i32],
    ll: &[i32],
    r: &[f64],
    enl: &mut [f64],
    v0: &mut [f64],
    vxt: &mut [f64],
    vpot: &mut [Vec<f64>; 2],
    enne: &mut f64,
    nspin: usize,
    frozen_core: bool,
    noscf: bool,
) {
    //
    *enne = 0.0;
    let zz = zed.max(zval);
    for n in 0..nwf {
        let oce = oc[n].max(0.0);
        *enne += oce;
        let mut zen = 0.0;
        for i in 0..nwf {
            let oce = oc[i].max(0.0);
            if nn[i] < nn[n] {
                zen += oce;
            }
            if nn[i] == nn[n] && ll[i] <= ll[n] {
                zen += oce;
            }
        }
        zen = (zz - zen + 1.0).max(1.0);
        if enl[n].abs() < 1.0e-7 || !frozen_core {
            let ratio = zen / f64::from(nn[n]);
            enl[n] = -(ratio * ratio);
        }
    }
    //
    for i in 0..mesh {
        vxt[i] = vext(r[i]);
        let x = r[i] * enne.powf(1.0 / 3.0) / 0.885;
        let mut t = zz
            / (1.0
                + x.sqrt() * (0.02747 - x * (0.1486 - 0.007298 * x))
                + x * (1.243 + x * (0.2302 + 0.006944 * x)));
        t = t.max(1.0);
        v0[i] = -e2 * zed / r[i];
        if noscf {
            vpot[0][i] = v0[i] + vxt[i];
        } else {
            vpot[0][i] = -e2 * t / r[i] + vxt[i];
        }
    }
    //
    if nspin == 2 {
        for i in 0..mesh {
            vpot[1][i] = vpot[0][i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carbon_starts_from_slater_like_levels() {
        let r = [1.0e-9, 1.0, 1.0e3];
        let (oc, nn, ll) = ([2.0, 2.0, 2.0, -1.0], [1, 2, 2, 3], [0, 0, 1, 0]);
        // Only levels without a value are set with a frozen core.
        for (frozen_core, first) in [(false, -25.0), (true, -20.0)] {
            let mut enl = [-20.0, 0.0, 0.0, 0.0];
            let (mut v0, mut vxt) = ([1.0; 3], [1.0; 3]);
            let mut vpot = [vec![1.0; 3], vec![1.0; 3]];
            let mut enne = 1.0;
            starting_potential(
                3,
                0.0,
                6.0,
                4,
                &oc,
                &nn,
                &ll,
                &r,
                &mut enl,
                &mut v0,
                &mut vxt,
                &mut vpot,
                &mut enne,
                2,
                frozen_core,
                false,
            );
            // Screening by 1, 3 and 5 electrons, and a charge of at least 1.
            assert_eq!(enl[..3], [first, -2.25, -0.25]);
            assert_eq!(enl[3], -((1.0_f64 / 3.0) * (1.0 / 3.0)));
            assert_eq!((enne, vxt), (6.0, [0.0; 3]));
            assert_eq!(v0, [-12.0 / 1.0e-9, -12.0, -12.0e-3]);
            // The bare charge at the nucleus and charge 1 far away.
            assert!((vpot[0][0] / v0[0] - 1.0).abs() < 1.0e-5);
            assert_eq!(vpot[0][2], -2.0e-3);
            assert_eq!(vpot[0], vpot[1]);
        }
    }

    #[test]
    fn a_hydrogenic_atom_starts_from_the_nuclear_potential() {
        let r = [0.5, 2.0];
        let mut enl = [0.0];
        let (mut v0, mut vxt) = ([0.0; 2], [1.0; 2]);
        let mut vpot = [vec![0.0; 2], vec![0.0; 2]];
        let mut enne = 0.0;
        starting_potential(
            2,
            0.0,
            3.0,
            1,
            &[1.0],
            &[1],
            &[0],
            &r,
            &mut enl,
            &mut v0,
            &mut vxt,
            &mut vpot,
            &mut enne,
            1,
            false,
            true,
        );
        assert_eq!(enl, [-9.0]);
        assert_eq!(vpot, [vec![-12.0, -3.0], vec![0.0; 2]]);
    }
}
