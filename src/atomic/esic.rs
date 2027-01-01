//! QE 7.6 atomic/src/esic.f90, Copyright (C) 2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The energies of the self-interaction. The point i and the state n of the
//! original have the indices i-1 and n-1.

use super::int_0_inf_dr::int_0_inf_dr;
use super::ld1inc::{Ld1inc, orbital_density, points};
use super::sic_correction::sic_correction;
use crate::fortran::extent;
use crate::fortran::stream::Result;
use crate::upf::radial_grids::ndmx;
use crate::xc::funct::Funct;

/// Subtract the energies of the states in their own potentials from the
/// kinetic, the exchange and correlation and the total energy.
pub fn esic(ld1: &mut Ld1inc, funct: &mut Funct) -> Result<()> {
    let mesh = points(&ld1.grid)?.mesh;
    let radial = || vec![0.0; extent(ndmx)];
    let (mut work1, mut v, mut vsic) = (radial(), radial(), radial());
    //
    let mut deksic = 0.0;
    let mut dhrsic = 0.0;
    let mut dxcsic = 0.0;
    for n in 0..ld1.nwf {
        sic_correction(n, &mut v, &mut vsic, &mut work1, ld1, funct)?;
        for i in 0..mesh {
            let density = orbital_density(&ld1.psi[n], i, ld1.rel == 2);
            v[i] *= density;
            vsic[i] *= density;
        }
        let oc = ld1.oc[n];
        let integral = |f: &[f64], nst: i32| int_0_inf_dr(f, &ld1.grid, mesh, nst);
        deksic += oc * integral(&vsic, 2 * (ld1.ll[n] + 1))?;
        dhrsic -= 0.5 * oc * integral(&v, 2)?;
        dxcsic -= oc * integral(&work1, 2)?;
    }
    (ld1.dhrsic, ld1.dxcsic) = (dhrsic, dxcsic);
    //
    ld1.ekin += deksic;
    ld1.ecxc = ld1.ecxc + dxcsic + dhrsic;
    ld1.etot = ld1.etot + dhrsic + dxcsic + deksic;
    //
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::{bare_atom, functional};
    use super::*;

    #[test]
    fn one_electron_loses_its_hartree_energy() {
        // The hartree energy of the density of the state 1s is 5 z/8 Ry. Its
        // potential enters the kinetic energy with twice this value.
        // Without exchange the hartree functional has no other terms.
        let z = 2.0;
        let mut ld1 = bare_atom(z, &[(1, 1.0, 1), (2, 0.0, 1)]);
        (ld1.ekin, ld1.ecxc, ld1.etot) = (1.0, 2.0, 3.0);
        esic(&mut ld1, &mut functional("NOX-NOC")).unwrap();
        let hartree = 0.625 * z;
        for (found, expected) in [
            (ld1.dhrsic, -hartree),
            (ld1.dxcsic, 0.0),
            (ld1.ekin, 1.0 + 2.0 * hartree),
            (ld1.ecxc, 2.0 - hartree),
            (ld1.etot, 3.0 + hartree),
        ] {
            assert!((found - expected).abs() < 1.0e-9, "{found} {expected}");
        }
    }
}
