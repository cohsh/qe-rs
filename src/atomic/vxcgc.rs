//! QE 7.6 atomic/src/vxcgc.f90, Copyright (C) 2004-2009 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Exchange and correlation of a spherical density. The point i of the
//! original has the index i-1, and the spin is an index, too.
//!
//! With two spins the original sums the energy egc of a gradient
//! correction from two scalars that never get a value. The sum of the
//! exchange and correlation energies is used here. The potential of the
//! meta-GGA functionals, which the original leaves undefined, is an error;
//! the arguments tau and vtau belong to that branch.

use crate::constants::{e2, fpi};
use crate::fortran::stream::Result;
use crate::precision::square;
use crate::upf::radial_gradients::radial_gradient;
use crate::xc::dft_setting_params::DftSettingParams;
use crate::xc::dft_setting_routines::XcSettings;
use crate::xc::wrapper_gga::xc_gcx;
use crate::xc::wrapper_lda::xc;

/// This function returns the XC potential and energy in LDA or LSDA
/// approximation. lsd is 1 in the LSDA case, 0 otherwise, and rho and rhoc
/// are the system density. Without spin vxc has no second component.
pub fn vxc_t(
    params: &mut DftSettingParams,
    lsd: i32,
    rho: &[f64; 2],
    rhoc: f64,
    exc: &mut f64,
    vxc: &mut [f64; 2],
) -> Result<()> {
    const length: i32 = 1;
    const eps: f64 = 1.0e-30;
    let (mut ex, mut ec) = ([0.0], [0.0]);
    let (mut vx, mut vc) = ([0.0; 2], [0.0; 2]);
    //
    vxc[0] = 0.0;
    *exc = 0.0;
    //
    if lsd == 0 {
        //
        //     LDA case
        //
        let rhoaux = [(rho[0] + rhoc).abs()];
        if rhoaux[0] > eps {
            xc(
                params,
                length,
                1,
                1,
                &rhoaux,
                &mut ex,
                &mut ec,
                &mut vx[..1],
                &mut vc[..1],
                None,
            )?;
            vxc[0] = e2 * (vx[0] + vc[0]);
            *exc = e2 * (ex[0] + ec[0]);
        }
    } else {
        //
        //     LSDA case
        //
        vxc[1] = 0.0;
        let rhoaux = [rho[0] + rho[1] + rhoc, rho[0] - rho[1]];
        xc(
            params, length, 2, 2, &rhoaux, &mut ex, &mut ec, &mut vx, &mut vc, None,
        )?;
        vxc[0] = e2 * (vx[0] + vc[0]);
        vxc[1] = e2 * (vx[1] + vc[1]);
        *exc = e2 * (ex[0] + ec[0]);
    }
    Ok(())
}

/// This routine computes the exchange and correlation potential and
/// energy to be added to the local density, to have the first
/// gradient correction.
/// In input the density is rho(r) (multiplied by 4*pi*r2).
///
/// The units of the potential are Ry.
pub fn vxcgc(
    mesh: usize,
    nspin: usize,
    r: &[f64],
    r2: &[f64],
    rho: &[Vec<f64>; 2],
    rhoc: &[f64],
    vgc: &mut [Vec<f64>; 2],
    egc: &mut [f64],
    iflag: i32,
    xc_lib: &mut XcSettings,
) -> Result<()> {
    const eps: f64 = 1.0e-12;
    const small: f64 = 1.0e-10;
    if xc_lib.xclib_dft_is(b"meta")? {
        return Err(
            "vxcgc: the original leaves the potential of meta-GGA functionals undefined".into(),
        );
    }
    //
    //      First compute the charge and the charge gradient, assumed
    //      to have spherical symmetry. The gradient is the derivative of
    //      the charge with respect to the modulus of r.
    //
    let radial = || [vec![0.0; mesh], vec![0.0; mesh]];
    let (mut rhoaux, mut grho, mut h) = (radial(), radial(), radial());
    let mut dh = vec![0.0; mesh];

    egc.fill(0.0);
    vgc.iter_mut().for_each(|vgc| vgc.fill(0.0));

    for is in 0..nspin {
        for i in 0..mesh {
            rhoaux[is][i] = (rho[is][i] + rhoc[i] / nspin as f64) / fpi / r2[i];
        }
        radial_gradient(&rhoaux[is], &mut grho[is], r, mesh, iflag)?;
    }
    //
    let grho_v = |is: usize, i: usize| [grho[is][i] / 3.0_f64.sqrt(); 3];
    //
    if nspin == 1 {
        //
        //     GGA case
        //
        xc_lib.xclib_set_threshold(b"gga", small, Some(square(eps)), None)?;
        //
        let grho_v: Vec<_> = (0..mesh).map(|i| grho_v(0, i)).collect();
        let terms = xc_gcx(&xc_lib.params, &rhoaux[0], &grho_v)?;
        //
        for (i, term) in terms.iter().enumerate() {
            egc[i] = term.sx + term.sc;
            vgc[0][i] = term.v1x + term.v1c;
            h[0][i] = (term.v2x + term.v2c) * grho[0][i] * r2[i];
        }
    } else {
        //
        //   this is the \sigma-GGA case
        //
        xc_lib.xclib_set_threshold(b"gga", small, Some(small), None)?;
        //
        let rhoaux: Vec<_> = (0..mesh).map(|i| [rhoaux[0][i], rhoaux[1][i]]).collect();
        let grho_v: Vec<_> = (0..mesh).map(|i| [grho_v(0, i), grho_v(1, i)]).collect();
        let terms = xc_gcx(&xc_lib.params, &rhoaux, &grho_v)?;
        //
        for (i, term) in terms.iter().enumerate() {
            let (v2x, v2c) = (term.v2x, term.v2c);
            egc[i] = term.ex + term.ec;
            vgc[0][i] = term.v1x[0] + term.v1c[0];
            vgc[1][i] = term.v1x[1] + term.v1c[1];
            h[0][i] = ((v2x[0] + v2c[0]) * grho[0][i] + v2c[0] * grho[1][i]) * r2[i];
            h[1][i] = ((v2x[1] + v2c[0]) * grho[1][i] + v2c[0] * grho[0][i]) * r2[i];
        }
    }
    //
    //     We need the gradient of h to calculate the last part of the exchange
    //     and correlation potential.
    //
    for is in 0..nspin {
        radial_gradient(&h[is], &mut dh, r, mesh, iflag)?;
        //
        //     Finally we compute the total exchange and correlation energy and
        //     potential. We put the original values on the charge and multiply
        //     by e^2 = two to have as output Ry units.
        //
        for i in 0..mesh {
            vgc[is][i] -= dh[i] / r2[i];
            vgc[is][i] *= e2;
            if is == 0 {
                egc[i] *= e2;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::points;
    use super::super::ld1inc::tests::{coulomb_grid, functional};
    use super::*;
    use crate::constants::pi;

    #[test]
    fn slater_exchange_has_the_analytic_energy_and_potential() {
        let mut params = functional("SLA-NOC").xc_lib.params;
        for (lsd, rho, rhoc, factor) in [
            (0, [0.3, 9.0], 0.0, 1.0),
            (0, [-0.1, 9.0], 0.4, 1.0),
            // Full polarization is a doubled density of one spin.
            (1, [0.3, 0.0], 0.0, 2.0),
        ] {
            let (mut exc, mut vxc) = (9.0, [9.0; 2]);
            vxc_t(&mut params, lsd, &rho, rhoc, &mut exc, &mut vxc).unwrap();
            let expected = -2.0 * (3.0 * factor * 0.3 / pi).powf(1.0 / 3.0);
            assert!((vxc[0] - expected).abs() < 1.0e-12);
            assert!((exc - 0.75 * expected).abs() < 1.0e-12);
            assert_eq!(vxc[1], if lsd == 0 { 9.0 } else { 0.0 });
        }
        let (mut exc, mut vxc) = (9.0, [9.0; 2]);
        vxc_t(&mut params, 0, &[0.0; 2], 0.0, &mut exc, &mut vxc).unwrap();
        assert_eq!((exc, vxc[0]), (0.0, 0.0));
    }

    #[test]
    fn the_gradient_potential_is_the_derivative_of_the_energy() {
        // Scaling the density by 1+d changes the energy by d times the
        // integral of the potential and the density. The derivatives on the
        // grid have errors of the order dx^2.
        let grid = coulomb_grid(2.0);
        let grid = points(&grid).unwrap();
        let (mesh, r, r2) = (grid.mesh, &*grid.r, &*grid.r2);
        let state = |z: f64, oc: f64| -> Vec<f64> {
            r.iter()
                .map(|r| oc * 4.0 * z.powi(3) * r * r * (-2.0 * z * r).exp())
                .collect()
        };
        let mut xc_lib = functional("PBE").xc_lib;
        let rhoc = vec![0.0; mesh];
        for (nspin, rho) in [
            (1, [state(2.0, 2.0), vec![0.0; mesh]]),
            (2, [state(2.0, 1.0), state(1.5, 0.5)]),
        ] {
            let mut evaluate = |scale: f64, iflag: i32| {
                let rho = rho
                    .each_ref()
                    .map(|rho| rho.iter().map(|rho| scale * rho).collect::<Vec<_>>());
                let (mut vgc, mut egc) = ([vec![9.0; mesh], vec![9.0; mesh]], vec![9.0; mesh]);
                vxcgc(
                    mesh,
                    nspin,
                    r,
                    r2,
                    &rho,
                    &rhoc,
                    &mut vgc,
                    &mut egc,
                    iflag,
                    &mut xc_lib,
                )
                .unwrap();
                let energy: f64 = (0..mesh).map(|i| egc[i] * fpi * r2[i] * grid.rab[i]).sum();
                (energy, vgc)
            };
            for iflag in [0, 1] {
                let slope = (evaluate(1.001, iflag).0 - evaluate(0.999, iflag).0) / 0.002;
                let vgc = evaluate(1.0, iflag).1;
                let integral: f64 = (0..nspin)
                    .flat_map(|is| (0..mesh).map(move |i| (is, i)))
                    .map(|(is, i)| vgc[is][i] * rho[is][i] * grid.rab[i])
                    .sum();
                assert!(slope < -0.08 && (integral / slope - 1.0).abs() < 1.0e-3);
            }
        }
    }

    #[test]
    fn an_undefined_potential_is_an_error() {
        let grid = coulomb_grid(1.0);
        let grid = points(&grid).unwrap();
        let zeros = || vec![0.0; grid.mesh];
        let result = vxcgc(
            grid.mesh,
            1,
            &grid.r,
            &grid.r2,
            &[zeros(), zeros()],
            &zeros(),
            &mut [zeros(), zeros()],
            &mut zeros(),
            1,
            &mut functional("TPSS").xc_lib,
        );
        assert!(result.is_err());
    }
}
