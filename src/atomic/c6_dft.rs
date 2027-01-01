//! QE 7.6 atomic/src/c6_dft.f90, Copyright (C) 2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31. Revised 2027-01-01.
//!
//! The coefficient C6 from the response of all states. The point i and the
//! state n of the original have the indices i-1 and n-1. The parts that it
//! shares with c6_tfvw, and the derivative of the xc-potential that the
//! original leaves undefined, are in that module. As in the original, the
//! grid stays shorter afterwards and rho stays without the volume element.
//!
//! The printed difference of the potentials leaves out the second spin,
//! which the original does not define for the ions that are allowed here.

use super::{
    ascheq::ascheq,
    c6_tfvw::{
        closed_shells, density_response, occupied_mesh, polarizability, remove_volume_element,
        sternheimer,
    },
    ld1inc::{Ld1inc, LogGrid, points},
    new_potential::all_electron_potential,
    scf::charge_density,
};
use crate::{
    constants::e2,
    diagnostics::QeError,
    fortran::{
        Complex64, extent,
        format::Format,
        formatted_write::{formatted, list_number, write_formatted},
        list_read::ListValue::{Integer, Real},
        stream::Result,
    },
    upf::radial_grids::ndmx,
    xc::funct::Funct,
};
use std::io::Write;

/// C6 from the polarizability of the Kohn-Sham states
pub fn c6_dft(ld1: &mut Ld1inc, funct: &mut Funct, output: &mut impl Write) -> Result<()> {
    let title = "(/,/,/,5x,20('-'),' Compute C6 from polarizability.',10('-'),/)";
    output.write_all(formatted(title, &[], &[]).as_bytes())?;
    //
    let mesh = points(&ld1.grid)?.mesh;
    let mesh = occupied_mesh(&ld1.rho[0][..mesh])?;
    ld1.grid.mesh = Some(mesh as i32);
    closed_shells("c6_dft", ld1)?;
    //
    let ze2 = -ld1.zed * e2;
    let thresh = 1.0e-10;
    //
    let rho_save = ld1.rho.clone();
    charge_density(mesh, ld1);

    let grid = points(&ld1.grid)?;
    let error = radial_error(&grid, &ld1.rho, &rho_save);
    drop(grid);

    if error > 1.0e-8 {
        writeln!(output, "{}", list_number(error))?;
        return Err(QeError {
            routine: "c6_dft",
            message: "charge density rho from last vnew is inaccurate",
            code: 1,
        }
        .into());
    }

    let rhoc1 = vec![0.0; extent(ndmx)];
    let mut vnew = [rhoc1.clone(), rhoc1.clone()];
    all_electron_potential(&rhoc1, &mut vnew, 0, ld1, funct, output)?;

    let grid = points(&ld1.grid)?;
    let error = radial_error(&grid, &ld1.vpot[..1], &vnew[..1]);
    writeln!(output, " Vpot-Vnew{}", list_number(error))?;

    // All shells are full, and none has a negative occupation.
    let format = Format::parse(b"(4i3,2f10.5,i5)")?;
    for n in 0..ld1.nwf {
        let (nn, ll, isw) = (ld1.nn[n], ld1.ll[n], ld1.isw[n]);
        let nstop = ascheq(
            nn,
            ll,
            &mut ld1.enl[n],
            mesh,
            &ld1.grid,
            &vnew[isw - 1],
            ze2,
            thresh,
            &mut ld1.psi[n][0][..mesh],
        )?;
        let row = [
            Integer(Some(n as i32 + 1)),
            Integer(Some(nn)),
            Integer(Some(ll)),
            Integer(Some(isw as i32)),
            Real(Some(ld1.oc[n])),
            Real(Some(ld1.enl[n])),
            Integer(Some(nstop)),
        ];
        output.write_all(&write_formatted(&format, &row)?)?;
    }

    //  from now on rho is the REAL rho w/o the volume element
    remove_volume_element(&grid.r, &mut ld1.rho[0]);

    let ld1 = &*ld1;
    let mut dy = vec![Complex64::default(); mesh];
    polarizability(
        "freq-pol-dft.dat",
        " (in angstrom^3)   --->",
        &grid,
        &ld1.rho[0],
        false,
        funct,
        |u, dvscf, drho| drho_of_states(u, dvscf, ld1, &grid, &vnew, &mut dy, drho),
        output,
    )
}

/// Sum the defined spin components at each point in the original order.
fn radial_error(grid: &LogGrid<'_>, left: &[Vec<f64>], right: &[Vec<f64>]) -> f64 {
    let mut error = 0.0;
    for i in 0..grid.mesh {
        for (a, b) in left.iter().zip(right) {
            error += (a[i] - b[i]).abs() * grid.r2[i] * grid.dx;
        }
    }
    error
}

/// The change drho of the density for the perturbation dvscf with the
/// frequency u, from the changes dy of all states in the potential vnew.
///
/// The weights of the final angular momenta are those of closed shells with
/// s, p and d states. For f states the original has none.
fn drho_of_states(
    u: f64,
    dvscf: &[f64],
    ld1: &Ld1inc,
    grid: &LogGrid<'_>,
    vnew: &[Vec<f64>; 2],
    dy: &mut [Complex64],
    drho: &mut [f64],
) -> Result<()> {
    let mesh = grid.mesh;
    let (mut y, mut vme) = (vec![0.0; mesh], vec![0.0; mesh]);
    //
    // solve Sternheimer equation for the auxiliary wavefunction
    //
    drho.fill(0.0);
    for n in 0..ld1.nwf {
        let ll = ld1.ll[n];
        for i in 0..mesh {
            y[i] = ld1.psi[n][0][i] / grid.sqr[i];
            vme[i] = vnew[ld1.isw[n] - 1][i] - ld1.enl[n];
        }
        let last = (1 - ll).max(0);
        for l in (last..=1 + ll).rev().step_by(2) {
            sternheimer(
                u, l, mesh, grid.dx, &grid.r, &grid.sqr, &grid.r2, &vme, ld1.zed, &y, dvscf, dy,
            )?;
            let (numerator, denominator) = match (ll, l) {
                (1, 2) => (2.0, 3.0),
                (1, 0) => (1.0, 3.0),
                (2, 3) => (3.0, 5.0),
                (2, 1) => (2.0, 5.0),
                _ => (1.0, 1.0),
            };
            let fac = 2.0 * (2.0 * f64::from(ll) + 1.0) * numerator / denominator;
            inc_drho_of_r(mesh, &grid.r, &grid.r2, &y, dy, fac, drho);
        }
    }
    Ok(())
}

/// compute the first order variation of the density from
/// the zeroth and first order auxiliary wavefunctions y and dy
pub fn inc_drho_of_r(
    mesh: usize,
    r: &[f64],
    r2: &[f64],
    y: &[f64],
    dy: &[Complex64],
    fac: f64,
    drho: &mut [f64],
) {
    for i in 0..mesh {
        drho[i] += density_response(fac, y[i], dy[i], r[i], r2[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::super::c6_tfvw::{drho_of_r, dv_of_drho, init_dpot};
    use super::super::ld1inc::tests::{bare_atom, coulomb_grid};
    use super::*;
    use crate::constants::fpi;

    #[test]
    fn tfvw_assigns_the_response_and_dft_adds_each_channel() {
        let r = [2.0, 4.0];
        let r2 = [4.0, 16.0];
        let y = [fpi; 2];
        let dy = [
            Complex64 { re: 1.0, im: 7.0 },
            Complex64 { re: -0.0, im: 3.0 },
        ];
        let mut drho = [9.0, 8.0, 7.0];
        drho_of_r(2, &r, &r2, &y, &dy, &mut drho);
        assert_eq!(drho, [1.0, 0.0, 7.0]);
        assert!(drho[1].is_sign_negative());

        inc_drho_of_r(2, &r, &r2, &y, &dy, 2.0, &mut drho);
        assert_eq!(drho, [3.0, 0.0, 7.0]);
    }

    #[test]
    fn radial_errors_use_the_selected_spins_and_active_points() {
        let mut radial_grid = coulomb_grid(2.0);
        radial_grid.mesh = Some(2);
        let grid = points(&radial_grid).unwrap();
        let left = [vec![1.0, 0.0, f64::NAN], vec![0.0, -1.0, f64::NAN]];
        let right = [vec![0.0; 2], vec![0.0; 2]];
        let first = grid.r2[0] * grid.dx;
        assert_eq!(radial_error(&grid, &left[..1], &right[..1]), first);
        assert_eq!(radial_error(&grid, &left, &right), first + grid.r2[1] * grid.dx);
    }

    #[test]
    fn full_shells_in_an_oscillator_respond_like_one_oscillator() {
        // An electron in any state of the potential r**2 moves in a dipole
        // field like a classical one, with the polarizability 4/(4+u**2).
        // The lowest states of l=0, 1 and 2 are r**(l+1) exp(-r**2/2) times
        // a constant with the energies 3, 5 and 7.
        let mut ld1 = bare_atom(1.0, &[(1, 2.0, 1), (2, 6.0, 1), (3, 10.0, 1)]);
        ld1.zed = 0.0;
        let r = points(&ld1.grid).unwrap().r.to_vec();
        let mesh = r.iter().filter(|&&r| r < 8.0).count();
        ld1.grid.mesh = Some(mesh as i32);
        // int(r**(2l+2) exp(-r**2)) = (2l+1)!!/2**(l+2) sqrt(pi)
        let root = std::f64::consts::PI.sqrt();
        for (n, integral) in [0.25, 0.375, 0.9375].into_iter().enumerate() {
            let l = n as i32;
            ld1.enl[n] = f64::from(3 + 2 * l);
            for (psi, r) in ld1.psi[n][0].iter_mut().zip(&r) {
                *psi = r.powi(l + 1) * (-0.5 * r * r).exp() / (integral * root).sqrt();
            }
        }
        let zeros = vec![0.0; mesh];
        let vnew: [Vec<f64>; 2] = [r.iter().map(|r| r * r).collect(), Vec::new()];
        let grid = points(&ld1.grid).unwrap();
        let mut dvpot = zeros.clone();
        init_dpot(&grid.r, mesh, &mut dvpot);
        let mut dy = vec![Complex64::default(); mesh];
        let (mut drho, mut dvhx, mut pp) = (zeros.clone(), zeros.clone(), zeros.clone());
        for u in [0.0, 1.0, 5.0] {
            drho_of_states(u, &dvpot, &ld1, &grid, &vnew, &mut dy, &mut drho).unwrap();
            dv_of_drho(
                mesh, grid.dx, &grid.r, &grid.r2, &zeros, &drho, &mut dvhx, &zeros, &mut pp, false,
            );
            let expected = 18.0 * 4.0 / (4.0 + u * u);
            let found = pp[mesh - 1];
            assert!((found / expected - 1.0).abs() < 1.0e-6, "{u} {found}");
        }
    }

    #[test]
    fn a_density_that_does_not_belong_to_the_states_is_an_error() {
        let mut ld1 = bare_atom(2.0, &[(1, 2.0, 1)]);
        ld1.rho[0].iter_mut().for_each(|rho| *rho *= 1.5);
        let mut output = Vec::new();
        let error = c6_dft(&mut ld1, &mut Funct::default(), &mut output).unwrap_err();
        assert_eq!(
            error.to_string(),
            "c6_dft: charge density rho from last vnew is inaccurate (1)"
        );
        let title = "\n\n\n     -------------------- Compute C6 from polarizability.----------\n\n";
        let output = String::from_utf8(output).unwrap();
        let printed: f64 = output.strip_prefix(title).unwrap().trim().parse().unwrap();
        // The error is half of int(rho r2 dx) = 2 <r> = 1.5.
        assert!((printed - 0.75).abs() < 1.0e-6, "{printed}");
    }

    #[test]
    fn an_open_shell_is_an_error() {
        let mut ld1 = bare_atom(2.0, &[(1, 1.0, 1)]);
        let error = c6_dft(&mut ld1, &mut Funct::default(), &mut Vec::new()).unwrap_err();
        assert_eq!(
            error.to_string(),
            "c6_dft: implemented only for closed-shell ions (1)"
        );
    }
}
