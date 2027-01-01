//! QE 7.6 atomic/src/kli.f90, by Miguel Carvajal, Instituto Balseiro,
//! Condensed Matter Research Group, 2017. Quantum ESPRESSO is Copyright (C)
//! 2001-2025 Quantum ESPRESSO Foundation. GPL-2.0-or-later. Rust
//! translation, 2026-12-31.
//!
//! Implementation of the KLI exchange potential aproximation. States, spins
//! and points start at zero. The variables that every call computes anew are
//! arguments here, and average_kli_potential is kept in Ld1inc. The routines
//! compute_mat_m, solve_linear_problem, init_module and print_vec, which
//! nothing calls, are not included.

use super::dvex::dvex;
use super::int_0_inf_dr::int_0_inf_dr;
use super::ld1_parameters::nwfx;
use super::ld1inc::{Ld1inc, points};
use crate::diagnostics::Stop;
use crate::fortran::formatted_write::list_number;
use crate::fortran::stream::Result;
use crate::precision::square;
use std::io::Write;

/// determine the number of up and down wavefunctions. The result is idx, the
/// mapping between the vector of all wawefunctions and the values depending
/// on the spin. The number num_wf is the length of its elements.
fn compute_num_wf(ld1: &Ld1inc) -> Result<[Vec<usize>; 2]> {
    let mut idx = [Vec::new(), Vec::new()];
    for i in 0..ld1.nwf {
        let s = ld1.isw[i] - 1;
        if ld1.oc[i] > 0.0 {
            idx[s].push(i); // index of the jth wf with spin s in the global array
        }
    }

    if ld1.nspin == 1 && !idx[1].is_empty() {
        return Err(Stop("error").into());
    }
    Ok(idx)
}

fn shell_occupancy(i: usize, ld1: &Ld1inc) -> f64 {
    ld1.oc[i]
}

/// The average of the potentials v_x_hf, `\sum_i \phi_i v_x_hf_i / rho` for
/// each spin.
fn compute_slater_potential(
    grid_size: &[usize; 2],
    idx: &[Vec<usize>; 2],
    v_x_hf: &[Vec<f64>],
    rho: &[Vec<f64>; 2],
    ld1: &Ld1inc,
) -> [Vec<f64>; 2] {
    let mut slater_potential = grid_size.map(|n| vec![0.0; n]);
    for s in 0..ld1.nspin {
        for &i in &idx[s] {
            let fact = shell_occupancy(i, ld1);
            for k in 0..grid_size[s] {
                slater_potential[s][k] += ld1.psi[i][0][k] * v_x_hf[i][k] * fact;
            }
        }
        for k in 0..grid_size[s] {
            slater_potential[s][k] /= rho[s][k];
        }
    }
    slater_potential
}

/// computes  `<i| u_xi| i> = \int dr r^2 R_nl(r) V^{HF} (r)`
fn compute_average_ux_kli(
    grid_size: &[usize; 2],
    v_x_hf: &[Vec<f64>],
    ld1: &Ld1inc,
    output: &mut impl Write,
) -> Result<[f64; nwfx]> {
    let mut average_ux_kli = [0.0; nwfx];
    for i in 0..ld1.nwf {
        let work: Vec<_> = ld1.psi[i][0]
            .iter()
            .zip(&v_x_hf[i])
            .map(|(psi, v)| psi * v)
            .collect();
        let nst = 2 * ld1.ll[i] + 2;
        average_ux_kli[i] = int_0_inf_dr(&work, &ld1.grid, grid_size[ld1.isw[i] - 1], nst)?;
    }
    // check for nan values
    check_nan(&average_ux_kli[..ld1.nwf], output)?;
    Ok(average_ux_kli)
}

/// Computes the average integral of the KLI potential for each KS
/// wavefunction, `\int dr r^2 R^2_{nl}(r) V^{KLI}(r)`.
fn compute_average_kli_potential(
    kli_pot: &[Vec<f64>; 2],
    grid_size: &[usize; 2],
    idx: &[Vec<usize>; 2],
    ld1: &Ld1inc,
    average_kli_potential: &mut [f64; nwfx],
) -> Result<()> {
    for s in 0..ld1.nspin {
        for &idx_i in &idx[s] {
            let nst = 2 * ld1.ll[idx_i] + 2; // compute asymtotic power
            let work: Vec<_> = ld1.psi[idx_i][0]
                .iter()
                .zip(&kli_pot[s])
                .map(|(&psi, v)| square(psi) * v)
                .collect();
            average_kli_potential[idx_i] = int_0_inf_dr(&work, &ld1.grid, grid_size[s], nst)?;
        }
    }
    Ok(())
}

/// Computes the exchange potential in the KLI aproximation (Krieger, J. B.,
/// Li, Y. & Iafrate, G. J. Phys. Rev. A 46, 5453-5458 (1992)) for the density
/// rho. The averages of the last call are the start of the iterations.
pub fn compute_kli_potential(
    exchange_potential: &mut [Vec<f64>; 2],
    rho: &[Vec<f64>; 2],
    ld1: &Ld1inc,
    average_kli_potential: &mut [f64; nwfx],
    output: &mut impl Write,
) -> Result<()> {
    let grid_size = points(&ld1.grid)?.mesh;
    // check for valid input pased to the routine
    for j in 0..grid_size {
        for psi in &ld1.psi[..ld1.nwf] {
            if psi[0][j].is_nan() {
                writeln!(output, " We got a problem!!!")?;
                writeln!(output, " Invalid wavefunction passed")?;
                writeln!(output, "{}", list_number(psi[0][j]))?;
                return Err(Stop("").into());
            }
        }
    }
    let last_index = rho.each_ref().map(|rho| {
        rho[..grid_size]
            .iter()
            .take_while(|&&rho| rho > f64::MIN_POSITIVE)
            .count()
    });

    // compute the N_up and N_down wawefunctions
    let idx = compute_num_wf(ld1)?;

    let mut v_x_hf = vec![vec![0.0; grid_size]; ld1.nwf];
    for i in 0..ld1.nwf {
        dvex(i, &mut v_x_hf[i], ld1)?;
    }

    // compute the average slater potential
    let slater_potential = compute_slater_potential(&last_index, &idx, &v_x_hf, rho, ld1);
    let average_ux_kli = compute_average_ux_kli(&last_index, &v_x_hf, ld1, output)?;
    // fill the output array for the potential
    for potential in exchange_potential.iter_mut() {
        potential.fill(0.0);
    }
    for _j in 0..10 {
        // do it ten times
        for s in 0..ld1.nspin {
            let mut work = vec![0.0; last_index[s]];

            let num_wf = idx[s].len();
            for &idx_i in &idx[s][..num_wf.saturating_sub(1)] {
                let fact = average_kli_potential[idx_i] - average_ux_kli[idx_i];
                for (work, &psi) in work.iter_mut().zip(&ld1.psi[idx_i][0]) {
                    *work += square(psi) * fact * shell_occupancy(idx_i, ld1);
                }
            }

            // s can be zero as in the hidrogen case
            if num_wf > 0 {
                for k in 0..last_index[s] {
                    work[k] /= rho[s][k];
                    exchange_potential[s][k] = slater_potential[s][k] + work[k];
                }
            }
        }
        // compute the average
        compute_average_kli_potential(
            exchange_potential,
            &last_index,
            &idx,
            ld1,
            average_kli_potential,
        )?;
    }
    Ok(())
}

fn check_nan(arr: &[f64], output: &mut impl Write) -> Result<()> {
    if arr.iter().any(|value| value.is_nan()) {
        writeln!(output, " We got a problem")?; // NaN value
        writeln!(output, " Found NaN value in array, forcing stop")?;
        return Err(Stop("").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::{bare_atom, repulsion};
    use super::*;

    #[test]
    fn one_electron_per_spin_does_not_interact_with_itself() {
        // The state without an electron has no influence, and its spin has
        // no potential.
        let z = 2.0;
        for occupation in [0.0, 1.0] {
            let ld1 = bare_atom(z, &[(1, 1.0, 1), (1, occupation, 2)]);
            let mut average = [0.0; nwfx];
            let mut vx = [vec![9.0; 3500], vec![9.0; 3500]];
            let output = &mut Vec::new();
            compute_kli_potential(&mut vx, &ld1.rho, &ld1, &mut average, output).unwrap();
            let grid = points(&ld1.grid).unwrap();
            for (i, &r) in grid.r.iter().enumerate() {
                let expected = -repulsion(z, r);
                assert!((vx[0][i] - expected).abs() < 1.0e-9 * z);
                assert!((vx[1][i] - occupation * expected).abs() < 1.0e-9 * z);
            }
            assert_eq!(vx[0][grid.mesh], 0.0);
            // <u| v |u> of the hydrogen ground state is 5 z/4 Ry.
            assert!((average[0] + 1.25 * z).abs() < 1.0e-9);
        }
    }

    #[test]
    fn repeated_calls_solve_the_equation_of_the_averages() {
        // With two states the average v of the first one satisfies
        // v = s + m (v - u) with the average s of the Slater potential, the
        // average u of the exchange operator and m = \int oc u1^4/rho.
        let ld1 = bare_atom(3.0, &[(1, 2.0, 1), (2, 6.0, 1)]);
        let mesh = points(&ld1.grid).unwrap().mesh;
        let mut average = [0.0; nwfx];
        let mut vx = [vec![0.0; mesh], vec![0.0; mesh]];
        for _ in 0..40 {
            compute_kli_potential(&mut vx, &ld1.rho, &ld1, &mut average, &mut Vec::new()).unwrap();
        }
        let mut v_x_hf = vec![vec![0.0; mesh]; 2];
        for i in 0..2 {
            dvex(i, &mut v_x_hf[i], &ld1).unwrap();
        }
        let rho = &ld1.rho[0];
        let integral = |f: &dyn Fn(usize, f64, f64) -> f64| {
            let values: Vec<_> = (0..mesh)
                .map(|i| f(i, ld1.psi[0][0][i], ld1.psi[1][0][i]))
                .collect();
            int_0_inf_dr(&values, &ld1.grid, mesh, 2).unwrap()
        };
        let slater = |i: usize, u1: f64, u2: f64| {
            (2.0 * u1 * v_x_hf[0][i] + 6.0 * u2 * v_x_hf[1][i]) / rho[i]
        };
        let s = integral(&|i, u1, u2| u1 * u1 * slater(i, u1, u2));
        let u = integral(&|i, u1, _| u1 * v_x_hf[0][i]);
        let m = integral(&|i, u1, _| 2.0 * u1.powi(4) / rho[i]);
        assert!((average[0] - u - (s - u) / (1.0 - m)).abs() < 1.0e-9);
    }

    #[test]
    fn a_wavefunction_that_is_not_a_number_stops_the_program() {
        let mut ld1 = bare_atom(1.0, &[(1, 1.0, 1)]);
        ld1.psi[0][0][5] = f64::NAN;
        let mut output = Vec::new();
        let error = compute_kli_potential(
            &mut [vec![0.0; 3500], vec![0.0; 3500]],
            &ld1.rho,
            &ld1,
            &mut [0.0; nwfx],
            &mut output,
        )
        .unwrap_err();
        assert!(error.downcast_ref::<Stop>().is_some());
        assert!(output.starts_with(b" We got a problem!!!\n Invalid wavefunction passed\n"));
    }
}
