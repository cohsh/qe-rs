//! QE 7.6 atomic/src/dfx_new.f90. The file names no authors; Quantum
//! ESPRESSO is Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The optimized effective potential. The point i of the original has the
//! index i-1, and so have the spins, the states and the iterations. The
//! original always starts from the Slater potential, because it never
//! resets its flag first. The quantities that only a debugging build of the
//! original prints are not computed.

use super::drho0ofvx::drho0ofvx;
use super::drhoofv::drhoofv;
use super::int_0_inf_dr::int_0_inf_dr;
use super::ld1inc::{Ld1inc, fatal, points};
use crate::constants::pi;
use crate::diagnostics::Stop;
use crate::fortran::stream::Result;
use crate::lapack::indefinite::{DSYTRF, DSYTRI};
use crate::upf::radial_grids::hartree;
use std::io::Write;

/// OEP calculation of the exchange potential vx from the exchange operators
/// dchi0 of the states and their density rho.
pub fn dfx_new(
    dchi0: &[Vec<f64>],
    vx: &mut [Vec<f64>; 2],
    rho: &[Vec<f64>; 2],
    ld1: &Ld1inc,
    output: &mut impl Write,
) -> Result<()> {
    const niterx: usize = 12; // 6, 12, 24
    let grid = points(&ld1.grid)?;
    let (mesh, nspin) = (grid.mesh, ld1.nspin);
    let spins = || [vec![0.0; mesh], vec![0.0; mesh]];
    // The potentials of the densities of both spins.
    let potential = |f: &[Vec<f64>; 2]| -> Result<[Vec<f64>; 2]> {
        let mut vh = spins();
        for is in 0..nspin {
            hartree(0, 2, mesh as i32, &ld1.grid, &f[is], &mut vh[is]).map_err(fatal)?;
        }
        Ok(vh)
    };
    // The integral of densities and potentials.
    let product = |f: &[Vec<f64>; 2], vh: &[Vec<f64>; 2]| -> Result<f64> {
        let mut aux = vec![0.0; mesh];
        for i in 0..mesh {
            aux[i] = f[0][i] * vh[0][i];
            if nspin == 2 {
                aux[i] = 2.0 * (aux[i] + f[1][i] * vh[1][i]);
            }
        }
        int_0_inf_dr(&aux, &ld1.grid, mesh, 2)
    };

    //-set the left hand side of the equation
    let mut drho0 = spins();
    drho0ofvx(&mut drho0, dchi0, ld1, output)?;

    //-slater exchange potential
    let mut vslater = spins();
    for is in 0..nspin {
        for nu in 0..ld1.nwf {
            if ld1.isw[nu] == is + 1 {
                for i in 0..mesh {
                    vslater[is][i] += ld1.oc[nu] * ld1.psi[nu][0][i] * dchi0[nu][i];
                }
            }
        }
        for i in 0..mesh {
            vslater[is][i] /= rho[is][i];
        }
    }
    //- is a reasonable starting guess
    let mut drho1 = spins();
    drhoofv(&mut drho1, &vslater, ld1, output)?;
    for is in 0..nspin {
        for i in 0..mesh {
            drho1[is][i] -= drho0[is][i];
        }
    }
    let dvh1 = potential(&drho1)?;
    let c1 = product(&drho1, &dvh1)?;

    //- simple Thomas-Fermi approximation to \chi^-1
    let third = 1.0 / 3.0;
    let fac = -(0.75 * pi).powf(2.0 / 3.0);
    let mut appchim1 = spins();
    for is in 0..nspin {
        for i in 0..mesh {
            appchim1[is][i] =
                fac / (grid.r[i] * (nspin as f64 * rho[is][i] * grid.r[i]).powf(third));
        }
    }

    for is in 0..nspin {
        vx[is][..mesh].copy_from_slice(&vslater[is]);
    }
    if c1 < 1.0e-12 {
        return Ok(());
    }
    let mut drhox = vec![drho1.clone()];
    let (mut vvx, mut dvh) = (Vec::new(), Vec::new());
    let mut a = [0.0; niterx * niterx];
    let (mut b1, mut b2) = ([0.0; niterx], [0.0; niterx]);
    //- ITERATE !
    for iterx in 0..niterx {
        //- set a new normalized correction vector vvx = chim1*drho/norm
        let mut vector = spins();
        for is in 0..nspin {
            for i in 0..mesh {
                vector[is][i] = appchim1[is][i] * drhox[iterx][is][i];
            }
        }
        let mut capel = product(&vector, &potential(&vector)?)?;
        if capel > 0.0 {
            capel = 1.0 / capel.sqrt();
            for vector in vector.iter_mut().flatten() {
                *vector *= capel;
            }
        }
        vvx.push(vector);
        //- compute the corresponding drho
        drhoofv(&mut drhox[iterx], &vvx[iterx], ld1, output)?;
        dvh.push(potential(&drhox[iterx])?);

        b1[iterx] = product(&drhox[iterx], &dvh1)?;
        b2[iterx] = product(&drho1, &dvh[iterx])?;
        for jter in 0..=iterx {
            a[iterx + niterx * jter] = product(&drhox[iterx], &dvh[jter])?;
            a[jter + niterx * iterx] = product(&drhox[jter], &dvh[iterx])?;
        }
        for i in 0..=iterx {
            for j in 0..=iterx {
                let (ij, ji) = (i + niterx * j, j + niterx * i);
                a[ij] = 0.5 * (a[ij] + a[ji]);
                a[ji] = a[ij];
            }
        }

        let mut inva = a;
        let (n, lda) = (iterx as i32 + 1, niterx as i32);
        let (mut iwork, mut work) = ([0; niterx], [0.0; niterx]);
        if DSYTRF(b'U', n, &mut inva, lda, &mut iwork, &mut work, lda)? != 0 {
            return Err(Stop("factorization").into());
        }
        if DSYTRI(b'U', n, &mut inva, lda, &iwork, &mut work)? != 0 {
            return Err(Stop("DSYTRI").into());
        }
        for i in 0..=iterx {
            for j in i + 1..=iterx {
                inva[j + niterx * i] = inva[i + niterx * j];
            }
        }

        let mut x = [0.0; niterx];
        for i in 0..=iterx {
            for j in 0..=iterx {
                x[i] -= inva[i + niterx * j] * 0.5 * (b1[j] + b2[j]);
            }
        }

        for is in 0..nspin {
            for i in 0..mesh {
                vx[is][i] = vslater[is][i];
            }
            for j in 0..=iterx {
                for i in 0..mesh {
                    vx[is][i] += x[j] * vvx[j][is][i];
                }
            }
        }

        if iterx + 1 < niterx {
            let mut drho = spins();
            drhoofv(&mut drho, vx, ld1, output)?;
            for is in 0..nspin {
                for i in 0..mesh {
                    drho[is][i] -= drho0[is][i];
                }
            }
            drhox.push(drho);
        }
    }
    //
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::dvex::dvex;
    use super::super::ld1inc::tests::{bare_atom, repulsion};
    use super::*;

    /// The potential, and the hartree energy of the difference between the
    /// responses of the density to it and to the exchange operators.
    fn optimize(zed: f64, states: &[(i32, f64, usize)]) -> (Ld1inc, [Vec<f64>; 2], f64) {
        let ld1 = bare_atom(zed, states);
        let mesh = points(&ld1.grid).unwrap().mesh;
        let mut dchi0 = vec![vec![0.0; mesh]; ld1.nwf];
        for (nu, dchi0) in dchi0.iter_mut().enumerate() {
            dvex(nu, dchi0, &ld1).unwrap();
        }
        let output = &mut Vec::new();
        let spins = || [vec![0.0; mesh], vec![0.0; mesh]];
        let mut vx = spins();
        dfx_new(&dchi0, &mut vx, &ld1.rho, &ld1, output).unwrap();
        let (mut drho0, mut drho) = (spins(), spins());
        drho0ofvx(&mut drho0, &dchi0, &ld1, output).unwrap();
        drhoofv(&mut drho, &vx, &ld1, output).unwrap();
        let mut residual = 0.0;
        for is in 0..ld1.nspin {
            let mut vh = vec![0.0; mesh];
            for i in 0..mesh {
                drho[is][i] -= drho0[is][i];
            }
            hartree(0, 2, mesh as i32, &ld1.grid, &drho[is], &mut vh).unwrap();
            for i in 0..mesh {
                vh[i] *= drho[is][i];
            }
            residual += int_0_inf_dr(&vh, &ld1.grid, mesh, 2).unwrap();
        }
        (ld1, vx, residual)
    }

    #[test]
    fn one_state_has_the_potential_of_its_exchange_operator() {
        // It cancels the interaction of an electron with itself.
        let (z, states) = (2.0, [(1, 2.0, 1)]);
        let (ld1, vx, _) = optimize(z, &states);
        for (&r, vx) in points(&ld1.grid).unwrap().r.iter().zip(&vx[0]) {
            assert!((vx + repulsion(z, r)).abs() < 1.0e-9 * z);
        }
    }

    #[test]
    fn the_responses_agree_for_several_states_and_spins() {
        // The residual of the Slater potential is 0.081 and 0.023.
        for states in [
            vec![(1, 2.0, 1), (2, 6.0, 1)],
            vec![(1, 1.0, 1), (2, 2.0, 1), (1, 1.0, 2)],
        ] {
            let (_, _, residual) = optimize(3.0, &states);
            assert!(residual.abs() < 1.0e-9, "{residual}");
        }
    }
}
