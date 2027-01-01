//! QE 7.6 atomic/src/lderiv.f90, Copyright (C) 2004-201 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Logarithmic derivatives of the all-electron solutions. The point n of the
//! original has the index n-1, here also for ikrld and nin. A radius too
//! close to the first or to the last point of the grid is an error, because
//! the original then reads outside of its arrays.

use super::dir_outward::dir_outward;
use super::find_qi::compute_log;
use super::intref::intref;
use super::ld1_parameters::nwfsx;
use super::ld1inc::{Ld1inc, points};
use super::lschps::lschps;
use super::write_files::write_efun;
use crate::diagnostics::QeError;
use crate::fortran::formatted_write::formatted;
use crate::fortran::stream::Result;
use crate::fortran::{FChar, extent, integer_conversion};
use std::io::Write;

/// numerical integration of the radial schroedinger equation
/// computing logarithmic derivatives for Coulomb potential
pub fn lderiv(ld1: &mut Ld1inc, output: &mut impl Write) -> Result<()> {
    let failure = |message| QeError {
        routine: "lderiv",
        message,
        code: 1,
    };
    if ld1.nld == 0 || ld1.file_logder.trimmed_bytes().is_empty() {
        return Ok(());
    }
    if ld1.nld > nwfsx as i32 {
        return Err(failure("nld is too large").into());
    }

    let ze2 = -ld1.zed * 2.0;

    let grid = points(&ld1.grid)?;
    let Some(n) = grid.r.iter().position(|&r| r > ld1.rlderiv) else {
        return Err(failure("wrong rlderiv?").into());
    };
    // The integration goes over ikrld+5 points. The routine intref compares
    // this number with the mesh itself.
    let points_needed = n + 5;
    if n < 4 || (ld1.rel > 0 && points_needed > grid.mesh) {
        return Err("lderiv: rlderiv is too close to an end of the grid".into());
    }
    let ikrld = n - 1;
    output.write_all(
        formatted(
            "(5x,'Computing logarithmic derivative in',f10.5)",
            &[],
            &[(grid.r[ikrld] + grid.r[ikrld + 1]) * 0.5],
        )
        .as_bytes(),
    )?;

    ld1.npte = integer_conversion((ld1.emaxld - ld1.eminld) / ld1.deld + 1.0, false)
        .ok_or("lderiv: the number of energies is not an integer")?;
    let ene: Vec<_> = (0..ld1.npte)
        .map(|ie| ld1.eminld + ld1.deld * f64::from(ie))
        .collect();

    let mut aux = vec![0.0; grid.mesh];
    for is in 0..ld1.nspin {
        let vpot = &ld1.vpot[is];
        let mut dlchi = vec![vec![0.0; ene.len()]; extent(ld1.nld)];
        for nc in 1..=ld1.nld {
            let (lam, j) = if ld1.rel < 2 {
                (nc - 1, 0.0)
            } else {
                let lam = nc / 2;
                let half = if nc % 2 == 0 { -0.5 } else { 0.5 };
                (lam, f64::from(lam) + half)
            };
            let dlchi = &mut dlchi[extent(nc) - 1];
            for (dlchi, &energy) in dlchi.iter_mut().zip(&ene) {
                let mut e = energy;
                //
                //    integrate outward up to ikrld+1
                //
                if ld1.rel == 1 {
                    lschps(
                        3,
                        ld1.zed,
                        0.0,
                        &ld1.grid,
                        &mut (points_needed - 1),
                        1,
                        lam,
                        &mut e,
                        vpot,
                        &mut aux,
                        ld1.cau_fact,
                    )?;
                } else if ld1.rel == 2 {
                    [aux, _] = dir_outward(
                        points_needed,
                        lam,
                        j,
                        e,
                        &ld1.grid,
                        vpot,
                        ld1.cau_fact,
                        ld1.zed,
                        output,
                    )?;
                } else {
                    intref(lam, e, points_needed, &ld1.grid, vpot, ze2, &mut aux)?;
                }
                //
                //    compute the logarithmic derivative and save in dlchi
                //
                *dlchi = compute_log(&aux[ikrld - 3..], grid.r[ikrld], grid.dx);
            }
        }

        let mut flld = ld1.file_logder.trimmed_bytes().to_vec();
        if ld1.nspin == 2 {
            flld.extend(if is == 0 { b"up" } else { b"dw" });
        }
        write_efun(FChar::<256>::from_bytes(&flld).as_bytes(), &dlchi, &ene)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::bare_atom;
    use super::*;
    use crate::ph::io_dyn_mat::tests::Scratch;
    use std::path::Path;

    /// One proton with derivatives at the energies -1 and -1/4.
    fn hydrogen(rel: i32, path: &Path) -> Ld1inc {
        Ld1inc {
            rel,
            cau_fact: 1.0e5,
            nld: if rel == 2 { 3 } else { 2 },
            rlderiv: 4.0,
            eminld: -1.0,
            emaxld: -0.25,
            deld: 0.75,
            file_logder: path.to_str().unwrap().into(),
            ..bare_atom(1.0, &[(1, 1.0, 1)])
        }
    }

    #[test]
    fn the_derivatives_in_a_coulomb_potential_are_known() {
        let scratch = Scratch::new("lderiv");
        let path = scratch.file("h.dlog");
        // The scalar-relativistic solver starts with r**(l+1) alone, which
        // is an error of the order of the first radius.
        for (rel, tolerance) in [(0, 1.0e-7), (1, 1.0e-3), (2, 1.0e-6)] {
            let mut ld1 = hydrogen(rel, &path);
            let mut output = Vec::new();
            lderiv(&mut ld1, &mut output).unwrap();
            assert_eq!(ld1.npte, 2);
            assert_eq!(
                String::from_utf8(output).unwrap(),
                "     Computing logarithmic derivative in   4.00686\n"
            );
            // exp(-r) and 1-r/2 times exp(-r/2) with l=0,
            // exp(r)-(1+2r+2r**2) exp(-r) over r and r exp(-r/2) with l=1,
            // all of them times r
            let r = points(&ld1.grid).unwrap().r.to_vec();
            let r = r.into_iter().rfind(|&r| r <= 4.0).unwrap();
            let (up, down) = (r.exp(), (-r).exp());
            let g = up - down * (1.0 + 2.0 * r + 2.0 * r * r);
            let dg = up + down * (2.0 * r * r - 2.0 * r - 1.0);
            let expected = [
                [-1.0, 1.0 / r - 1.0, dg / g - 1.0 / r],
                [-0.25, 1.0 / r - 0.5 - 1.0 / (2.0 - r), 2.0 / r - 0.5],
            ];
            let text = std::fs::read_to_string(&path).unwrap();
            assert_eq!(text.lines().count(), 2);
            for (line, [e, s, p]) in text.lines().zip(expected) {
                let row: Vec<f64> = line
                    .split_whitespace()
                    .map(|field| field.parse().unwrap())
                    .collect();
                // l=1 has two columns with the full dirac equation.
                assert_eq!((row.len(), row[0]), (if rel == 2 { 4 } else { 3 }, e));
                assert!((row[1] - s).abs() < tolerance, "{rel} {} {s}", row[1]);
                for found in &row[2..] {
                    assert!((found - p).abs() < tolerance, "{rel} {found} {p}");
                }
            }
        }
    }

    #[test]
    fn each_spin_has_its_own_file() {
        let scratch = Scratch::new("lderiv-spin");
        let path = scratch.file("h.dlog");
        let mut ld1 = Ld1inc {
            nspin: 2,
            ..hydrogen(0, &path)
        };
        // A constant shifts the energies: the first one of spin 2 becomes
        // the second one of spin 1.
        for vpot in &mut ld1.vpot[1] {
            *vpot -= 0.75;
        }
        lderiv(&mut ld1, &mut Vec::new()).unwrap();
        let row = |name: &str, line: usize| -> Vec<f64> {
            let text = std::fs::read_to_string(scratch.file(name)).unwrap();
            let line = text.lines().nth(line).unwrap().to_owned();
            line.split_whitespace()
                .skip(1)
                .map(|field| field.parse().unwrap())
                .collect()
        };
        let (up, down) = (row("h.dlogup", 1), row("h.dlogdw", 0));
        assert_eq!((up.len(), down.len()), (2, 2));
        for (up, down) in up.iter().zip(&down) {
            assert!((up - down).abs() < 1.0e-7, "{up} {down}");
        }
        assert!(!path.exists());
    }

    #[test]
    fn a_wrong_radius_and_too_many_waves_are_errors() {
        let scratch = Scratch::new("lderiv-errors");
        let path = scratch.file("h.dlog");
        for (rel, rlderiv, nld, message) in [
            (0, 200.0, 2, "lderiv: wrong rlderiv? (1)"),
            (0, 4.0, 18, "lderiv: nld is too large (1)"),
            (0, 99.0, 2, "intref: mesh dimension is too large (1)"),
            (
                1,
                99.0,
                2,
                "lderiv: rlderiv is too close to an end of the grid",
            ),
            (
                0,
                0.0,
                2,
                "lderiv: rlderiv is too close to an end of the grid",
            ),
        ] {
            let mut ld1 = Ld1inc {
                rlderiv,
                nld,
                ..hydrogen(rel, &path)
            };
            let error = lderiv(&mut ld1, &mut Vec::new()).unwrap_err();
            assert_eq!(error.to_string(), message);
        }
        // Nothing happens without a file name or without waves.
        let mut ld1 = hydrogen(0, &path);
        ld1.file_logder = FChar::blank();
        let mut output = Vec::new();
        lderiv(&mut ld1, &mut output).unwrap();
        assert_eq!((output.len(), ld1.npte, path.exists()), (0, 0, false));
    }
}
