//! QE 7.6 PHonon/PH/matdyn.f90, Copyright (C) 2001-2012 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The phonon linewidths at any q point from those on a grid, and the
//! Eliashberg function a2F with the electron-phonon coupling constant. Only
//! dos_gam and a2Fdos. The displacements of the modes stay in memory. The
//! original reads them back from the file dyna2F, whose numbers have all
//! their digits.

#![allow(
    non_snake_case,
    clippy::too_many_arguments,
    reason = "Keep the original names and argument lists"
)]

use super::geometry::block;
use super::matdyn::{Energies, QList};
use super::q_points::plot_lines;
use super::readfc::{InteratomicForces, readfg};
use super::setupmat::Interpolation;
use super::write_eigenvectors::open;
use crate::constants::{K_BOLTZMANN_RY, RY_TO_THZ, pi};
use crate::diagnostics::named_error;
use crate::fortran::formatted_write::{formatted, list_number};
use crate::fortran::list_read::RecordFile;
use crate::fortran::stream::{Result, record_reals};
use crate::fortran::{Complex64 as Z, FChar};
use crate::precision::{complex_product, square};
use crate::sort::hpsort;
use std::io::Write;

/// The surface integral of gamma / et over the energy ef for one mode with
/// the tetrahedron method (Bloechl version). gamma(nbndx,nq) and
/// et(nbndx,nq) are flat, jbnd counts from zero, and tetra lists the
/// positions of the four corners of each tetrahedron.
pub(super) fn dos_gam(
    nbndx: usize,
    jbnd: usize,
    gamma: &[f64],
    et: &[f64],
    tetra: &[[usize; 4]],
    ef: f64,
) -> Result<f64> {
    let mut Tint = 0.0;
    let o13 = 1.0 / 3.0;
    let vol = 1.0 / tetra.len() as f64;
    let f = |ei: f64, ej: f64| (ef - ej) / (ei - ej);
    for corners in tetra {
        // Sort the corners in ascending order of their energies.
        let mut etetra = corners.map(|ik| et[jbnd + nbndx * ik]);
        let mut itetra = [0; 4];
        hpsort(4, &mut etetra, &mut itetra)?;
        let [e1, e2, e3, e4] = etetra;
        let [Y1, Y2, Y3, Y4] = itetra.map(|corner| {
            let mode = jbnd + nbndx * corners[corner as usize - 1];
            gamma[mode] / et[mode]
        });
        let (G, [P1, P2, P3, P4]) = if e3 < ef && ef < e4 {
            let f14 = f(e1, e4);
            let f24 = f(e2, e4);
            let f34 = f(e3, e4);
            let G = 3.0 * f14 * f24 * f34 / (e4 - ef);
            let P4 = (3.0 - f14 - f24 - f34) * o13;
            (G, [f14 * o13, f24 * o13, f34 * o13, P4])
        } else if e2 < ef && ef < e3 {
            let f13 = f(e1, e3);
            let f31 = 1.0 - f13;
            let f14 = f(e1, e4);
            let f41 = 1.0 - f14;
            let f23 = f(e2, e3);
            let f32 = 1.0 - f23;
            let f24 = f(e2, e4);
            let f42 = 1.0 - f24;
            let G = 3.0 * (f23 * f31 + f32 * f24);
            let P = [
                f14 * o13 + f13 * f31 * f23 / G,
                f23 * o13 + f24 * f24 * f32 / G,
                f32 * o13 + f31 * f31 * f23 / G,
                f41 * o13 + f42 * f24 * f32 / G,
            ];
            (G / (e4 - e1), P)
        } else if e1 < ef && ef < e2 {
            let f12 = f(e1, e2);
            let f21 = 1.0 - f12;
            let f13 = f(e1, e3);
            let f31 = 1.0 - f13;
            let f14 = f(e1, e4);
            let f41 = 1.0 - f14;
            let G = 3.0 * f21 * f31 * f41 / (ef - e1);
            let P1 = o13 * (f12 + f13 + f14);
            (G, [P1, o13 * f21, o13 * f31, o13 * f41])
        } else {
            (0.0, [0.0; 4])
        };
        Tint += G * (Y1 * P1 + Y2 * P2 + Y3 * P3 + Y4 * P4) * vol;
    }
    Ok(Tint)
}

/// The diagonal element of the matrix gam(3,3,nat,nat) for one mode.
fn projection(z: &[Z], gam: &[Z]) -> f64 {
    let nat = z.len() / 3;
    let mut gamma = 0.0;
    for i in 0..3 {
        for na in 0..nat {
            for j in 0..3 {
                for nb in 0..nat {
                    let gam = gam[block(nat, na, nb) + i + 3 * j];
                    let left = complex_product(z[3 * na + i].conj(), gam);
                    gamma += complex_product(left, z[3 * nb + j]).re;
                }
            }
        }
    }
    gamma
}

/// Interpolate the linewidths of the files elph_dir/a2Fmatdyn, one for each
/// of the el_ph_nsigma broadenings. The modes at the points have the
/// frequencies freq(3*nat,nq) in Ry and the displacements z(3*nat,3*nat).
/// With `dos` write a2F at these energies, also in Ry, and the coupling
/// constant, otherwise the linewidths. The names of all files follow the
/// prefix `folder`.
pub fn a2Fdos(
    folder: &str,
    el_ph_nsigma: i32,
    asr: &FChar<10>,
    huang: bool,
    constants: &InteratomicForces,
    interpolation: &Interpolation,
    points: &QList,
    freq: &[f64],
    z: &[Vec<Z>],
    dos: Option<&Energies>,
    output: &mut impl Write,
) -> Result<()> {
    let nmodes = freq.len() / points.q.len();
    let mut files = Vec::new();
    for isig in 1..=el_ph_nsigma {
        let name = format!("{folder}elph_dir/a2Fmatdyn.{}", 60 + isig);
        let missing = |_| named_error("a2Fdos", format!("problem opening file{name}"), 1);
        let mut file = RecordFile::from_bytes(&std::fs::read(&name).map_err(missing)?);
        // The broadening, the Fermi energy and the density of states.
        let head: [f64; 3] = record_reals(&mut file)?;
        files.push((file, head));
    }
    let (name, title) = if dos.is_some() {
        ("lambda", "Electron-phonon coupling constant, lambda")
    } else {
        output.write_all(b"\n  Gamma lines for all modes [Rydberg] \n\n")?;
        ("gam.lines", "Gamma lines for all modes [THz]")
    };
    let mut table = open(format!("{folder}{name}").as_bytes())?;
    write!(table, "\n  {title} \n\n")?;

    // The sum rule corrects the effective charges once more each time.
    let mut linewidths = constants.clone();
    for (isig, (mut file, [deg, _, dos_ee])) in (1..).zip(files) {
        linewidths.frc = readfg(&mut file, constants.nr, nmodes / 3, output)?;
        if asr.trimmed_bytes() != b"no" {
            linewidths.enforce(asr, huang, output)?;
        }
        let mut gamma = Vec::with_capacity(freq.len());
        for (q, z) in points.q.iter().zip(z) {
            let gam = interpolation.setgam(q, &linewidths.frc)?;
            for z in z.chunks_exact(nmodes) {
                gamma.push(projection(z, &gam) * pi / 2.0);
            }
        }
        if let Some(energies) = dos {
            let mut file = open(format!("{folder}a2F.dos{isig}").as_bytes())?;
            spectral_function(points, freq, &mut gamma, dos_ee, energies, &mut file)?;
            file.flush()?;
            let (lambda, E) = coupling(points, freq, &gamma, dos_ee);
            let title = "' Broadening ',f8.4,' lambda ',f12.4,' dos(Ef)',f8.4";
            let format = format!("({title},' omega_ln [K]',f12.4)");
            let line = formatted(&format, &[], &[deg, lambda, dos_ee, E]);
            table.write_all(line.as_bytes())?;
        } else {
            let broadening = formatted("(' Broadening ',f8.4)", &[], &[deg]);
            table.write_all(broadening.as_bytes())?;
            output.write_all(broadening.as_bytes())?;
            let mut file = open(format!("{folder}elph.gamma.{isig}").as_bytes())?;
            write_lines(points, &gamma, &mut table, output, &mut file)?;
            file.flush()?;
        }
    }
    Ok(table.flush()?)
}

/// Write a2F and its contributions from each mode in the middle of every
/// interval of energies, and lambda from their integral. The linewidths of
/// modes with tiny frequencies are set to zero first.
fn spectral_function(
    points: &QList,
    freq: &[f64],
    gamma: &mut [f64],
    dos_ee: f64,
    energies: &Energies,
    ifn: &mut impl Write,
) -> Result<()> {
    let nmodes = freq.len() / points.q.len();
    ifn.write_all(
        concat!(
            "\n # Eliashberg function a2F (per both spin)\n",
            " #  frequencies in Rydberg  \n",
            " # DOS normalized to E in Rydberg: a2F_total, a2F(mode) \n\n"
        )
        .as_bytes(),
    )?;
    for (gamma, &freq) in gamma.iter_mut().zip(freq) {
        if freq <= 1.0e-7 {
            *gamma = 0.0;
        }
    }
    let &Energies { Emin, DeltaE, ndos } = energies;
    let mut lambda = 0.0;
    for n in 0..ndos {
        let E = Emin + f64::from(n) * DeltaE + 0.5 * DeltaE;
        let mut dos_tot = 0.0;
        let mut values = vec![E, dos_tot];
        for j in 0..nmodes {
            let dos_a2F = dos_gam(nmodes, j, gamma, freq, &points.tetra, E)?;
            let dos_a2F = dos_a2F / dos_ee / 2.0 / pi;
            dos_tot += dos_a2F;
            values.push(dos_a2F);
        }
        values[1] = dos_tot;
        lambda += 2.0 * dos_tot / E * DeltaE;
        ifn.write_all(formatted("(3x,1000e16.6)", &[], &values).as_bytes())?;
    }
    let (lambda, delta) = (list_number(lambda), list_number(DeltaE));
    writeln!(ifn, "  lambda ={lambda}    Delta = {delta}")?;
    Ok(())
}

/// The coupling constant from a simple sum over the modes, and omega_ln in
/// kelvin.
fn coupling(points: &QList, freq: &[f64], gamma: &[f64], dos_ee: f64) -> (f64, f64) {
    let nmodes = freq.len() / points.q.len();
    let (mut lambda, mut E) = (0.0, 0.0);
    let modes = gamma.chunks_exact(nmodes).zip(freq.chunks_exact(nmodes));
    for ((gamma, freq), wq) in modes.zip(&points.wq) {
        let (mut sum, mut logarithms) = (0.0, 0.0);
        for (&gamma, &freq) in gamma.iter().zip(freq) {
            if freq > 1.0e-5 {
                sum += gamma / square(freq);
                logarithms += freq.ln() * gamma / square(freq);
            }
        }
        lambda += sum * wq;
        E += logarithms * wq;
    }
    let omega_ln = (E / lambda).exp() / K_BOLTZMANN_RY;
    (lambda / (dos_ee * pi), omega_ln)
}

/// Write the linewidths at every point in THz, in Ry to the output, and in
/// GHz for plotband.
fn write_lines(
    points: &QList,
    gamma: &[f64],
    table: &mut impl Write,
    output: &mut impl Write,
    plot: &mut impl Write,
) -> Result<()> {
    let nmodes = gamma.len() / points.q.len();
    let thz: Vec<_> = gamma.iter().map(|gamma| gamma * RY_TO_THZ).collect();
    let ghz: Vec<_> = thz.iter().map(|gamma| gamma * 1000.0).collect();
    plot.write_all(plot_lines(&points.q, &ghz)?.as_bytes())?;
    let lines = gamma.chunks_exact(nmodes).zip(thz.chunks_exact(nmodes));
    for (n, (gamma, thz)) in (1..).zip(lines) {
        let label = formatted("(3x,i5)", &[n], &[]);
        table.write_all((label.clone() + &formatted("(9f8.4)", &[], thz)).as_bytes())?;
        output.write_all((label + &formatted("(6f12.9)", &[], gamma)).as_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::io_dyn_mat::tests::Scratch;
    use super::super::readfc::tests::chain;
    use super::super::setupmat::tests::supercell;
    use super::*;
    use crate::diagnostics::QeError;

    /// The four points in an order that differs from that of the energies.
    const TETRA: [[usize; 4]; 1] = [[2, 0, 3, 1]];

    #[test]
    fn one_tetrahedron_has_the_density_of_a_linear_band() {
        let et = [1.0, 2.0, 3.0, 4.0];
        let squares = et.map(|et| et * et);
        for (ef, dos) in [
            (0.5, 0.0),
            (1.5, 0.125),
            (2.0, 0.0),
            (2.5, 0.75),
            (3.5, 0.125),
            (4.5, 0.0),
        ] {
            // gamma / et is one, or the energy itself.
            let found = dos_gam(1, 0, &et, &et, &TETRA, ef).unwrap();
            assert!((found - dos).abs() < 1.0e-14);
            let found = dos_gam(1, 0, &squares, &et, &TETRA, ef).unwrap();
            assert!((found - ef * dos).abs() < 1.0e-14);
        }
    }

    /// A folder with the linewidth matrices g and 2 g times the identity at
    /// two broadenings, for the grid of the chain.
    fn linewidths(g: f64) -> (Scratch, String) {
        let scratch = Scratch::new("matdyn-a2F");
        std::fs::create_dir(scratch.file("elph_dir")).unwrap();
        for isig in [1, 2] {
            let mut text = format!(" 0.0{isig} 0.25 0.5\n 4 1 1\n");
            for i in 1..=3 {
                for j in 1..=3 {
                    text.push_str(&format!(" {i} {j} 1 1\n"));
                    for m1 in 1..=4 {
                        let diagonal = i == j && m1 == 1;
                        let value = if diagonal { f64::from(isig) * g } else { 0.0 };
                        text.push_str(&format!(" {m1} 1 1 {value}\n"));
                    }
                }
            }
            let name = format!("elph_dir/a2Fmatdyn.{}", 60 + isig);
            std::fs::write(scratch.file(&name), text).unwrap();
        }
        let folder = format!("{}/", scratch.file("").to_str().unwrap());
        (scratch, folder)
    }

    /// Four points with the frequencies 1, 2, 3 and 4 of every mode, whose
    /// displacements are proportional to them.
    fn modes() -> (QList, Vec<f64>, Vec<Vec<Z>>) {
        let points = QList {
            q: [0.0, 0.1, 0.2, 0.3].map(|x| [x, 0.0, 0.0]).to_vec(),
            wq: vec![0.25; 4],
            tetra: TETRA.to_vec(),
        };
        let energies = [1.0, 2.0, 3.0, 4.0];
        let displacements = |energy: f64| -> Vec<Z> {
            let element = |entry: usize| if entry % 4 == 0 { energy } else { 0.0 };
            (0..9).map(|entry| Z::from_real(element(entry))).collect()
        };
        let freq = energies.iter().flat_map(|&energy| [energy; 3]).collect();
        (points, freq, energies.map(displacements).to_vec())
    }

    fn run(folder: &str, el_ph_nsigma: i32, dos: Option<&Energies>) -> Result<String> {
        let constants = chain();
        let cell = supercell(constants.header.at);
        let mut output = Vec::new();
        let interpolation = Interpolation::new(&constants, &cell, false, &mut output)?;
        let (points, freq, z) = modes();
        a2Fdos(
            folder,
            el_ph_nsigma,
            &FChar::from("no"),
            true,
            &constants,
            &interpolation,
            &points,
            &freq,
            &z,
            dos,
            &mut output,
        )?;
        Ok(String::from_utf8(output)?)
    }

    #[test]
    fn the_integral_of_a2F_is_the_sum_over_the_modes() {
        let (scratch, folder) = linewidths(0.125);
        let read = |name: &str| std::fs::read_to_string(scratch.file(name)).unwrap();
        // The middles of the intervals are 1.5, 2.5 and 3.5.
        let energies = Energies {
            Emin: 1.0,
            DeltaE: 1.0,
            ndos: 3,
        };
        assert_eq!(run(&folder, 2, Some(&energies)).unwrap(), "");
        // gamma is pi/2 g et^2, and the mean of ln(et) is ln(24) / 4.
        let omega_ln = 24.0_f64.powf(0.25) / K_BOLTZMANN_RY;
        let line = |deg: &str, lambda: &str| {
            format!(
                " Broadening   {deg} lambda       {lambda} dos(Ef)  0.5000 omega_ln [K]{omega_ln:12.4}\n"
            )
        };
        let title = "\n  Electron-phonon coupling constant, lambda \n\n";
        let expected = [title, &line("0.0100", "0.3750"), &line("0.0200", "0.7500")];
        assert_eq!(read("lambda"), expected.concat());

        let text = read("a2F.dos1");
        let lines: Vec<_> = text.lines().collect();
        assert_eq!((lines.len(), lines[0], lines[4]), (9, "", ""));
        assert_eq!(lines[1], " # Eliashberg function a2F (per both spin)");
        for (line, (energy, dos)) in
            lines[5..8]
                .iter()
                .zip([(1.5, 0.125), (2.5, 0.75), (3.5, 0.125)])
        {
            // g / (4 dos_ee) times the energy and the density of states.
            let value = 0.0625 * energy * dos;
            let numbers = line.split_whitespace().map(|x| x.parse::<f64>().unwrap());
            let expected = [energy, 3.0 * value, value, value, value];
            assert_eq!(numbers.clone().count(), 5);
            for (number, expected) in numbers.zip(expected) {
                assert!((number - expected).abs() < 1.0e-5 * expected);
            }
        }
        let (lambda, delta) = lines[8].split_once("Delta =").unwrap();
        let lambda = lambda.strip_prefix("  lambda =").unwrap();
        assert!((lambda.trim().parse::<f64>().unwrap() - 0.375).abs() < 1.0e-14);
        assert_eq!(delta, "    1.0000000000000000     ");
    }

    #[test]
    fn linewidths_are_written_in_three_units() {
        let g = 1.0e-6;
        let (scratch, folder) = linewidths(g);
        let read = |name: &str| std::fs::read_to_string(scratch.file(name)).unwrap();
        let output = run(&folder, 1, None).unwrap();
        let gamma = g * pi / 2.0;
        let start = "\n  Gamma lines for all modes [Rydberg] \n\n Broadening   0.0100\n       1\n";
        let first = format!("{gamma:12.9}").repeat(3);
        assert!(output.starts_with(&format!("{start}{first}\n       2\n")));
        let table = read("gam.lines");
        let start = "\n  Gamma lines for all modes [THz] \n\n Broadening   0.0100\n       1\n";
        let first = format!("{:8.4}", gamma * RY_TO_THZ).repeat(3);
        assert!(table.starts_with(&format!("{start}{first}\n       2\n")));
        let plot = read("elph.gamma.1");
        let start = " &plot nbnd=   3, nks=   4 /\n            0.000000  0.000000  0.000000\n";
        let first = format!("{:10.4}", gamma * RY_TO_THZ * 1000.0).repeat(3);
        assert!(plot.starts_with(&format!("{start}{first}\n")));
        assert_eq!(plot.lines().count(), 9);

        let error = run(&folder, 3, None).unwrap_err();
        let error = error.downcast::<QeError>().unwrap();
        assert!(error.message.starts_with("problem opening file"));
    }
}
