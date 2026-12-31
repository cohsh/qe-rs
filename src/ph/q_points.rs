//! The wave vectors of a phonon run, QE 7.6.
//! PHonon/PH/q_points.f90, Copyright (C) 2001-2007 PWSCF group.
//! PHonon/PH/check_initial_status.f90, Copyright (C) 2012-2023 Quantum
//! ESPRESSO group. PHonon/PH/prepare_q.f90, Copyright (C) 2009 Quantum
//! ESPRESSO group. PHonon/PH/write_qplot_data.f90, Copyright (C) 2013
//! Quantum ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! A run treats one q point or, with ldisp, a list from the input or a
//! uniform grid reduced by the symmetry of the crystal. Every
//! representation of a q point is computed. The shifted grid of the
//! tetrahedron method, images, restarts and separate directories are not
//! included.

use super::geometry::Cartesian;
use super::init_representations::{Representations, init_representations};
use super::phq_readin::PhononInput;
use super::symmetry::check_q_points_sym;
use super::write_eigenvectors::frequency;
use crate::constants::RY_TO_CMM1;
use crate::diagnostics::QeError;
use crate::fortran::formatted_write::formatted;
use crate::pw::cartesian_column;
use crate::pw::electrons::{Result, StationaryIons};
use crate::pw::random_numbers::RandomNumbers;
use crate::pw::start_k::StartK;
use std::ops::Range;

/// The variables x_q, in units of 2 pi / alat, and lgamma_iq of module disp.
#[derive(Clone, Debug, PartialEq)]
pub struct QPoints {
    pub x_q: Vec<Cartesian>,
    pub lgamma_iq: Vec<bool>,
}

/// Calculate the grid of q points without the points that the symmetry of
/// the crystal or time reversal generates. The zone center is the first.
pub fn q_points(ions: &StationaryIons, nq: [i32; 3], search_sym: bool) -> Result<QPoints> {
    let failure = |message| QeError {
        routine: "q_points",
        message,
        code: 1,
    };
    let [nq1, nq2, nq3] = nq;
    let mut grid = StartK::default();
    if !grid.reset_grid(nq1, nq2, nq3, 0, 0, 0) {
        return Err(failure("nq1 or nq2 or nq3 <= 0").into());
    }
    let symmetry = &ions.symmetry;
    let list = grid.starting_points(symmetry.nsym, symmetry, true)?;
    let mut x_q = (1..=list.nks)
        .map(|iq| cartesian_column(&list.xk, iq))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    // Check if the Gamma point is one of the points and put it in the first
    // position (it should already be the first).
    let mut exist_gamma = false;
    for iq in 0..x_q.len() {
        if x_q[iq].iter().all(|x| x.abs() < 1.0e-10) {
            exist_gamma = true;
            if iq != 0 {
                x_q[iq] = x_q[0];
                x_q[0] = [0.0; 3];
            }
        }
    }
    let mut lgamma_iq = vec![false; x_q.len()];
    if !exist_gamma {
        return Err(failure("Gamma is not a q point").into());
    }
    lgamma_iq[0] = true;
    // Check that the q point grid is compatible with the symmetry. If this
    // test is not passed, q2r will stop in any case.
    if search_sym && !check_q_points_sym(&x_q, &symmetry.view(), nq)? {
        return Err(failure("q-mesh breaks symmetry").into());
    }
    Ok(QPoints { x_q, lgamma_iq })
}

/// Write the information on the grid of q points to the file that q2r.x
/// reads, fildyn followed by 0.
pub fn write_q_points(fildyn: &str, nq: [i32; 3], x_q: &[Cartesian]) -> Result<()> {
    let name = format!("{}0", fildyn.trim_end());
    Ok(std::fs::write(name, list_of_q_points(nq, x_q)?)?)
}

fn list_of_q_points(nq: [i32; 3], x_q: &[Cartesian]) -> Result<String> {
    let nqs = i32::try_from(x_q.len())?;
    let mut iudyn = formatted("(3i4)", &nq, &[]) + &formatted("( i4)", &[nqs], &[]);
    for xq in x_q {
        iudyn.push_str(&formatted("(3e24.15)", &[], xq));
    }
    Ok(iudyn)
}

/// Write the frequencies of a list of q points in the format of the
/// program plotband to the file auxdyn.freq. omega_disp holds the squares
/// in Ry^2.
pub fn write_qplot_data(auxdyn: &str, x_q: &[Cartesian], omega_disp: &[Vec<f64>]) -> Result<()> {
    let name = format!("{}.freq", auxdyn.trim_end());
    Ok(std::fs::write(name, qplot_data(x_q, omega_disp)?)?)
}

fn qplot_data(x_q: &[Cartesian], omega_disp: &[Vec<f64>]) -> Result<String> {
    let w1: Vec<_> = omega_disp
        .iter()
        .flatten()
        .map(|&w2| frequency(w2) * RY_TO_CMM1)
        .collect();
    plot_lines(x_q, &w1)
}

/// The text of a list of q points for the program plotband: the coordinates
/// of each point, which a fourth number can follow, and the values of its
/// modes. `values` holds the modes of one point after the other.
pub(super) fn plot_lines<const N: usize>(x_q: &[[f64; N]], values: &[f64]) -> Result<String> {
    let nbnd = values.len().checked_div(x_q.len()).unwrap_or(0);
    let sizes = [i32::try_from(nbnd)?, i32::try_from(x_q.len())?];
    let mut iunit = formatted("(' &plot nbnd=',i4,', nks=',i4,' /')", &sizes, &[]);
    for (xq, values) in x_q.iter().zip(values.chunks(nbnd.max(1))) {
        iunit.push_str(&formatted("(10x,4f10.6)", &[], xq));
        iunit.push_str(&formatted("(6f10.4)", &[], values));
    }
    Ok(iunit)
}

/// Set the list of q points, the displacement patterns of each of them and
/// the range of the list that this run computes.
pub fn check_initial_status(
    ions: &mut StationaryIons,
    input: &PhononInput,
    random: &mut RandomNumbers,
) -> Result<(QPoints, Vec<Representations>, Range<usize>)> {
    let mut last_q = input.last_q;
    let points = if let Some(x_q) = &input.x_q {
        QPoints {
            x_q: x_q.clone(),
            lgamma_iq: x_q
                .iter()
                .map(|xq| xq.iter().all(|x| x.abs() < 1.0e-10))
                .collect(),
        }
    } else if input.ldisp {
        q_points(ions, input.nq, input.search_sym)?
    } else {
        last_q = 1;
        QPoints {
            x_q: vec![input.xq],
            lgamma_iq: vec![input.lgamma],
        }
    };
    let representations = init_representations(ions, input, &points, random)?;
    let nqs = i32::try_from(points.x_q.len())?;
    if last_q < 1 || last_q > nqs {
        last_q = nqs;
    }
    if input.start_q < 1 || input.start_q > last_q {
        return Err(QeError {
            routine: "check_initial_status",
            message: "wrong start_q",
            code: 1,
        }
        .into());
    }
    let range = usize::try_from(input.start_q - 1)?..usize::try_from(last_q)?;
    Ok((points, representations, range))
}

/// Prepare what depends on the q point at the zero-based position iq of
/// the list. Returns the input with the values of this point and whether
/// its bands have to be calculated.
pub fn prepare_q(
    input: &PhononInput,
    points: &QPoints,
    iq: usize,
    lgauss: bool,
    newgrid: bool,
) -> (PhononInput, bool) {
    let mut input = input.clone();
    if input.ldisp {
        input.xq = points.x_q[iq];
        input.lgamma = points.lgamma_iq[iq];
        // Set the name for the output file.
        input.fildyn = format!("{}{}", input.fildyn.trim_end(), iq + 1);
        // In the case of an insulator at q=0 one has to calculate the
        // dielectric constant and the Born effective charges. For a metal
        // no electric field perturbation is available, and for q /= 0 there
        // is no such calculation.
        let field = input.lgamma && !lgauss;
        input.epsil = field;
        input.zeu = field;
        input.zue = field;
    }
    // At q=0 the bands of the ground state are used unless there is a new
    // grid of k points. The bands at gamma are redone if it is not the first
    // point of a list.
    let setup_pw = !input.lgamma || newgrid || (input.x_q.is_some() && iq != 0);
    (input, setup_pw)
}

#[cfg(test)]
mod tests {
    use super::super::phq_readin::phq_readin;
    use super::super::setup_nscf::tests::argon;
    use super::*;

    const GRID: &str = "title\n&inputph ldisp=.true., nq1=2, nq2=2, nq3=2 /\n";

    /// The start of a run on argon in a cube.
    fn start(input: &PhononInput) -> Result<(QPoints, Vec<Representations>, Range<usize>)> {
        let mut ions = argon("tpiba\n1\n0.25 0.25 0.25 1.0")?;
        check_initial_status(&mut ions, input, &mut RandomNumbers::default())
    }

    #[test]
    fn the_grid_of_a_cube_keeps_one_point_of_each_star() -> Result<()> {
        let ions = argon("tpiba\n1\n0.25 0.25 0.25 1.0")?;
        let points = q_points(&ions, [2, 2, 2], true)?;
        let expected = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -0.5],
            [0.0, -0.5, -0.5],
            [-0.5, -0.5, -0.5],
        ];
        assert_eq!(points.x_q.len(), 4);
        for (xq, expected) in points.x_q.iter().zip(&expected) {
            assert!(
                xq.iter()
                    .zip(expected)
                    .all(|(a, b)| a.abs() == f64::abs(*b))
            );
        }
        assert_eq!(points.lgamma_iq, [true, false, false, false]);
        // The rotations of the cube need equal divisions of the three axes.
        assert!(q_points(&ions, [2, 1, 1], true).is_err());
        assert!(q_points(&ions, [2, 1, 1], false).is_ok());
        assert!(q_points(&ions, [2, 0, 2], false).is_err());
        Ok(())
    }

    #[test]
    fn the_list_of_a_grid_starts_with_its_divisions_and_its_length() -> Result<()> {
        let text = list_of_q_points([2, 1, 12], &[[0.0; 3], [0.5, -0.5, 1.0 / 3.0]])?;
        assert_eq!(
            text,
            "   2   1  12\n   2\n\
             \x20  0.000000000000000E+00   0.000000000000000E+00   0.000000000000000E+00\n\
             \x20  0.500000000000000E+00  -0.500000000000000E+00   0.333333333333333E+00\n"
        );
        Ok(())
    }

    #[test]
    fn every_point_of_the_grid_has_patterns_and_the_range_is_checked() -> Result<()> {
        let mut input = phq_readin(GRID, &[39.95])?;
        let (points, modes, range) = start(&input)?;
        assert_eq!((points.x_q.len(), modes.len(), range), (4, 4, 0..4));
        // One atom in a cube: a triplet at the zone center and at the
        // corner, a doublet and a singlet in between.
        let degeneracies: Vec<_> = modes
            .iter()
            .map(|found| {
                let mut npert = found.npert[..found.nirr].to_vec();
                npert.sort_unstable();
                npert
            })
            .collect();
        assert_eq!(
            degeneracies,
            [vec![3], vec![1, 2], vec![1, 2], vec![3]] as [Vec<i32>; 4]
        );
        (input.start_q, input.last_q) = (2, 3);
        assert_eq!(start(&input)?.2, 1..3);
        input.last_q = 9;
        assert_eq!(start(&input)?.2, 1..4);
        input.start_q = 5;
        assert!(start(&input).is_err());
        Ok(())
    }

    #[test]
    fn a_list_repeats_the_bands_at_a_later_zone_center() -> Result<()> {
        let list = "3\n0 0 0.5 1\n0 0 1.0e-11 1\n0.5 0 0 1\n";
        let text = format!("title\n&inputph ldisp=.true., qplot=.true. /\n{list}");
        let input = phq_readin(&text, &[39.95])?;
        let (points, modes, range) = start(&input)?;
        // No symmetry reduces the list.
        assert_eq!((modes.len(), range), (3, 0..3));
        assert_eq!(points.lgamma_iq, [false, true, false]);
        let (found, setup_pw) = prepare_q(&input, &points, 1, false, false);
        assert!(found.lgamma && found.epsil && setup_pw);
        Ok(())
    }

    #[test]
    fn the_frequencies_of_a_list_keep_the_sign_of_their_squares() -> Result<()> {
        let squares = [vec![0.0; 3], vec![-1.0e-6, 0.0, 1.0e-6]];
        let text = qplot_data(&[[0.0, 0.0, 0.5], [0.0; 3]], &squares)?;
        let zero = "    0.0000";
        let last = format!("{:10.4}", 1.0e-3 * RY_TO_CMM1);
        assert_eq!(
            text,
            format!(
                " &plot nbnd=   3, nks=   2 /\n\
                 \x20           0.000000  0.000000  0.500000\n{zero}{zero}{zero}\n\
                 \x20           0.000000  0.000000  0.000000\n{:10.4}{zero}{last}\n",
                -1.0e-3 * RY_TO_CMM1
            )
        );
        Ok(())
    }

    #[test]
    fn a_grid_requests_the_electric_field_at_the_center_of_an_insulator() -> Result<()> {
        let input = phq_readin(GRID, &[39.95])?;
        let points = QPoints {
            x_q: vec![[0.0; 3], [0.0, 0.0, 0.5]],
            lgamma_iq: vec![true, false],
        };
        for (iq, lgauss, newgrid, field, setup_pw) in [
            (0, false, false, true, false),
            (0, true, true, false, true),
            (1, false, false, false, true),
        ] {
            let (found, bands) = prepare_q(&input, &points, iq, lgauss, newgrid);
            assert_eq!((found.xq, found.lgamma), (points.x_q[iq], iq == 0));
            assert_eq!((found.epsil, found.zeu, found.zue), (field, field, field));
            assert_eq!(
                (found.fildyn, bands),
                (format!("matdyn{}", iq + 1), setup_pw)
            );
        }
        // A single q point keeps the choices of the input.
        let input = phq_readin("title\n&inputph epsil=.true. /\n0 0 0\n", &[1.0])?;
        let (found, bands) = prepare_q(&input, &points, 0, false, false);
        assert!(found.epsil && found.zeu && !found.zue && !bands);
        assert_eq!(found.fildyn, "matdyn");
        Ok(())
    }
}
