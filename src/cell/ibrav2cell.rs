//! QE 7.6 PW/tools/ibrav2cell.f90. Copyright (C) 2017 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::{
    cartesian_component, latgen,
    wrappers::{real_field, write_info, write_vectors},
};
use crate::constants::pi;
use crate::fortran::stream::{Result, prompt};
use crate::pw::read_namelists_module::{Section, records};
use std::io::{BufRead, Write};

type Basis = [[f64; 3]; 3];

fn axis_rotation(theta: f64, axis: usize) -> Basis {
    let mut r = [[0.; 3]; 3];
    let (s, c) = (theta.sin(), theta.cos());
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    r[axis][axis] = 1.;
    r[u][u] = c;
    r[u][v] = -s;
    r[v][u] = s;
    r[v][v] = c;
    r
}

pub(super) fn rotx(theta: f64) -> Basis {
    axis_rotation(theta, 0)
}
pub(super) fn roty(theta: f64) -> Basis {
    axis_rotation(theta, 1)
}
pub(super) fn rotz(theta: f64) -> Basis {
    axis_rotation(theta, 2)
}

fn matmul(left: Basis, right: Basis) -> Basis {
    right.map(|column| std::array::from_fn(|i| cartesian_component(&left, &column, i)))
}

pub(super) fn rot(alpha: f64, beta: f64, gamma: f64) -> Basis {
    matmul(matmul(rotx(alpha), roty(beta)), rotz(gamma))
}

/// Both lattice tools consume precisely one SYSTEM section.
pub(super) fn read_system(input: &mut impl BufRead) -> Result<Section> {
    let mut text = String::new();
    for line in input.lines() {
        text.push_str(&records(&line?)?);
        if text.contains('/') {
            break;
        }
    }
    Section::read(&mut text.as_str(), "system")
}

/// Use the same indexed numeric SYSTEM entries as the PW reader. The
/// original reads undefined memory if angles are missing. The optional
/// rotation defaults to zero here. The comparisons set all three angles.
pub fn ibrav2cell(input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    prompt(
        output,
        concat!(
            " This code reads a &system/ namelist from standard input\n",
            " containing only ibrav and celldm(1..6) as in INPUT_PW,\n",
            " and optionally, three angles as angle(1..3) (in degrees).\n",
            " If you specify the three angles, the cell will be rotated \n",
            " accordingly around the three cartesian axis\n"
        )
        .as_bytes(),
    )?;
    let mut fields = read_system(input)?;
    let ibrav = fields.integer("ibrav")?;
    if ibrav == 0 {
        return Err("ibrav2cell requires a defined Bravais lattice".into());
    }
    let mut celldm = fields.real_array::<6>("celldm")?;
    let angle = fields.real_array::<3>("angle")?;
    fields.end()?;
    let mut at = [[0.; 3]; 3];
    for message in latgen(ibrav, &mut celldm, &mut at)?.messages {
        write_info(output, message)?;
    }
    if angle.iter().any(|&x| x != 0.) {
        let grad_to_rad = pi / 180.;
        let [alpha, beta, gamma] = angle.map(|x| x * grad_to_rad);
        at = matmul(rot(alpha, beta, gamma), at);
    }
    writeln!(output, "Unit cell (bohr):")?;
    write_vectors(output, at, 1., 25, 15)?;
    writeln!(
        output,
        "Unit cell in units of alat (={} bohr):",
        real_field(celldm[0], 12, 6)
    )?;
    write_vectors(output, at, celldm[0], 15, 8)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn positive_angles_rotate_the_other_two_basis_columns_with_opposite_signs() {
        for (axis, r) in [rotx(pi / 2.), roty(pi / 2.), rotz(pi / 2.)]
            .into_iter()
            .enumerate()
        {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            assert_eq!(r[axis][axis], 1.);
            assert_eq!(r[u][v], -1.);
            assert_eq!(r[v][u], 1.);
        }
    }
}
