//! Classes and character tables of the 32 point groups, QE 7.6.
//! PW/src/divide_class.f90, Copyright (C) 2006-2014 Quantum ESPRESSO group.
//! PW/src/pwcom.f90, module rap_point_group, Copyright (C) 2001-2025
//! Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The tables are those of P.W. Atkins, M.S. Child and C.S.G. Phillips,
//! "Tables for group theory". The representations have several equivalent
//! names, with D, G, L and S for Delta, Gamma, Lambda and Sigma.
//!
//! Matrices are in Cartesian coordinates with Fortran columns in the outer
//! index. Operations, classes and representations have one-based numbers.
//! The double groups of divide_class_so.f90 are not included.

#![allow(
    non_upper_case_globals,
    clippy::needless_range_loop,
    reason = "Keep the original names and indices"
)]

use super::find_group::{Matrix, Result, by_code, errore, operations, tipo_sym};
use crate::cell::{cross_row, dot, matmul, transpose};
use crate::constants::pi;
use crate::fortran::{Complex64 as Z, FChar, extent};
use crate::precision::square;

const eps: f64 = 1.0e-7;

/// The point group of a set of operations, its classes and its character
/// table: the variables of the modules rap_point_group and, for the
/// operations that do not need time reversal, rap_point_group_is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RapPointGroup {
    /// The code of the point group, see group_name.
    pub code_group: i32,
    /// The number of classes of the point group.
    pub nclass: i32,
    /// The number of elements of each class.
    pub nelem: [i32; 12],
    /// elem(i,iclass): the operations of each class.
    pub elem: [[i32; 8]; 12],
    /// For each class its position in the character table.
    pub which_irr: [i32; 12],
    /// The character table char_mat(irap,iclass).
    pub char_mat: [[Z; 12]; 12],
    /// The name of each representation.
    pub name_rap: [FChar<15>; 12],
    /// I, R or I+R for infrared, Raman or infrared and Raman modes.
    pub ir_ram: [FChar<3>; 12],
    /// The name of the group.
    pub gname: FChar<11>,
    /// The name of each class.
    pub name_class: [FChar<5>; 12],
    /// elem_name(i,iclass): the name of each operation of each class.
    pub elem_name: [[FChar<55>; 8]; 12],
    pub code_group_is: i32,
    pub gname_is: FChar<11>,
}

/// The value of the reference that equals x.
fn matching(x: f64, table: &[(f64, i32)]) -> Option<i32> {
    table
        .iter()
        .find(|(reference, _)| (x - reference).abs() < eps)
        .map(|&(_, value)| value)
}

/// Divide the nrot operations smat of the point group code_group in
/// classes. elem holds the nelem operations of each of the nclass classes
/// and which_irr the position of the class in the table of set_irr_rap.
pub fn divide_class(
    code_group: i32,
    nrot: i32,
    smat: &[Matrix],
    nclass: &mut i32,
    nelem: &mut [i32; 12],
    elem: &mut [[i32; 8]; 12],
    which_irr: &mut [i32; 12],
) -> Result<()> {
    let wrong = |message| errore("divide_class", message, 1);
    let smat = operations("divide_class", nrot, smat)?;
    *nclass = 0;
    nelem.fill(0);
    let mut done = vec![false; smat.len()];
    for irot in 0..smat.len() {
        if done[irot] {
            continue;
        }
        let iclass = extent(*nclass);
        if iclass == elem.len() {
            return Err(wrong("more than 12 classes"));
        }
        *nclass += 1;
        for jrot in 0..smat.len() {
            let cmat = coniug_mat(&smat[jrot], &smat[irot]);
            for krot in 0..smat.len() {
                if !done[krot] && compare_mat(&cmat, &smat[krot]) {
                    let ielem = extent(nelem[iclass]);
                    if ielem == elem[iclass].len() {
                        return Err(wrong("more than 8 elements in a class"));
                    }
                    nelem[iclass] += 1;
                    elem[iclass][ielem] = krot as i32 + 1;
                    done[krot] = true;
                }
            }
        }
        if nelem[iclass] == 0 {
            return Err(wrong("the operations are not a group"));
        }
    }
    // The first operation of each class decides its position.
    let nclass = extent(*nclass);
    let first: Vec<&Matrix> = (0..nclass)
        .map(|iclass| &smat[extent(elem[iclass][0]) - 1])
        .collect();
    let &(expected, message) =
        by_code(&CLASSES, code_group).ok_or(wrong("code_group not correct"))?;
    if nclass != expected {
        return Err(wrong(message));
    }
    // Zero marks a class without a position.
    which_irr.fill(0);
    which_irr[0] = 1;
    // The direction of the two-fold axes and of the normals of the mirrors,
    // with their class, for the groups that order them together.
    let mut axes = Vec::new();
    let mut mirrors = Vec::new();
    if matches!(code_group, 8 | 12 | 20) {
        for iclass in 1..nclass {
            match tipo_sym(first[iclass])? {
                4 => axes.push((which_c2(&versor(first[iclass])?)?, iclass)),
                5 => mirrors.push((which_c2(&mirror_axis(first[iclass])?)?, iclass)),
                2 if code_group == 20 => which_irr[iclass] = 5,
                _ if code_group == 20 => return Err(wrong("D_2h operation not recognized")),
                _ => {}
            }
        }
    }
    match code_group {
        // D_2, D_2h
        8 | 20 => {
            let &[(iax, aclass), (ibx, bclass), (icx, cclass)] = &axes[..] else {
                return Err(wrong("D_2h too many C_2 axis"));
            };
            let ind2 = is_d2(iax, ibx, icx)?;
            which_irr[aclass] = ind2[0] + 1;
            which_irr[bclass] = ind2[1] + 1;
            which_irr[cclass] = ind2[2] + 1;
            if mirrors.len() > 3 {
                return Err(wrong("D_2h too many mirrors"));
            }
            // A mirror comes four positions after the axis along its normal.
            for &(imx, mclass) in &mirrors {
                for &(iax, aclass) in &axes {
                    if imx == iax {
                        which_irr[mclass] = which_irr[aclass] + 4;
                    }
                }
            }
        }
        // C_2v
        12 => {
            let (&[(iax, aclass)], &[(ibx, bclass), (icx, cclass)]) = (&axes[..], &mirrors[..])
            else {
                return Err(wrong("problem with C_2v"));
            };
            which_irr[aclass] = 2;
            if is_c2v(iax, ibx, icx) {
                which_irr[bclass] = 3;
                which_irr[cclass] = 4;
            } else if is_c2v(iax, icx, ibx) {
                which_irr[bclass] = 4;
                which_irr[cclass] = 3;
            } else {
                return Err(wrong("problem with C_2v"));
            }
        }
        _ => {
            // The coordinate axis of the rotations of 90 degrees.
            let mut axis = 0;
            if matches!(code_group, 10 | 22) {
                for iclass in 1..nclass {
                    if tipo_sym(first[iclass])? == 3 {
                        let ax = versor(first[iclass])?;
                        axis = 0;
                        for ipol in 1..=3 {
                            if is_axis(&ax, ipol)? {
                                axis = ipol;
                            }
                        }
                        if axis == 0 {
                            return Err(wrong(if code_group == 10 {
                                "unknown D_4 axis "
                            } else {
                                "unknown D_4h axis "
                            }));
                        }
                    }
                }
            }
            for iclass in 1..nclass {
                which_irr[iclass] = position(code_group, axis, nelem[iclass], first[iclass])?;
            }
        }
    }
    if which_irr[..nclass].contains(&0) {
        return Err(wrong("class without a position"));
    }
    Ok(())
}

/// The number of classes of each point group and the message for another
/// number.
const CLASSES: [(usize, &str); 32] = [
    (1, "Wrong classes for C_1"),
    (2, "Wrong classes for C_i, C_s or C_2"),
    (2, "Wrong classes for C_i, C_s or C_2"),
    (2, "Wrong classes for C_i, C_s or C_2"),
    (3, "Wrong classes for C_3"),
    (4, "Wrong classes for C_4"),
    (6, "Wrong classes for C_6"),
    (4, "Wrong classes for D_2"),
    (3, "Wrong classes for D_3"),
    (5, "Wrong classes for D_4"),
    (6, "Wrong classes for D_6"),
    (4, "Wrong classes for C_2v"),
    (3, "Wrong classes for C_3v"),
    (5, "Wrong classes for C_4v"),
    (6, "Wrong classes for C_6v"),
    (4, "Wrong classes for C_2h"),
    (6, "Wrong classes for C_3h"),
    (8, "Wrong classes for C_4h"),
    (12, "Wrong classes for C_6h"),
    (8, "Wrong classes for D_2h"),
    (6, "Wrong classes for D_3h"),
    (10, "Wrong classes for D_4h"),
    (12, "Wrong classes for D_6h"),
    (5, "Wrong classes for D_2d"),
    (6, "Wrong classes for D_3d"),
    (4, "Wrong classes for S_4"),
    (6, "Wrong classes for S_6"),
    (4, "Wrong classes for T"),
    (8, "Wrong classes for T_h"),
    (5, "Wrong classes for T_d"),
    (5, "Wrong classes for O"),
    (10, "Wrong classes for O_h"),
];

/// The position in the character table of the class of smat, which has
/// nelem elements, for the groups that place one class at a time. axis is
/// the four-fold axis of D_4 and D_4h. The result is 0 where the original
/// leaves the position undefined.
fn position(code_group: i32, axis: i32, nelem: i32, smat: &Matrix) -> Result<i32> {
    let wrong = |message| errore("divide_class", message, 1);
    let either = |condition: bool, yes: i32, no: i32| if condition { yes } else { no };
    // The position for the angle of a proper or of an improper rotation.
    let proper =
        |table: &[(f64, i32)]| -> Result<Option<i32>> { Ok(matching(angle_rot(smat)?, table)) };
    let improper =
        |table: &[(f64, i32)]| -> Result<Option<i32>> { Ok(matching(angle_rot_s(smat)?, table)) };
    // Tetragonal directions: the four-fold axis, another coordinate axis or
    // a diagonal.
    let tetragonal = |ax: [f64; 3], [main, side, diagonal]: [i32; 3]| -> Result<i32> {
        if is_axis(&ax, axis)? {
            return Ok(main);
        }
        for ipol in 1..=3 {
            if is_axis(&ax, ipol)? {
                return Ok(side);
            }
        }
        Ok(diagonal)
    };
    // Hexagonal directions in the plane: x or y and their images.
    let hexagonal = |ax: [f64; 3], along_x: i32, along_y: i32, message| -> Result<i32> {
        match which_c2(&ax)? {
            1 | 10 | 11 => Ok(along_x),
            2 | 12 | 13 => Ok(along_y),
            _ => Err(wrong(message)),
        }
    };
    let which_irr = match (code_group, tipo_sym(smat)?) {
        // C_i, C_s, C_2
        (2..=4, _) => 2,
        // C_3
        (5, _) => proper(&[(120.0, 2)])?.unwrap_or(3),
        // C_4
        (6, 4) => 3,
        (6, 3) => proper(&[(90.0, 2), (270.0, 4)])?.ok_or(wrong("wrong angle"))?,
        // C_6
        (7, 4) => 4,
        (7, 3) => {
            proper(&[(60.0, 2), (120.0, 3), (240.0, 5), (300.0, 6)])?.ok_or(wrong("wrong angle"))?
        }
        // D_3
        (9, 4) => 3,
        (9, 3) => 2,
        // D_4. The original computes the other two axes after the loop that
        // finds the four-fold axis, so they are always y and z. The order of
        // the operations in symm_base puts one of these two first.
        (10, 3) => 2,
        (10, 4) => {
            let ax = versor(smat)?;
            if is_axis(&ax, axis)? {
                3
            } else {
                either(is_axis(&ax, 2)? || is_axis(&ax, 3)?, 4, 5)
            }
        }
        // D_6
        (11, 3) => proper(&[(60.0, 2), (300.0, 2)])?.unwrap_or(3),
        (11, 4) => {
            let ax = versor(smat)?;
            if is_axis(&ax, 3)? {
                4
            } else {
                hexagonal(ax, 5, 6, "D_6 C_2 axis not recognized")?
            }
        }
        // C_3v
        (13, 3) => 2,
        (13, 5) => 3,
        // C_4v
        (14, 3) => 2,
        (14, 4) => 3,
        (14, 5) => either(which_c2(&mirror_axis(smat)?)? < 4, 4, 5),
        // C_6v
        (15, 3) => proper(&[(60.0, 2), (300.0, 2)])?.unwrap_or(3),
        (15, 4) => 4,
        (15, 5) => hexagonal(mirror_axis(smat)?, 5, 6, "C_6v mirror not recognized")?,
        // C_2h
        (16, 4) => 2,
        (16, 2) => 3,
        (16, 5) => 4,
        // C_3h
        (17, 3) => proper(&[(120.0, 2)])?.unwrap_or(3),
        (17, 5) => 4,
        (17, 6) => improper(&[(120.0, 5)])?.unwrap_or(6),
        // C_4h
        (18, 3) => either(angle_rot(smat)? - 90.0 < eps, 2, 4),
        (18, 4) => 3,
        (18, 2) => 5,
        (18, 5) => 7,
        (18, 6) => improper(&[(90.0, 8)])?.unwrap_or(6),
        // C_6h
        (19, 3) => proper(&[(60.0, 2), (120.0, 3), (240.0, 5), (300.0, 6)])?.unwrap_or(0),
        (19, 4) => 4,
        (19, 2) => 7,
        (19, 5) => 10,
        (19, 6) => improper(&[(60.0, 11), (120.0, 12), (240.0, 8), (300.0, 9)])?.unwrap_or(0),
        // D_3h
        (21, 3) => 2,
        (21, 4) => 3,
        (21, 5) => either(nelem > 1, 6, 4),
        (21, 6) => 5,
        // D_4h
        (22, 3) => 2,
        (22, 4) => tetragonal(versor(smat)?, [3, 4, 5])?,
        (22, 2) => 6,
        (22, 5) => tetragonal(mirror_axis(smat)?, [8, 9, 10])?,
        (22, 6) => 7,
        // D_6h
        (23, 3) => proper(&[(60.0, 2), (300.0, 2)])?.unwrap_or(3),
        (23, 4) if nelem == 1 => 4,
        (23, 4) => hexagonal(versor(smat)?, 5, 6, "Problem with C_2 of D_6h")?,
        (23, 2) => 7,
        (23, 5) if nelem == 1 => 10,
        (23, 5) => hexagonal(mirror_axis(smat)?, 11, 12, "Problem with mirror of D_6h")?,
        (23, 6) => improper(&[(60.0, 9), (300.0, 9)])?.unwrap_or(8),
        // D_2d
        (24, 6) => 2,
        (24, 4) => either(nelem == 1, 3, 4),
        (24, 5) => 5,
        // D_3d
        (25, 3) => 2,
        (25, 4) => 3,
        (25, 2) => 4,
        (25, 6) => 5,
        (25, 5) => 6,
        // S_4
        (26, 4) => 3,
        (26, 6) => improper(&[(90.0, 4)])?.unwrap_or(2),
        // S_6
        (27, 3) => proper(&[(120.0, 2)])?.unwrap_or(3),
        (27, 2) => 4,
        (27, 6) => improper(&[(60.0, 6)])?.unwrap_or(5),
        // T
        (28, _) => proper(&[(120.0, 3), (240.0, 4), (180.0, 2)])?.ok_or(wrong("wrong angle"))?,
        // T_h
        (29, 3) => proper(&[(120.0, 3)])?.unwrap_or(4),
        (29, 4) => 2,
        (29, 2) => 5,
        (29, 6) => improper(&[(60.0, 8)])?.unwrap_or(7),
        (29, 5) => 6,
        // T_d
        (30, 3) => 2,
        (30, 4) => 3,
        (30, 6) => 4,
        (30, 5) => 5,
        // O, O_h
        (31 | 32, 4) => either(nelem == 3, 3, 5),
        (31 | 32, 3) => either(nelem == 8, 2, 4),
        (32, 2) => 6,
        (32, 5) => either(nelem == 6, 10, 8),
        (32, 6) => either(nelem == 8, 7, 9),
        (6 | 7 | 9..=11 | 16 | 17, _) => return Err(wrong("wrong sym_type")),
        (13 | 18 | 19 | 24..=27 | 29..=31, _) => return Err(wrong("wrong operation")),
        (32, _) => return Err(errore("divide_class_so", "wrong operation", 1)),
        _ => 0,
    };
    Ok(which_irr)
}

/// A (B A^T).
pub fn coniug_mat(a: &Matrix, b: &Matrix) -> Matrix {
    matmul(*a, matmul(*b, transpose(*a)))
}

/// Whether two matrices coincide.
pub fn compare_mat(a: &Matrix, b: &Matrix) -> bool {
    let difference = a
        .iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(a, b)| a - b);
    let maxval = difference.clone().fold(f64::NEG_INFINITY, f64::max);
    let minval = difference.fold(f64::INFINITY, f64::min);
    maxval.abs() < eps && minval.abs() < eps
}

/// Whether ax is along x (iflag = 1), y (iflag = 2) or z (iflag = 3).
pub fn is_axis(ax: &[f64; 3], iflag: i32) -> Result<bool> {
    let (i, j) = match iflag {
        1 => (1, 2),
        2 => (0, 2),
        3 => (0, 1),
        _ => return Err(errore("is_axis", "iflag not allowed", 1)),
    };
    Ok(ax[i].abs() < eps && ax[j].abs() < eps)
}

/// The antisymmetric part of a rotation, along its axis.
fn antisymmetric(smat: &Matrix) -> [f64; 3] {
    let s = |i: usize, j: usize| smat[j - 1][i - 1];
    [-s(2, 3) + s(3, 2), -s(3, 1) + s(1, 3), -s(1, 2) + s(2, 1)]
}

/// The direction of a1 for which the first component that is not zero, in
/// this order of the components, is positive.
fn oriented(a1: [f64; 3], order: [usize; 3]) -> [f64; 3] {
    let [i, j, k] = order.map(|ipol| a1[ipol]);
    if i < -eps || (i.abs() < eps && j < -eps) || (i.abs() < eps && j.abs() < eps && k < -eps) {
        a1.map(|x| -x)
    } else {
        a1
    }
}

/// The versor of the axis of a rotation, in the hemisphere z >= 0. In the
/// xy plane it has x > 0, and it is the positive y axis for z = x = 0.
pub fn versor(smat: &Matrix) -> Result<[f64; 3]> {
    let ts = tipo_sym(smat)?;
    if !matches!(ts, 3 | 4 | 6) {
        return Err(errore("versor", "called in the wrong case", 1));
    }
    let a1 = if ts == 4 {
        // First the case where the axis is parallel to a coordinate axis.
        let mut ax = [0.0; 3];
        for ipol in 0..3 {
            if (smat[ipol][ipol] - 1.0).abs() < eps {
                ax[ipol] = 1.0;
            }
        }
        if dot(ax, ax).sqrt().abs() > eps {
            return Ok(ax);
        }
        // Then the general case.
        let mut a1: [f64; 3] =
            std::array::from_fn(|ipol| ((smat[ipol][ipol] + 1.0).abs() / 2.0).sqrt());
        for ipol in 0..3 {
            for jpol in ipol + 1..3 {
                if (a1[ipol] * a1[jpol]).abs() > eps {
                    a1[ipol] = 0.5 * smat[jpol][ipol] / a1[jpol];
                }
            }
        }
        a1
    } else {
        antisymmetric(smat)
    };
    let a1 = oriented(a1, [2, 0, 1]);
    let norm = dot(a1, a1).sqrt();
    if norm < eps {
        return Err(errore("versor", "problem with the matrix", 1));
    }
    Ok(a1.map(|x| x / norm))
}

fn opposite(smat: &Matrix) -> Matrix {
    smat.map(|column| column.map(|x| -x))
}

/// The normal of the plane of a mirror symmetry.
pub fn mirror_axis(smat: &Matrix) -> Result<[f64; 3]> {
    versor(&opposite(smat))
}

/// The angle of a rotation in degrees.
pub fn angle_rot(smat: &Matrix) -> Result<f64> {
    if tipo_sym(smat)? == 4 {
        return Ok(180.0);
    }
    let wrong_matrix = errore("angle_rot", "problem with the matrix", 1);
    let a1 = antisymmetric(smat);
    let mut sint = 0.5 * dot(a1, a1).sqrt();
    if sint < eps {
        return Err(wrong_matrix);
    }
    if sint.abs() > 1.0 + eps {
        return Err(errore("angle_rot", "problem with sint", 1));
    }
    // Small rounding errors that make |sint| > 1 would produce NaN below.
    if sint.abs() > 1.0 {
        sint = 1.0_f64.copysign(sint);
    }
    // The first component of the axis that is not zero is positive in the
    // order z, y, x.
    let ax = oriented(a1, [2, 1, 0]);
    if let Some(ipol) = (0..3).find(|&ipol| a1[ipol].abs() > eps) {
        sint = sint.copysign(a1[ipol] / ax[ipol]);
    }
    // Compute the cos of the angle.
    let ax = a1.map(|x| x / (2.0 * sint));
    let Some(ipol) = (0..3).find(|&ipol| (square(ax[ipol]) - 1.0).abs() > eps) else {
        return Err(wrong_matrix);
    };
    let cost = (smat[ipol][ipol] - square(ax[ipol])) / (1.0 - square(ax[ipol]));
    if (square(sint) + square(cost) - 1.0).abs() > eps {
        return Err(wrong_matrix);
    }
    let angle_rot1 = sint.asin() * 180.0 / pi;
    Ok(if cost < 0.0 {
        -angle_rot1 + 180.0
    } else if angle_rot1 < 0.0 {
        360.0 + angle_rot1
    } else {
        angle_rot1
    })
}

/// The angle of an improper rotation in degrees.
pub fn angle_rot_s(smat: &Matrix) -> Result<f64> {
    Ok((angle_rot(&opposite(smat))? + 180.0) % 360.0)
}

/// Set the character table of the point group code_group: its nclass_ref
/// classes and representations with their names, the characters
/// char_mat(irap,iclass) and the infrared (I) and Raman (R) activity ir_ram
/// of the modes of each representation.
pub fn set_irr_rap(
    code_group: i32,
    nclass_ref: &mut i32,
    char_mat: &mut [[Z; 12]; 12],
    name_rap: &mut [FChar<15>; 12],
    name_class: &mut [FChar<5>; 12],
    ir_ram: &mut [FChar<3>; 12],
) -> Result<()> {
    let table =
        by_code(&TABLES, code_group).ok_or(errore("set_irr_rap", "code number not allowed", 1))?;
    *char_mat = [[Z { re: 1.0, im: 0.0 }; 12]; 12];
    name_class[0] = "E   ".into();
    *ir_ram = [FChar::blank(); 12];
    *nclass_ref = table.name_rap.len() as i32;
    for (name, &class) in name_class[1..].iter_mut().zip(table.name_class) {
        *name = class.into();
    }
    for (irap, &(name, activity)) in table.name_rap.iter().enumerate() {
        name_rap[irap] = name.into();
        ir_ram[irap] = activity.into();
        for iclass in 0..table.name_rap.len() {
            char_mat[iclass][irap] = table.char_mat.entry(irap, iclass);
        }
    }
    Ok(())
}

/// One branch of set_irr_rap: the classes after the identity, the
/// representations with their infrared and Raman activity, and the
/// characters.
struct CharacterTable {
    name_class: &'static [&'static str],
    name_rap: &'static [(&'static str, &'static str)],
    char_mat: Characters,
}

/// One row per representation and one column per class, with s for sqr3d2.
/// The real part and the imaginary part are separate when some
/// representations are complex.
#[derive(Clone, Copy)]
enum Characters {
    Real(&'static [&'static str]),
    Complex(&'static [&'static str], &'static [&'static str]),
}

impl Characters {
    fn entry(self, irap: usize, iclass: usize) -> Z {
        let number = |table: &[&str]| match table[irap].split_whitespace().nth(iclass) {
            Some("s") => sqr3d2,
            Some("-s") => -sqr3d2,
            text => text
                .and_then(|text| text.parse().ok())
                .expect("a row has one number per class"),
        };
        match self {
            Self::Real(re) => Z::from_real(number(re)),
            Self::Complex(re, im) => Z {
                re: number(re),
                im: number(im),
            },
        }
    }
}

/// SQRT(3.d0)*0.5d0
const sqr3d2: f64 = 0.8660254037844386;

/// C_1.
const C_1: Characters = Characters::Real(&["1"]);

/// C_i, C_s and C_2.
const C_2: Characters = Characters::Real(&["1  1", "1 -1"]);

/// C_3.
const C_3: Characters = Characters::Complex(
    &["1    1    1", "1 -0.5 -0.5", "1 -0.5 -0.5"],
    &["0  0  0", "0  s -s", "0 -s  s"],
);

/// C_4 and S_4.
const C_4: Characters = Characters::Complex(
    &["1  1  1  1", "1 -1  1 -1", "1  0 -1  0", "1  0 -1  0"],
    &["0  0 0  0", "0  0 0  0", "0  1 0 -1", "0 -1 0  1"],
);

/// C_6.
const C_6: Characters = Characters::Complex(
    &[
        "1    1    1  1    1    1",
        "1   -1    1 -1    1   -1",
        "1  0.5 -0.5 -1 -0.5  0.5",
        "1  0.5 -0.5 -1 -0.5  0.5",
        "1 -0.5 -0.5  1 -0.5 -0.5",
        "1 -0.5 -0.5  1 -0.5 -0.5",
    ],
    &[
        "0  0  0 0  0  0",
        "0  0  0 0  0  0",
        "0  s  s 0 -s -s",
        "0 -s -s 0  s  s",
        "0  s -s 0  s -s",
        "0 -s  s 0 -s  s",
    ],
);

/// D_2 and C_2v.
const D_2: Characters = Characters::Real(&["1  1  1  1", "1  1 -1 -1", "1 -1  1 -1", "1 -1 -1  1"]);

/// D_3 and C_3v.
const D_3: Characters = Characters::Real(&["1  1  1", "1  1 -1", "2 -1  0"]);

/// D_4, C_4v and D_2d.
const D_4: Characters = Characters::Real(&[
    "1  1  1  1  1",
    "1  1  1 -1 -1",
    "1 -1  1  1 -1",
    "1 -1  1 -1  1",
    "2  0 -2  0  0",
]);

/// D_6 and C_6v.
const D_6: Characters = Characters::Real(&[
    "1  1  1  1  1  1",
    "1  1  1  1 -1 -1",
    "1 -1  1 -1  1 -1",
    "1 -1  1 -1 -1  1",
    "2  1 -1 -2  0  0",
    "2 -1 -1  2  0  0",
]);

/// C_2h.
const C_2h: Characters =
    Characters::Real(&["1  1  1  1", "1 -1  1 -1", "1  1 -1 -1", "1 -1 -1  1"]);

/// C_3h and S_6.
const C_3h: Characters = Characters::Complex(
    &[
        "1    1    1  1    1    1",
        "1 -0.5 -0.5  1 -0.5 -0.5",
        "1 -0.5 -0.5  1 -0.5 -0.5",
        "1    1    1 -1   -1   -1",
        "1 -0.5 -0.5 -1  0.5  0.5",
        "1 -0.5 -0.5 -1  0.5  0.5",
    ],
    &[
        "0  0  0 0  0  0",
        "0  s -s 0  s -s",
        "0 -s  s 0 -s  s",
        "0  0  0 0  0  0",
        "0  s -s 0 -s  s",
        "0 -s  s 0  s -s",
    ],
);

/// C_4h.
const C_4h: Characters = Characters::Complex(
    &[
        "1  1  1  1  1  1  1  1",
        "1 -1  1 -1  1 -1  1 -1",
        "1  0 -1  0  1  0 -1  0",
        "1  0 -1  0  1  0 -1  0",
        "1  1  1  1 -1 -1 -1 -1",
        "1 -1  1 -1 -1  1 -1  1",
        "1  0 -1  0 -1  0  1  0",
        "1  0 -1  0 -1  0  1  0",
    ],
    &[
        "0  0 0  0 0  0 0  0",
        "0  0 0  0 0  0 0  0",
        "0  1 0 -1 0  1 0 -1",
        "0 -1 0  1 0 -1 0  1",
        "0  0 0  0 0  0 0  0",
        "0  0 0  0 0  0 0  0",
        "0  1 0 -1 0 -1 0  1",
        "0 -1 0  1 0  1 0 -1",
    ],
);

/// C_6h.
const C_6h: Characters = Characters::Complex(
    &[
        "1    1    1  1    1    1  1    1    1  1    1    1",
        "1   -1    1 -1    1   -1  1   -1    1 -1    1   -1",
        "1  0.5 -0.5 -1 -0.5  0.5  1  0.5 -0.5 -1 -0.5  0.5",
        "1  0.5 -0.5 -1 -0.5  0.5  1  0.5 -0.5 -1 -0.5  0.5",
        "1 -0.5 -0.5  1 -0.5 -0.5  1 -0.5 -0.5  1 -0.5 -0.5",
        "1 -0.5 -0.5  1 -0.5 -0.5  1 -0.5 -0.5  1 -0.5 -0.5",
        "1    1    1  1    1    1 -1   -1   -1 -1   -1   -1",
        "1   -1    1 -1    1   -1 -1    1   -1  1   -1    1",
        "1  0.5 -0.5 -1 -0.5  0.5 -1 -0.5  0.5  1  0.5 -0.5",
        "1  0.5 -0.5 -1 -0.5  0.5 -1 -0.5  0.5  1  0.5 -0.5",
        "1 -0.5 -0.5  1 -0.5 -0.5 -1  0.5  0.5 -1  0.5  0.5",
        "1 -0.5 -0.5  1 -0.5 -0.5 -1  0.5  0.5 -1  0.5  0.5",
    ],
    &[
        "0  0  0 0  0  0 0  0  0 0  0  0",
        "0  0  0 0  0  0 0  0  0 0  0  0",
        "0  s  s 0 -s -s 0  s  s 0 -s -s",
        "0 -s -s 0  s  s 0 -s -s 0  s  s",
        "0  s -s 0  s -s 0  s -s 0  s -s",
        "0 -s  s 0 -s  s 0 -s  s 0 -s  s",
        "0  0  0 0  0  0 0  0  0 0  0  0",
        "0  0  0 0  0  0 0  0  0 0  0  0",
        "0  s  s 0 -s -s 0 -s -s 0  s  s",
        "0 -s -s 0  s  s 0  s  s 0 -s -s",
        "0  s -s 0  s -s 0 -s  s 0 -s  s",
        "0 -s  s 0 -s  s 0  s -s 0  s -s",
    ],
);

/// D_2h.
const D_2h: Characters = Characters::Real(&[
    "1  1  1  1  1  1  1  1",
    "1  1 -1 -1  1  1 -1 -1",
    "1 -1  1 -1  1 -1  1 -1",
    "1 -1 -1  1  1 -1 -1  1",
    "1  1  1  1 -1 -1 -1 -1",
    "1  1 -1 -1 -1 -1  1  1",
    "1 -1  1 -1 -1  1 -1  1",
    "1 -1 -1  1 -1  1  1 -1",
]);

/// D_3h and D_3d.
const D_3h: Characters = Characters::Real(&[
    "1  1  1  1  1  1",
    "1  1 -1  1  1 -1",
    "2 -1  0  2 -1  0",
    "1  1  1 -1 -1 -1",
    "1  1 -1 -1 -1  1",
    "2 -1  0 -2  1  0",
]);

/// D_4h.
const D_4h: Characters = Characters::Real(&[
    "1  1  1  1  1  1  1  1  1  1",
    "1  1  1 -1 -1  1  1  1 -1 -1",
    "1 -1  1  1 -1  1 -1  1  1 -1",
    "1 -1  1 -1  1  1 -1  1 -1  1",
    "2  0 -2  0  0  2  0 -2  0  0",
    "1  1  1  1  1 -1 -1 -1 -1 -1",
    "1  1  1 -1 -1 -1 -1 -1  1  1",
    "1 -1  1  1 -1 -1  1 -1 -1  1",
    "1 -1  1 -1  1 -1  1 -1  1 -1",
    "2  0 -2  0  0 -2  0  2  0  0",
]);

/// D_6h.
const D_6h: Characters = Characters::Real(&[
    "1  1  1  1  1  1  1  1  1  1  1  1",
    "1  1  1  1 -1 -1  1  1  1  1 -1 -1",
    "1 -1  1 -1  1 -1  1 -1  1 -1  1 -1",
    "1 -1  1 -1 -1  1  1 -1  1 -1 -1  1",
    "2  1 -1 -2  0  0  2  1 -1 -2  0  0",
    "2 -1 -1  2  0  0  2 -1 -1  2  0  0",
    "1  1  1  1  1  1 -1 -1 -1 -1 -1 -1",
    "1  1  1  1 -1 -1 -1 -1 -1 -1  1  1",
    "1 -1  1 -1  1 -1 -1  1 -1  1 -1  1",
    "1 -1  1 -1 -1  1 -1  1 -1  1  1 -1",
    "2  1 -1 -2  0  0 -2 -1  1  2  0  0",
    "2 -1 -1  2  0  0 -2  1  1 -2  0  0",
]);

/// T.
const T: Characters = Characters::Complex(
    &[
        "1  1    1    1",
        "1  1 -0.5 -0.5",
        "1  1 -0.5 -0.5",
        "3 -1    0    0",
    ],
    &["0 0  0  0", "0 0  s -s", "0 0 -s  s", "0 0  0  0"],
);

/// T_h.
const T_h: Characters = Characters::Complex(
    &[
        "1  1    1    1  1  1    1    1",
        "1  1 -0.5 -0.5  1  1 -0.5 -0.5",
        "1  1 -0.5 -0.5  1  1 -0.5 -0.5",
        "3 -1    0    0  3 -1    0    0",
        "1  1    1    1 -1 -1   -1   -1",
        "1  1 -0.5 -0.5 -1 -1  0.5  0.5",
        "1  1 -0.5 -0.5 -1 -1  0.5  0.5",
        "3 -1    0    0 -3  1    0    0",
    ],
    &[
        "0 0  0  0 0 0  0  0",
        "0 0  s -s 0 0  s -s",
        "0 0 -s  s 0 0 -s  s",
        "0 0  0  0 0 0  0  0",
        "0 0  0  0 0 0  0  0",
        "0 0  s -s 0 0 -s  s",
        "0 0 -s  s 0 0  s -s",
        "0 0  0  0 0 0  0  0",
    ],
);

/// T_d and O.
const T_d: Characters = Characters::Real(&[
    "1  1  1  1  1",
    "1  1  1 -1 -1",
    "2 -1  2  0  0",
    "3  0 -1  1 -1",
    "3  0 -1 -1  1",
]);

/// O_h.
const O_h: Characters = Characters::Real(&[
    "1  1  1  1  1  1  1  1  1  1",
    "1  1  1 -1 -1  1  1  1 -1 -1",
    "2 -1  2  0  0  2 -1  2  0  0",
    "3  0 -1  1 -1  3  0 -1  1 -1",
    "3  0 -1 -1  1  3  0 -1 -1  1",
    "1  1  1  1  1 -1 -1 -1 -1 -1",
    "1  1  1 -1 -1 -1 -1 -1  1  1",
    "2 -1  2  0  0 -2  1 -2  0  0",
    "3  0 -1  1 -1 -3  0  1 -1  1",
    "3  0 -1 -1  1 -3  0  1  1 -1",
]);

/// The branches of set_irr_rap in the order of the group codes.
static TABLES: [CharacterTable; 32] = [
    // C_1
    CharacterTable {
        name_class: &[],
        name_rap: &[("A    ", "I+R")],
        char_mat: C_1,
    },
    // C_i
    CharacterTable {
        name_class: &["i    "],
        name_rap: &[("A_g ", "R"), ("A_u ", "I")],
        char_mat: C_2,
    },
    // C_s
    CharacterTable {
        name_class: &["s    "],
        name_rap: &[("A'  ", "I+R"), ("A'' ", "I+R")],
        char_mat: C_2,
    },
    // C_2
    CharacterTable {
        name_class: &["C2   "],
        name_rap: &[("A   ", "I+R"), ("B   ", "I+R")],
        char_mat: C_2,
    },
    // C_3
    CharacterTable {
        name_class: &["C3   ", "C3^2 "],
        name_rap: &[("A   ", "I+R"), ("E   ", "I+R"), ("E*  ", "I+R")],
        char_mat: C_3,
    },
    // C_4
    CharacterTable {
        name_class: &["C4   ", "C2   ", "C4^3 "],
        name_rap: &[
            ("A   ", "I+R"),
            ("B   ", "R"),
            ("E   ", "I+R"),
            ("E*  ", "I+R"),
        ],
        char_mat: C_4,
    },
    // C_6
    CharacterTable {
        name_class: &["C6   ", "C3   ", "C2   ", "C3^2 ", "C6^5 "],
        name_rap: &[
            ("A   ", "I+R"),
            ("B   ", ""),
            ("E_1 ", "I+R"),
            ("E_1*", "I+R"),
            ("E_2 ", "R"),
            ("E_2*", "R"),
        ],
        char_mat: C_6,
    },
    // D_2
    CharacterTable {
        name_class: &["C2   ", "C2'  ", "C2'' "],
        name_rap: &[
            ("A   ", "R"),
            ("B_1 ", "I+R"),
            ("B_2 ", "I+R"),
            ("B_3 ", "I+R"),
        ],
        char_mat: D_2,
    },
    // D_3
    CharacterTable {
        name_class: &["2C3  ", "3C2' "],
        name_rap: &[("A_1 ", "R"), ("A_2 ", "I"), ("E   ", "I+R")],
        char_mat: D_3,
    },
    // D_4
    CharacterTable {
        name_class: &["2C4  ", "C2   ", "2C2' ", "2C2''"],
        name_rap: &[
            ("A_1 ", "R"),
            ("A_2 ", "I"),
            ("B_1 ", "R"),
            ("B_2 ", "R"),
            ("E   ", "I+R"),
        ],
        char_mat: D_4,
    },
    // D_6
    CharacterTable {
        name_class: &["2C6  ", "2C3  ", "C2   ", "3C2' ", "3C2''"],
        name_rap: &[
            ("A_1 ", "R"),
            ("A_2 ", "I"),
            ("B_1 ", ""),
            ("B_2 ", ""),
            ("E_1 ", "I+R"),
            ("E_2 ", "R"),
        ],
        char_mat: D_6,
    },
    // C_2v
    CharacterTable {
        name_class: &["C2   ", "s_v  ", "s_v' "],
        name_rap: &[
            ("A_1  D_1  S_1", "I+R"),
            ("A_2  D_2  S_2", "R"),
            ("B_1  D_3  S_3", "I+R"),
            ("B_2  D_4  S_4", "I+R"),
        ],
        char_mat: D_2,
    },
    // C_3v
    CharacterTable {
        name_class: &["2C3  ", "3s_v "],
        name_rap: &[("A_1  L_1", "I+R"), ("A_2  L_2", ""), ("E    L_3", "I+R")],
        char_mat: D_3,
    },
    // C_4v
    CharacterTable {
        name_class: &["2C4  ", "C2   ", "2s_v ", "2s_d "],
        name_rap: &[
            ("A_1  G_1 D_1", "I+R"),
            ("A_2  G_2 D_1'", ""),
            ("B_1  G_3 D_2", "R"),
            ("B_2  G_4 D_2'", "R"),
            ("E    G_5 D_5", "I+R"),
        ],
        char_mat: D_4,
    },
    // C_6v
    CharacterTable {
        name_class: &["2C6  ", "2C3  ", "C2   ", "3s_v ", "3s_d "],
        name_rap: &[
            ("A_1 ", "I+R"),
            ("A_2 ", ""),
            ("B_1 ", ""),
            ("B_2 ", ""),
            ("E_1 ", "I+R"),
            ("E_2 ", "R"),
        ],
        char_mat: D_6,
    },
    // C_2h
    CharacterTable {
        name_class: &["C2   ", "i    ", "s_h  "],
        name_rap: &[("A_g ", "R"), ("B_g ", "R"), ("A_u ", "I"), ("B_u ", "I")],
        char_mat: C_2h,
    },
    // C_3h
    CharacterTable {
        name_class: &["C3   ", "C3^2 ", "s_h  ", "S3   ", "S3^5 "],
        name_rap: &[
            ("A'  ", "R"),
            ("E'  ", "I+R"),
            ("E'* ", "I+R"),
            ("A'' ", "I"),
            ("E'' ", "R"),
            ("E''*", "R"),
        ],
        char_mat: C_3h,
    },
    // C_4h
    CharacterTable {
        name_class: &[
            "C4   ", "C2   ", "C4^3 ", "i    ", "S4^3 ", "s_h  ", "S4   ",
        ],
        name_rap: &[
            ("A_g ", "R"),
            ("B_g ", "R"),
            ("E_g ", "R"),
            ("E_g*", "R"),
            ("A_u ", "I"),
            ("B_u ", ""),
            ("E_u ", "I"),
            ("E_u*", "I"),
        ],
        char_mat: C_4h,
    },
    // C_6h
    CharacterTable {
        name_class: &[
            "C6   ", "C3   ", "C2   ", "C3^2 ", "C6^5 ", "i    ", "S3^5 ", "S6^5 ", "s_h ", "S6  ",
            "S3  ",
        ],
        name_rap: &[
            ("A_g ", "R"),
            ("B_g ", ""),
            ("E_1g", "R"),
            ("E1g*", "R"),
            ("E_2g", "R"),
            ("E2g*", "R"),
            ("A_u ", "I"),
            ("B_u ", ""),
            ("E_1u", "I"),
            ("E1u*", "I"),
            ("E_2u", ""),
            ("E2u*", ""),
        ],
        char_mat: C_6h,
    },
    // D_2h
    CharacterTable {
        name_class: &[
            "C2   ", "C2'  ", "C2'' ", "i    ", "s_v  ", "s_v' ", "s_v''",
        ],
        name_rap: &[
            ("A_g ", "R"),
            ("B_1g", "R"),
            ("B_2g", "R"),
            ("B_3g", "R"),
            ("A_u ", ""),
            ("B_1u", "I"),
            ("B_2u", "I"),
            ("B_3u", "I"),
        ],
        char_mat: D_2h,
    },
    // D_3h
    CharacterTable {
        name_class: &["2C3  ", "3C2  ", "s_h  ", "2S3  ", "3s_v "],
        name_rap: &[
            ("A'_1", "R"),
            ("A'_2", ""),
            ("E'  ", "I+R"),
            ("A''1", ""),
            ("A''2", "I"),
            ("E'' ", "R"),
        ],
        char_mat: D_3h,
    },
    // D_4h
    CharacterTable {
        name_class: &[
            "2C4  ", "C2   ", "2C2' ", "2C2''", "i    ", "2S4  ", "s_h  ", "2s_v ", "2s_d ",
        ],
        name_rap: &[
            ("A_1g X_1  M_1", "R"),
            ("A_2g X_4  M_4", ""),
            ("B_1g X_2  M_2", "R"),
            ("B_2g X_3  M_3", "R"),
            ("E_g  X_5  M_5", "R"),
            ("A_1u X_1' M_1'", ""),
            ("A_2u X_4' M_4'", "I"),
            ("B_1u X_2' M_2'", ""),
            ("B_2u X_3' M_3'", ""),
            ("E_u  X_5' M_5'", "I"),
        ],
        char_mat: D_4h,
    },
    // D_6h
    CharacterTable {
        name_class: &[
            "2C6  ", "2C3  ", "C2   ", "3C2' ", "3C2''", "i    ", "2S3  ", "2S6  ", "s_h ",
            "3s_d ", "3s_v ",
        ],
        name_rap: &[
            ("A_1g", "R"),
            ("A_2g", ""),
            ("B_1g", ""),
            ("B_2g", ""),
            ("E_1g", "R"),
            ("E_2g", "R"),
            ("A_1u", ""),
            ("A_2u", "I"),
            ("B_1u", ""),
            ("B_2u", ""),
            ("E_1u", "I"),
            ("E_2u", ""),
        ],
        char_mat: D_6h,
    },
    // D_2d
    CharacterTable {
        name_class: &["2S4  ", "C2   ", "2C2' ", "2s_d "],
        name_rap: &[
            ("A_1  X_1  W_1", "R"),
            ("A_2  X_4  W_2'", ""),
            ("B_1  X_2  W_1'", "R"),
            ("B_2  X_3  W_2", "I+R"),
            ("E    X_5  W_3", "I+R"),
        ],
        char_mat: D_4,
    },
    // D_3d
    CharacterTable {
        name_class: &["2C3  ", "3C2' ", "i    ", "2S6  ", "3s_d "],
        name_rap: &[
            ("A_1g L_1", "R"),
            ("A_2g L_2", ""),
            ("E_g  L_3", "R"),
            ("A_1u L_1'", ""),
            ("A_2u L_2'", "I"),
            ("E_u  L_3'", "I"),
        ],
        char_mat: D_3h,
    },
    // S_4
    CharacterTable {
        name_class: &["S4^3 ", "C2   ", "S4   "],
        name_rap: &[
            ("A    W_1", "R"),
            ("B    W_3", "I+R"),
            ("E    W_4", "I+R"),
            ("E*   W_2", "I+R"),
        ],
        char_mat: C_4,
    },
    // S_6
    CharacterTable {
        name_class: &["C3   ", "C3^2 ", "i    ", "S6^5 ", "S6   "],
        name_rap: &[
            ("A_g ", "R"),
            ("E_g ", "R"),
            ("E_g*", "R"),
            ("A_u ", "I"),
            ("E_u ", "I"),
            ("E_u*", "I"),
        ],
        char_mat: C_3h,
    },
    // T
    CharacterTable {
        name_class: &["3C2  ", "4C3  ", "4C3' "],
        name_rap: &[("A   ", "R"), ("E   ", "R"), ("E*  ", "R"), ("T   ", "I+R")],
        char_mat: T,
    },
    // T_h
    CharacterTable {
        name_class: &[
            "3C2  ", "4C3  ", "4C3' ", "i    ", "3s_h ", "4S6^5", "4S6  ",
        ],
        name_rap: &[
            ("A_g ", "R"),
            ("E_g ", "R"),
            ("E_g*", "R"),
            ("T_g ", "R"),
            ("A_u ", ""),
            ("E_u ", ""),
            ("E_u*", ""),
            ("T_u ", "I"),
        ],
        char_mat: T_h,
    },
    // T_d
    CharacterTable {
        name_class: &["8C3  ", "3C2  ", "6S4  ", "6s_d "],
        name_rap: &[
            ("A_1  G_1  P_1", "R"),
            ("A_2  G_2  P_2", ""),
            ("E    G_12 P_3", "R"),
            ("T_1  G_25 P_5", ""),
            ("T_2  G_15 P_4", "I+R"),
        ],
        char_mat: T_d,
    },
    // O
    CharacterTable {
        name_class: &["8C3  ", "3C2  ", "6C4  ", "6C2' "],
        name_rap: &[
            ("A_1 ", "R"),
            ("A_2 ", ""),
            ("E   ", "R"),
            ("T_1 ", "I"),
            ("T_2 ", "R"),
        ],
        char_mat: T_d,
    },
    // O_h
    CharacterTable {
        name_class: &[
            "8C3  ", "3C2  ", "6C4  ", "6C2' ", "i    ", "8S6  ", "3s_h ", "6S4  ", "6s_d ",
        ],
        name_rap: &[
            ("A_1g G_1   G_1+", "R"),
            ("A_2g G_2   G_2+", ""),
            ("E_g  G_12  G_3+", "R"),
            ("T_1g G_15' G_4+", ""),
            ("T_2g G_25' G_5+", "R"),
            ("A_1u G_1'  G_1-", ""),
            ("A_2u G_2'  G_2-", ""),
            ("E_u  G_12' G_3-", ""),
            ("T_1u G_15  G_4-", "I"),
            ("T_2u G_25  G_5-", ""),
        ],
        char_mat: O_h,
    },
];

/// Whether the group with this code has complex representations.
pub fn is_complex(code: i32) -> Result<bool> {
    if !(1..=32).contains(&code) {
        return Err(errore("is_complex", "code is out of range", 1));
    }
    Ok(matches!(code, 5..=7 | 17..=19 | 26..=29))
}

/// Whether two vectors are parallel.
pub fn is_parallel(a: &[f64; 3], b: &[f64; 3]) -> bool {
    let cross = cross_row(*a, *b, false);
    dot(cross, cross).abs() < 1.0e-6
}

/// The angle in degrees between two vectors.
pub fn angle_vectors(ax: &[f64; 3], bx: &[f64; 3]) -> Result<f64> {
    let moda = dot(*ax, *ax).sqrt();
    let modb = dot(*bx, *bx).sqrt();
    if moda < 1.0e-12 || modb < 1.0e-12 {
        return Err(errore("angle vectors", "zero module vector", 1));
    }
    let cosangle = dot(*ax, *bx) / moda / modb;
    Ok(cosangle.acos() * 180.0 / pi)
}

/// Set the name of the elements of each class from the names sname of the
/// operations.
pub fn set_class_el_name(
    sname: &[FChar<45>],
    nclass: i32,
    nelem: &[i32; 12],
    elem: &[[i32; 8]; 12],
    elem_name: &mut [[FChar<55>; 8]; 12],
) -> Result<()> {
    let wrong = errore("set_class_el_name", "wrong elements of the classes", 1);
    for iclass in 0..extent(nclass).min(12) {
        for ielem in 0..extent(nelem[iclass]).min(8) {
            let name = extent(elem[iclass][ielem])
                .checked_sub(1)
                .and_then(|isym| sname.get(isym))
                .ok_or(wrong.clone())?;
            elem_name[iclass][ielem].assign(name.as_bytes());
        }
    }
    Ok(())
}

/// The code of the direction of a two-fold axis: 1 x, 2 y, 3 z; for x=0
/// 4 y=z, 5 y=-z; for y=0 6 x=z, 7 x=-z; for z=0 8 y=x, 9 y=-x, 10 y=mx,
/// 11 y=-mx, 12 y=x/m, 13 y=-x/m, where m is the square root of 3.
pub fn which_c2(a: &[f64; 3]) -> Result<i32> {
    let sqr3 = 3.0_f64.sqrt();
    let [x, y, z] = *a;
    for ia in 1..=3 {
        if is_axis(a, ia)? {
            return Ok(ia);
        }
    }
    let (ia, code) = if x.abs() < eps {
        (matching(y, &[(z, 4), (-z, 5)]), 1)
    } else if y.abs() < eps {
        (matching(x, &[(z, 6), (-z, 7)]), 2)
    } else if z.abs() < eps {
        let table = [
            (y, 8),
            (-y, 9),
            (y / sqr3, 10),
            (-(y / sqr3), 11),
            (y * sqr3, 12),
            (-(y * sqr3), 13),
        ];
        (matching(x, &table), 3)
    } else {
        (None, 4)
    };
    ia.ok_or(errore("which_c2", "c2 axis not recognized", code))
}

/// Whether the axis iax and the normals ibx and icx of two mirrors, with
/// the codes of which_c2, are in the order of the classes of C_2v. The
/// order gives C_2v the double group multiplication table of D_2.
pub fn is_c2v(iax: i32, ibx: i32, icx: i32) -> bool {
    matches!(
        (iax, ibx, icx),
        (1, 2, 3)
            | (1, 4, 5)
            | (2, 3, 1)
            | (2, 7, 6)
            | (3, 1, 2)
            | (3, 8, 9)
            | (4, 5, 1)
            | (5, 1, 4)
            | (6, 2, 7)
            | (7, 6, 2)
            | (8, 3, 9)
            | (9, 8, 3)
            | (3, 11, 12)
            | (3, 13, 10)
            | (12, 3, 11)
            | (13, 10, 3)
            | (10, 3, 13)
            | (11, 12, 3)
    )
}

/// The positions of three orthogonal two-fold axes, with the codes of
/// which_c2, in the list C_2, C_2', C_2'' of the classes of D_2. The third
/// axis follows from the other two.
pub fn is_d2(iax: i32, ibx: i32, _icx: i32) -> Result<[i32; 3]> {
    Ok(match (iax, ibx) {
        (1, 4) | (2, 7) | (3, 1 | 9 | 11 | 13) => [1, 2, 3],
        (1, 5) | (2, 6) | (3, 2 | 8 | 10 | 12) => [1, 3, 2],
        (1 | 2 | 9 | 11 | 13, 3) | (4, 1) | (7, 2) => [2, 1, 3],
        (1, 2) | (4, 5) | (7, 6) | (9, 8) | (11, 12) | (13, 10) => [2, 3, 1],
        (5, 1) | (6, 2) | (8 | 10 | 12, 3) => [3, 1, 2],
        (2, 1) | (5, 4) | (6, 7) | (8, 9) | (10, 13) | (12, 11) => [3, 2, 1],
        _ => {
            let code = match iax {
                1..=4 => iax,
                5..=13 => iax - 1,
                _ => 9,
            };
            return Err(errore("is_d2", "D_2 problem with C_2 axis", code));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::super::find_group::tests::{point_group, rotation};
    use super::*;
    use crate::blas::ZDOTC;
    use crate::ph::prepare_sym_analysis::prepare_sym_analysis;

    /// The classes and the character table of a group of operations.
    fn classify(group: &[Matrix]) -> RapPointGroup {
        let nsym = i32::try_from(group.len()).unwrap();
        prepare_sym_analysis(nsym, group, &[0; 48], false).unwrap()
    }

    fn divide(code_group: i32, group: &[Matrix], rap: &mut RapPointGroup) -> Result<()> {
        divide_class(
            code_group,
            i32::try_from(group.len()).unwrap(),
            group,
            &mut rap.nclass,
            &mut rap.nelem,
            &mut rap.elem,
            &mut rap.which_irr,
        )
    }

    fn trace(s: &Matrix) -> f64 {
        s[0][0] + s[1][1] + s[2][2]
    }

    #[test]
    fn classes_fit_the_character_table_of_every_group() {
        for code in 1..=32 {
            let group = point_group(code);
            let rap = classify(&group);
            let n = extent(rap.nclass);
            // Every class has its own position, and the name at that
            // position starts with the number of elements.
            let mut positions = rap.which_irr[..n].to_vec();
            positions.sort_unstable();
            assert!(positions.into_iter().eq(1..=rap.nclass), "{code}");
            let mut chi = vec![vec![Z::default(); group.len()]; n];
            for iclass in 0..n {
                let column = extent(rap.which_irr[iclass]) - 1;
                let digit = rap.name_class[column].as_bytes()[0];
                let size = if digit.is_ascii_digit() {
                    digit - b'0'
                } else {
                    1
                };
                assert_eq!(rap.nelem[iclass], i32::from(size), "{code} {iclass}");
                for &isym in &rap.elem[iclass][..usize::from(size)] {
                    for irap in 0..n {
                        chi[irap][extent(isym) - 1] = rap.char_mat[column][irap];
                    }
                }
            }
            // How many times a representation occurs in the one with the
            // characters of the second argument.
            let nrot = i32::try_from(group.len()).unwrap();
            let times = |irap: usize, other: &[Z]| {
                let sum = ZDOTC(nrot, &chi[irap], 1, other, 1).unwrap();
                assert!(sum.im.abs() < 1.0e-9, "{code} {irap}");
                sum.re / f64::from(nrot)
            };
            // Displacements transform as vectors and polarizabilities as
            // symmetric tensors.
            let vector: Vec<Z> = group.iter().map(|s| Z::from_real(trace(s))).collect();
            let tensor: Vec<Z> = group
                .iter()
                .map(|s| Z::from_real((square(trace(s)) + trace(&matmul(*s, *s))) / 2.0))
                .collect();
            for irap in 0..n {
                for jrap in 0..n {
                    let expected = if irap == jrap { 1.0 } else { 0.0 };
                    assert!((times(irap, &chi[jrap]) - expected).abs() < 1.0e-9);
                }
                let activity = rap.ir_ram[irap].as_bytes();
                assert_eq!(times(irap, &vector) > 0.5, activity.contains(&b'I'));
                assert_eq!(times(irap, &tensor) > 0.5, activity.contains(&b'R'));
            }
            let complex = rap.char_mat.iter().flatten().any(|z| z.im != 0.0);
            assert_eq!(is_complex(code), Ok(complex), "{code}");
        }
    }

    #[test]
    fn tables_keep_the_original_names_and_characters() {
        let rap = classify(&point_group(32));
        assert_eq!(rap.nclass, 10);
        assert_eq!(rap.gname.to_string(), "O_h (m-3m)");
        assert_eq!(
            rap.name_class[..3],
            ["E", "8C3", "3C2"].map(FChar::<5>::from)
        );
        assert_eq!(rap.name_rap[8].as_bytes(), b"T_1u G_15  G_4-");
        assert_eq!(rap.name_rap[4].as_bytes(), b"T_2g G_25' G_5+");
        assert_eq!(
            [8, 4].map(|irap: usize| rap.ir_ram[irap].as_bytes()[0]),
            *b"IR"
        );
        let row = |irap: usize| -> Vec<f64> { rap.char_mat.iter().map(|c| c[irap].re).collect() };
        let t_1u = [3.0, 0.0, -1.0, 1.0, -1.0, -3.0, 0.0, 1.0, -1.0, 1.0];
        assert_eq!(row(8)[..10], t_1u);
        // Entries outside the table keep the initial value.
        assert_eq!((row(8)[10], row(11)[0]), (1.0, 1.0));
        assert_eq!(rap.name_rap[10].trimmed_bytes(), b"");

        let rap = classify(&point_group(5));
        assert_eq!(rap.name_rap[2].to_string(), "E*");
        let expected = Z {
            re: -0.5,
            im: -3.0_f64.sqrt() * 0.5,
        };
        assert_eq!(rap.char_mat[1][2], expected);
        let mut rap = RapPointGroup::default();
        let error = set_irr_rap(
            33,
            &mut rap.nclass,
            &mut rap.char_mat,
            &mut rap.name_rap,
            &mut rap.name_class,
            &mut rap.ir_ram,
        );
        assert_eq!(
            error,
            Err(errore("set_irr_rap", "code number not allowed", 1))
        );
    }

    #[test]
    fn a_code_that_does_not_fit_the_operations_is_rejected() {
        let mut rap = RapPointGroup::default();
        let error = |message| Err(errore("divide_class", message, 1));
        let c_2 = point_group(4);
        assert_eq!(divide(5, &c_2, &mut rap), error("Wrong classes for C_3"));
        assert_eq!(divide(0, &c_2, &mut rap), error("code_group not correct"));
        // D_4 and D_2d have the same number of classes.
        assert_eq!(
            divide(24, &point_group(10), &mut rap),
            error("wrong operation")
        );
        // The identity only.
        divide(1, &point_group(1), &mut rap).unwrap();
        assert_eq!((rap.nclass, rap.nelem[0], rap.elem[0][0]), (1, 1, 1));
    }

    #[test]
    fn axes_and_angles_follow_the_sign_convention() {
        let close = |a: [f64; 3], b: [f64; 3]| (0..3).all(|i| (a[i] - b[i]).abs() < 1.0e-12);
        let r = 0.5_f64.sqrt();
        // The axis points to z >= 0, then to x > 0, then to y > 0.
        for (axis, expected) in [
            ([0.0, 0.0, -1.0], [0.0, 0.0, 1.0]),
            ([-1.0, 1.0, 0.0], [r, -r, 0.0]),
            ([0.0, -1.0, 0.0], [0.0, 1.0, 0.0]),
            ([1.0, 0.0, -1.0], [-r, 0.0, r]),
        ] {
            for degrees in [90.0, 180.0] {
                let ax = versor(&rotation(axis, degrees, 1.0)).unwrap();
                assert!(close(ax, expected), "{axis:?} {degrees}");
            }
            let mirror = rotation(axis, 180.0, -1.0);
            assert!(close(mirror_axis(&mirror).unwrap(), expected));
        }
        for degrees in [60.0, 90.0, 120.0, 180.0, 240.0, 270.0, 300.0] {
            for axis in [[0.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]] {
                // The arcsine magnifies rounding errors at a right angle.
                let angle = angle_rot(&rotation(axis, degrees, 1.0)).unwrap();
                assert!((angle - degrees).abs() < 1.0e-5, "{degrees}");
                // The inversion adds half a turn to a rotatory reflection.
                let angle = angle_rot_s(&rotation(axis, degrees, -1.0)).unwrap();
                assert!((angle - (degrees + 180.0) % 360.0).abs() < 1.0e-5);
            }
        }
        let identity = rotation([0.0, 0.0, 1.0], 0.0, 1.0);
        assert!(versor(&identity).is_err());
        assert!(angle_rot(&identity).is_err());
        assert!(is_axis(&[1.0, 0.0, 0.0], 0).is_err());
    }

    #[test]
    fn two_fold_axes_have_one_code_and_a_fixed_order() {
        let m = 3.0_f64.sqrt();
        let directions = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, -1.0, 1.0],
            [1.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, m, 0.0],
            [1.0, -m, 0.0],
            [m, 1.0, 0.0],
            [m, -1.0, 0.0],
        ];
        let axes = directions.map(|v| versor(&rotation(v, 180.0, 1.0)).unwrap());
        for (ia, axis) in (1..).zip(&axes) {
            assert_eq!(which_c2(axis), Ok(ia));
        }
        for (code, a) in (1..).zip([[0.0, 0.6, 0.8], [0.6, 0.0, 0.8], [0.6, 0.8, 0.0], [0.5; 3]]) {
            let error = errore("which_c2", "c2 axis not recognized", code);
            assert_eq!(which_c2(&a), Err(error));
        }
        // Three orthogonal axes have the same positions in every order, except
        // that the original table exchanges x and y in the order y, z, x.
        for (i, a) in (1..).zip(&axes) {
            for (j, b) in (1..).zip(&axes) {
                if dot(*a, *b).abs() > 1.0e-9 || (i, j) == (2, 3) {
                    continue;
                }
                let third = |c: &[f64; 3]| dot(*a, *c).abs() + dot(*b, *c).abs() < 1.0e-9;
                let k = i32::try_from(axes.iter().position(third).unwrap()).unwrap() + 1;
                let [p, q, r] = is_d2(i, j, k).unwrap();
                assert_eq!(p + q + r, 6);
                if (j, i) != (2, 3) {
                    assert_eq!(is_d2(j, i, k), Ok([q, p, r]), "{i} {j}");
                }
                if (j, k) != (2, 3) {
                    assert_eq!(is_d2(j, k, i), Ok([q, r, p]), "{i} {j}");
                }
            }
        }
        assert_eq!(is_d2(2, 3, 1), Ok([2, 1, 3]));
        assert_eq!(
            is_d2(5, 2, 0),
            Err(errore("is_d2", "D_2 problem with C_2 axis", 4))
        );
        // C_2v accepts the mirrors in one of the two orders.
        assert!(is_c2v(3, 1, 2) && !is_c2v(3, 2, 1));
    }

    #[test]
    fn vectors_and_element_names() {
        assert!(is_parallel(&[1.0, 2.0, 3.0], &[-2.0, -4.0, -6.0]));
        assert!(!is_parallel(&[1.0, 0.0, 0.0], &[1.0, 0.1, 0.0]));
        let angle = angle_vectors(&[2.0, 0.0, 0.0], &[-1.0, 1.0, 0.0]).unwrap();
        assert!((angle - 135.0).abs() < 1.0e-9);
        assert!(angle_vectors(&[0.0; 3], &[1.0; 3]).is_err());

        let mut rap = classify(&point_group(9));
        let sname: Vec<FChar<45>> = (1..=6)
            .map(|isym| FChar::from(format!("operation {isym}").as_str()))
            .collect();
        let (nclass, nelem, elem) = (rap.nclass, rap.nelem, rap.elem);
        set_class_el_name(&sname, nclass, &nelem, &elem, &mut rap.elem_name).unwrap();
        for iclass in 0..extent(nclass) {
            for ielem in 0..extent(nelem[iclass]) {
                let expected = format!("operation {}", elem[iclass][ielem]);
                assert_eq!(rap.elem_name[iclass][ielem].to_string(), expected);
            }
        }
        let short = &sname[..5];
        assert!(set_class_el_name(short, nclass, &nelem, &elem, &mut rap.elem_name).is_err());
    }
}
