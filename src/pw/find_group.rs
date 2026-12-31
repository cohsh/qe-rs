//! Name of the point group formed by a set of rotations, QE 7.6.
//! PW/src/find_group.f90, Copyright (C) 2006 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The matrices are in Cartesian coordinates with Fortran columns in the
//! outer index. The 32 point groups have the codes of group_name.

#![allow(
    non_upper_case_globals,
    reason = "Keep the original names of the parameters"
)]

use crate::diagnostics::QeError;
use crate::fortran::{FChar, extent};

pub(super) type Result<T> = std::result::Result<T, QeError>;
pub(super) type Matrix = [[f64; 3]; 3];

const eps: f64 = 1.0e-7;

/// The value of CALL errore(routine, message, code).
pub(super) fn errore(routine: &'static str, message: &'static str, code: i32) -> QeError {
    QeError {
        routine,
        message,
        code,
    }
}

/// table(code) for the code of a point group.
pub(super) fn by_code<T>(table: &[T; 32], code: i32) -> Option<&T> {
    table.get(usize::try_from(code).ok()?.checked_sub(1)?)
}

/// The nrot matrices of the group.
pub(super) fn operations<'a>(
    routine: &'static str,
    nrot: i32,
    smat: &'a [Matrix],
) -> Result<&'a [Matrix]> {
    smat.get(..extent(nrot))
        .ok_or(errore(routine, "smat holds fewer than nrot matrices", 1))
}

/// Find the name and the code of the point group of nrot rotation matrices.
/// They are assumed to form one of the 32 point groups.
pub fn find_group(
    nrot: i32,
    smat: &[Matrix],
    gname: &mut FChar<11>,
    code_group: &mut i32,
) -> Result<()> {
    // Count how many operations of every type the group has.
    let mut noperation = [0; 7];
    for smat in operations("find_group", nrot, smat)? {
        noperation[extent(tipo_sym(smat)?)] += 1;
    }
    let n = |ts: usize| noperation[ts];
    if n(1) != 1 {
        return Err(errore("find_group", "the group has not identity", 1));
    }
    // The code of the first condition that holds, 0 without any.
    let first = |codes: &[(bool, i32)]| {
        codes
            .iter()
            .find(|(condition, _)| *condition)
            .map_or(0, |&(_, code)| code)
    };
    *code_group = match (n(2), nrot) {
        // There is not inversion.
        (0, 1) => 1, // C_1
        // C_2, C_s
        (0, 2) => first(&[(n(4) == 1, 4), (n(5) == 1, 3)]),
        // C_3
        (0, 3) => first(&[(n(3) == 2, 5)]),
        // S_4, C_2v, C_4, D_2
        (0, 4) => first(&[(n(6) > 0, 26), (n(5) > 0, 12), (n(3) > 0, 6), (n(4) > 0, 8)]),
        // C_3v, C_3h, D_3, C_6
        (0, 6) => first(&[
            (n(5) == 3, 13),
            (n(5) == 1, 17),
            (n(4) == 3, 9),
            (n(3) > 0, 7),
        ]),
        // C_4v, D_2d, D_4
        (0, 8) => first(&[(n(5) == 4, 14), (n(5) == 2, 24), (n(3) > 0, 10)]),
        // C_6v, D_3h, D_6, T
        (0, 12) => first(&[
            (n(5) == 6, 15),
            (n(5) == 4, 21),
            (n(4) > 6, 11),
            (n(3) > 0, 28),
        ]),
        // T_d, O
        (0, 24) => first(&[(n(5) > 0, 30), (n(5) == 0, 31)]),
        // There is inversion.
        (1, 2) => 2,  // C_i
        (1, 4) => 16, // C_2h
        (1, 6) => 27, // S_6
        // D_2h, C_4h
        (1, 8) => first(&[(n(5) == 3, 20), (n(5) == 1, 18)]),
        // D_3d, C_6h
        (1, 12) => first(&[(n(5) == 3, 25), (n(5) == 1, 19)]),
        // D_4h
        (1, 16) => first(&[(n(5) == 5, 22)]),
        // D_6h, T_h
        (1, 24) => first(&[(n(5) > 6, 23), (n(5) == 3, 29)]),
        (1, 48) => 32, // O_h
        (0 | 1, _) => return Err(errore("find_group", "wrong number of elements", 1)),
        _ => return Err(errore("find_group", "too many inversions", 1)),
    };
    if *code_group == 0 {
        return Err(errore("find_group", "incompatible operations", 1));
    }
    *gname = group_name(*code_group)?;
    Ok(())
}

/// The name of the group with this code.
pub fn group_name(code: i32) -> Result<FChar<11>> {
    const gname: [&str; 32] = [
        "C_1 (1)    ",
        "C_i (-1)   ",
        "C_s (m)    ",
        "C_2  (2)   ",
        "C_3 (3)    ",
        "C_4 (4)    ",
        "C_6 (6)    ",
        "D_2  (222) ",
        "D_3 (32)   ",
        "D_4 (422)  ",
        "D_6 (622)  ",
        "C_2v (mm2) ",
        "C_3v (3m)  ",
        "C_4v (4mm) ",
        "C_6v (6mm) ",
        "C_2h (2/m) ",
        "C_3h (-6)  ",
        "C_4h (4/m) ",
        "C_6h (6/m) ",
        "D_2h (mmm) ",
        "D_3h (-62m)",
        "D_4h(4/mmm)",
        "D_6h(6/mmm)",
        "D_2d (-42m)",
        "D_3d (-3m) ",
        "S_4 (-4)   ",
        "S_6 (-3)   ",
        "T    (23)  ",
        "T_h (m-3)  ",
        "T_d (-43m) ",
        "O   (432)  ",
        "O_h (m-3m) ",
    ];
    let name = by_code(&gname, code).ok_or(errore("group_name", "code is out of range", 1))?;
    Ok((*name).into())
}

/// The type of an orthogonal matrix: 1 identity, 2 inversion, 3 proper
/// rotation of an angle other than 180 degrees, 4 proper rotation of 180
/// degrees, 5 mirror symmetry, 6 improper rotation.
pub fn tipo_sym(s: &Matrix) -> Result<i32> {
    let s = |i: usize, j: usize| s[j - 1][i - 1];
    // Whether s is the unit matrix times sign.
    let is_unit = |sign: f64| {
        (1..=3).all(|i| {
            (1..=3).all(|j| {
                let expected = if i == j { sign } else { 0.0 };
                (s(i, j) - expected).abs() < eps
            })
        })
    };
    if is_unit(1.0) {
        return Ok(1);
    }
    if is_unit(-1.0) {
        return Ok(2);
    }
    // The determinant of s plus shift times the unit matrix.
    let determinant = |shift: f64| {
        (s(1, 1) + shift) * ((s(2, 2) + shift) * (s(3, 3) + shift) - s(3, 2) * s(2, 3))
            - s(1, 2) * (s(2, 1) * (s(3, 3) + shift) - s(3, 1) * s(2, 3))
            + s(1, 3) * (s(2, 1) * s(3, 2) - s(3, 1) * (s(2, 2) + shift))
    };
    let det = determinant(0.0);
    if (det - 1.0).abs() < eps {
        // A proper rotation of 180 degrees has the eigenvalue -1.
        return Ok(if determinant(1.0).abs() < eps { 4 } else { 3 });
    }
    if (det + 1.0).abs() < eps {
        // A mirror symmetry has the eigenvalue 1.
        return Ok(if determinant(-1.0).abs() < eps { 5 } else { 6 });
    }
    Err(errore("tipo_sym", "symmetry not recognized", 1))
}

/// The code of the point group that defines the Laue class of the group
/// with this code, the one obtained by adding the inversion.
pub fn laue_class(code: i32) -> Result<i32> {
    const laue: [i32; 32] = [
        2, 2, 16, 16, 27, 18, 19, 20, 25, 22, //
        23, 20, 25, 22, 23, 16, 19, 18, 19, 20, //
        23, 22, 23, 22, 25, 18, 27, 29, 29, 32, //
        32, 32,
    ];
    by_code(&laue, code)
        .copied()
        .ok_or(errore("laue_class", "code is out of range", 1))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::cell::{dot, matmul};

    const X: [f64; 3] = [1.0, 0.0, 0.0];
    const Y: [f64; 3] = [0.0, 1.0, 0.0];
    const Z: [f64; 3] = [0.0, 0.0, 1.0];
    const XYZ: [f64; 3] = [1.0, 1.0, 1.0];

    /// Axis, angle in degrees and determinant of the generators of every
    /// point group, in the order of the codes.
    const GENERATORS: [&[([f64; 3], f64, f64)]; 32] = [
        &[],
        &[(Z, 0.0, -1.0)],
        &[(Z, 180.0, -1.0)],
        &[(Z, 180.0, 1.0)],
        &[(Z, 120.0, 1.0)],
        &[(Z, 90.0, 1.0)],
        &[(Z, 60.0, 1.0)],
        &[(Z, 180.0, 1.0), (Y, 180.0, 1.0)],
        &[(Z, 120.0, 1.0), (X, 180.0, 1.0)],
        &[(Z, 90.0, 1.0), (Y, 180.0, 1.0)],
        &[(Z, 60.0, 1.0), (X, 180.0, 1.0)],
        &[(Z, 180.0, 1.0), (X, 180.0, -1.0)],
        &[(Z, 120.0, 1.0), (X, 180.0, -1.0)],
        &[(Z, 90.0, 1.0), (X, 180.0, -1.0)],
        &[(Z, 60.0, 1.0), (X, 180.0, -1.0)],
        &[(Z, 180.0, 1.0), (Z, 0.0, -1.0)],
        &[(Z, 120.0, 1.0), (Z, 180.0, -1.0)],
        &[(Z, 90.0, 1.0), (Z, 0.0, -1.0)],
        &[(Z, 60.0, 1.0), (Z, 0.0, -1.0)],
        &[(Z, 180.0, 1.0), (Y, 180.0, 1.0), (Z, 0.0, -1.0)],
        &[(Z, 120.0, 1.0), (Z, 180.0, -1.0), (X, 180.0, 1.0)],
        &[(Z, 90.0, 1.0), (Y, 180.0, 1.0), (Z, 0.0, -1.0)],
        &[(Z, 60.0, 1.0), (X, 180.0, 1.0), (Z, 0.0, -1.0)],
        &[(Z, 90.0, -1.0), (X, 180.0, 1.0)],
        &[(Z, 120.0, 1.0), (X, 180.0, 1.0), (Z, 0.0, -1.0)],
        &[(Z, 90.0, -1.0)],
        &[(Z, 120.0, -1.0)],
        &[(Z, 180.0, 1.0), (XYZ, 120.0, 1.0)],
        &[(Z, 180.0, 1.0), (XYZ, 120.0, 1.0), (Z, 0.0, -1.0)],
        &[(Z, 90.0, -1.0), (XYZ, 120.0, 1.0)],
        &[(Z, 90.0, 1.0), (XYZ, 120.0, 1.0)],
        &[(Z, 90.0, 1.0), (XYZ, 120.0, 1.0), (Z, 0.0, -1.0)],
    ];

    /// Rotation by an angle in degrees around an axis, times the inversion
    /// when the determinant is -1.
    pub(crate) fn rotation(axis: [f64; 3], degrees: f64, determinant: f64) -> Matrix {
        let norm = dot(axis, axis).sqrt();
        let u = axis.map(|x| x / norm);
        let (sin, cos) = degrees.to_radians().sin_cos();
        std::array::from_fn(|j| {
            std::array::from_fn(|i| {
                let mut value = u[i] * u[j] * (1.0 - cos);
                if i == j {
                    value += cos;
                } else {
                    // The antisymmetric part, -u(k) for i,j,k cyclic.
                    let sign = if (i + 1) % 3 == j { -1.0 } else { 1.0 };
                    value += sign * u[3 - i - j] * sin;
                }
                determinant * value
            })
        })
    }

    /// Every product of the generators, starting with the identity.
    pub(crate) fn generate(generators: &[Matrix]) -> Vec<Matrix> {
        let mut group = vec![rotation(Z, 0.0, 1.0)];
        let mut next = 0;
        while next < group.len() {
            for &generator in generators {
                let product = matmul(group[next], generator);
                let known = group.iter().any(|op| {
                    let mut pairs = op.iter().flatten().zip(product.iter().flatten());
                    pairs.all(|(a, b)| (a - b).abs() < 1.0e-9)
                });
                if !known {
                    group.push(product);
                }
            }
            next += 1;
        }
        group
    }

    /// The operations of the point group with this code.
    pub(crate) fn point_group(code: i32) -> Vec<Matrix> {
        let generators = by_code(&GENERATORS, code).unwrap();
        let generators: Vec<Matrix> = generators
            .iter()
            .map(|&(axis, degrees, determinant)| rotation(axis, degrees, determinant))
            .collect();
        generate(&generators)
    }

    /// The code and the name found for a set of operations.
    pub(crate) fn identify(group: &[Matrix]) -> Result<(i32, FChar<11>)> {
        let (mut gname, mut code_group) = (FChar::blank(), 0);
        let nrot = i32::try_from(group.len()).unwrap();
        find_group(nrot, group, &mut gname, &mut code_group)?;
        Ok((code_group, gname))
    }

    #[test]
    fn every_point_group_is_recognized_with_its_laue_class() {
        let order = [
            1, 2, 2, 2, 3, 4, 6, 4, 6, 8, 12, 4, 6, 8, 12, 4, 6, 8, 12, 8, 12, 16, 24, 8, 12, 4, 6,
            12, 24, 24, 24, 48,
        ];
        let inversion = rotation(Z, 0.0, -1.0);
        for code in 1..=32 {
            let group = point_group(code);
            assert_eq!(group.len(), *by_code(&order, code).unwrap(), "{code}");
            assert_eq!(identify(&group), Ok((code, group_name(code).unwrap())));
            // The Laue class adds the inversion to the group.
            let mut generators = group;
            generators.push(inversion);
            let (laue, _) = identify(&generate(&generators)).unwrap();
            assert_eq!(laue_class(code), Ok(laue), "{code}");
        }
    }

    #[test]
    fn names_keep_their_width_and_codes_have_a_range() {
        assert_eq!(group_name(13).unwrap().as_bytes(), b"C_3v (3m)  ");
        assert_eq!(group_name(22).unwrap().as_bytes(), b"D_4h(4/mmm)");
        assert_eq!(group_name(32).unwrap().to_string(), "O_h (m-3m)");
        for code in [-1, 0, 33] {
            let message = "code is out of range";
            assert_eq!(group_name(code), Err(errore("group_name", message, 1)));
            assert_eq!(laue_class(code), Err(errore("laue_class", message, 1)));
        }
    }

    #[test]
    fn operation_types_do_not_depend_on_the_axis() {
        for axis in [X, Y, Z, XYZ, [1.0, -2.0, 0.5]] {
            for (degrees, proper, improper) in
                [(0.0, 1, 2), (180.0, 4, 5), (90.0, 3, 6), (300.0, 3, 6)]
            {
                assert_eq!(tipo_sym(&rotation(axis, degrees, 1.0)), Ok(proper));
                assert_eq!(tipo_sym(&rotation(axis, degrees, -1.0)), Ok(improper));
            }
        }
        let stretched = [[2.0, 0.0, 0.0], Y, Z];
        let error = errore("tipo_sym", "symmetry not recognized", 1);
        assert_eq!(tipo_sym(&stretched), Err(error));
    }

    #[test]
    fn sets_that_are_not_point_groups_are_rejected() {
        let identity = rotation(Z, 0.0, 1.0);
        let inversion = rotation(Z, 0.0, -1.0);
        let fourfold = rotation(Z, 90.0, 1.0);
        let error = |message| Err(errore("find_group", message, 1));
        assert_eq!(identify(&[]), error("the group has not identity"));
        assert_eq!(
            identify(&[identity, inversion, inversion]),
            error("too many inversions")
        );
        assert_eq!(
            identify(&[identity, fourfold]),
            error("incompatible operations")
        );
        assert_eq!(
            identify(&[identity, fourfold, fourfold, fourfold, fourfold]),
            error("wrong number of elements")
        );
        let (mut gname, mut code_group) = (FChar::blank(), 0);
        assert!(find_group(2, &[identity], &mut gname, &mut code_group).is_err());
    }
}
