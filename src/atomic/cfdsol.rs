//! QE 7.6 atomic/src/cfdsol.f90, Copyright (C) 2004 PWSCF group, a f90
//! translation of the routine present in Vanderbilt code.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Two coupled differential equations on the grid. The point i of the
//! original has the index i-1, and zz(x,i,j) is zz[i-1][j-1][x-1].

use crate::diagnostics::QeError;
use crate::fortran::formatted_write::formatted;
use crate::fortran::stream::Result;
use std::io::Write;

/// routine for solving coupled first order differential equations
///
///  d yy(x,1)/dx = zz(x,1,1) * yy(x,1) + zz(x,1,2) * yy(x,2)
///  d yy(x,2)/dx = zz(x,2,1) * yy(x,1) + zz(x,2,2) * yy(x,2)
///
/// using fifth order predictor corrector algorithm
///
/// routine integrates from jj1 to jj2 and can cope with both cases
/// jj1 < jj2 and jj1 > jj2.  first five starting values of yy must
/// be provided by the calling program.
pub fn cfdsol(
    zz: &[[Vec<f64>; 2]; 2],
    yy: &mut [Vec<f64>; 2],
    jj1: usize,
    jj2: usize,
    output: &mut impl Write,
) -> Result<()> {
    let idim1 = yy[0].len();
    let (mut fa, mut fb) = ([0.0; 6], [0.0; 6]);
    //
    //     decide whether integrating from:
    //            left to right ---> isgn = + 1
    //        or  right to left ---> isgn = - 1
    //
    let forward = jj1 < jj2;
    let isgn = if forward { 1.0 } else { -1.0 };
    let back = |j: usize, steps: usize| if forward { j - steps } else { j + steps };
    //
    //     run some test just to be conservative
    let message = if forward && (jj1 < 5 || jj2 >= idim1) {
        "stopping jj1 to small or jj2 to large"
    } else if !forward && (jj1 == jj2 || jj1 + 5 >= idim1) {
        "stopping jj1 to large or jj2 too small"
    } else {
        ""
    };
    if !message.is_empty() {
        output.write_all(
            formatted(
                "(' ***error in subroutine cfdsol',/,\
                 ' isgn =',i2,' jj1 =',i5,' jj2 =',i5,' idim1 =',i5,\
                 ' are not allowed')",
                &[
                    if forward { 1 } else { -1 },
                    jj1 as i32 + 1,
                    jj2 as i32 + 1,
                    idim1 as i32,
                ],
                &[],
            )
            .as_bytes(),
        )?;
        return Err(QeError {
            routine: "cfdsol",
            message,
            code: 1,
        }
        .into());
    }
    //
    //     integration coefficients, abp(1:5) and amc(0:4)
    //
    let abp = [
        0.0,
        1901.0 / 720.0,
        -1387.0 / 360.0,
        109.0 / 30.0,
        -637.0 / 360.0,
        251.0 / 720.0,
    ];
    let amc = [
        251.0 / 720.0,
        323.0 / 360.0,
        -11.0 / 30.0,
        53.0 / 360.0,
        -19.0 / 720.0,
    ];
    //
    //     set up the arrays of derivatives
    for j in 1..=5 {
        let ip = back(jj1, j);
        fa[j] = zz[0][0][ip] * yy[0][ip] + zz[0][1][ip] * yy[1][ip];
        fb[j] = zz[1][0][ip] * yy[0][ip] + zz[1][1][ip] * yy[1][ip];
    }
    //
    //                i n t e g r a t i o n  l o o p
    //
    for step in 0..=jj1.abs_diff(jj2) {
        let j = if forward { jj1 + step } else { jj1 - step };
        //
        //       predictor (adams-bashforth)
        //
        let mut arp = yy[0][back(j, 1)];
        let mut brp = yy[1][back(j, 1)];
        for i in 1..=5 {
            arp += isgn * abp[i] * fa[i];
            brp += isgn * abp[i] * fb[i];
        }

        fa[0] = zz[0][0][j] * arp + zz[0][1][j] * brp;
        fb[0] = zz[1][0][j] * arp + zz[1][1][j] * brp;
        //
        //       corrector (adams-moulton)
        //
        yy[0][j] = yy[0][back(j, 1)];
        yy[1][j] = yy[1][back(j, 1)];
        for i in 0..=4 {
            yy[0][j] += isgn * amc[i] * fa[i];
            yy[1][j] += isgn * amc[i] * fb[i];
        }
        //
        //       book keeping
        //
        for i in (2..=5).rev() {
            fa[i] = fa[i - 1];
            fb[i] = fb[i - 1];
        }
        fa[1] = zz[0][0][j] * yy[0][j] + zz[0][1][j] * yy[1][j];
        fb[1] = zz[1][0][j] * yy[0][j] + zz[1][1][j] * yy[1][j];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rotation_is_integrated_in_both_directions() {
        // d(cos, sin)/dx = (-sin, cos) with the step 0.01.
        let h = 0.01;
        let zz = [
            [vec![0.0; 101], vec![-h; 101]],
            [vec![h; 101], vec![0.0; 101]],
        ];
        let exact: Vec<_> = (0..101).map(|i| (h * f64::from(i)).sin_cos()).collect();
        for (start, jj1, jj2) in [(0..5, 5, 100), (96..101, 95, 0)] {
            let mut yy = [vec![0.0; 101], vec![0.0; 101]];
            for i in start {
                (yy[1][i], yy[0][i]) = exact[i];
            }
            cfdsol(&zz, &mut yy, jj1, jj2, &mut Vec::new()).unwrap();
            for i in 0..101 {
                assert!((yy[1][i] - exact[i].0).abs() < 1.0e-11);
                assert!((yy[0][i] - exact[i].1).abs() < 1.0e-11);
            }
        }
    }

    #[test]
    fn five_points_must_come_before_the_first_one() {
        let zeros = || [vec![0.0; 9], vec![0.0; 9]];
        let mut output = Vec::new();
        let error = cfdsol(&[zeros(), zeros()], &mut zeros(), 4, 8, &mut output).unwrap_err();
        assert_eq!(
            error.to_string(),
            "cfdsol: stopping jj1 to small or jj2 to large (1)"
        );
        assert_eq!(
            output,
            b" ***error in subroutine cfdsol\n isgn = 1 jj1 =    5 jj2 =    9 idim1 =    9 are not allowed\n"
        );
    }
}
