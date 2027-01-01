//! QE 7.6 atomic/src/dmixp.f90, Copyright (C) 2004 PWSCF group. Written by
//! K. C. Pandey, April 1981; heavily modified version, last modified by PG
//! in March 1996. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The mixing of the potentials. The saved arrays of the original are an
//! argument, and their owner releases them.

use crate::blas::{DCOPY, DDOT};
use crate::fortran::formatted_write::formatted;
use crate::fortran::stream::Result;
use std::io::Write;

/// The working space, which dmixp keeps between the iterations: the vectors
/// c and d, a1 = r(l-1), a2 = r(l-2), b1 = V_in(l-1) and b2 = V_in(l-2).
#[derive(Default)]
pub struct Saved {
    c: Vec<f64>,
    d: Vec<f64>,
    a1: Vec<f64>,
    a2: Vec<f64>,
    b1: Vec<f64>,
    b2: Vec<f64>,
}

/// using anderson's extrapolation scheme
/// eqs. 4.1 - 4.9, eqs. 4.15 - 4.18 of:
/// donald g. anderson, j. assoc. computing machinery, 12, 547 (1965)
/// computes input vector for the next iteration
///
/// input:
/// - nmsh = size of a and b
/// - a = y(l) = new vector (potential)
/// - b = x(l) = old vector
/// - beta = mixing factor, in simple schemes one uses:
///   new input = (1-beta)*b + beta*a
/// - tr2 = convergence factor, if r2 < tr2 we assume convergence has been
///   achieved and no new input vector is calculated
/// - in = iteration number, even if id = 2 or 3, for in = 1 calculations are
///   done as if id = 1, for in = 2 and id = 3, calculations are done as if
///   id = 2
/// - id = 1, 2, or 3 depending on whether we want to use: only a and b; a, b
///   and the last iteration; a, b, and the last two iterations
///
/// output:
/// - a = y(l)-x(l)
/// - b = x(l+1) = new input vector (potential)
/// - r2 = mean-square of (a(i)-b(i))**2
pub fn dmixp(
    nmsh: usize,
    a: &mut [f64],
    b: &mut [f64],
    beta: f64,
    tr2: f64,
    r#in: i32,
    id: i32,
    r2: &mut f64,
    conv: &mut bool,
    itmax: i32,
    saved: &mut Saved,
    output: &mut impl Write,
) -> Result<()> {
    // detol: if det < d11*d22*detol we assume that the det = 0
    //        in this case only last iteration is used for
    //        computation of the new input vector
    const detol: f64 = 1.0e-9;
    let n = nmsh as i32;
    let Saved {
        c,
        d,
        a1,
        a2,
        b1,
        b2,
    } = saved;

    // a = y(l) = V_out(l), b = x(l) = V_in(l)
    *conv = false;
    trns(a, b, -1.0, nmsh);
    // Now: a = r(l) == (V_out-V_in)(l)
    *r2 = DDOT(n, a, 1, a, 1)? / nmsh as f64;

    if *r2 < tr2 || r#in == itmax {
        if *r2 < tr2 {
            *conv = true;
        }
        // Convergence achieved or last iteration
        return Ok(());
    }
    //
    if id == 1 {
        trns(b, a, beta, nmsh);
        // id=1, simple mixing: b = beta*a+ (1-beta)*b
        return Ok(());
    } else if !(1..=3).contains(&id) || r#in < 1 {
        let text = formatted("(' *** stop in dmixp *** id,in = ',2i6 )", &[id, r#in], &[]);
        output.write_all(text.as_bytes())?;
    }

    if r#in == 1 {
        // First iteration: allocate working space
        for vector in [&mut *c, &mut *d, &mut *a1, &mut *a2, &mut *b1, &mut *b2] {
            *vector = vec![0.0; nmsh];
        }

        DCOPY(n, a, 1, a1, 1)?;
        DCOPY(n, b, 1, b1, 1)?;
        // a1 = r(l-1),  b1 = V_in(l-1)
        trns(b, a, beta, nmsh);
        // Simple mixing: b = beta*a+ (1-beta)*b
        return Ok(());
    }

    for i in 0..nmsh {
        c[i] = a1[i] - a[i];
    }
    // Now: c = r(l-1)-r(l)

    let d11 = DDOT(n, c, 1, c, 1)?;
    let rd1m = DDOT(n, a, 1, c, 1)?;

    if id == 3 && r#in > 2 {
        for i in 0..nmsh {
            d[i] = a2[i] - a[i];
        }
        // Now: d = r(l-2)-r(l)

        let d22 = DDOT(n, d, 1, d, 1)?;
        let d12 = DDOT(n, c, 1, d, 1)?;
        let rd2m = DDOT(n, a, 1, d, 1)?;
        let aa2 = d11 * d22;
        let det = aa2 - d12 * d12;
        let dett = det / aa2;
        let (t1, t2) = if dett.abs() < detol {
            (-rd1m / d11, 0.0)
        } else {
            (
                (-rd1m * d22 + rd2m * d12) / det,
                (rd1m * d12 - rd2m * d11) / det,
            )
        };
        // Write the new input vector on c
        for i in 0..nmsh {
            c[i] = (1.0 - t1 - t2) * b[i]
                + (t1 * b1[i] + t2 * b2[i])
                + beta * (a[i] + t1 * c[i] + t2 * d[i]);
        }
    } else {
        // t1 = theta1   (eq 4.8)
        let t1 = -rd1m / d11;
        // Write the new input vector on c
        for i in 0..nmsh {
            c[i] = (1.0 - t1) * b[i] + t1 * b1[i] + beta * (a[i] + t1 * c[i]);
        }
    }

    // Save a1=r(l-1), a2=r(l-2), b1=V_in(l-1), b2=V_in(l-2), for next iteration

    if id == 3 {
        DCOPY(n, b1, 1, b2, 1)?;
        DCOPY(n, a1, 1, a2, 1)?;
    }
    DCOPY(n, a, 1, a1, 1)?;
    DCOPY(n, b, 1, b1, 1)?;

    // Copy the new input vector on b

    DCOPY(n, c, 1, b, 1)?;
    Ok(())
}

/// trns calculates a(i)=a(i)+c*b(i) for i=1,n
/// b(i) and n remain unchanged
fn trns(a: &mut [f64], b: &[f64], c: f64, n: usize) {
    for i in 0..n {
        a[i] += c * b[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The iterations for the fixed point (1, -2, 0.5) of a linear map, the
    /// number of the last one and the mean square of its difference.
    fn iterate(id: i32, tr2: f64, itmax: i32) -> ([f64; 3], i32, f64, bool) {
        let fixed = [1.0, -2.0, 0.5];
        let slope = [0.5, -0.25, -0.25];
        let (mut b, mut saved) = ([0.0; 3], Saved::default());
        let (mut r2, mut conv) = (0.0, false);
        for iteration in 1.. {
            let mut a = [0.0; 3];
            for i in 0..3 {
                a[i] = fixed[i] + slope[i] * (b[i] - fixed[i]);
            }
            dmixp(
                3,
                &mut a,
                &mut b,
                0.5,
                tr2,
                iteration,
                id,
                &mut r2,
                &mut conv,
                itmax,
                &mut saved,
                &mut Vec::new(),
            )
            .unwrap();
            if conv || iteration == itmax {
                return (b, iteration, r2, conv);
            }
        }
        unreachable!()
    }

    #[test]
    fn two_older_iterations_solve_a_map_with_two_slopes() {
        // The residuals of a linear map with two different slopes span two
        // dimensions, so that the fourth input is the fixed point.
        let (b, iteration, r2, conv) = iterate(3, 1.0e-24, 50);
        assert!(conv && iteration == 4 && r2 < 1.0e-24);
        for (b, fixed) in b.iter().zip([1.0, -2.0, 0.5]) {
            assert!((b - fixed).abs() < 1.0e-12);
        }
        // One older iteration needs more steps, and simple mixing has the
        // factors 1 - 0.5 (1 - slope) = 0.75 and 0.375.
        assert!(iterate(2, 1.0e-20, 50).1 > 4);
        let (b, _, r2, conv) = iterate(1, 1.0e-20, 4);
        assert!(!conv);
        let expected = [1.0 - 0.75_f64.powi(3), -2.0 * (1.0 - 0.375_f64.powi(3))];
        assert!((b[0] - expected[0]).abs() < 1.0e-15 && (b[1] - expected[1]).abs() < 1.0e-15);
        // The difference is that before the last mixing: (slope - 1) times
        // the errors 1, 2 and 0.5 with their factors.
        let (x, y) = (0.75_f64.powi(6) * 0.25, 0.375_f64.powi(6) * 1.5625);
        assert!((r2 - (x + y * (4.0 + 0.25)) / 3.0).abs() < 1.0e-15);
    }

    #[test]
    fn a_wrong_method_is_reported() {
        let (mut a, mut b, mut output) = ([1.0], [0.0], Vec::new());
        let (mut r2, mut conv) = (0.0, false);
        dmixp(
            1,
            &mut a,
            &mut b,
            0.5,
            0.0,
            1,
            4,
            &mut r2,
            &mut conv,
            9,
            &mut Saved::default(),
            &mut output,
        )
        .unwrap();
        assert_eq!(output, b" *** stop in dmixp *** id,in =      4     1\n");
        assert_eq!((b, r2, conv), ([0.5], 1.0, false));
    }
}
