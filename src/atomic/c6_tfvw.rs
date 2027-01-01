//! QE 7.6 atomic/src/c6_tfvw.f90, Copyright (C) 2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31. Revised 2027-01-01.
//!
//! The coefficient C6 from the response of the density in the Thomas-Fermi
//! and von Weizsaecker approximation. The point i of the original has the
//! index i-1. The tests of the ion and the loop over the frequencies, which
//! the original repeats in c6_dft, are functions for both. The weight
//! vw_lambda of the gradient term is 1 and does not appear.
//!
//! Deviations: dvxc_dn returns the derivative of the xc-potential, which the
//! original computes but never copies to its result. A density without a
//! point below 1.e-30 or, in c6_tfvw, with a zero is an error.

use super::{
    ascheq::ascheq,
    ld1inc::{Ld1inc, LogGrid, points},
};
use crate::{
    constants::{BOHR_RADIUS_ANGS, e2, fpi, pi},
    diagnostics::QeError,
    fortran::{
        Complex64,
        formatted_write::formatted,
        stream::{self, Result},
    },
    precision::{
        complex_difference, complex_from_real, complex_product, complex_quotient, complex_sum,
        real_complex_product, square,
    },
    xc::{funct::Funct, wrapper_d_lda::dmxc},
};
use std::io::Write;

/// C6 from the polarizability with the TFvW approximation
pub fn c6_tfvw(ld1: &mut Ld1inc, funct: &mut Funct, output: &mut impl Write) -> Result<()> {
    let title = "(/,/,/,5x,10('-'),' Compute C6 from polarizability with TFvW approx.',10('-'),/)";
    output.write_all(formatted(title, &[], &[]).as_bytes())?;
    //
    let grid = points(&ld1.grid)?;
    let mut rho = ld1.rho[0][..grid.mesh].to_vec();
    remove_volume_element(&grid.r, &mut rho);
    drop(grid);
    //
    let mesh_save = ld1.grid.mesh;
    let mesh = occupied_mesh(&rho)?;
    ld1.grid.mesh = Some(mesh as i32);
    closed_shells("c6_tfvw", ld1)?;
    if rho[..mesh].contains(&0.0) {
        return Err("c6_tfvw: a density with zeros is not supported".into());
    }
    let grid = points(&ld1.grid)?;
    //
    // compute unperturbed effective potential
    //
    let zeros = vec![0.0; mesh];
    let (mut y, mut yy, mut veff) = (zeros.clone(), zeros.clone(), zeros);
    veff_of_rho(mesh, grid.dx, &grid.r, &grid.r2, &rho, &mut y, &mut veff);
    //
    // check that veff and y are what we think
    //
    let (n, l) = (1, 0);
    let mut e = -1.0e-7;
    let mut charge = 0.0;
    let ze2 = -ld1.zed * e2;
    let thresh = 1.0e-14;

    for i in 0..mesh {
        charge += rho[i] * fpi * grid.r2[i] * grid.r[i] * grid.dx;
    }
    ascheq(n, l, &mut e, mesh, &ld1.grid, &veff, ze2, thresh, &mut yy)?;

    let mut error = 0.0;
    for i in 0..mesh {
        error += square(y[i] - yy[i] / grid.sqr[i] * charge.sqrt()) * grid.r2[i] * grid.dx;
    }
    if error > 1.0e-8 {
        return Err(QeError {
            routine: "c6_tfvw",
            message: "auxiliary funtions veff(r) and y(r) are inaccurate",
            code: 1,
        }
        .into());
    }
    //
    let zed = ld1.zed;
    let mut dy = vec![Complex64::default(); mesh];
    polarizability(
        "freq-pol.dat",
        " (in A^3) --->",
        &grid,
        &rho,
        true,
        funct,
        |u, dvscf, drho| {
            //
            // solve Sternheimer equation for the auxiliary wavefunction
            //
            let l = 1;
            sternheimer(
                u, l, mesh, grid.dx, &grid.r, &grid.sqr, &grid.r2, &veff, zed, &y, dvscf, &mut dy,
            )?;
            // compute drho of r
            //
            drho_of_r(mesh, &grid.r, &grid.r2, &y, &dy, drho);
            Ok(())
        },
        output,
    )?;

    drop(grid);
    ld1.grid.mesh = mesh_save;
    Ok(())
}

/// TFvW converts a copy before counting points. DFT converts the rebuilt
/// density in place on the shorter grid, after solving for the orbitals.
pub(super) fn remove_volume_element(r: &[f64], rho: &mut [f64]) {
    for (i, &r) in r.iter().enumerate() {
        rho[i] /= fpi * square(r);
    }
}

/// The number of points with a density, and one more.
pub(super) fn occupied_mesh(rho: &[f64]) -> Result<usize> {
    let counter = 1 + rho.iter().filter(|&&rho| rho > 1.0e-30).count();
    if counter > rho.len() {
        return Err("c6: the density does not vanish at the end of the grid".into());
    }
    Ok(counter)
}

/// The errors for ions that have no spherical response.
pub(super) fn closed_shells(routine: &'static str, ld1: &Ld1inc) -> Result<()> {
    let failure = |message, code| QeError {
        routine,
        message,
        code,
    };
    if ld1.lsd != 0 {
        return Err(failure("implemented only for non-magnetic ions", ld1.lsd).into());
    }
    let csi = (0..ld1.nwf).all(|i| {
        let l = ld1.ll[i];
        (0..=3).contains(&l) && ld1.oc[i] == f64::from(4 * l + 2)
    });
    if !csi {
        return Err(failure("implemented only for closed-shell ions", 1).into());
    }
    Ok(())
}

/// The static polarizability, the file with the polarizabilities at
/// imaginary frequencies, and C6 from their integral.
///
/// The argument compute_drho gives the change of the density rho for a
/// frequency u and a potential. The text unit follows the first value of
/// the static polarizability.
pub(super) fn polarizability(
    filename: &str,
    unit: &str,
    grid: &LogGrid<'_>,
    rho: &[f64],
    l_add_tf_term: bool,
    funct: &mut Funct,
    mut compute_drho: impl FnMut(f64, &[f64], &mut [f64]) -> Result<()>,
    output: &mut impl Write,
) -> Result<()> {
    let mesh = grid.mesh;
    let zeros = vec![0.0; mesh];
    //
    // initialize external perturbation (electric field)
    //
    let mut dvpot = zeros.clone();
    init_dpot(&grid.r, mesh, &mut dvpot);
    //
    // derivative of xc-potential
    //
    let mut dvxc = zeros.clone();
    dvxc_dn(mesh, rho, &mut dvxc, funct)?;
    //
    let text = "(5x,'Frequency dependent polarizability is written into freq-pol.dat',/)";
    output.write_all(formatted(text, &[], &[]).as_bytes())?;

    let mut c6 = 0.0;

    let mut file = stream::open(filename.as_bytes())?;
    let text = "(15x,'    u          alpha(angstrom)       alpha(a.u.)  ',/)";
    file.write_all(formatted(text, &[], &[]).as_bytes())?;
    //
    let Nu = 230;
    let Nc = 50;
    let du1 = 0.1;
    let du2 = 0.25;
    let mut u = -du1;
    //
    // Every frequency starts from the potential of the one before.
    let mut dvscf = dvpot.clone();
    let (mut drho, mut dvhx, mut pp) = (zeros.clone(), zeros.clone(), zeros);
    for iu in 0..=Nu {
        u += if iu <= Nc { du1 } else { du2 };
        // a constant with single precision
        let beta = f64::from(0.05_f32);
        let mut dalpha = 1.0e99;
        let mut alpha = 0.0;
        while dalpha > 1.0e-9 {
            compute_drho(u, &dvscf, &mut drho)?;
            //
            // compute dv of drho
            //
            dv_of_drho(
                mesh,
                grid.dx,
                &grid.r,
                &grid.r2,
                rho,
                &drho,
                &mut dvhx,
                &dvxc,
                &mut pp,
                l_add_tf_term,
            );
            //
            // mix
            //
            for i in 0..mesh {
                dvscf[i] += beta * (dvpot[i] + dvhx[i] - dvscf[i]);
            }
            dalpha = f64::abs(alpha + pp[mesh - 1]);
            alpha = -pp[mesh - 1];
        }

        let values = [u, pp[mesh - 1] * BOHR_RADIUS_ANGS.powi(3), pp[mesh - 1]];
        let row = formatted("(17x,f8.4,3x,es14.6,9x,es14.6)", &[], &values);
        file.write_all(row.as_bytes())?;
        if iu == 0 {
            let format =
                format!("(5x,'Static polarizability: ',f10.5,'{unit}',f10.5,'  (in e^2a0^3)')");
            output.write_all(formatted(&format, &[], &values[1..]).as_bytes())?;
        }

        let factor = if iu == 0 {
            0.5 * du1
        } else if iu < Nc {
            du1
        } else if iu == Nc {
            0.5 * (du1 + du2)
        } else if iu < Nu {
            du2
        } else {
            0.5 * du2
        };
        c6 += factor * alpha * alpha;
    }
    file.flush()?;

    c6 = c6 * 3.0 / pi;

    let text = "(/,5x,'C6 coefficient in units [e2*a0**5]',f12.6)";
    output.write_all(formatted(text, &[], &[c6 / e2]).as_bytes())?;
    //
    let text = "(/,5x,20('-'),' End of C6 calculation ',20('-'),/)";
    output.write_all(formatted(text, &[], &[]).as_bytes())?;
    Ok(())
}

/// compute unperturbed auxiliary wavefunction y and
/// the corresponding effective potential veff
pub fn veff_of_rho(
    mesh: usize,
    dx: f64,
    r: &[f64],
    r2: &[f64],
    rho: &[f64],
    y: &mut [f64],
    veff: &mut [f64],
) {
    //
    // compute auxiliary wavefunction y
    //
    for i in 0..mesh {
        y[i] = (rho[i] * r[i] * fpi).sqrt();
    }
    //
    // compute effective potential veff
    //
    let mut vold = vec![0.0; mesh];
    let dx2 = dx * dx;
    let mut error = 1.0;
    while error > 1.0e-9 {
        for i in 1..mesh - 1 {
            veff[i] = (y[i + 1] / y[i] + y[i - 1] / y[i] - 2.0) / dx2
                - (vold[i + 1] * y[i + 1] / y[i] + vold[i - 1] * y[i - 1] / y[i] - 2.0 * vold[i])
                    / 12.0;
        }
        veff[0] = veff[1] + (veff[2] - veff[1]) * (r[0] - r[1]) / (r[2] - r[1]);
        veff[mesh - 1] = (y[mesh - 2] / y[mesh - 1] - 2.0) / dx2
            - (vold[mesh - 2] * y[mesh - 2] / y[mesh - 1] - 2.0 * vold[mesh - 1]) / 12.0;
        //
        // the routine that integrates the Sh.Eq. requires that v(mesh) is an upper bound
        //
        veff[mesh - 1] = veff[mesh - 1].max(veff[mesh - 2]);
        //
        error = 0.0;
        for i in 0..mesh {
            error += (veff[i] - vold[i]).abs();
            vold[i] = veff[i];
        }
        error /= mesh as f64;
    }
    //
    for i in 0..mesh {
        veff[i] = (veff[i] - 0.25) / r2[i];
    }
}

/// The potential dvhx of the change drho of the density, with the
/// Thomas-Fermi term if l_add_tf_term is true. The last element of pp is the
/// dipole moment of drho.
pub fn dv_of_drho(
    mesh: usize,
    dx: f64,
    r: &[f64],
    r2: &[f64],
    rho: &[f64],
    drho: &[f64],
    dvhx: &mut [f64],
    dvxc: &[f64],
    pp: &mut [f64],
    l_add_tf_term: bool,
) {
    let mut qq = vec![0.0; mesh];

    for i in 0..mesh {
        let dr3 = fpi * r2[i] * r[i] * dx;
        pp[i] = drho[i] * r[i] * dr3 / 3.0;
        qq[i] = drho[i] / r2[i] * dr3 / 3.0;
    }
    for i in 1..mesh {
        pp[i] += pp[i - 1];
    }
    for i in (0..mesh - 1).rev() {
        qq[i] += qq[i + 1];
    }
    for i in 0..mesh {
        dvhx[i] = e2 * (pp[i] / r2[i] + qq[i] * r[i]); // Hartree term
    }

    // add TF term
    if l_add_tf_term {
        for i in 0..mesh {
            let kf2 = (3.0 * pi * pi * rho[i]).powf(2.0 / 3.0);
            dvhx[i] += e2 / 3.0 * kf2 / rho[i] * drho[i];
        }
    }
    //
    //add xc term
    //
    for i in 0..mesh {
        dvhx[i] += dvxc[i] * drho[i];
    }
}

/// compute the derivative of xc-potential w.r.t local density.
pub fn dvxc_dn(mesh: usize, rho: &[f64], dvxc: &mut [f64], funct: &mut Funct) -> Result<()> {
    let xc_lib = &mut funct.xc_lib;
    if xc_lib.xclib_dft_is(b"gradient")? {
        return Err(QeError {
            routine: "dvxc_dn",
            message: "gradient correction to dvxc not yet implemented",
            code: 1,
        }
        .into());
    }
    //
    // LDA only
    //
    xc_lib.xclib_set_threshold(b"lda", 1.0e-10, None, None)?;
    dmxc(
        &mut xc_lib.params,
        mesh as i32,
        1,
        &rho[..mesh],
        &mut dvxc[..mesh],
        None,
    )?;
    Ok(())
}

/// One contribution to the density. DFT weights each channel before
/// multiplying by the wavefunctions. TFvW has a single unit weight.
pub(super) fn density_response(fac: f64, y: f64, dy: Complex64, r: f64, r2: f64) -> f64 {
    fac * 2.0 * y * dy.re * r / (fpi * r2)
}

/// compute the first order variation of the density from
/// the zeroth and first order auxiliary wavefunctions y and dy
pub fn drho_of_r(
    mesh: usize,
    r: &[f64],
    r2: &[f64],
    y: &[f64],
    dy: &[Complex64],
    drho: &mut [f64],
) {
    for i in 0..mesh {
        drho[i] = density_response(1.0, y[i], dy[i], r[i], r2[i]);
    }
}

/// initialize external potential
pub fn init_dpot(r: &[f64], mesh: usize, dvpot: &mut [f64]) {
    for i in 0..mesh {
        dvpot[i] = -e2 * r[i];
    }
}

/// solve the sternheimer equation for imaginary frequency
/// in radial coordinates by Numerov method
///
/// y is the unperturbed function in the potential vpot, from which its
/// energy is subtracted. dy is the change of the angular momentum l for the
/// perturbation dvpot with the frequency u. The angular momentum ll of y,
/// which the original does not use, is not an argument.
pub fn sternheimer(
    u: f64,
    l: i32,
    mesh: usize,
    dx: f64,
    r: &[f64],
    sqr: &[f64],
    r2: &[f64],
    vpot: &[f64],
    zed: f64,
    y: &[f64],
    dvpot: &[f64],
    dy: &mut [Complex64],
) -> Result<()> {
    let real = complex_from_real::<f64>;
    let one = real(1.0);
    let ddx12 = dx * dx / 12.0;
    let sqlhf = square(f64::from(l) + 0.5);
    let x2l2 = f64::from(2 * l + 2);
    let e = Complex64 { re: 0.0, im: u };
    //
    // set up the f-function and determine the position of its last
    // change of sign
    // f < 0 (approximatively) means classically allowed   region
    // f > 0         "           "        "      forbidden   "
    //
    let mut icl = 1;
    let real_f = |i: usize| ddx12 * (r2[i] * vpot[i]);
    for i in 1..mesh {
        let f = real_f(i);
        if f != f.copysign(real_f(i - 1)) && f > 0.0 {
            icl = i;
        }
    }
    if icl + 1 >= mesh {
        return Err("sternheimer: the grid ends at the classical turning point".into());
    }

    let mut f = vec![Complex64::default(); mesh];
    let mut g = vec![0.0; mesh];
    for i in 0..mesh {
        let kinetic = real_complex_product(r2[i], complex_difference(real(vpot[i]), e));
        f[i] = real_complex_product(ddx12, complex_sum(real(sqlhf), kinetic));
        f[i] = complex_difference(one, f[i]);
        g[i] = ddx12 * r2[i] * dvpot[i] * y[i];
    }
    // The terms (12-10 f(i)) u(i) and - f(j) u(j) of the integrations.
    let centre = |u: &[Complex64], i: usize| {
        let factor = complex_difference(real(12.0), real_complex_product(10.0, f[i]));
        complex_product(factor, u[i])
    };
    let step = |u: &[Complex64], i: usize, j: usize| {
        complex_difference(centre(u, i), complex_product(f[j], u[j]))
    };
    let gg = |i: usize| real(g[i + 1] + 10.0 * g[i] + g[i - 1]);
    // Both solutions start at the origin and at the outer boundary and
    // match at icl. The second integration includes the source gg and
    // subtracts multiples of the normalized homogeneous solution yy.
    let start = |i: usize| real(r[i].powi(l + 1) * (1.0 - 2.0 * zed * r[i] / x2l2) / sqr[i]);
    let integrate = |u: &mut [Complex64], yy: Option<&[Complex64]>| {
        let advance = |u: &[Complex64], i: usize, previous: usize, next: usize| {
            let value = step(u, i, previous);
            let value = if yy.is_some() {
                complex_sum(value, gg(i))
            } else {
                value
            };
            complex_quotient(value, f[next])
        };
        let match_at_icl = |u: &mut [Complex64], range: std::ops::Range<usize>| {
            if let Some(yy) = yy {
                let fac = complex_difference(u[icl], one);
                subtract(&mut u[range.clone()], fac, &yy[range]);
            } else {
                let fac = complex_quotient(one, u[icl]);
                scale(&mut u[range], fac);
            }
        };

        (u[0], u[1]) = (start(0), start(1));
        for i in 1..icl {
            u[i + 1] = advance(u, i, i - 1, i + 1);
        }
        match_at_icl(u, 0..icl + 1);

        // QE uses yy(mesh) in both cases, including after rescaling yy.
        u[mesh - 1] = real(dx);
        let last = centre(yy.unwrap_or(u), mesh - 1);
        u[mesh - 2] = complex_quotient(last, f[mesh - 2]);
        for i in (icl + 1..mesh - 1).rev() {
            u[i - 1] = advance(u, i, i + 1, i - 1);
            if modulus(u[i - 1]) > 1.0e6 {
                if let Some(yy) = yy {
                    if modulus(yy[i - 1]) > 1.0e-12 {
                        let fac = complex_quotient(complex_difference(u[i - 1], one), yy[i - 1]);
                        subtract(&mut u[i - 1..], fac, &yy[i - 1..]);
                    } else {
                        u[i - 1..].fill(real(0.0));
                    }
                } else {
                    let fac = complex_quotient(one, u[i - 1]);
                    scale(&mut u[i - 1..], fac);
                }
            }
        }
        match_at_icl(u, icl..mesh);
    };
    let mut yy = vec![Complex64::default(); mesh];
    let dy = &mut dy[..mesh];
    integrate(&mut yy, None);
    integrate(dy, Some(&yy));
    //
    // step 3) chose the proper combination of dy and yy so that the
    //         inhomogeneous equation is satisfied also in icl
    let i = icl;
    let residual = |u: &[Complex64]| {
        let u_before = complex_product(f[i - 1], u[i - 1]);
        complex_difference(step(u, i, i + 1), u_before)
    };
    let aa = complex_sum(residual(dy), gg(i));
    let bb = residual(&yy);
    let fac = complex_quotient(aa, bb);
    subtract(dy, fac, &yy);
    Ok(())
}

/// Multiply the function yy with fac.
fn scale(yy: &mut [Complex64], fac: Complex64) {
    for yy in yy {
        *yy = complex_product(*yy, fac);
    }
}

/// Subtract the function yy times fac from dy.
fn subtract(dy: &mut [Complex64], fac: Complex64, yy: &[Complex64]) {
    for (dy, &yy) in dy.iter_mut().zip(yy) {
        *dy = complex_difference(*dy, complex_product(fac, yy));
    }
}

fn modulus(z: Complex64) -> f64 {
    z.re.hypot(z.im)
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::{bare_atom, coulomb_grid, functional};
    use super::*;
    use crate::ph::io_dyn_mat::tests::Scratch;

    #[test]
    fn removing_the_volume_element_changes_the_mesh_cutoff() {
        let r = [0.5, 1.0, 2.0];
        let mut rho = [fpi, 2.0e-30, 1.0e-30, 9.0];
        // DFT counts the radial density, excluding the point at the cutoff.
        assert_eq!(occupied_mesh(&rho[..r.len()]).unwrap(), 3);
        remove_volume_element(&r, &mut rho);
        // TFvW counts the density per unit volume.
        assert_eq!(occupied_mesh(&rho[..r.len()]).unwrap(), 2);
        assert_eq!(rho[0], 4.0);
        assert_eq!(rho[3], 9.0);
    }

    #[test]
    fn the_response_of_an_oscillator_is_known_for_all_frequencies() {
        // The ground state r exp(-r**2/2) of the potential r**2 has the
        // energy 3. The dipole field changes it by its product with r, a
        // level at 5, times 2/(2-iu).
        let radial_grid = coulomb_grid(1.0);
        let grid = points(&radial_grid).unwrap();
        let mesh = grid.r.iter().filter(|&&r| r < 7.0).count();
        let vpot: Vec<_> = grid.r2.iter().map(|r2| r2 - 3.0).collect();
        let y: Vec<_> = (0..mesh)
            .map(|i| grid.r[i] * (-0.5 * grid.r2[i]).exp() / grid.sqr[i])
            .collect();
        let mut dvpot = vec![0.0; mesh];
        init_dpot(&grid.r, mesh, &mut dvpot);
        let mut dy = vec![Complex64::default(); mesh];
        for u in [0.0, 1.0, 5.0, 50.0] {
            sternheimer(
                u, 1, mesh, grid.dx, &grid.r, &grid.sqr, &grid.r2, &vpot, 0.0, &y, &dvpot, &mut dy,
            )
            .unwrap();
            let (re, im) = (4.0 / (4.0 + u * u), 2.0 * u / (4.0 + u * u));
            // The last points have the starting value dx.
            for i in (0..mesh).filter(|&i| grid.r[i] < 4.0) {
                let dy0 = grid.r[i] * y[i];
                assert!((dy[i].re - re * dy0).abs() < 1.0e-7, "{u} {i}");
                assert!((dy[i].im - im * dy0).abs() < 1.0e-7, "{u} {i}");
            }
        }
        // A turning point needs a point behind it.
        let vpot: Vec<_> = (0..mesh).map(|i| i as f64 - mesh as f64 + 1.5).collect();
        let error = sternheimer(
            0.0, 1, mesh, grid.dx, &grid.r, &grid.sqr, &grid.r2, &vpot, 0.0, &y, &dvpot, &mut dy,
        );
        assert!(error.is_err());
    }

    #[test]
    fn hydrogen_has_the_static_polarizability_4_5() {
        // The first-order function of 1s is (r+r**2/2) times 1s.
        let radial_grid = coulomb_grid(1.0);
        let grid = points(&radial_grid).unwrap();
        let mesh = grid.mesh;
        let zeros = vec![0.0; mesh];
        let rho: Vec<_> = grid.r.iter().map(|r| (-2.0 * r).exp() / pi).collect();
        let (mut y, mut veff) = (zeros.clone(), zeros.clone());
        veff_of_rho(mesh, grid.dx, &grid.r, &grid.r2, &rho, &mut y, &mut veff);
        for (i, &r) in grid.r.iter().enumerate() {
            let u = 2.0 * r * (-r).exp();
            assert!((y[i] * grid.sqr[i] - u).abs() < 1.0e-14);
            // The step r dx is too long for the points far outside.
            if i < 1000 {
                let error = veff[i] - (1.0 - 2.0 / r);
                assert!(error.abs() < 1.0e-6 * (1.0 + 2.0 / r), "{i}");
            }
        }
        let vpot: Vec<_> = grid.r.iter().map(|r| 1.0 - 2.0 / r).collect();
        let (mut dvpot, mut drho) = (zeros.clone(), zeros.clone());
        init_dpot(&grid.r, mesh, &mut dvpot);
        let mut dy = vec![Complex64::default(); mesh];
        sternheimer(
            0.0, 1, mesh, grid.dx, &grid.r, &grid.sqr, &grid.r2, &vpot, 1.0, &y, &dvpot, &mut dy,
        )
        .unwrap();
        drho_of_r(mesh, &grid.r, &grid.r2, &y, &dy, &mut drho);
        let (mut dvhx, mut pp) = (zeros.clone(), zeros.clone());
        dv_of_drho(
            mesh, grid.dx, &grid.r, &grid.r2, &rho, &drho, &mut dvhx, &zeros, &mut pp, false,
        );
        assert!((pp[mesh - 1] - 4.5).abs() < 1.0e-7);
        // Far outside the potential is that of a dipole, e2 4.5/r**2.
        let far = mesh - 30;
        assert!((dvhx[far] * grid.r2[far] / 9.0 - 1.0).abs() < 1.0e-7);
    }

    #[test]
    fn the_local_terms_of_the_potential_are_added() {
        // One point with the density rho, drho=1 and dvxc=0.5 has
        // pp = fpi r**4 dx/3, qq = fpi r dx/3 and kf2/rho.
        let (r, dx, rho) = (2.0_f64, 0.01, 0.125);
        let mut potential = [[0.0]; 2];
        let mut pp = [0.0];
        for (dvhx, tf) in potential.iter_mut().zip([false, true]) {
            dv_of_drho(
                1,
                dx,
                &[r],
                &[r * r],
                &[rho],
                &[1.0],
                dvhx,
                &[0.5],
                &mut pp,
                tf,
            );
        }
        let hartree = 2.0 * 2.0 * fpi * r * r * dx / 3.0;
        assert!((pp[0] - fpi * 16.0 * dx / 3.0).abs() < 1.0e-14);
        assert!((potential[0][0] - hartree - 0.5).abs() < 1.0e-14);
        let tf = 2.0 / 3.0 * (3.0 * pi * pi).powf(2.0 / 3.0) / rho.cbrt();
        assert!((potential[1][0] - potential[0][0] - tf).abs() < 1.0e-13);
    }

    #[test]
    fn the_derivative_of_the_slater_potential_is_known() {
        // vx = -2 (3 rho/pi)**(1/3) Ry, and its derivative is vx/(3 rho).
        let rho = [0.5, 0.01, 0.0];
        let mut dvxc = [9.0; 3];
        dvxc_dn(3, &rho, &mut dvxc, &mut functional("SLA-NOC")).unwrap();
        for (rho, dvxc) in rho.into_iter().zip(dvxc).take(2) {
            let vx = -2.0 * (3.0 * rho / pi).powf(1.0 / 3.0);
            assert!((dvxc / (vx / (3.0 * rho)) - 1.0).abs() < 1.0e-6);
        }
        assert_eq!(dvxc[2], 0.0);
        let error = dvxc_dn(3, &rho, &mut dvxc, &mut functional("PBE")).unwrap_err();
        assert_eq!(
            error.to_string(),
            "dvxc_dn: gradient correction to dvxc not yet implemented (1)"
        );
    }

    #[test]
    fn one_oscillator_gives_the_coefficient_of_london() {
        // alpha(iu) = 4/(1+u**2) has the integral 3/pi int(alpha**2) = 12,
        // or 6 in units of e2. The sum over the frequencies has this value
        // and 1.8e-5.
        let scratch = Scratch::new("c6");
        let path = scratch.file("freq.dat");
        let radial_grid = coulomb_grid(1.0);
        let grid = points(&radial_grid).unwrap();
        let mut calls = 0;
        let mut output = Vec::new();
        polarizability(
            path.to_str().unwrap(),
            " (unit)",
            &grid,
            &vec![0.0; grid.mesh],
            false,
            &mut functional("SLA-PZ"),
            |u, _, drho| {
                // The dipole moment of one point.
                let i = 700;
                let dr3 = fpi * grid.r2[i] * grid.r[i] * grid.dx;
                drho[i] = 4.0 / (1.0 + u * u) * 3.0 / (grid.r[i] * dr3);
                calls += 1;
                Ok(())
            },
            &mut output,
        )
        .unwrap();
        // The second step finds no change.
        assert_eq!(calls, 2 * 231);
        let expected = [
            "     Frequency dependent polarizability is written into freq-pol.dat\n\n",
            "     Static polarizability:    0.59274 (unit)   4.00000  (in e^2a0^3)\n\n",
            "     C6 coefficient in units [e2*a0**5]    6.000018\n\n",
            "     -------------------- End of C6 calculation --------------------\n\n",
        ];
        assert_eq!(String::from_utf8(output).unwrap(), expected.concat());
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 233);
        let title = "                   u          alpha(angstrom)       alpha(a.u.)";
        assert_eq!((lines[0].trim_end(), lines[1]), (title, ""));
        let first = "                   0.0000     5.927388E-01           4.000000E+00";
        let last = "                  50.0000     2.370007E-04           1.599360E-03";
        assert_eq!((lines[2], lines[232]), (first, last));
        let frequency = |iu: usize| lines[iu + 2].split_whitespace().next().unwrap();
        assert_eq!([49, 50, 51].map(frequency), ["4.9000", "5.0000", "5.2500"]);
    }

    #[test]
    fn open_shells_and_magnetic_ions_are_errors() {
        let mut ld1 = bare_atom(2.0, &[(1, 2.0, 1), (2, 6.0, 1), (3, 10.0, 1), (4, 14.0, 1)]);
        closed_shells("c6_dft", &ld1).unwrap();
        ld1.oc[1] = 5.0;
        let error = closed_shells("c6_dft", &ld1).unwrap_err().to_string();
        assert_eq!(error, "c6_dft: implemented only for closed-shell ions (1)");
        ld1.lsd = 1;
        let error = closed_shells("c6_tfvw", &ld1).unwrap_err().to_string();
        assert_eq!(error, "c6_tfvw: implemented only for non-magnetic ions (1)");
        assert_eq!(occupied_mesh(&[1.0, 1.0e-20, 1.0e-31, 0.0]).unwrap(), 3);
        assert!(occupied_mesh(&[1.0, 1.0]).is_err());
    }
}
