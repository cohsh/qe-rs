//! Gradient correction to the exchange-correlation potential of a density
//! response, QE 7.6. LR_Modules/dgradcorr.f90, Copyright (C) 2001-2016
//! Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spin channel. The collinear spin-polarized and noncollinear branches
//! are not included.

#![allow(
    non_upper_case_globals,
    clippy::too_many_arguments,
    reason = "Keep the original parameter names and argument list"
)]

use crate::cell::dot;
use crate::fortran::Complex64 as Z;
use crate::precision::{
    complex_difference, complex_real_product, complex_sum, real_complex_product,
};
use crate::pw::electrons::{Result, StationaryIons};
use crate::pw::fft_scalar_FFTW::storage;

/// Add to dvxc the gradient correction of the potential that is linear in
/// drho, in Ry. drho and dvxc are the periodic parts of fields with the
/// phase exp(iqr), xq is in units of 2 pi / alat, grho is the gradient of
/// rho and the derivatives of the functional are those of setup_dgc.
pub fn dgradcorr(
    ions: &StationaryIons,
    rho: &[f64],
    grho: &[[f64; 3]],
    dvxc_rr: &[f64],
    dvxc_sr: &[f64],
    dvxc_ss: &[f64],
    dvxc_s: &[f64],
    xq: [f64; 3],
    drho: &[Z],
    nspin: usize,
    nspin0: usize,
    dvxc: &mut [Z],
) -> Result<()> {
    const epsr: f64 = 1.0e-6;
    const epsg: f64 = 1.0e-10;
    if nspin < nspin0 || !(1..=4).contains(&nspin) {
        return Err("dgradcorr: incorrect number of spin components".into());
    }
    if nspin != 1 || nspin0 != 1 {
        return Err("dgradcorr: spin polarization is not ported".into());
    }
    let nnr = ions.basis.nnr();
    for length in [
        rho.len(),
        grho.len(),
        dvxc_rr.len(),
        dvxc_sr.len(),
        dvxc_ss.len(),
        dvxc_s.len(),
        drho.len(),
        dvxc.len(),
    ] {
        storage(length, nnr)?;
    }
    let gdrho = ions.fft_qgradient(drho, xq)?;
    let mut h = vec![[Z::default(); 3]; nnr];
    for k in 0..nnr {
        let grho2 = dot(grho[k], grho[k]);
        if rho[k].abs() > epsr && grho2 > epsg {
            let s1 = complex_sum(
                complex_sum(
                    real_complex_product(grho[k][0], gdrho[k][0]),
                    real_complex_product(grho[k][1], gdrho[k][1]),
                ),
                real_complex_product(grho[k][2], gdrho[k][2]),
            );
            // Linear variation of the first term.
            dvxc[k] = complex_sum(
                complex_sum(dvxc[k], real_complex_product(dvxc_rr[k], drho[k])),
                real_complex_product(dvxc_sr[k], s1),
            );
            let along = complex_sum(
                real_complex_product(dvxc_sr[k], drho[k]),
                real_complex_product(dvxc_ss[k], s1),
            );
            for ipol in 0..3 {
                h[k][ipol] = complex_sum(
                    complex_real_product(along, grho[k][ipol]),
                    real_complex_product(dvxc_s[k], gdrho[k][ipol]),
                );
            }
        }
    }
    // Linear variation of the second term.
    let dh = ions.fft_qgraddot(&h, xq)?;
    for (z, &term) in dvxc.iter_mut().zip(&dh) {
        *z = complex_difference(*z, term);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::dfpt::setup_dmuxc;
    use super::super::setup_dgc::{GradientResponse, setup_dgc};
    use super::*;
    use crate::constants::tpi;
    use crate::precision::complex_product;
    use crate::pw::electrons::Density;
    use crate::pw::read_cards_module::read_cards;
    use crate::pw::read_namelists_module::split_input;
    use std::path::Path;

    fn crystal(input_dft: &str) -> Result<StationaryIons> {
        let text = include_str!("../../tests/pw/ar.in").replace("'PZ'", input_dft);
        let (params, cards) = split_input(&text)?;
        read_cards(&cards, &params, Path::new("tests/fixtures/upf"))
    }

    /// Superposed atomic charges on a uniform background that keeps the
    /// density away from the cutoffs of the functional.
    fn density(ions: &StationaryIons) -> Result<Density> {
        let background = 0.2;
        let mut rho = ions.potinit()?;
        for r in &mut rho.of_r {
            *r += background;
        }
        rho.of_g[0].re += background;
        assert!(rho.of_r.iter().all(|&r| r > 0.5 * background));
        Ok(rho)
    }

    fn derivatives(ions: &StationaryIons, rho: &Density) -> Result<GradientResponse> {
        let mut params = ions.dft.clone();
        let gc = setup_dgc(ions, &mut params, rho)?.ok_or("no gradient correction")?;
        assert_eq!(params.rho_threshold_gga, 1.0e-10);
        assert_eq!(params.grho_threshold_gga, 1.0e-10);
        Ok(gc)
    }

    fn response(
        ions: &StationaryIons,
        gc: &GradientResponse,
        xq: [f64; 3],
        drho: &[Z],
    ) -> Result<Vec<Z>> {
        let mut dvxc = vec![Z::default(); drho.len()];
        dgradcorr(
            ions,
            &gc.rho,
            &gc.grho,
            &gc.dvxc_rr,
            &gc.dvxc_sr,
            &gc.dvxc_ss,
            &gc.dvxc_s,
            xq,
            drho,
            1,
            1,
            &mut dvxc,
        )?;
        Ok(dvxc)
    }

    #[test]
    fn response_is_the_derivative_of_the_exchange_correlation_potential() -> Result<()> {
        let ions = crystal("'PBE'")?;
        let rho = density(&ions)?;
        let gc = derivatives(&ions, &rho)?;
        let dmuxc = setup_dmuxc(&ions, &rho)?;
        let drho = ions.potinit()?.of_r;
        let field: Vec<Z> = drho.iter().map(|&x| Z::from_real(x)).collect();
        let dv = response(&ions, &gc, [0.0; 3], &field)?;
        let step = 1.0e-4;
        let potential = |sign: f64| -> Result<Vec<f64>> {
            let shifted: Vec<f64> = rho
                .of_r
                .iter()
                .zip(&drho)
                .map(|(&r, &d)| r + sign * step * d)
                .collect();
            Ok(ions.v_xc(&shifted)?.0)
        };
        let (plus, minus) = (potential(1.0)?, potential(-1.0)?);
        // PBE nearly cancels its gradient correction in the linear response of a
        // weakly inhomogeneous density, so that part is judged on its own scale.
        let local: Vec<f64> = dmuxc.iter().zip(&drho).map(|(k, d)| k * d).collect();
        let expected: Vec<f64> = plus
            .iter()
            .zip(&minus)
            .zip(&local)
            .map(|((p, m), l)| (p - m) / (2.0 * step) - l)
            .collect();
        let largest = |values: &[f64]| values.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
        let size = largest(&expected);
        // The truncation error of the difference quotient stays below the allowance.
        assert!(1.0e-4 * size > step * step * largest(&local));
        for (ir, &x) in expected.iter().enumerate() {
            let z = dv[ir];
            assert!(
                (z.re - x).abs() <= 1.0e-4 * size,
                "{ir}: {} {x} {size}",
                z.re
            );
            assert!(z.im.abs() <= 1.0e-12 * largest(&local));
        }
        Ok(())
    }

    #[test]
    fn kernel_is_hermitian_at_a_general_wave_vector() -> Result<()> {
        let ions = crystal("'PBE'")?;
        let rho = density(&ions)?;
        let gc = derivatives(&ions, &rho)?;
        let field = |a: f64, b: f64| -> Vec<Z> {
            (0..ions.basis.nnr())
                .map(|k| Z {
                    re: (a * k as f64 + 0.3).sin(),
                    im: (b * k as f64).cos(),
                })
                .collect()
        };
        let xq = [0.1, -0.2, 0.3];
        let (x, y) = (field(0.7, 1.9), field(1.1, 0.4));
        let kx = response(&ions, &gc, xq, &x)?;
        let ky = response(&ions, &gc, xq, &y)?;
        let inner = |a: &[Z], b: &[Z]| {
            a.iter().zip(b).fold(Z::default(), |sum, (u, v)| {
                complex_sum(sum, complex_product(u.conj(), *v))
            })
        };
        let modulus = |z: Z| z.re.hypot(z.im);
        let size: f64 = x
            .iter()
            .zip(&ky)
            .map(|(&u, &v)| modulus(u) * modulus(v))
            .sum();
        let (left, right) = (inner(&x, &ky), inner(&kx, &y));
        assert!(modulus(left) > 1.0e-6 * size);
        assert!(modulus(complex_difference(left, right)) <= 1.0e-12 * size);
        // The wave vector enters through both derivatives.
        let at_center = response(&ions, &gc, [0.0; 3], &y)?;
        let change = ky
            .iter()
            .zip(&at_center)
            .map(|(&a, &b)| modulus(complex_difference(a, b)))
            .fold(0.0, f64::max);
        assert!(change > 1.0e-6);
        Ok(())
    }

    #[test]
    fn bloch_gradient_and_divergence_of_a_plane_wave_are_exact() -> Result<()> {
        let ions = crystal("'PZ'")?;
        let ig = 5;
        let g = ions.g_vectors()?[ig];
        let mut a = vec![Z::default(); ions.basis.nnr()];
        a[ions.basis.nl()[ig] as usize - 1] = Z::from_real(1.0);
        ions.basis.fft().cfft3d(&mut a, 1)?;
        let xq = [0.1, -0.2, 0.3];
        let tpiba = tpi / ions.cell.alat;
        let k = [0, 1, 2].map(|i: usize| tpiba * (xq[i] + g[i]));
        let times_ik = |k: f64, z: Z| Z {
            re: -k * z.im,
            im: k * z.re,
        };
        let near = |x: Z, y: Z| {
            let error = complex_difference(x, y);
            assert!(error.re.abs() <= 1.0e-12 && error.im.abs() <= 1.0e-12);
        };
        let ga = ions.fft_qgradient(&a, xq)?;
        let vector: Vec<[Z; 3]> = a
            .iter()
            .map(|&z| {
                [
                    z,
                    real_complex_product(2.0, z),
                    real_complex_product(-1.0, z),
                ]
            })
            .collect();
        let da = ions.fft_qgraddot(&vector, xq)?;
        let projection = k[0] + 2.0 * k[1] - k[2];
        for (ir, &z) in a.iter().enumerate() {
            for (&component, &ki) in ga[ir].iter().zip(&k) {
                near(component, times_ik(ki, z));
            }
            near(da[ir], times_ik(projection, z));
        }
        assert!(ions.fft_qgradient(&a[1..], xq).is_err());
        assert!(ions.fft_qgraddot(&vector[1..], xq).is_err());
        Ok(())
    }

    #[test]
    fn unported_branches_and_wrong_lengths_are_rejected() -> Result<()> {
        let ions = crystal("'PZ'")?;
        let rho = ions.potinit()?;
        let mut params = ions.dft.clone();
        assert!(setup_dgc(&ions, &mut params, &rho)?.is_none());
        assert_eq!(params, ions.dft);
        let nnr = ions.basis.nnr();
        let real = vec![0.0; nnr];
        let vector = vec![[0.0; 3]; nnr];
        let field = vec![Z::default(); nnr];
        let rejected = |nspin: usize, nspin0: usize, drho: &[Z]| {
            dgradcorr(
                &ions,
                &real,
                &vector,
                &real,
                &real,
                &real,
                &real,
                [0.0; 3],
                drho,
                nspin,
                nspin0,
                &mut field.clone(),
            )
            .is_err()
        };
        assert!(rejected(2, 1, &field));
        assert!(rejected(2, 2, &field));
        assert!(rejected(1, 2, &field));
        assert!(rejected(5, 1, &field));
        assert!(rejected(1, 1, &field[1..]));
        assert!(!rejected(1, 1, &field));
        Ok(())
    }
}
