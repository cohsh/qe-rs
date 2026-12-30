//! QE 7.6 EPW/src/supercond_iso.f90.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2010-2016 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! Copyright (C) 2007-2009 Roxana Margine
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Isotropic Eliashberg kernels on supplied phonon and electronic meshes.
//! Frequency and temperature arguments are in eV.
use super::interpolation::{Result, require};
use crate::{
    constants::pi,
    fortran::Complex64 as Z,
    precision::{
        complex_difference as sub, complex_product as mul, complex_quotient as div,
        complex_sum as add, scale_parts as scale,
    },
    smearing::w0gauss,
};

pub struct Spectrum<'a> {
    pub wsph: &'a [f64],
    pub a2f_tmp: &'a [f64],
    pub dwsph: f64,
}

impl Spectrum<'_> {
    fn validate(&self) -> Result<()> {
        require(
            !self.wsph.is_empty() && self.wsph.len() == self.a2f_tmp.len() && self.dwsph > 0.,
            "invalid Eliashberg spectrum",
        )
    }

    pub fn lambdar_iso(&self, omega: f64) -> Result<f64> {
        self.validate()?;
        let mut lambda_eph = 0.;
        for (&w, &a) in self.wsph.iter().zip(self.a2f_tmp) {
            let denominator = w * w + omega * omega;
            require(denominator != 0., "singular imaginary-axis kernel")?;
            lambda_eph += w * a / denominator;
        }
        Ok(2. * lambda_eph * self.dwsph)
    }

    pub fn lambdai_iso(&self, omega: f64, omegap: f64) -> Result<Z> {
        self.validate()?;
        let mut lambda_eph = Z::default();
        let z = Z {
            re: omega,
            im: -omegap,
        };
        let argument = mul(z, z);
        for (&w, &a) in self.wsph.iter().zip(self.a2f_tmp) {
            let denominator = sub(Z::from_real(w * w), argument);
            require(denominator != Z::default(), "singular continuation kernel")?;
            lambda_eph = add(lambda_eph, div(Z::from_real(w * a), denominator));
        }
        Ok(scale(scale(lambda_eph, 2.), self.dwsph))
    }

    pub fn kernel_iso_iaxis(&self, wsn: &[i32], gtemp: f64) -> Result<Vec<f64>> {
        let last = wsn.last().copied().unwrap_or(-1);
        require(
            last >= 0 && last < i32::MAX / 2 && gtemp > 0.,
            "invalid Matsubara index",
        )?;
        let n = last + 1;
        (1..=2 * n)
            .map(|iw| self.lambdar_iso(f64::from(2 * (iw - 1)) * pi * gtemp))
            .collect()
    }

    pub fn kernel_iso_analytic_cont(
        &self,
        ws: &[f64],
        wsi: &[f64],
        deltai: &[f64],
        muc: f64,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        require(wsi.len() == deltai.len(), "inconsistent Matsubara data")?;
        let mut dsumi = vec![0.; ws.len()];
        let mut zsumi = vec![0.; ws.len()];
        for (&omegap, &gap) in wsi.iter().zip(deltai) {
            let esqrt = 1. / (omegap * omegap + gap * gap).sqrt();
            require(esqrt.is_finite(), "zero energy in analytic continuation")?;
            let zesqrt = omegap * esqrt;
            let desqrt = gap * esqrt;
            for (iw, &omega) in ws.iter().enumerate() {
                let lambda_eph = self.lambdai_iso(omega, omegap)?;
                let kernelr = 2. * lambda_eph.re;
                let kerneli = 2. * lambda_eph.im;
                zsumi[iw] += zesqrt * kerneli;
                dsumi[iw] += desqrt * (kernelr - 2. * muc);
            }
        }
        Ok((dsumi, zsumi))
    }

    /// One ordered pair of real frequencies. Supply the Bose weights of
    /// every phonon and the Fermi weight of the second electronic point.
    pub fn kernel_raxis(
        &self,
        omega: f64,
        omegap: f64,
        bewph: &[f64],
        fdwp: f64,
    ) -> Result<(Z, Z)> {
        self.validate()?;
        require(bewph.len() == self.wsph.len(), "phonon occupation count")?;
        let degaussw0 = self.dwsph;
        let inv_degaussw0 = 1. / degaussw0;
        let propagator = |w: f64, sign: f64| -> Result<Z> {
            let e = div(
                Z::from_real(1.),
                Z {
                    re: w,
                    im: sign * degaussw0,
                },
            );
            let f = w0gauss(w * inv_degaussw0, 0)? * inv_degaussw0;
            Ok(Z {
                re: e.re,
                im: -sign * pi * f,
            })
        };
        let (mut kernelp, mut kernelm) = (Z::default(), Z::default());
        for ((&w, &a), &b) in self.wsph.iter().zip(self.a2f_tmp).zip(bewph) {
            let g1 = propagator(w + omegap + omega, 1.)?;
            let g2 = propagator(w + omegap - omega, -1.)?;
            let g3 = propagator(w - omegap + omega, 1.)?;
            let g4 = propagator(w - omegap - omega, -1.)?;
            let var1 = 1. - fdwp + b;
            let var2 = fdwp + b;
            kernelp = add(
                kernelp,
                scale(sub(scale(add(g1, g2), var1), scale(add(g3, g4), var2)), a),
            );
            kernelm = add(
                kernelm,
                scale(add(scale(sub(g1, g2), var1), scale(sub(g3, g4), var2)), a),
            );
        }
        Ok((scale(kernelp, self.dwsph), scale(kernelm, self.dwsph)))
    }
}
