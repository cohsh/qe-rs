//! QE 7.6 Modules/ions_base.f90, Copyright (C) 2002-2011 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::cell_base::{Matrix, Vector, r_to_s1b};
use crate::{
    basic_algebra_routines::Result,
    cell::dot,
    constants::{AMU_AU, K_BOLTZMANN_AU, eps8, pi},
    ph::{geometry::subscript, symmetry::cartesian},
    pw::random_numbers::RandomNumbers,
    w90_ws_distance::squared,
};

/// Species indices are one-based at construction. Every supplied mass
/// must correspond to at least one atom for the temperature calculation.
pub struct Atoms<'a> {
    species: Vec<usize>,
    pub(super) na: Vec<usize>,
    pub(super) pmass: &'a [f64],
}

pub struct Temperatures {
    pub tempp: f64,
    pub temps: Vec<f64>,
    pub ekinpr: f64,
    pub ekin2nhp: Vec<f64>,
}

pub(super) fn conform(nat: usize, extents: &[usize]) -> Result<()> {
    if extents.iter().any(|&n| n != nat) {
        return Err("inconsistent atom dimensions".into());
    }
    Ok(())
}

impl<'a> Atoms<'a> {
    pub fn new(ityp: &[i32], pmass: &'a [f64]) -> Result<Self> {
        let mut na = vec![0; pmass.len()];
        let mut species = Vec::new();
        for &index in ityp {
            let is = subscript(index, pmass.len())?;
            na[is] += 1;
            species.push(is);
        }
        if na.is_empty()
            || na.contains(&0)
            || pmass.iter().any(|&mass| !(mass > 0. && mass.is_finite()))
        {
            return Err("expected represented species with positive mass".into());
        }
        Ok(Self { species, na, pmass })
    }

    pub(super) fn species(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.species.iter().copied().enumerate()
    }
    pub(super) fn nat(&self) -> usize {
        self.species.len()
    }

    pub(super) fn weighted_sum(&self, tau: &[Vector], weights: &[f64]) -> Result<Vector> {
        conform(self.nat(), &[tau.len()])?;
        conform(self.na.len(), &[weights.len()])?;
        let mut sum = [0.; 3];
        for (ia, is) in self.species() {
            for i in 0..3 {
                sum[i] += tau[ia][i] * weights[is];
            }
        }
        Ok(sum)
    }

    pub fn ions_cofmass(&self, tau: &[Vector]) -> Result<Vector> {
        let cdm = self.weighted_sum(tau, self.pmass)?;
        let tmas = self.species().fold(0., |sum, (_, is)| sum + self.pmass[is]);
        if tmas < eps8 {
            return Err("total ionic mass is too small".into());
        }
        Ok(cdm.map(|x| x / tmas))
    }

    pub fn ions_reference_positions(&self, tau: &[Vector]) -> Result<(Vector, Vec<Vector>)> {
        let cdmi = self.ions_cofmass(tau)?;
        let taui = tau
            .iter()
            .map(|v| std::array::from_fn(|i| v[i] - cdmi[i]))
            .collect();
        Ok((cdmi, taui))
    }

    pub fn ions_displacement(&self, tau: &[Vector], taui: &[Vector]) -> Result<Vec<f64>> {
        conform(self.nat(), &[taui.len()])?;
        let (_, rdist) = self.ions_reference_positions(tau)?;
        let mut dis = vec![0.; self.na.len()];
        for (ia, is) in self.species() {
            dis[is] += squared(rdist[ia], taui[ia]);
        }
        for (v, &count) in dis.iter_mut().zip(&self.na) {
            *v /= count as f64;
        }
        Ok(dis)
    }

    pub fn randpos(
        &self,
        tau: &mut [Vector],
        tranp: &[bool],
        amprp: &[f64],
        hinv: &Matrix,
        ifor: &[[i32; 3]],
        rng: &mut RandomNumbers,
    ) -> Result<()> {
        conform(self.nat(), &[tau.len(), ifor.len()])?;
        conform(self.na.len(), &[tranp.len(), amprp.len()])?;
        for (ia, is) in self.species() {
            if tranp[is] {
                let rdisp = std::array::from_fn(|_| amprp[is] * (rng.randy(None) - 0.5));
                let rand_disp = r_to_s1b(rdisp, hinv);
                for k in 0..3 {
                    tau[ia][k] += rand_disp[k] * f64::from(ifor[ia][k]);
                }
            }
        }
        Ok(())
    }

    /// The kinetic energy and temperature have different loop nests.
    /// The latter subtracts the centre velocity before contraction.
    fn contribution(&self, is: usize, h: &Matrix, v: Vector, i: usize, j: usize, ii: usize) -> f64 {
        self.pmass[is] * h[i][j] * v[i] * h[ii][j] * v[ii]
    }

    pub fn ions_kinene(&self, vels: &[Vector], h: &Matrix) -> Result<f64> {
        conform(self.nat(), &[vels.len()])?;
        let mut ekinp = 0.;
        for (ia, is) in self.species() {
            for j in 0..3 {
                for i in 0..3 {
                    for ii in 0..3 {
                        ekinp += self.contribution(is, h, vels[ia], i, j, ii);
                    }
                }
            }
        }
        Ok(0.5 * ekinp)
    }

    pub fn ions_temp(
        &self,
        vels: &[Vector],
        h: &Matrix,
        ndega: i32,
        nhpdim: usize,
        atm2nhp: &[usize],
    ) -> Result<Temperatures> {
        conform(self.nat(), &[atm2nhp.len()])?;
        if atm2nhp.iter().any(|&index| !(1..=nhpdim).contains(&index)) {
            return Err("invalid ionic thermostat".into());
        }
        let (_, relative) = self.ions_reference_positions(vels)?;
        let mut temps = vec![0.; self.na.len()];
        let mut ekin2nhp = vec![0.; nhpdim];
        let mut ekinpr = 0.;
        for i in 0..3 {
            for j in 0..3 {
                for ii in 0..3 {
                    for (ia, is) in self.species() {
                        let eks1 = self.contribution(is, h, relative[ia], i, j, ii);
                        ekin2nhp[atm2nhp[ia] - 1] += eks1;
                        ekinpr += eks1;
                        temps[is] += eks1;
                    }
                }
            }
        }
        for x in &mut ekin2nhp {
            *x *= 0.5;
        }
        for (x, &count) in temps.iter_mut().zip(&self.na) {
            *x = 0.5 * *x / K_BOLTZMANN_AU / (1.5 * count as f64);
        }
        ekinpr *= 0.5;
        let tempp = if ndega < 1 {
            0.
        } else {
            ekinpr / K_BOLTZMANN_AU * 2. / f64::from(ndega)
        };
        Ok(Temperatures {
            tempp,
            temps,
            ekinpr,
            ekin2nhp,
        })
    }

    pub fn ions_thermal_stress(
        &self,
        stress: &mut Matrix,
        omega: f64,
        h: &Matrix,
        vels: &[Vector],
    ) -> Result<Matrix> {
        conform(self.nat(), &[vels.len()])?;
        if omega < eps8 {
            return Err("invalid cell volume".into());
        }
        let mut nstress = [[0.; 3]; 3];
        for (ia, is) in self.species() {
            let v = cartesian(h, vels[ia]);
            for i in 0..3 {
                for j in 0..3 {
                    let term = self.pmass[is] / omega * (v[i] * v[j]);
                    stress[j][i] += term;
                    nstress[j][i] += term;
                }
            }
        }
        Ok(nstress)
    }

    fn thermal_draws(
        &self,
        delt: f64,
        tempw: f64,
        mass_factor: f64,
        rng: &mut RandomNumbers,
    ) -> Result<Vec<Vector>> {
        if tempw < 0. {
            return Err("negative target temperature".into());
        }
        let gausp = delt * (tempw * K_BOLTZMANN_AU).sqrt();
        let mut draw = vec![[0.; 3]; self.nat()];
        for i in 0..3 {
            let mut qr = 0.;
            for (ia, is) in self.species() {
                let a = gausp / (self.pmass[is] * mass_factor).sqrt()
                    * (2. * pi * rng.randy(None)).cos()
                    * (-2. * rng.randy(None).ln()).sqrt();
                if !a.is_finite() {
                    return Err("nonfinite velocity draw".into());
                }
                draw[ia][i] = a;
                qr += a;
            }
            qr /= self.nat() as f64;
            for v in &mut draw {
                v[i] -= qr;
            }
        }
        Ok(draw)
    }

    /// Supply masses in atomic mass units to this routine.
    pub fn randvel(
        &self,
        tempw: f64,
        tau0: &[Vector],
        iforce: &[[i32; 3]],
        delt: f64,
        rng: &mut RandomNumbers,
    ) -> Result<Vec<Vector>> {
        conform(self.nat(), &[tau0.len(), iforce.len()])?;
        let mut taum = self.thermal_draws(delt, tempw, AMU_AU, rng)?;
        for (ia, v) in taum.iter_mut().enumerate() {
            for i in 0..3 {
                v[i] = tau0[ia][i] - f64::from(iforce[ia][i]) * v[i];
            }
        }
        Ok(taum)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Retain the velocity-rescaling call"
    )]
    pub fn ions_vrescal(
        &self,
        tcap: bool,
        tempw: f64,
        tempp: f64,
        taup: &mut [Vector],
        tau0: &[Vector],
        taum: &[Vector],
        fion: &[Vector],
        iforce: &[[i32; 3]],
        delt: f64,
        rng: &mut RandomNumbers,
    ) -> Result<()> {
        conform(
            self.nat(),
            &[taup.len(), tau0.len(), taum.len(), fion.len(), iforce.len()],
        )?;
        let dt2by2 = 0.5 * delt * delt;
        if !tcap && (tempp < eps8 || tempw < 0.) {
            return Err("invalid rescaling temperature".into());
        }
        let random = if tcap {
            Some(self.thermal_draws(delt, tempw, 1., rng)?)
        } else {
            None
        };
        let alfap = if tcap {
            0.
        } else {
            0.5 * (tempw / tempp).sqrt()
        };
        for (ia, is) in self.species() {
            for i in 0..3 {
                let flag = f64::from(iforce[ia][i]);
                let force = dt2by2 / self.pmass[is] * fion[ia][i];
                taup[ia][i] = if let Some(v) = &random {
                    tau0[ia][i] + flag * (v[ia][i] + force)
                } else {
                    tau0[ia][i] + alfap * (taup[ia][i] - taum[ia][i]) + force * flag
                };
            }
        }
        Ok(())
    }
}

pub fn ions_vel(taup: &[Vector], taum: &[Vector], dt: f64) -> Result<Vec<Vector>> {
    conform(taup.len(), &[taum.len()])?;
    if dt < eps8 {
        return Err("nonpositive time step".into());
    }
    let fac = 1. / (dt * 2.);
    Ok(taup
        .iter()
        .zip(taum)
        .map(|(a, b)| std::array::from_fn(|i| (a[i] - b[i]) * fac))
        .collect())
}

pub fn ions_cofmsub(
    tausp: &mut [Vector],
    iforce: &[[i32; 3]],
    cdm: Vector,
    cdm0: Vector,
) -> Result<()> {
    conform(tausp.len(), &[iforce.len()])?;
    for (v, flags) in tausp.iter_mut().zip(iforce) {
        for i in 0..3 {
            v[i] += f64::from(flags[i]) * (cdm0[i] - cdm[i]);
        }
    }
    Ok(())
}

pub fn compute_eextfor(tau0: &[Vector], extfor: &[Vector]) -> Result<f64> {
    conform(tau0.len(), &[extfor.len()])?;
    Ok(-extfor
        .iter()
        .zip(tau0)
        .fold(0., |e, (&f, &t)| e + dot(f, t)))
}
