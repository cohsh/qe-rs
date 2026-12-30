//! QE 7.6 CPV/src/ions_positions.f90, Copyright (C) 2002-2012 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::{
    cell_base::{Matrix, Vector, verlet_coefficients},
    ions_base::{Atoms, conform},
};
use crate::{basic_algebra_routines::Result, ph::symmetry::cartesian};

pub struct Motion<'a> {
    pub iforce: &'a [[i32; 3]],
    pub fion: &'a [Vector],
    pub ainv: Matrix,
    pub delt: f64,
}
pub enum Dynamics<'a> {
    Steepest,
    Nose {
        vnhp: &'a [f64],
        atm2nhp: &'a [usize],
    },
    Damped(f64),
}
pub struct Next {
    pub tausp: Vec<Vector>,
    /// The upstream steepest step leaves velsp undefined.
    pub velsp: Option<Vec<Vector>>,
}

pub fn set_velocities(
    taus0: &mut [Vector],
    vels: &[Vector],
    iforce: &[[i32; 3]],
    delt: f64,
) -> Result<Vec<Vector>> {
    conform(taus0.len(), &[vels.len(), iforce.len()])?;
    let tausm = taus0.to_vec();
    for ia in 0..taus0.len() {
        for i in 0..3 {
            if iforce[ia][i] > 0 {
                taus0[ia][i] += vels[ia][i] * delt;
            }
        }
    }
    Ok(tausm)
}

impl Atoms<'_> {
    fn motion_dimensions(&self, step: &Motion<'_>, tausm: &[Vector]) -> Result<()> {
        conform(
            self.nat(),
            &[step.iforce.len(), step.fion.len(), tausm.len()],
        )
    }

    pub fn ions_hmove(&self, step: &Motion<'_>, tausm: &[Vector]) -> Result<Vec<Vector>> {
        self.motion_dimensions(step, tausm)?;
        let dt2by2 = 0.5 * step.delt * step.delt;
        let mut taus = tausm.to_vec();
        for (ia, is) in self.species() {
            let fac = dt2by2 / self.pmass[is];
            let fions = cartesian(&step.ainv, step.fion[ia]);
            for i in 0..3 {
                taus[ia][i] += f64::from(step.iforce[ia][i]) * fac * fions[i];
            }
        }
        Ok(taus)
    }

    #[allow(clippy::too_many_arguments, reason = "Retain adjacent time slices")]
    pub fn ions_move(
        &self,
        step: &Motion<'_>,
        taus: &[Vector],
        tausm: &[Vector],
        hgamma: &Matrix,
        vels: &[Vector],
        velsm: &[Vector],
        fionm: &mut [Vector],
        mode: Dynamics<'_>,
    ) -> Result<Next> {
        self.motion_dimensions(step, tausm)?;
        conform(
            self.nat(),
            &[taus.len(), vels.len(), velsm.len(), fionm.len()],
        )?;
        let (dt2, twodel) = (step.delt * step.delt, 2. * step.delt);
        let mut tausp = vec![[0.; 3]; self.nat()];
        let mut velsp = (!matches!(mode, Dynamics::Steepest)).then(|| velsm.to_vec());
        let fricp = match mode {
            Dynamics::Damped(f) => f,
            _ => 0.,
        };
        if fricp == -1. {
            return Err("singular Verlet friction".into());
        }
        let [verl1, verl2, verl3] = verlet_coefficients(step.delt, fricp);
        for (ia, is) in self.species() {
            let pmass = self.pmass[is];
            let force = cartesian(&step.ainv, step.fion[ia]);
            let gamma = cartesian(hgamma, vels[ia]);
            for i in 0..3 {
                let flag = f64::from(step.iforce[ia][i]);
                tausp[ia][i] = match mode {
                    Dynamics::Steepest => {
                        taus[ia][i] - pmass * gamma[i] + flag * dt2 / pmass * force[i]
                    }
                    Dynamics::Nose { vnhp, atm2nhp } => {
                        let index = atm2nhp
                            .get(ia)
                            .and_then(|v| v.checked_sub(1))
                            .ok_or("missing thermostat")?;
                        let v = *vnhp.get(index).ok_or("thermostat index")?;
                        fionm[ia][i] = force[i] - v * vels[ia][i] * pmass - pmass * gamma[i];
                        velsp.as_mut().unwrap()[ia][i] =
                            velsm[ia][i] + twodel * fionm[ia][i] / pmass;
                        2. * taus[ia][i] - tausm[ia][i] + dt2 * flag * fionm[ia][i] / pmass
                    }
                    Dynamics::Damped(_) => {
                        let accelerated = |base: f64, factor: f64| {
                            base + factor / pmass * flag * force[i] - factor * flag * gamma[i]
                        };
                        velsp.as_mut().unwrap()[ia][i] =
                            accelerated(velsm[ia][i] - 4. * fricp * vels[ia][i], twodel);
                        accelerated(verl1 * taus[ia][i] + verl2 * tausm[ia][i], verl3)
                    }
                };
            }
        }
        Ok(Next { tausp, velsp })
    }
}
