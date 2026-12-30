//! QE 7.6 CPV/src/electrons_nose.f90, Copyright (C) 2002-2011
//! Quantum ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::cell_nose::{leapfrog, oscillator_square, shift, velocity};

/// The SAVE variables are owned per simulated system.
#[derive(Default, Clone, Debug)]
pub struct Thermostat {
    pub fnosee: f64,
    pub qne: f64,
    pub ekincw: f64,
    pub xnhe0: f64,
    pub xnhep: f64,
    pub xnhem: f64,
    pub vnhe: f64,
}

impl Thermostat {
    /// Initialize the reference energy and frequency in THz.
    pub fn electrons_nose_init(ekincw_: f64, fnosee_: f64) -> Self {
        let mut state = Self {
            ekincw: ekincw_,
            fnosee: fnosee_,
            ..Default::default()
        };
        if state.fnosee > 0. {
            state.qne = 4. * state.ekincw / oscillator_square(state.fnosee);
        }
        state
    }

    pub fn electrons_nose_nrg(&self) -> f64 {
        0.5 * self.qne * self.vnhe * self.vnhe + 2. * self.ekincw * self.xnhe0
    }

    pub fn electrons_nose_shiftvar(&mut self) {
        shift(self.xnhep, &mut self.xnhe0, &mut self.xnhem);
    }

    pub fn electrons_nosevel(&mut self, delt: f64) {
        self.vnhe = velocity(self.xnhe0, self.xnhem, delt, self.vnhe);
    }

    pub fn electrons_noseupd(&mut self, delt: f64, ekinc: f64) {
        (self.xnhep, self.vnhe) = leapfrog(
            self.xnhe0,
            self.xnhem,
            2. * (delt.powi(2) / self.qne) * (ekinc - self.ekincw),
            delt,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn target_energy_retains_zero_thermostat_velocity() {
        let mut state = Thermostat::electrons_nose_init(0.1, 125.);
        assert!(state.qne > 0.);
        state.electrons_noseupd(3., state.ekincw);
        state.electrons_nose_shiftvar();
        state.electrons_nosevel(3.);
        assert_eq!(state.electrons_nose_nrg(), 0.);
        assert_eq!(Thermostat::electrons_nose_init(1., 0.).qne, 0.);
    }
}
