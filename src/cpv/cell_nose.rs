//! QE 7.6 Modules/cell_nose.f90, Copyright (C) 2002-2011 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::cell_base::{Flags, Matrix, elements};
use crate::constants::{AU_TERAHERTZ, K_BOLTZMANN_AU, pi};

pub(super) fn oscillator_square(frequency: f64) -> f64 {
    (frequency * (2. * pi) * AU_TERAHERTZ).powi(2)
}

pub(super) fn velocity(current: f64, previous: f64, delt: f64, v: f64) -> f64 {
    2. * (current - previous) / delt - v
}

pub(super) fn shift<T: Copy>(next: T, current: &mut T, previous: &mut T) {
    *previous = *current;
    *current = next;
}

pub(super) fn leapfrog(x: f64, old: f64, force: f64, delt: f64) -> (f64, f64) {
    let new = 2. * x - old + force;
    (new, (new - old) / (2. * delt))
}

#[derive(Clone, Debug, Default)]
pub struct CellThermostat {
    pub temph: f64,
    pub fnoseh: f64,
    pub qnh: f64,
    pub xnhh0: Matrix,
    pub xnhhm: Matrix,
    pub xnhhp: Matrix,
    pub vnhh: Matrix,
}

impl CellThermostat {
    pub fn cell_nose_init(temph_init: f64, fnoseh_init: f64) -> Self {
        let mut state = Self {
            temph: temph_init,
            fnoseh: fnoseh_init,
            ..Default::default()
        };
        if state.fnoseh > 0. {
            state.qnh = 2. * 9. * state.temph * K_BOLTZMANN_AU / oscillator_square(state.fnoseh);
        }
        state
    }
    pub fn cell_nosezero(&mut self) {
        self.vnhh = [[0.; 3]; 3];
        self.xnhh0 = self.vnhh;
        self.xnhhm = self.vnhh;
    }
    pub fn cell_nosevel(&mut self, delt: f64) {
        self.vnhh =
            elements(|i, j| velocity(self.xnhh0[j][i], self.xnhhm[j][i], delt, self.vnhh[j][i]));
    }
    pub fn cell_noseupd(&mut self, delt: f64, temphh: &Matrix) {
        self.xnhhp = elements(|i, j| {
            let force = (delt.powi(2) / self.qnh) * K_BOLTZMANN_AU * (temphh[j][i] - self.temph);
            let (x, v) = leapfrog(self.xnhh0[j][i], self.xnhhm[j][i], force, delt);
            self.vnhh[j][i] = v;
            x
        });
    }
    pub fn cell_nose_nrg(&self, iforceh: &Flags) -> f64 {
        let mut energy = 0.;
        for i in 0..3 {
            for j in 0..3 {
                let v = self.vnhh[j][i];
                let enij = 0.5 * self.qnh * v * v + self.temph * K_BOLTZMANN_AU * self.xnhh0[j][i];
                energy += f64::from(iforceh[j][i]) * enij;
            }
        }
        energy
    }
    pub fn cell_nose_shiftvar(&mut self) {
        shift(self.xnhhp, &mut self.xnhh0, &mut self.xnhhm);
    }
}
