//! QE 7.6 Modules/random_numbers.f90, Copyright (C) 2001-2012 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.

/// SAVE state belongs to a calculation, including across k points.
pub struct RandomNumbers {
    ir: [i32; 97],
    iy: i32,
    idum: i32,
    first: bool,
}

impl Default for RandomNumbers {
    fn default() -> Self {
        Self {
            ir: [0; 97],
            iy: 0,
            idum: 0,
            first: true,
        }
    }
}

impl RandomNumbers {
    pub fn randy(&mut self, irand: Option<i32>) -> f64 {
        let (m, ia, ic) = (714025, 1366, 150889);
        let rm = 1. / f64::from(m);
        let advance = |idum| (ia * idum + ic) % m;
        if let Some(seed) = irand {
            self.idum = seed.saturating_abs().min(ic);
            self.first = true;
        }
        if self.first {
            self.first = false;
            self.idum = (ic - self.idum) % m;
            for x in &mut self.ir {
                self.idum = advance(self.idum);
                *x = self.idum;
            }
            self.idum = advance(self.idum);
            self.iy = self.idum;
        }
        let j = (self.ir.len() as i32 * self.iy / m) as usize;
        self.iy = self.ir[j];
        self.idum = advance(self.idum);
        self.ir[j] = self.idum;
        f64::from(self.iy) * rm
    }
}
