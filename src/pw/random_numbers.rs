//! QE 7.6 Modules/random_numbers.f90, Copyright (C) 2001-2012 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.

use crate::fortran::Complex64;

/// SAVE state belongs to a calculation, including across k points.
#[derive(Clone, Debug)]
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

    /// A point (x1, x2) inside the unit circle and the factor that turns
    /// its coordinates into two normal deviates.
    fn gaussian_pair(&mut self) -> (f64, f64, f64) {
        loop {
            let x1 = 2.0 * self.randy(None) - 1.0;
            let x2 = 2.0 * self.randy(None) - 1.0;
            let w = x1 * x1 + x2 * x2;
            if w < 1.0 {
                return (x1, x2, ((-2.0 * w.ln()) / w).sqrt());
            }
        }
    }

    /// A normal deviate with mean mu and standard deviation sigma.
    pub fn gauss_dist_scal(&mut self, mu: f64, sigma: f64) -> f64 {
        let (x1, _, w) = self.gaussian_pair();
        x1 * w * sigma + mu
    }

    /// Two normal deviates of one pair as the parts of a complex number.
    pub fn gauss_dist_cmplx(&mut self, mu: f64, sigma: f64) -> Complex64 {
        let (x1, x2, w) = self.gaussian_pair();
        Complex64 {
            re: x1 * w * sigma + mu,
            im: x2 * w * sigma + mu,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_deviates_follow_the_uniform_sequence_of_the_same_seed() {
        let mut uniform = RandomNumbers::default();
        uniform.randy(Some(0));
        // randy(0) itself returns the first number of the restarted sequence.
        let mut pairs = Vec::new();
        while pairs.len() < 3 {
            let x1 = 2.0 * uniform.randy(None) - 1.0;
            let x2 = 2.0 * uniform.randy(None) - 1.0;
            let w = x1 * x1 + x2 * x2;
            if w < 1.0 {
                pairs.push((x1, x2, ((-2.0 * w.ln()) / w).sqrt()));
            }
        }
        let mut normal = RandomNumbers::default();
        normal.randy(Some(0));
        assert_eq!(normal.gauss_dist_scal(0.0, 1.0), pairs[0].0 * pairs[0].2);
        let z = normal.gauss_dist_cmplx(0.5, 2.0);
        assert_eq!(z.re, pairs[1].0 * pairs[1].2 * 2.0 + 0.5);
        assert_eq!(z.im, pairs[1].1 * pairs[1].2 * 2.0 + 0.5);
        assert_eq!(
            normal.gauss_dist_scal(1.0, 3.0),
            pairs[2].0 * pairs[2].2 * 3.0 + 1.0
        );
        assert!(pairs.iter().all(|(x1, x2, _)| x1 * x1 + x2 * x2 < 1.0));
    }

    #[test]
    fn many_normal_deviates_have_zero_mean_and_unit_variance() {
        let mut random = RandomNumbers::default();
        let n = 20000;
        let values: Vec<f64> = (0..n).map(|_| random.gauss_dist_scal(0.0, 1.0)).collect();
        let mean = values.iter().sum::<f64>() / f64::from(n);
        let variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / f64::from(n);
        assert!(mean.abs() < 0.03, "{mean}");
        assert!((variance - 1.0).abs() < 0.05, "{variance}");
    }
}
