//! QE 7.6 `at2ibrav` recognition, including upstream tolerance gaps and quirks.
//! Derived from `Modules/latgen.f90`, distributed under GPL-2.0-or-later.
//! Copyright (C) 2001-2011 Quantum ESPRESSO group. See `License`.
//! Reference commit: `9f93ddec427d2b9a45bb72d828c6d324f62fcabd`.

use super::dot;

fn eqq(x: f64, y: f64) -> bool {
    (x - y).abs() < 1.0e-5
}

fn neqq(x: f64, y: f64) -> bool {
    (x - y).abs() > 1.0e-5
}

/// Recognize vector-major QE primitive vectors using the original absolute tests.
///
/// The upstream default is 14, despite its comment suggesting a zero fallback.
pub fn at2ibrav(vectors: [[f64; 3]; 3]) -> i32 {
    let [a1, a2, a3] = vectors;
    let v1 = dot(a1, a1).sqrt();
    let v2 = dot(a2, a2).sqrt();
    let v3 = dot(a3, a3).sqrt();
    let cosbc = dot(a2, a3) / v2 / v3;
    let cosac = dot(a1, a3) / v1 / v3;
    let cosab = dot(a1, a2) / v1 / v2;

    let mut ibrav = 14;
    if eqq(v1, v2) && eqq(v1, v3) {
        if eqq(cosab, cosac) && eqq(cosab, cosbc) {
            if eqq(cosab, 0.0) {
                ibrav = 1;
            } else if eqq(cosab, 0.5) {
                ibrav = 2;
            } else if eqq(cosab, -1.0 / 3.0) {
                ibrav = -3;
            } else if eqq(a1[2].abs(), a2[2].abs()) && eqq(a2[2].abs(), a3[2].abs()) {
                ibrav = 5;
            } else {
                ibrav = -5;
            }
        } else if eqq(cosab, cosac) && neqq(cosab, cosbc) {
            if eqq(a1[0].abs(), a1[1].abs()) && eqq(a2[0].abs(), a2[1].abs()) {
                ibrav = 7;
            } else {
                ibrav = 3;
            }
        } else if eqq(cosab, -cosac) && eqq(cosab, cosbc) && eqq(cosab, 1.0 / 3.0) {
            ibrav = 3;
        } else if eqq(a1[0].abs(), a2[0].abs()) && eqq(a2[1].abs(), a2[1].abs()) {
            // Preserve the upstream a2(2)-versus-itself comparison verbatim.
            ibrav = 11;
        }
    } else if eqq(v1, v2) && neqq(v1, v3) {
        if eqq(cosab, 0.0) && eqq(cosac, 0.0) && eqq(cosbc, 0.0) {
            ibrav = 6;
        } else if eqq(cosab, -0.5) && eqq(cosac, 0.0) && eqq(cosbc, 0.0) {
            ibrav = 4;
        } else if eqq(cosac, 0.0) && eqq(cosbc, 0.0) {
            if eqq(a1[0], a2[0]) && eqq(a1[1], -a2[1]) {
                ibrav = -9;
            } else if eqq(a1[0], -a2[0]) && eqq(a1[1], a2[1]) {
                ibrav = 9;
            }
        } else if eqq(cosac, -cosbc) {
            ibrav = -13;
        }
    } else if eqq(v1, v3) && neqq(v1, v2) {
        ibrav = 13;
    } else if eqq(v2, v3) && neqq(v1, v2) {
        ibrav = 91;
    } else if neqq(v1, v2) && neqq(v1, v3) && neqq(v2, v3) {
        if eqq(cosab, 0.0) && eqq(cosac, 0.0) && eqq(cosbc, 0.0) {
            ibrav = 8;
        } else if neqq(cosab, 0.0) && eqq(cosac, 0.0) && eqq(cosbc, 0.0) {
            ibrav = 12;
        } else if eqq(cosab, 0.0) && neqq(cosac, 0.0) && eqq(cosbc, 0.0) {
            ibrav = -12;
        } else if neqq(cosab, 0.0) && neqq(cosac, 0.0) && neqq(cosbc, 0.0) {
            if eqq(a1[0].abs(), a2[0].abs())
                && eqq(a1[2].abs(), a3[2].abs())
                && eqq(a2[1].abs(), a3[1].abs())
            {
                ibrav = 10;
            } else {
                ibrav = 14;
            }
        }
    }
    ibrav
}

#[cfg(test)]
mod tests {
    use super::{eqq, neqq};

    #[test]
    fn equality_threshold_retains_the_upstream_gap() {
        let threshold = 1.0e-5_f64;
        let below = f64::from_bits(threshold.to_bits() - 1);
        let above = f64::from_bits(threshold.to_bits() + 1);
        assert!(eqq(0.0, below));
        assert!(!neqq(0.0, below));
        assert!(!eqq(0.0, threshold));
        assert!(!neqq(0.0, threshold));
        assert!(!eqq(0.0, above));
        assert!(neqq(0.0, above));
        assert!(!eqq(f64::NAN, 0.0));
        assert!(!neqq(f64::NAN, 0.0));
        assert!(!eqq(f64::INFINITY, f64::INFINITY));
        assert!(!neqq(f64::INFINITY, f64::INFINITY));
    }
}
