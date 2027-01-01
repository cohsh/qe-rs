//! QE 7.6 atomic/src/set_sl3.f90. The file names no authors; Quantum
//! ESPRESSO is Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Integrals over three Legendre polynomials. The angular momenta start at
//! zero as in the original.

use super::ld1inc::lmx2;

/// Compute sl3(l1,l2,l3)=\int pl(x,l1) pl(x,l2) pl(x,l3) dx
///                       = 2 | l1 l2 l3 |^2
///                           |  0  0  0 |
pub fn set_sl3(sl3: &mut [[[f64; lmx2 + 1]; lmx2 + 1]; lmx2 + 1], lmax: usize) {
    let lmax2 = 2 * lmax;
    for l1 in 0..=lmax2 {
        for l2 in 0..=lmax2 {
            for l3 in 0..=lmax2 {
                sl3[l1][l2][l3] = 0.0;
            }
        }
    }

    for l3 in 0..=lmax2 {
        sl3[l3][0][l3] = 2.0 / (2.0 * l3 as f64 + 1.0);
        sl3[0][l3][l3] = 2.0 / (2.0 * l3 as f64 + 1.0);
        for l2 in 1..=lmax2 {
            let l1i = l2.abs_diff(l3).max(1);
            let mut l1f = lmax2 - lmax2.abs_diff(l2 + l3);
            if l1f == lmax2 {
                sl3[lmax2][l2][l3] = (2.0 * l2 as f64 - 1.0) / (2.0 * l1f as f64 + 1.0)
                    * l1f as f64
                    * sl3[l1f - 1][l2 - 1][l3]
                    / l2 as f64;
                l1f -= 1;
            }
            for l1 in l1i..=l1f {
                sl3[l1][l2][l3] = (2.0 * l2 as f64 - 1.0) / (2.0 * l1 as f64 + 1.0)
                    * ((l1 as f64 + 1.0) * sl3[l1 + 1][l2 - 1][l3]
                        + l1 as f64 * sl3[l1 - 1][l2 - 1][l3])
                    / l2 as f64;
                if l2 > 1 {
                    sl3[l1][l2][l3] -= (l2 as f64 - 1.0) / l2 as f64 * sl3[l1][l2 - 2][l3];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::lmx;
    use super::*;

    #[test]
    fn the_integrals_are_twice_the_squares_of_the_3j_symbols() {
        let mut sl3 = [[[1.0; lmx2 + 1]; lmx2 + 1]; lmx2 + 1];
        set_sl3(&mut sl3, lmx);
        for (l, expected) in [
            ([0, 0, 0], 2.0),
            ([1, 1, 0], 2.0 / 3.0),
            ([1, 1, 2], 4.0 / 15.0),
            ([2, 2, 2], 4.0 / 35.0),
            ([1, 2, 3], 6.0 / 35.0),
            ([3, 3, 6], 200.0 / 3003.0),
            // Odd sums and those outside of the triangle vanish.
            ([1, 1, 1], 0.0),
            ([1, 2, 2], 0.0),
            ([1, 1, 4], 0.0),
        ] {
            for [l1, l2, l3] in [l, [l[1], l[0], l[2]]] {
                let error = sl3[l1][l2][l3] - expected;
                assert!(error.abs() < 1.0e-14, "{l1} {l2} {l3}: {error}");
            }
        }
    }
}
