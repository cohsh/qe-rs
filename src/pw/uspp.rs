//! QE 7.6 upflib/uspp.f90, Copyright (C) 2004-2024 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Expansion of the product of two real spherical harmonics in real
//! spherical harmonics, with the order of the harmonics given by ylmr2:
//!
//! Y_limi(r) * Y_ljmj(r) = sum over LM of ap(LM,limi,ljmj) Y_LM(r)
//!
//! The indices of the projectors belong to each species
//! (`nonlocal::AtomicProjectors`) and those of the atoms to the crystal.

#![allow(
    non_snake_case,
    non_upper_case_globals,
    reason = "Keep the original names"
)]

use super::electrons::Result;
use super::random_numbers::RandomNumbers;
use crate::constants::tpi;
use crate::diagnostics::QeError;
use crate::fortran::{FArray, extent};
use crate::upf::spherical::ylmr2;
use crate::upf::upf_invmat::invmat;

/// Largest angular momentum of a projector, and the number of angular
/// momenta in the product of two projectors.
pub const lmaxx: i32 = 4;
pub const lqmax: i32 = 2 * lmaxx + 1;

/// Largest number of combined momenta lm, and of harmonics in one product.
pub const nlx: i32 = (lmaxx + 1) * (lmaxx + 1);
const mx: i32 = 2 * lqmax - 1;

/// Clebsch-Gordan coefficients for real spherical harmonics.
#[derive(Debug)]
pub struct ClebschGordan {
    /// ap(LM,lm1,lm2), including the values below the threshold of lpl.
    pub ap: FArray<f64, 3>,
    /// Number of harmonics LM in the product of each pair of momenta.
    pub lpx: FArray<i32, 2>,
    /// The harmonics LM of each pair, lpl(lm1,lm2,1:lpx).
    pub lpl: FArray<i32, 3>,
}

impl ClebschGordan {
    /// The harmonics LM in the product of ivl and jvl with their coefficients.
    pub fn product(&self, ivl: i32, jvl: i32) -> Result<impl Iterator<Item = Result<(i32, f64)>>> {
        let count = *self.lpx.get([ivl, jvl])?;
        Ok((1..=count).map(move |lm| {
            let lp = *self.lpl.get([ivl, jvl, lm])?;
            Ok((lp, *self.ap.get([lp, ivl, jvl])?))
        }))
    }
}

fn aainit_error(message: &'static str, code: i32) -> Box<dyn std::error::Error> {
    QeError {
        routine: "aainit",
        message,
        code,
    }
    .into()
}

/// Coefficients for all momenta below lli. They solve the linear system of
/// the expansion on random directions. The sequence of random numbers is
/// that of the module, which starts at its first call.
pub fn aainit(lli: i32, random: &mut RandomNumbers) -> Result<ClebschGordan> {
    if lli < 0 {
        return Err(aainit_error("lli not allowed", lli));
    }
    if lli * lli > nlx {
        return Err(aainit_error("nlx is too small ", lli * lli));
    }
    let llx = (2 * lli - 1) * (2 * lli - 1);
    if 2 * lli - 1 > lqmax {
        return Err(aainit_error("ap leading dimension is too small", llx));
    }
    let size = extent(llx);
    let (r, rr) = gen_rndm_r(llx, random);
    let mut ylm = vec![0.0; size * size];
    ylmr2(llx, llx, &r, &rr, &mut ylm)?;
    let ylm = FArray::from_vec([size, size], [1, 1], ylm)?;
    let mut mly = FArray::uninitialized([size, size], [1, 1])?;
    invmat(llx, &ylm, &mut mly)?;
    let momenta = extent(lli * lli);
    let mut ap = FArray::uninitialized([size, momenta, momenta], [1; 3])?;
    let mut lpx = FArray::uninitialized([momenta, momenta], [1; 2])?;
    let mut lpl = FArray::uninitialized([momenta, momenta, extent(mx)], [1; 3])?;
    for li in 1..=lli * lli {
        for lj in 1..=lli * lli {
            let mut count = 0;
            for l in 1..=llx {
                let value = compute_ap(l, li, lj, llx, &ylm, &mly)?;
                ap.set([l, li, lj], value)?;
                if value.abs() > 1.0e-3 {
                    count += 1;
                    if count > mx {
                        return Err(aainit_error("mx dimension too small", count));
                    }
                    lpl.set([li, lj, count], l)?;
                }
            }
            lpx.set([li, lj], count)?;
        }
    }
    Ok(ClebschGordan { ap, lpx, lpl })
}

/// Random vectors, uniform on the unit sphere, and their norms.
fn gen_rndm_r(llx: i32, random: &mut RandomNumbers) -> (Vec<[f64; 3]>, Vec<f64>) {
    let r = (0..extent(llx))
        .map(|_| {
            let costheta = 2.0 * random.randy(None) - 1.0;
            let sintheta = (1.0 - costheta * costheta).sqrt();
            let phi = tpi * random.randy(None);
            [sintheta * phi.cos(), sintheta * phi.sin(), costheta]
        })
        .collect();
    (r, vec![1.0; extent(llx)])
}

fn compute_ap(
    l: i32,
    li: i32,
    lj: i32,
    llx: i32,
    ylm: &FArray<f64, 2>,
    mly: &FArray<f64, 2>,
) -> Result<f64> {
    let mut sum = 0.0;
    for ir in 1..=llx {
        sum += mly.get([l, ir])? * ylm.get([ir, li])? * ylm.get([ir, lj])?;
    }
    Ok(sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::fpi;

    #[test]
    fn products_of_harmonics_are_expanded_on_new_directions() {
        let lli = 3;
        let mut random = RandomNumbers::default();
        let aa = aainit(lli, &mut random).unwrap();
        let llx = (2 * lli - 1) * (2 * lli - 1);
        // Unit vectors other than the ones that determine the coefficients.
        let r = [[0.6, 0.0, 0.8], [0.0, -0.8, 0.6], [0.36, 0.48, -0.8]];
        let mut ylm = vec![0.0; r.len() * extent(llx)];
        ylmr2(llx, 3, &r, &[1.0; 3], &mut ylm).unwrap();
        let y = |ir: usize, lm: i32| ylm[ir + r.len() * extent(lm - 1)];
        for li in 1..=lli * lli {
            for lj in 1..=lli * lli {
                for ir in 0..r.len() {
                    let mut sum = 0.0;
                    for term in aa.product(li, lj).unwrap() {
                        let (lp, ap) = term.unwrap();
                        sum += ap * y(ir, lp);
                    }
                    assert!((sum - y(ir, li) * y(ir, lj)).abs() < 1.0e-10);
                }
            }
        }
    }

    #[test]
    fn a_constant_factor_keeps_the_harmonic_and_the_order_is_symmetric() {
        let aa = aainit(4, &mut RandomNumbers::default()).unwrap();
        for lm in 1..=16 {
            let terms: Vec<_> = aa.product(1, lm).unwrap().map(|t| t.unwrap()).collect();
            assert_eq!(terms.len(), 1);
            assert_eq!(terms[0].0, lm);
            assert!((terms[0].1 - (1.0 / fpi).sqrt()).abs() < 1.0e-10);
            for other in 1..=16 {
                let list = |a, b| -> Vec<i32> {
                    aa.product(a, b).unwrap().map(|t| t.unwrap().0).collect()
                };
                assert_eq!(list(lm, other), list(other, lm));
                // The diagonal contains the constant harmonic.
                assert_eq!(list(lm, other).contains(&1), lm == other);
            }
        }
    }

    #[test]
    fn momenta_outside_the_original_dimensions_are_refused() {
        let run = |lli| aainit(lli, &mut RandomNumbers::default());
        assert!(run(5).is_ok());
        for (lli, code) in [(-1, -1), (6, 36)] {
            let error = run(lli).unwrap_err().downcast::<QeError>().unwrap();
            assert_eq!((error.routine, error.code), ("aainit", code));
        }
    }
}
