// Direct port of LAPACK3.7.0 SRC/{s,d,c,z}ladiv.f, pinned at
// 12d825396fcef1e0a1b27be9f119f9e554621e55 (QE7.6).
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.

//! Original scaled real-arithmetic complex division and its scalar helpers.
//!
//! Keep scaling/order/grouping, original argument/local/parameter names,
//! DLADIV1's A write, and DLADIV2's separate ratio/product-underflow branches.
//! The routines add no zero/NaN rejection or intrinsic complex-division shortcut.
//! Both precisions use the same sequence of scalar operations. Single precision added 2026-12-30.
#![allow(non_snake_case)]
#![allow(
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    clippy::let_and_return,
    reason = "Preserve the original declarations and reached assignments"
)]

use super::lu::machine;
use crate::fortran::{Complex, Complex32, Complex64};
use crate::precision::Real;

/// Compute (A+iB)/(C+iD) using the original scaled real operations.
fn ladiv<F: Real>(A: F, B: F, C: F, D: F, P: &mut F, Q: &mut F) {
    let BS = F::from_f64(2.0);
    let HALF = F::from_f64(0.5);
    let TWO = F::from_f64(2.0);
    let mut AA;
    let mut BB;
    let mut CC;
    let mut DD;
    let AB;
    let CD;
    let mut S;
    let OV;
    let UN;
    let BE;
    let EPS;

    AA = A;
    BB = B;
    CC = C;
    DD = D;
    AB = A.abs().max(B.abs());
    CD = C.abs().max(D.abs());
    S = F::ONE;

    OV = machine::<F>(b'O');
    UN = machine::<F>(b'S');
    EPS = machine::<F>(b'E');
    BE = BS / (EPS * EPS);

    if AB >= HALF * OV {
        AA = HALF * AA;
        BB = HALF * BB;
        S = TWO * S;
    }
    if CD >= HALF * OV {
        CC = HALF * CC;
        DD = HALF * DD;
        S = HALF * S;
    }
    if AB <= UN * BS / EPS {
        AA = AA * BE;
        BB = BB * BE;
        S = S / BE;
    }
    if CD <= UN * BS / EPS {
        CC = CC * BE;
        DD = DD * BE;
        S = S * BE;
    }
    if D.abs() <= C.abs() {
        ladiv1(&mut AA, BB, CC, DD, P, Q);
    } else {
        ladiv1(&mut BB, AA, DD, CC, P, Q);
        *Q = -*Q;
    }
    *P = *P * S;
    *Q = *Q * S;
}

/// Preserve the original helper's observable sign change of its A argument.
fn ladiv1<F: Real>(A: &mut F, B: F, C: F, D: F, P: &mut F, Q: &mut F) {
    let ONE = F::from_f64(1.0);
    let R;
    let T;

    R = D / C;
    T = ONE / (C + D * R);
    *P = ladiv2(*A, B, C, D, R, T);
    *A = -*A;
    *Q = ladiv2(B, *A, C, D, R, T);
}

/// Keep separate B*R==0 and R==0 fallback expressions and their grouping.
fn ladiv2<F: Real>(A: F, B: F, C: F, D: F, R: F, T: F) -> F {
    let ZERO = F::from_f64(0.0);
    let BR;
    let DLADIV2;

    if R != ZERO {
        BR = B * R;
        if BR != ZERO {
            DLADIV2 = (A + BR) * T;
        } else {
            DLADIV2 = A * T + (B * T) * R;
        }
    } else {
        DLADIV2 = (A + D * (B / C)) * T;
    }
    DLADIV2
}

pub(crate) fn complex_ladiv<R: Real>(X: Complex<R>, Y: Complex<R>) -> Complex<R> {
    let (mut ZR, mut ZI) = (R::ZERO, R::ZERO);
    ladiv(X.re, X.im, Y.re, Y.im, &mut ZR, &mut ZI);
    Complex { re: ZR, im: ZI }
}

crate::precision::precision_entries! {
    pub fn SLADIV(A:f32,B:f32,C:f32,D:f32,P:&mut f32,Q:&mut f32) -> () { ladiv }
    pub fn DLADIV(A:f64,B:f64,C:f64,D:f64,P:&mut f64,Q:&mut f64) -> () { ladiv }
    pub fn SLADIV1(A:&mut f32,B:f32,C:f32,D:f32,P:&mut f32,Q:&mut f32) -> () { ladiv1 }
    pub fn DLADIV1(A:&mut f64,B:f64,C:f64,D:f64,P:&mut f64,Q:&mut f64) -> () { ladiv1 }
    pub fn SLADIV2(A:f32,B:f32,C:f32,D:f32,R:f32,T:f32) -> f32 { ladiv2 }
    pub fn DLADIV2(A:f64,B:f64,C:f64,D:f64,R:f64,T:f64) -> f64 { ladiv2 }
    pub fn CLADIV(X:Complex32,Y:Complex32) -> Complex32 { complex_ladiv }
    pub fn ZLADIV(X:Complex64,Y:Complex64) -> Complex64 { complex_ladiv }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(P: f64, Q: f64) -> (u64, u64) {
        (P.to_bits(), Q.to_bits())
    }

    #[test]
    fn both_denominator_orderings_and_signs_keep_hand_derived_components() {
        for (A, B, C, D, expected) in [
            (6.0, 8.0, 2.0, 0.0, (3.0, 4.0)),
            (6.0, 8.0, 0.0, 2.0, (4.0, -3.0)),
            (6.0, 8.0, 2.0, 2.0, (3.5, 0.5)),
            (6.0, 8.0, -2.0, 0.0, (-3.0, -4.0)),
        ] {
            let (mut P, mut Q) = (f64::NAN, f64::NAN);
            DLADIV(A, B, C, D, &mut P, &mut Q);
            assert_eq!((P, Q), expected);
        }
    }

    #[test]
    fn large_numerator_denominator_and_simultaneous_scaling_avoid_overflow() {
        let large = f64::from_bits(0x7fe0_0000_0000_0000);
        let mut P = f64::NAN;
        let mut Q = f64::NAN;
        DLADIV(large, large, large, large, &mut P, &mut Q);
        assert_eq!(bits(P, Q), bits(1.0, 0.0));
        DLADIV(large, 0.0, 2.0, 0.0, &mut P, &mut Q);
        assert_eq!(P.to_bits(), 0x7fd0_0000_0000_0000);
        DLADIV(2.0, 0.0, large, 0.0, &mut P, &mut Q);
        assert_eq!(P.to_bits(), f64::MIN_POSITIVE.to_bits());
    }

    #[test]
    fn simultaneous_small_scaling_preserves_subnormal_ratios() {
        let tiny = f64::from_bits(1);
        let (mut P, mut Q) = (f64::NAN, f64::NAN);
        DLADIV(tiny, tiny, tiny, tiny, &mut P, &mut Q);
        assert_eq!(bits(P, Q), bits(1.0, 0.0));
        DLADIV(f64::MIN_POSITIVE, 0.0, tiny, 0.0, &mut P, &mut Q);
        assert_eq!(P.to_bits(), (1023_u64 + 52) << 52);
    }

    #[test]
    fn tiny_numerator_scaling_restores_the_smallest_component() {
        let (mut P, mut Q) = (f64::NAN, f64::NAN);
        DLADIV(f64::from_bits(1), 0.0, 1.0, 0.0, &mut P, &mut Q);
        assert_eq!(P.to_bits(), 1);
    }

    #[test]
    fn tiny_denominator_scaling_keeps_a_finite_large_quotient() {
        let (mut P, mut Q) = (f64::NAN, f64::NAN);
        DLADIV(
            1.0,
            0.0,
            f64::from_bits((1023_u64 - 969) << 52),
            0.0,
            &mut P,
            &mut Q,
        );
        assert_eq!(P.to_bits(), (1023_u64 + 969) << 52);
    }

    #[test]
    fn helper1_writes_p_before_negating_the_actual_a_argument() {
        let mut A = 3.0;
        let (mut P, mut Q) = (f64::NAN, f64::NAN);
        DLADIV1(&mut A, 2.0, 2.0, 0.0, &mut P, &mut Q);
        assert_eq!(bits(P, Q), bits(1.5, 1.0));
        assert_eq!(A.to_bits(), (-3.0_f64).to_bits());
    }

    #[test]
    fn nonzero_ratio_keeps_the_product_underflow_fallback_distinct() {
        assert_eq!(DLADIV2(2.0, 4.0, 8.0, 4.0, 0.5, 0.25), 1.0);
        let tiny = f64::from_bits(1);
        let large = f64::from_bits(0x7fe0_0000_0000_0000);
        assert_eq!(
            DLADIV2(0.0, tiny, 2.0, 1.0, 0.5, large).to_bits(),
            f64::EPSILON.to_bits()
        );
    }

    #[test]
    fn zero_ratio_reaches_d_times_b_over_c_instead_of_reusing_r() {
        let tiny = f64::from_bits(1);
        let large = f64::from_bits(0x7fe0_0000_0000_0000);
        assert_eq!(
            DLADIV2(0.0, large, large, tiny, 0.0, large).to_bits(),
            (1023_u64 - 51) << 52
        );
    }

    #[test]
    fn negative_zero_ratio_takes_zero_branch_and_preserves_result_sign() {
        assert_eq!(
            DLADIV2(-0.0, -0.0, 1.0, 0.0, -0.0, 1.0).to_bits(),
            (-0.0_f64).to_bits()
        );
    }

    #[test]
    fn complex_wrapper_maps_real_and_imaginary_components_without_interchange() {
        for (Y, expected) in [
            (Complex64 { re: 2.0, im: 0.0 }, (3.0, 4.0)),
            (Complex64 { re: 0.0, im: 2.0 }, (4.0, -3.0)),
        ] {
            let Z = ZLADIV(Complex64 { re: 6.0, im: 8.0 }, Y);
            assert_eq!(bits(Z.re, Z.im), bits(expected.0, expected.1));
        }
    }
}
