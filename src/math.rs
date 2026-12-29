//! Error functions used by pseudopotential and exchange calculations.
//! Adapted from rust-lang/libm libm/src/math/erf.rs at
//! 8f7436d260f000f054042545bb6e4c0d99fe35b2. See reference/math-intrinsics.json,
//! NOTICE and licenses/libm-LICENSE.txt. Word operations use safe f64 bit
//! conversions and exp uses std.

/* origin: FreeBSD /usr/src/lib/msun/src/s_erf.c */
/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */
/* double erf(double x)
 * double erfc(double x)
 *                           x
 *                    2      |\
 *     erf(x)  =  ---------  | exp(-t*t)dt
 *                 sqrt(pi) \|
 *                           0
 *
 *     erfc(x) =  1-erf(x)
 *  Note that
 *              erf(-x) = -erf(x)
 *              erfc(-x) = 2 - erfc(x)
 *
 * Method:
 *      1. For |x| in [0, 0.84375]
 *          erf(x)  = x + x*R(x^2)
 *          erfc(x) = 1 - erf(x)           if x in [-.84375,0.25]
 *                  = 0.5 + ((0.5-x)-x*R)  if x in [0.25,0.84375]
 *         where R = P/Q where P is an odd poly of degree 8 and
 *         Q is an odd poly of degree 10.
 *                                               -57.90
 *                      | R - (erf(x)-x)/x | <= 2
 *
 *
 *         Remark. The formula is derived by noting
 *          erf(x) = (2/sqrt(pi))*(x - x^3/3 + x^5/10 - x^7/42 + ....)
 *         and that
 *          2/sqrt(pi) = 1.128379167095512573896158903121545171688
 *         is close to one. The interval is chosen because the fix
 *         point of erf(x) is near 0.6174 (i.e., erf(x)=x when x is
 *         near 0.6174), and by some experiment, 0.84375 is chosen to
 *         guarantee the error is less than one ulp for erf.
 *
 *      2. For |x| in [0.84375,1.25], let s = |x| - 1, and
 *         c = 0.84506291151 rounded to single (24 bits)
 *              erf(x)  = sign(x) * (c  + P1(s)/Q1(s))
 *              erfc(x) = (1-c)  - P1(s)/Q1(s) if x > 0
 *                        1+(c+P1(s)/Q1(s))    if x < 0
 *              |P1/Q1 - (erf(|x|)-c)| <= 2**-59.06
 *         Remark: here we use the taylor series expansion at x=1.
 *              erf(1+s) = erf(1) + s*Poly(s)
 *                       = 0.845.. + P1(s)/Q1(s)
 *         That is, we use rational approximation to approximate
 *                      erf(1+s) - (c = (single)0.84506291151)
 *         Note that |P1/Q1|< 0.078 for x in [0.84375,1.25]
 *         where
 *              P1(s) = degree 6 poly in s
 *              Q1(s) = degree 6 poly in s
 *
 *      3. For x in [1.25,1/0.35(~2.857143)],
 *              erfc(x) = (1/x)*exp(-x*x-0.5625+R1/S1)
 *              erf(x)  = 1 - erfc(x)
 *         where
 *              R1(z) = degree 7 poly in z, (z=1/x^2)
 *              S1(z) = degree 8 poly in z
 *
 *      4. For x in [1/0.35,28]
 *              erfc(x) = (1/x)*exp(-x*x-0.5625+R2/S2) if x > 0
 *                      = 2.0 - (1/x)*exp(-x*x-0.5625+R2/S2) if -6<x<0
 *                      = 2.0 - tiny            (if x <= -6)
 *              erf(x)  = sign(x)*(1.0 - erfc(x)) if x < 6, else
 *              erf(x)  = sign(x)*(1.0 - tiny)
 *         where
 *              R2(z) = degree 6 poly in z, (z=1/x^2)
 *              S2(z) = degree 7 poly in z
 *
 *      Note1:
 *         To compute exp(-x*x-0.5625+R/S), let s be a single
 *         precision number and s := x; then
 *              -x*x = -s*s + (s-x)*(s+x)
 *              exp(-x*x-0.5626+R/S) =
 *                      exp(-s*s-0.5625)*exp((s-x)*(s+x)+R/S);
 *      Note2:
 *         Here 4 and 5 make use of the asymptotic series
 *                        exp(-x*x)
 *              erfc(x) ~ ---------- * ( 1 + Poly(1/x^2) )
 *                        x*sqrt(pi)
 *         We use rational approximation to approximate
 *              g(s)=f(1/x^2) = log(erfc(x)*x) - x*x + 0.5625
 *         Here is the error bound for R1/S1 and R2/S2
 *              |R1/S1 - f(x)|  < 2**(-62.57)
 *              |R2/S2 - f(x)|  < 2**(-61.52)
 *
 *      5. For inf > x >= 28
 *              erf(x)  = sign(x) *(1 - tiny)  (raise inexact)
 *              erfc(x) = tiny*tiny (raise underflow) if x > 0
 *                      = 2 - tiny if x<0
 *
 *      7. Special case:
 *              erf(0)  = 0, erf(inf)  = 1, erf(-inf) = -1,
 *              erfc(0) = 1, erfc(inf) = 0, erfc(-inf) = 2,
 *              erfc/erf(NaN) is NaN
 */

const ERX: f64 = f64::from_bits(0x3FEB0AC160000000);
/*
 * Coefficients for approximation to  erf on [0,0.84375]
 */
const EFX8: f64 = f64::from_bits(0x3FF06EBA8214DB69);
const PP0: f64 = f64::from_bits(0x3FC06EBA8214DB68);
const PP1: f64 = f64::from_bits(0xBFD4CD7D691CB913);
const PP2: f64 = f64::from_bits(0xBF9D2A51DBD7194F);
const PP3: f64 = f64::from_bits(0xBF77A291236668E4);
const PP4: f64 = f64::from_bits(0xBEF8EAD6120016AC);
const QQ1: f64 = f64::from_bits(0x3FD97779CDDADC09);
const QQ2: f64 = f64::from_bits(0x3FB0A54C5536CEBA);
const QQ3: f64 = f64::from_bits(0x3F74D022C4D36B0F);
const QQ4: f64 = f64::from_bits(0x3F215DC9221C1A10);
const QQ5: f64 = f64::from_bits(0xBED09C4342A26120);
/*
 * Coefficients for approximation to  erf  in [0.84375,1.25]
 */
const PA0: f64 = f64::from_bits(0xBF6359B8BEF77538);
const PA1: f64 = f64::from_bits(0x3FDA8D00AD92B34D);
const PA2: f64 = f64::from_bits(0xBFD7D240FBB8C3F1);
const PA3: f64 = f64::from_bits(0x3FD45FCA805120E4);
const PA4: f64 = f64::from_bits(0xBFBC63983D3E28EC);
const PA5: f64 = f64::from_bits(0x3FA22A36599795EB);
const PA6: f64 = f64::from_bits(0xBF61BF380A96073F);
const QA1: f64 = f64::from_bits(0x3FBB3E6618EEE323);
const QA2: f64 = f64::from_bits(0x3FE14AF092EB6F33);
const QA3: f64 = f64::from_bits(0x3FB2635CD99FE9A7);
const QA4: f64 = f64::from_bits(0x3FC02660E763351F);
const QA5: f64 = f64::from_bits(0x3F8BEDC26B51DD1C);
const QA6: f64 = f64::from_bits(0x3F888B545735151D);
/*
 * Coefficients for approximation to  erfc in [1.25,1/0.35]
 */
const RA0: f64 = f64::from_bits(0xBF843412600D6435);
const RA1: f64 = f64::from_bits(0xBFE63416E4BA7360);
const RA2: f64 = f64::from_bits(0xC0251E0441B0E726);
const RA3: f64 = f64::from_bits(0xC04F300AE4CBA38D);
const RA4: f64 = f64::from_bits(0xC0644CB184282266);
const RA5: f64 = f64::from_bits(0xC067135CEBCCABB2);
const RA6: f64 = f64::from_bits(0xC054526557E4D2F2);
const RA7: f64 = f64::from_bits(0xC023A0EFC69AC25C);
const SA1: f64 = f64::from_bits(0x4033A6B9BD707687);
const SA2: f64 = f64::from_bits(0x4061350C526AE721);
const SA3: f64 = f64::from_bits(0x407B290DD58A1A71);
const SA4: f64 = f64::from_bits(0x40842B1921EC2868);
const SA5: f64 = f64::from_bits(0x407AD02157700314);
const SA6: f64 = f64::from_bits(0x405B28A3EE48AE2C);
const SA7: f64 = f64::from_bits(0x401A47EF8E484A93);
const SA8: f64 = f64::from_bits(0xBFAEEFF2EE749A62);
/*
 * Coefficients for approximation to  erfc in [1/.35,28]
 */
const RB0: f64 = f64::from_bits(0xBF84341239E86F4A);
const RB1: f64 = f64::from_bits(0xBFE993BA70C285DE);
const RB2: f64 = f64::from_bits(0xC031C209555F995A);
const RB3: f64 = f64::from_bits(0xC064145D43C5ED98);
const RB4: f64 = f64::from_bits(0xC083EC881375F228);
const RB5: f64 = f64::from_bits(0xC09004616A2E5992);
const RB6: f64 = f64::from_bits(0xC07E384E9BDC383F);
const SB1: f64 = f64::from_bits(0x403E568B261D5190);
const SB2: f64 = f64::from_bits(0x40745CAE221B9F0A);
const SB3: f64 = f64::from_bits(0x409802EB189D5118);
const SB4: f64 = f64::from_bits(0x40A8FFB7688C246A);
const SB5: f64 = f64::from_bits(0x40A3F219CEDF3BE6);
const SB6: f64 = f64::from_bits(0x407DA874E79FE763);
const SB7: f64 = f64::from_bits(0xC03670E242712D62);

fn erfc1(x: f64) -> f64 {
    let s = x.abs() - 1.0;
    let p = PA0 + s * (PA1 + s * (PA2 + s * (PA3 + s * (PA4 + s * (PA5 + s * PA6)))));
    let q = 1.0 + s * (QA1 + s * (QA2 + s * (QA3 + s * (QA4 + s * (QA5 + s * QA6)))));

    1.0 - ERX - p / q
}

// Additional Rust precision helpers, not translated QE declarations. They are
// used only for the bounded ERFC middle interval. All operands in these
// polynomials are small normal numbers (or zero), so Dekker splitting cannot
// overflow or underflow. The shared original erf path remains unchanged.
fn erfc_two_sum(a: f64, b: f64) -> (f64, f64) {
    let hi = a + b;
    let b_round = hi - a;
    let lo = (a - (hi - b_round)) + (b - b_round);
    (hi, lo)
}

fn erfc_two_product(a: f64, b: f64) -> (f64, f64) {
    const SPLITTER: f64 = 134217729.0;
    let a_split = SPLITTER * a;
    let a_hi = a_split - (a_split - a);
    let a_lo = a - a_hi;
    let b_split = SPLITTER * b;
    let b_hi = b_split - (b_split - b);
    let b_lo = b - b_hi;
    let hi = a * b;
    let error1 = hi - a_hi * b_hi;
    let error2 = error1 - a_lo * b_hi;
    let error3 = error2 - a_hi * b_lo;
    let lo = a_lo * b_lo - error3;
    (hi, lo)
}

fn erfc_compensated_horner(s: f64, coefficients: &[f64]) -> (f64, f64) {
    let mut hi = coefficients[coefficients.len() - 1];
    let mut lo = 0.0;
    for &coefficient in coefficients[..coefficients.len() - 1].iter().rev() {
        let (product_hi, product_lo) = erfc_two_product(hi, s);
        let (sum_hi, sum_lo) = erfc_two_sum(product_hi, coefficient);
        (hi, lo) = erfc_two_sum(sum_hi, (product_lo + lo * s) + sum_lo);
    }
    (hi, lo)
}

fn erfc1_compensated(x: f64) -> f64 {
    let s = x.abs() - 1.0;
    let p = erfc_compensated_horner(s, &[PA0, PA1, PA2, PA3, PA4, PA5, PA6]);
    let q = erfc_compensated_horner(s, &[1.0, QA1, QA2, QA3, QA4, QA5, QA6]);
    let quotient = p.0 / q.0;
    let product = erfc_two_product(quotient, q.0);
    let residual = erfc_two_sum(p.0, -product.0);
    let correction = (residual.0 + ((residual.1 + p.1) - product.1 - quotient * q.1)) / q.0;
    let quotient = erfc_two_sum(quotient, correction);
    let result = erfc_two_sum(1.0 - ERX, -quotient.0);
    result.0 + (result.1 - quotient.1)
}

fn erfc2(ix: u32, mut x: f64) -> f64 {
    let r: f64;
    let big_s: f64;

    if ix < 0x3ff40000 {
        /* |x| < 1.25 */
        return erfc1(x);
    }

    x = x.abs();
    let s = 1.0 / (x * x);
    if ix < 0x4006db6d {
        /* |x| < 1/.35 ~ 2.85714 */
        r = RA0 + s * (RA1 + s * (RA2 + s * (RA3 + s * (RA4 + s * (RA5 + s * (RA6 + s * RA7))))));
        big_s = 1.0
            + s * (SA1
                + s * (SA2 + s * (SA3 + s * (SA4 + s * (SA5 + s * (SA6 + s * (SA7 + s * SA8)))))));
    } else {
        /* |x| > 1/.35 */
        r = RB0 + s * (RB1 + s * (RB2 + s * (RB3 + s * (RB4 + s * (RB5 + s * RB6)))));
        big_s =
            1.0 + s * (SB1 + s * (SB2 + s * (SB3 + s * (SB4 + s * (SB5 + s * (SB6 + s * SB7))))));
    }
    let z = f64::from_bits(x.to_bits() & 0xffff_ffff_0000_0000);

    (-z * z - 0.5625).exp() * ((z - x) * (z + x) + r / big_s).exp() / x
}

/// Error function (f64)
///
/// Returns the dimensionless integral `2/sqrt(pi) * integral(0..x, exp(-t*t))`.
///
/// Piecewise rational approximations, constants and evaluation order follow the
/// pinned Rust-libm/Sun implementation. Standard Rust `f64::exp` supplies the
/// elementary exponential. IEEE exception flags/traps are not reproduced.
pub fn erf(x: f64) -> f64 {
    let r: f64;
    let s: f64;
    let z: f64;
    let y: f64;
    let mut ix: u32;
    ix = (x.to_bits() >> 32) as u32;
    let sign = (ix >> 31) as usize;
    ix &= 0x7fffffff;
    if ix >= 0x7ff00000 {
        /* erf(nan)=nan, erf(+-inf)=+-1 */
        return 1.0 - 2.0 * (sign as f64) + 1.0 / x;
    }
    if ix < 0x3feb0000 {
        /* |x| < 0.84375 */
        if ix < 0x3e300000 {
            /* |x| < 2**-28 */
            /* avoid underflow */
            return 0.125 * (8.0 * x + EFX8 * x);
        }
        z = x * x;
        r = PP0 + z * (PP1 + z * (PP2 + z * (PP3 + z * PP4)));
        s = 1.0 + z * (QQ1 + z * (QQ2 + z * (QQ3 + z * (QQ4 + z * QQ5))));
        y = r / s;
        return x + x * y;
    }
    if ix < 0x40180000 {
        /* 0.84375 <= |x| < 6 */
        y = 1.0 - erfc2(ix, x);
    } else {
        let x1p_1022 = f64::from_bits(0x0010000000000000);
        y = 1.0 - x1p_1022;
    }

    if sign != 0 { -y } else { y }
}

/// Complementary error function (f64).
///
/// Computes the dimensionless complementary integral directly, preserving
/// positive tails that would be lost by subtracting `erf(x)` from one.
/// The pinned Rust-libm/Sun coefficients and piecewise formula are retained.
/// Compensated arithmetic improves the middle interval's rounding; standard
/// Rust `f64::exp` supplies the elementary exponential. IEEE exception
/// flags/traps and nondefault rounding modes are not reproduced.
#[allow(clippy::needless_late_init)] // Preserve the upstream declaration order.
pub fn erfc(x: f64) -> f64 {
    let r: f64;
    let s: f64;
    let z: f64;
    let y: f64;
    let mut ix: u32;
    let sign: usize;

    ix = (x.to_bits() >> 32) as u32;
    sign = (ix >> 31) as usize;
    ix &= 0x7fffffff;
    if ix >= 0x7ff00000 {
        /* erfc(nan)=nan, erfc(+-inf)=0,2 */
        return 2.0 * (sign as f64) + 1.0 / x;
    }
    if ix < 0x3feb0000 {
        /* |x| < 0.84375 */
        if ix < 0x3c700000 {
            /* |x| < 2**-56 */
            return 1.0 - x;
        }
        z = x * x;
        r = PP0 + z * (PP1 + z * (PP2 + z * (PP3 + z * PP4)));
        s = 1.0 + z * (QQ1 + z * (QQ2 + z * (QQ3 + z * (QQ4 + z * QQ5))));
        y = r / s;
        if sign != 0 || ix < 0x3fd00000 {
            /* x < 1/4 */
            return 1.0 - (x + x * y);
        }
        return 0.5 - (x - 0.5 + x * y);
    }
    if ix < 0x403c0000 {
        /* 0.84375 <= |x| < 28 */
        if ix < 0x3ff40000 {
            y = erfc1_compensated(x);
            return if sign != 0 { 2.0 - y } else { y };
        }
        if sign != 0 {
            return 2.0 - erfc2(ix, x);
        } else {
            return erfc2(ix, x);
        }
    }

    let x1p_1022 = f64::from_bits(0x0010000000000000);
    if sign != 0 {
        2.0 - x1p_1022
    } else {
        x1p_1022 * x1p_1022
    }
}
