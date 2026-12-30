// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Reciprocal scaling, vector dependence, shift vectors and two-pole
//! secular equations used by the LAPACK eigensystem and SVD drivers.

#![allow(
    clippy::too_many_arguments,
    reason = "Preserve original LAPACK argument order"
)]

use super::aux_matrix::{matrix, scale_ratio};
use super::linear::{Field, Outcome, lapack};
use super::lu::machine;
use super::orthogonal::{las2, stride};
use super::positive_tridiagonal::Refine;
use super::reflector::Householder;
use super::triangle_solve::Factor;
use super::{LapackError, storage};
use crate::blas::{Scalar, rotations::rotate};
use crate::fortran::{Complex32, Complex64, workspace};
use crate::precision::{Real, square};

pub(super) fn adjust<T: Real>(
    _: &[u8],
    log10: fn(T) -> T,
    SMALL: &mut T,
    LARGE: &mut T,
) -> Outcome<()> {
    if log10(*LARGE) > T::from_f64(2000.) {
        *SMALL = SMALL.sqrt();
        *LARGE = LARGE.sqrt();
    }
    Ok(())
}

fn rscl<T: Factor>(
    name: &[u8],
    log10: fn(T::Kind) -> T::Kind,
    N: i32,
    SA: T::Kind,
    SX: &mut [T],
    INCX: i32,
) -> Outcome<()> {
    if N <= 0 {
        return Ok(());
    }
    if !SA.is_finite() && !SA.is_nan() {
        return Err(LapackError::InvalidArgument("SA"));
    }
    let mut small = machine::<T::Kind>(b'S');
    let mut big = T::Kind::ONE / small;
    adjust(name, log10, &mut small, &mut big)?;
    scale_ratio(SA, T::Kind::ONE, small, big, false, |mul| {
        T::scale_stride(N, SX, mul, INCX)
    })
}

fn lacrt<T: Scalar>(
    _: &[u8],
    N: i32,
    CX: &mut [T],
    INCX: i32,
    CY: &mut [T],
    INCY: i32,
    C: T,
    S: T,
) -> Outcome<()> {
    rotate(N, CX, INCX, CY, INCY, (C, S), |c, s, x, y| {
        (c.times(x).plus(s.times(y)), c.times(y).minus(s.times(x)))
    })?;
    Ok(())
}

// Gather the active vector entries once. The two reflectors and BLAS
// updates are independent of padding, which is never copied back.
fn lapll<T: Householder + Refine>(
    _: &[u8],
    N: i32,
    X: &mut [T],
    INCX: i32,
    Y: &mut [T],
    INCY: i32,
    SSMIN: &mut T::Kind,
) -> Outcome<()> {
    if N <= 1 {
        *SSMIN = T::Kind::ZERO;
        return Ok(());
    }
    let dx = stride("X", N, INCX, X.len())?;
    let dy = stride("Y", N, INCY, Y.len())?;
    let n = N as usize;
    let mut x = workspace(n, LapackError::AllocationFailure)?;
    let mut y = workspace(n, LapackError::AllocationFailure)?;
    for i in 0..n {
        x[i] = X[i * dx];
        y[i] = Y[i * dy];
    }
    let (alpha, tail) = x.split_at_mut(1);
    let tau = (T::LARFG)(N, &mut alpha[0], tail, 1)?;
    let a11 = alpha[0];
    alpha[0] = T::one();
    let c = tau.conjugated(true).negative().times(T::dot(&x, &y)?);
    T::axpy(c, &mut x, &mut y)?;
    let (head, tail) = y.split_at_mut(2);
    (T::LARFG)(N - 1, &mut head[1], tail, 1)?;
    let value = |v: T| if T::COMPLEX { v.magnitude() } else { v.real() };
    *SSMIN = las2(value(a11), value(head[0]), value(head[1])).0;
    for i in 0..n {
        X[i * dx] = x[i];
        Y[i * dy] = y[i];
    }
    Ok(())
}

fn shift<T: Field>(
    N: i32,
    H: &[T],
    LDH: i32,
    S1: T,
    S2: T,
    imag: Option<(T::Kind, T::Kind)>,
    V: &mut [T],
) -> Outcome<()> {
    if N != 2 && N != 3 {
        return Ok(());
    }
    matrix("H", N, N, LDH, H.len())?;
    storage("V", V.len(), N as usize)?;
    let ld = LDH as usize;
    let h11 = H[0];
    let first = h11.minus(S2);
    let mut scale = first.abs1();
    if let Some((_, si2)) = imag {
        scale += si2.abs();
    }
    scale += H[1].abs1();
    if N == 3 {
        scale += H[2].abs1();
    }
    if scale == T::Kind::ZERO {
        V[..N as usize].fill(T::default());
        return Ok(());
    }
    let h21s = H[1].divide_real(scale);
    let term = h11.minus(S1).times(first.divide_real(scale));
    let correction = |v: T| {
        if let Some((si1, si2)) = imag {
            v.minus(T::from_real(si1 * (si2 / scale)))
        } else {
            v
        }
    };
    let diagonal = |i: usize| h11.plus(H[i * (ld + 1)]).minus(S1).minus(S2);
    if N == 2 {
        V[0] = correction(h21s.times(H[ld]).plus(term));
        V[1] = h21s.times(diagonal(1));
    } else {
        let h31s = H[2].divide_real(scale);
        V[0] = correction(term)
            .plus(H[ld].times(h21s))
            .plus(H[ld * 2].times(h31s));
        V[1] = h21s.times(diagonal(1)).plus(H[1 + ld * 2].times(h31s));
        V[2] = h31s.times(diagonal(2)).plus(h21s.times(H[2 + ld]));
    }
    Ok(())
}

fn real_shift<T: Real>(
    _: &[u8],
    N: i32,
    H: &[T],
    LDH: i32,
    SR1: T,
    SI1: T,
    SR2: T,
    SI2: T,
    V: &mut [T],
) -> Outcome<()> {
    shift(N, H, LDH, SR1, SR2, Some((SI1, SI2)), V)
}
fn complex_shift<T: Field>(
    _: &[u8],
    N: i32,
    H: &[T],
    LDH: i32,
    S1: T,
    S2: T,
    V: &mut [T],
) -> Outcome<()> {
    shift(N, H, LDH, S1, S2, None, V)
}

// LAED5 and LASD5 choose the origin differently. Once selected, the
// quadratic in TAU has the same cancellation-avoiding branches.
fn secular<T: Real>(
    I: i32,
    D: &[T],
    Z: &[T],
    DELTA: &mut [T],
    RHO: T,
    value: &mut T,
    work: Option<&mut [T]>,
) -> Outcome<()> {
    storage("D", D.len(), 2)?;
    storage("Z", Z.len(), 2)?;
    storage("DELTA", DELTA.len(), 2)?;
    let (two, three, four) = (T::from_f64(2.), T::from_f64(3.), T::from_f64(4.));
    let del = D[1] - D[0];
    let gap = if work.is_some() {
        del * (D[1] + D[0])
    } else {
        del
    };
    let first = I == 1 && {
        let w = if work.is_some() {
            T::ONE
                + four
                    * RHO
                    * (square(Z[1]) / (D[0] + three * D[1]) - square(Z[0]) / (three * D[0] + D[1]))
                    / del
        } else {
            T::ONE + two * RHO * (square(Z[1]) - square(Z[0])) / del
        };
        w > T::ZERO
    };
    let index = usize::from(!first);
    let b = (if first { gap } else { -gap }) + RHO * (square(Z[0]) + square(Z[1]));
    let c = RHO * Z[index] * Z[index] * gap;
    let mut tau = if first {
        two * c / (b + (b * b - four * c).abs().sqrt())
    } else {
        let root = (b * b + four * c).sqrt();
        match (I == 1, b > T::ZERO) {
            (true, true) => -two * c / (b + root),
            (true, false) => (b - root) / two,
            (false, true) => (b + root) / two,
            (false, false) => two * c / (-b + root),
        }
    };
    if let Some(work) = work {
        storage("WORK", work.len(), 2)?;
        let sum = square(D[index]) + tau;
        let radicand = if I == 1 && !first { sum.abs() } else { sum };
        tau /= D[index] + radicand.sqrt();
        *value = D[index] + tau;
        DELTA[0] = if first { -tau } else { -(del + tau) };
        DELTA[1] = if first { del - tau } else { -tau };
        work[index] = two * D[index] + tau;
        work[1 - index] = D[0] + tau + D[1];
    } else {
        *value = D[index] + tau;
        DELTA[0] = -Z[0] / if first { tau } else { del + tau };
        DELTA[1] = if first {
            Z[1] / (del - tau)
        } else {
            -Z[1] / tau
        };
        let temp = (square(DELTA[0]) + square(DELTA[1])).sqrt();
        DELTA[0] /= temp;
        DELTA[1] /= temp;
    }
    Ok(())
}

fn laed5<T: Real>(
    _: &[u8],
    I: i32,
    D: &[T],
    Z: &[T],
    DELTA: &mut [T],
    RHO: T,
    DLAM: &mut T,
) -> Outcome<()> {
    secular(I, D, Z, DELTA, RHO, DLAM, None)
}
fn lasd5<T: Real>(
    _: &[u8],
    I: i32,
    D: &[T],
    Z: &[T],
    DELTA: &mut [T],
    RHO: T,
    DSIGMA: &mut T,
    WORK: &mut [T],
) -> Outcome<()> {
    secular(I, D, Z, DELTA, RHO, DSIGMA, Some(WORK))
}

// LANEG retries exactly one 128-element block when its recurrence yields
// NaN, substituting one only for a NaN quotient in that second pass.
fn negative_count<T: Real>(
    mut state: T,
    sigma: T,
    count: usize,
    terms: impl Fn(usize) -> (T, T),
) -> (i32, T) {
    let mut total = 0;
    for block in (0..count).step_by(128) {
        let saved = state;
        for retry in [false, true] {
            state = saved;
            let mut negative = 0;
            for i in block..count.min(block + 128) {
                let (add, mult) = terms(i);
                let pivot = add + state;
                negative += i32::from(pivot < T::ZERO);
                let mut ratio = state / pivot;
                if retry && ratio.is_nan() {
                    ratio = T::ONE;
                }
                state = ratio * mult - sigma;
            }
            if retry || !state.is_nan() {
                total += negative;
                break;
            }
        }
    }
    (total, state)
}

fn laneg<T: Real>(
    _: &[u8],
    N: i32,
    D: &[T],
    LLD: &[T],
    SIGMA: T,
    _pivmin: T,
    R: i32,
) -> Outcome<i32> {
    if !(1..=N).contains(&R) {
        return Err(LapackError::InvalidArgument("R"));
    }
    let n = N as usize;
    storage("D", D.len(), n)?;
    storage("LLD", LLD.len(), n - 1)?;
    let (neg1, t) = negative_count(-SIGMA, SIGMA, R as usize - 1, |i| (D[i], LLD[i]));
    let (neg2, p) = negative_count(D[n - 1] - SIGMA, SIGMA, (N - R) as usize, |i| {
        let j = n - 2 - i;
        (LLD[j], D[j])
    });
    Ok(neg1 + neg2 + i32::from((t + SIGMA) + p < T::ZERO))
}

lapack! {
    pub fn SLABAD(SMALL:value, LARGE:value) { "slabad.f", f32, (), adjust(f32::log10) }
    pub fn SRSCL(N, SA:real, SX:out, INCX) { "srscl.f", f32, (), rscl(f32::log10) }
    pub fn CSRSCL(N, SA:real, SX:out, INCX) { "csrscl.f", Complex32, (), rscl(f32::log10) }
    pub fn SLAPLL(N, X:out, INCX, Y:out, INCY, SSMIN:value) { "slapll.f", f32, (), lapll }
    pub fn CLAPLL(N, X:out, INCX, Y:out, INCY, SSMIN:value) { "clapll.f", Complex32, (), lapll }
    pub fn CLACRT(N, CX:out, INCX, CY:out, INCY, C:Complex32, S:Complex32) { "clacrt.f", Complex32, (), lacrt }
    pub fn SLAQR1(N, H:read, LDH, SR1:real, SI1:real, SR2:real, SI2:real, V:out) { "slaqr1.f", f32, (), real_shift }
    pub fn CLAQR1(N, H:read, LDH, S1:Complex32, S2:Complex32, V:out) { "claqr1.f", Complex32, (), complex_shift }
    pub fn SLAED5(I, D:read, Z:read, DELTA:out, RHO:real, DLAM:value) { "slaed5.f", f32, (), laed5 }
    pub fn SLASD5(I, D:read, Z:read, DELTA:out, RHO:real, DSIGMA:value, WORK:out) { "slasd5.f", f32, (), lasd5 }
    pub fn SLANEG(N, D:read, LLD:read, SIGMA:real, PIVMIN:real, R) { "slaneg.f", f32, i32, laneg }
    pub fn DLABAD(SMALL:value, LARGE:value) { "dlabad.f", f64, (), adjust(f64::log10) }
    pub fn DRSCL(N, SA:real, SX:out, INCX) { "drscl.f", f64, (), rscl(f64::log10) }
    pub fn ZDRSCL(N, SA:real, SX:out, INCX) { "zdrscl.f", Complex64, (), rscl(f64::log10) }
    pub fn DLAPLL(N, X:out, INCX, Y:out, INCY, SSMIN:value) { "dlapll.f", f64, (), lapll }
    pub fn ZLAPLL(N, X:out, INCX, Y:out, INCY, SSMIN:value) { "zlapll.f", Complex64, (), lapll }
    pub fn ZLACRT(N, CX:out, INCX, CY:out, INCY, C:Complex64, S:Complex64) { "zlacrt.f", Complex64, (), lacrt }
    pub fn DLAQR1(N, H:read, LDH, SR1:real, SI1:real, SR2:real, SI2:real, V:out) { "dlaqr1.f", f64, (), real_shift }
    pub fn ZLAQR1(N, H:read, LDH, S1:Complex64, S2:Complex64, V:out) { "zlaqr1.f", Complex64, (), complex_shift }
    pub fn DLAED5(I, D:read, Z:read, DELTA:out, RHO:real, DLAM:value) { "dlaed5.f", f64, (), laed5 }
    pub fn DLASD5(I, D:read, Z:read, DELTA:out, RHO:real, DSIGMA:value, WORK:out) { "dlasd5.f", f64, (), lasd5 }
    pub fn DLANEG(N, D:read, LLD:read, SIGMA:real, PIVMIN:real, R) { "dlaneg.f", f64, i32, laneg }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_shift_and_short_input_preserve_padding() {
        let mut v = [9.; 3];
        DLAQR1(1, &[], 0, 0., 0., 0., 0., &mut v).unwrap();
        assert_eq!(v, [9.; 3]);
        DLAQR1(2, &[0.; 4], 2, 0., 0., 0., 0., &mut v).unwrap();
        assert_eq!(v, [0., 0., 9.]);
    }
    #[test]
    fn laneg_restarts_only_the_block_containing_the_zero_ratio() {
        let mut diagonal = [2.; 132];
        diagonal[128] = 0.;
        assert_eq!(SLANEG(132, &diagonal, &[0.; 131], 0., 0., 132), Ok(0));
    }
}
