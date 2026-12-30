// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Triangular factors and products of columnwise and rowwise block reflectors.
//! Work matrices retain their original leading dimensions and unused triangle.
#![allow(
    non_snake_case,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "Preserve LAPACK operands and loop order"
)]

use super::aux_matrix::matrix;
use super::linear::{Outcome, lapack};
use super::reflector::{Form, Householder as Block};
use super::triangle_solve::adjoint;
use super::{LapackError, storage};
use crate::blas::{Scalar, matrix::LSAME};
use crate::fortran::{Complex32, Complex64};

impl Form {
    fn layout(direct: u8, storev: u8) -> Form {
        match (LSAME(direct, b'F'), LSAME(storev, b'C')) {
            (true, true) => Form::Qr,
            (true, false) => Form::Lq,
            (false, true) => Form::Ql,
            (false, false) => Form::Rq,
        }
    }
    fn check_v(self, n: i32, k: i32, ldv: i32, actual: usize) -> Outcome<()> {
        if k < 0 || k > n {
            return Err(LapackError::InvalidArgument("K"));
        }
        let (m, n) = self.shape(n as usize, k as usize);
        matrix("V", m as i32, n as i32, ldv, actual)
    }
    fn triangle(self) -> u8 {
        if self.trailing() { b'L' } else { b'U' }
    }
}

fn larft<T: Block>(
    _: &[u8],
    DIRECT: u8,
    STOREV: u8,
    N: i32,
    K: i32,
    V: &[T],
    LDV: i32,
    TAU: &[T],
    t: &mut [T],
    LDT: i32,
) -> Outcome<()> {
    factor(Form::layout(DIRECT, STOREV), N, K, V, LDV, TAU, t, LDT)
}

pub(super) fn factor<T: Block>(
    form: Form,
    N: i32,
    K: i32,
    V: &[T],
    LDV: i32,
    TAU: &[T],
    t: &mut [T],
    LDT: i32,
) -> Outcome<()> {
    if N == 0 || K == 0 {
        return Ok(());
    }
    form.check_v(N, K, LDV, V.len())?;
    matrix("T", K, K, LDT, t.len())?;
    let (n, k, ld, ldt) = (N as usize, K as usize, LDV as usize, LDT as usize);
    storage("TAU", TAU.len(), k)?;
    let back = form.trailing();
    let mut prev = if back { 0 } else { n };
    for step in 0..k {
        let i = if back { k - 1 - step } else { step };
        let diag = i * (ldt + 1);
        if !back {
            prev = prev.max(i + 1);
        }
        if TAU[i] == T::default() {
            let rows = if back { i..k } else { 0..i + 1 };
            for j in rows {
                t[j + i * ldt] = T::default();
            }
            continue;
        }
        let target = if back { n - k + i } else { i };
        let nonzero = |j: usize| V[form.index(j, i, ld)] != T::default();
        let (other, size, first, end, last) = if back {
            let last = (0..i).find(|&j| nonzero(j)).unwrap_or(i);
            (i + 1, k - 1 - i, last.max(prev), target, last)
        } else {
            let end = (i + 1..n)
                .rev()
                .find(|&j| nonzero(j))
                .map_or(i + 1, |j| j + 1);
            (0, i, i + 1, end.min(prev), end)
        };
        if size > 0 {
            let (block, current) = if back {
                let (before, after) = t.split_at_mut((i + 1) * ldt);
                (&after[other..], &mut before[diag + 1..diag + 1 + size])
            } else {
                let (before, after) = t.split_at_mut(i * ldt);
                (&*before, &mut after[..size])
            };
            let alpha = TAU[i].negative();
            for j in 0..size {
                // Fortran's leading minus applies to the complete product.
                // Moving it into TAU changes the sign of an exact zero.
                let value = V[form.index(target, other + j, ld)].conjugated(!form.row());
                current[j] = TAU[i].times(value).negative();
            }
            let cols = size as i32;
            if end > first {
                let rows = (end - first) as i32;
                let a = &V[form.index(first, other, ld)..];
                let x = &V[form.index(first, i, ld)..];
                if !form.row() {
                    (T::GEMV)(
                        adjoint::<T>(),
                        rows,
                        cols,
                        alpha,
                        a,
                        LDV,
                        x,
                        1,
                        T::one(),
                        current,
                        1,
                    )?;
                } else if T::COMPLEX {
                    (T::GEMM)(
                        b'N',
                        b'C',
                        cols,
                        1,
                        rows,
                        alpha,
                        a,
                        LDV,
                        x,
                        LDV,
                        T::one(),
                        current,
                        LDT,
                    )?;
                } else {
                    (T::GEMV)(
                        b'N',
                        cols,
                        rows,
                        alpha,
                        a,
                        LDV,
                        x,
                        LDV,
                        T::one(),
                        current,
                        1,
                    )?;
                }
            }
            (T::TRMV)(form.triangle(), b'N', b'N', cols, block, LDT, current, 1)?;
        }
        if !back {
            prev = if i == 0 { last } else { prev.max(last) };
        } else if i + 1 < k {
            prev = if i == 0 { last } else { prev.min(last) };
        }
        t[diag] = TAU[i];
    }
    Ok(())
}

fn larfb<T: Block>(
    _: &[u8],
    SIDE: u8,
    TRANS: u8,
    DIRECT: u8,
    STOREV: u8,
    M: i32,
    N: i32,
    K: i32,
    V: &[T],
    LDV: i32,
    t: &[T],
    LDT: i32,
    C: &mut [T],
    LDC: i32,
    WORK: &mut [T],
    LDWORK: i32,
) -> Outcome<()> {
    if !LSAME(SIDE, b'L') && !LSAME(SIDE, b'R') || !LSAME(STOREV, b'C') && !LSAME(STOREV, b'R') {
        return Ok(());
    }
    apply(
        Form::layout(DIRECT, STOREV),
        LSAME(SIDE, b'L'),
        TRANS,
        (M, N, K),
        (V, LDV),
        (t, LDT),
        (C, LDC),
        (WORK, LDWORK),
    )
}

pub(super) fn op<T: Scalar>(transpose: bool) -> u8 {
    if transpose { adjoint::<T>() } else { b'N' }
}

pub(super) fn check_product(
    (m, n, k): (i32, i32, i32),
    width: i32,
    t: (i32, usize),
    c: (i32, usize),
    work: (i32, usize),
) -> Outcome<()> {
    matrix("T", k, k, t.0, t.1)?;
    matrix("C", m, n, c.0, c.1)?;
    matrix("WORK", width, k, work.0, work.1)
}

pub(super) fn apply<T: Block>(
    form: Form,
    left: bool,
    TRANS: u8,
    (M, N, K): (i32, i32, i32),
    (V, LDV): (&[T], i32),
    (t, LDT): (&[T], i32),
    (C, LDC): (&mut [T], i32),
    (WORK, LDWORK): (&mut [T], i32),
) -> Outcome<()> {
    if M <= 0 || N <= 0 || K == 0 {
        return Ok(());
    }
    let (order, width) = if left { (M, N) } else { (N, M) };
    form.check_v(order, K, LDV, V.len())?;
    check_product(
        (M, N, K),
        width,
        (LDT, t.len()),
        (LDC, C.len()),
        (LDWORK, WORK.len()),
    )?;
    let rest = order - K;
    let (anchor, tail) = if form.trailing() {
        (rest as usize, 0)
    } else {
        (0, K as usize)
    };
    let index = |i: usize, j: usize| {
        if left {
            j + i * LDC as usize
        } else {
            i + j * LDC as usize
        }
    };
    for j in 0..K as usize {
        for i in 0..width as usize {
            WORK[i + j * LDWORK as usize] = C[index(i, anchor + j)].conjugated(left);
        }
    }
    let uplo = if form.row() ^ form.trailing() {
        b'U'
    } else {
        b'L'
    };
    let v1 = &V[form.index(anchor, 0, LDV as usize)..];
    let trmm = |u: u8, trans: u8, diag: u8, a: &[T], lda: i32, w: &mut [T]| {
        (T::TRMM)(b'R', u, trans, diag, width, K, T::one(), a, lda, w, LDWORK)
    };
    trmm(uplo, op::<T>(form.row()), b'U', v1, LDV, WORK)?;
    let tv = form.index(tail, 0, LDV as usize);
    let tc = index(0, tail);
    if rest > 0 {
        (T::GEMM)(
            op::<T>(left),
            op::<T>(form.row()),
            width,
            K,
            rest,
            T::one(),
            &C[tc..],
            LDC,
            &V[tv..],
            LDV,
            T::one(),
            WORK,
            LDWORK,
        )?;
    }
    let trans_t = if left {
        op::<T>(LSAME(TRANS, b'N'))
    } else {
        TRANS
    };
    trmm(form.triangle(), trans_t, b'N', t, LDT, WORK)?;
    if rest > 0 {
        let (ta, tb, m, n, a, lda, b, ldb) = if left {
            (
                op::<T>(form.row()),
                adjoint::<T>(),
                rest,
                width,
                &V[tv..],
                LDV,
                &*WORK,
                LDWORK,
            )
        } else {
            (
                b'N',
                op::<T>(!form.row()),
                width,
                rest,
                &*WORK,
                LDWORK,
                &V[tv..],
                LDV,
            )
        };
        T::gemm(ta, tb, m, n, K, a, lda, b, ldb, &mut C[tc..], LDC)?;
    }
    trmm(uplo, op::<T>(!form.row()), b'U', v1, LDV, WORK)?;
    for j in 0..K as usize {
        for i in 0..width as usize {
            let dst = index(i, anchor + j);
            C[dst] = C[dst].minus(WORK[i + j * LDWORK as usize].conjugated(left));
        }
    }
    Ok(())
}

lapack! {
    pub fn SLARFT(DIRECT:u8, STOREV:u8, N, K, V:read, LDV, TAU:read, T:out, LDT) { "slarft.f", f32, (), larft }
    pub fn DLARFT(DIRECT:u8, STOREV:u8, N, K, V:read, LDV, TAU:read, T:out, LDT) { "dlarft.f", f64, (), larft }
    pub fn CLARFT(DIRECT:u8, STOREV:u8, N, K, V:read, LDV, TAU:read, T:out, LDT) { "clarft.f", Complex32, (), larft }
    pub fn ZLARFT(DIRECT:u8, STOREV:u8, N, K, V:read, LDV, TAU:read, T:out, LDT) { "zlarft.f", Complex64, (), larft }
}

// Each matrix is followed by its own leading dimension in the external API.
macro_rules! applications {
    ($(pub fn $name:ident($side:ident,$trans:ident,$dir:ident,$store:ident,$m:ident,$n:ident,$k:ident,
        $v:ident,$lv:ident,$t:ident,$lt:ident,$c:ident,$lc:ident,$w:ident,$lw:ident){$path:literal,$ty:ident})+) => {
        lapack! {
            $(pub fn $name($side,$trans,$dir:u8,$store:u8,$m,$n,$k,$v:read,$lv,$t:read,$lt,$c:out,$lc,$w:out,$lw)
                { $path,$ty,(),larfb })+
        }
    };
}
applications! {
    pub fn SLARFB(SIDE, TRANS, DIRECT, STOREV, M, N, K, V, LDV, T, LDT, C, LDC, WORK, LDWORK) { "slarfb.f", f32 }
    pub fn DLARFB(SIDE, TRANS, DIRECT, STOREV, M, N, K, V, LDV, T, LDT, C, LDC, WORK, LDWORK) { "dlarfb.f", f64 }
    pub fn CLARFB(SIDE, TRANS, DIRECT, STOREV, M, N, K, V, LDV, T, LDT, C, LDC, WORK, LDWORK) { "clarfb.f", Complex32 }
    pub fn ZLARFB(SIDE, TRANS, DIRECT, STOREV, M, N, K, V, LDV, T, LDT, C, LDC, WORK, LDWORK) { "zlarfb.f", Complex64 }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn backward_factor_preserves_negation_after_complex_cancellation() {
        let zero = Complex64::default();
        let tau = [Complex64 { re: 1., im: 1. }, zero];
        for storage in *b"CR" {
            let mut t = [Complex64::from_real(3.); 4];
            ZLARFT(b'B', storage, 2, 2, &[zero; 4], 2, &tau, &mut t, 2).unwrap();
            let bits = (-0.0f64).to_bits();
            assert_eq!((t[1].re.to_bits(), t[1].im.to_bits()), (bits, bits));
            assert_eq!(t[2], Complex64::from_real(3.));
        }
    }
}
