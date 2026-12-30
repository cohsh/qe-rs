// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! QR, QL, LQ and RQ with LAPACK workspace queries and blocking. The
//! unblocked parts and all short panels use the same elementary routines.
#![allow(
    non_snake_case,
    clippy::too_many_arguments,
    reason = "Retain the LAPACK dimensions and interfaces"
)]

use super::aux_matrix::{Region, copy_matrix, matrix};
use super::block_reflector as block;
use super::linear::{Field, Outcome, adapter, lapack};
use super::reflector::{self, Form, Form::*, Householder as Block};
use super::{ILAENV, LapackError, illegal, storage};
use crate::fortran::{Complex32, Complex64, workspace};
use crate::precision::Real;

pub(super) fn query<T: Field>(work: &mut [T], value: i32) -> Outcome<()> {
    storage("WORK", work.len(), 1)?;
    work[0] = T::from_real(T::Kind::from_f64(f64::from(value)));
    Ok(())
}

pub(super) fn work_check(
    name: &[u8],
    len: usize,
    lwork: i32,
    minimum: i32,
    argument: i32,
) -> Outcome<()> {
    if lwork == -1 {
        return Ok(());
    }
    if lwork < minimum.max(1) {
        return Err(illegal(name, -argument));
    }
    storage("WORK", len, lwork as usize)
}

pub(super) fn product(a: i32, b: i32) -> Outcome<i32> {
    a.checked_mul(b).ok_or(LapackError::IntegerOverflow)
}

enum Task<'a, T> {
    Factor(&'a mut [T]),
    Generate(i32, &'a [T]),
}

impl<T: Block> Task<'_, T> {
    fn tau(&self) -> &[T] {
        match self {
            Self::Factor(tau) => tau,
            Self::Generate(_, tau) => tau,
        }
    }

    fn panel(
        &mut self,
        name: &[u8],
        form: Form,
        shape: (usize, usize, usize),
        a: &mut [T],
        lda: i32,
        start: usize,
        work: &mut [T],
    ) -> Outcome<()> {
        let (m, n) = form.shape(shape.0, shape.1);
        match self {
            Self::Factor(tau) => reflector::factor(
                name,
                form,
                m as i32,
                n as i32,
                a,
                lda,
                &mut tau[start..],
                work,
            )?,
            Self::Generate(_, tau) => reflector::form_q(
                name,
                form,
                m as i32,
                n as i32,
                shape.2 as i32,
                a,
                lda,
                &tau[start..],
                work,
            )?,
        };
        Ok(())
    }
}

// LARFT occupies the leading rows of WORK and LARFB the remaining rows.
// Snapshot their disjoint inputs before borrowing each mutable matrix.
fn panel_product<T: Block>(
    form: Form,
    generating: bool,
    order: usize,
    width: usize,
    ib: usize,
    a: &mut [T],
    offsets: (usize, usize),
    lda: i32,
    tau: &[T],
    work: &mut [T],
    ldwork: i32,
) -> Outcome<()> {
    let (vm, vn) = form.shape(order, ib);
    let mut v = workspace(vm * vn, LapackError::AllocationFailure)?;
    copy_matrix(
        Region::Full,
        vm as i32,
        vn as i32,
        &a[offsets.0..],
        lda,
        &mut v,
        vm as i32,
        Some,
    )?;
    let k = ib as i32;
    block::factor(form, order as i32, k, &v, vm as i32, tau, work, ldwork)?;
    let mut t = workspace(ib * ib, LapackError::AllocationFailure)?;
    let triangle = if form.trailing() {
        Region::Lower
    } else {
        Region::Upper
    };
    copy_matrix(triangle, k, k, work, ldwork, &mut t, k, Some)?;
    let (m, n) = form.shape(order, width);
    block::apply(
        form,
        !form.row(),
        block::op::<T>(form.row() == generating),
        (m as i32, n as i32, k),
        (&v, vm as i32),
        (&t, k),
        (&mut a[offsets.1..], lda),
        (&mut work[ib..], ldwork),
    )
}

// GE* and TZRZF use the same crossover and workspace test for
// bottom-up panels. The requested workspace and the usable width can differ.
pub(super) fn panel_plan(
    k: usize,
    nw: i32,
    mut nb: i32,
    LWORK: i32,
    env: impl Fn(i32) -> Outcome<i32>,
) -> Outcome<(usize, usize, i32)> {
    let mut iws = nw;
    let mut kk = 0;
    if nb > 1 && nb < k as i32 {
        let nx = env(3)?.max(0) as usize;
        if nx < k {
            iws = product(nw, nb)?;
            let mut minimum = 2;
            if LWORK < iws {
                nb = LWORK / nw;
                minimum = env(2)?.max(2);
            }
            if nb >= minimum && nb < k as i32 {
                kk = k.min((k - nx).div_ceil(nb as usize) * nb as usize);
            }
        }
    }
    let nb = nb.max(1) as usize;
    Ok((nb, kk, iws))
}

fn decompose<T: Block>(
    name: &[u8],
    form: Form,
    M: i32,
    N: i32,
    A: &mut [T],
    LDA: i32,
    mut task: Task<'_, T>,
    WORK: &mut [T],
    LWORK: i32,
) -> Outcome<i32> {
    let generating = matches!(task, Task::Generate(..));
    let back = form.trailing();
    let arg = if generating { 8 } else { 7 };
    let (order, lines, k, ld, source_k) = match task {
        Task::Generate(K, _) => {
            let (order, lines, k, ld) = reflector::generator_args(name, form, M, N, K, LDA)?;
            (order, lines, k, ld, K)
        }
        Task::Factor(_) => {
            let (m, n, ld) = reflector::dimensions(name, M, N, LDA)?;
            let (order, lines) = form.shape(m, n);
            (order, lines, m.min(n), ld, -1)
        }
    };
    let nw = lines as i32;
    let empty = if generating { lines == 0 } else { k == 0 };
    let env = |spec| ILAENV(spec, name, b" ", M, N, source_k, -1);
    let nb = env(1)?;
    let optimum = if back && empty {
        1
    } else {
        product(if generating { nw.max(1) } else { nw }, nb)?
    };
    query(WORK, optimum)?;
    work_check(name, WORK.len(), LWORK, nw, arg)?;
    if LWORK == -1 {
        return Ok(0);
    }
    if empty {
        query(WORK, 1)?;
        return Ok(0);
    }
    matrix("A", M, N, LDA, A.len())?;
    storage("TAU", task.tau().len(), k)?;
    let (nb, kk, iws) = panel_plan(k, nw, nb, LWORK, env)?;
    let unblocked = |task: &mut Task<'_, T>, a: &mut [T], work: &mut [T]| -> Outcome<()> {
        if kk < lines && (generating || kk < order) {
            let first = if back { 0 } else { kk };
            task.panel(
                name,
                form,
                (order - kk, lines - kk, k - kk),
                &mut a[first * (ld + 1)..],
                LDA,
                first,
                work,
            )?;
        }
        Ok(())
    };
    let clear = |a: &mut [T], start: usize, count: usize, padding: usize| {
        let rows = if back {
            order - padding..order
        } else {
            0..padding
        };
        for j in start..start + count {
            for i in rows.clone() {
                a[form.index(i, j, ld)] = T::default();
            }
        }
    };
    if generating {
        if kk > 0 {
            clear(A, if back { 0 } else { kk }, lines - kk, kk);
        }
        unblocked(&mut task, A, WORK)?;
    }
    let blocks = kk.div_ceil(nb);
    for b in 0..blocks {
        let j = if generating == back {
            b
        } else {
            blocks - 1 - b
        };
        let i = if back { k - kk + j * nb } else { j * nb };
        let ib = nb.min(k - i);
        let (start, active, line, target, width) = if back {
            (0, order - k + i + ib, lines - k + i, 0, lines - k + i)
        } else {
            (i, order - i, i, i + ib, lines - i - ib)
        };
        let panel = form.index(start, line, ld);
        if !generating {
            task.panel(name, form, (active, ib, ib), &mut A[panel..], LDA, i, WORK)?;
        }
        if width > 0 {
            let offsets = (panel, form.index(start, target, ld));
            panel_product(
                form,
                generating,
                active,
                width,
                ib,
                A,
                offsets,
                LDA,
                &task.tau()[i..],
                WORK,
                nw,
            )?;
        }
        if generating {
            task.panel(name, form, (active, ib, ib), &mut A[panel..], LDA, i, WORK)?;
            clear(A, line, ib, order - active);
        }
    }
    if !generating {
        unblocked(&mut task, A, WORK)?;
    }
    query(WORK, iws)?;
    Ok(0)
}

adapter!(pub(super) factor<T:Block>(form:Form,m:i32,n:i32,a:&mut[T],lda:i32,tau:&mut[T],work:&mut[T],lwork:i32)
    -> i32, decompose(form,m,n,a,lda,Task::Factor(tau),work,lwork));
adapter!(form_q<T:Block>(form:Form,m:i32,n:i32,k:i32,a:&mut[T],lda:i32,tau:&[T],work:&mut[T],lwork:i32)
    -> i32, generate(form,(m,n,k),(a,lda),tau,(work,lwork)));
adapter!(apply_q<T:Block>(form:Form,side:u8,trans:u8,m:i32,n:i32,k:i32,a:&[T],lda:i32,tau:&[T],c:&mut[T],ldc:i32,work:&mut[T],lwork:i32)
    -> i32, apply_blocks(form,(side,trans),(m,n,k),(a,lda),tau,(c,ldc),(work,lwork)));

pub(super) fn generate<T: Block>(
    name: &[u8],
    form: Form,
    (m, n, k): (i32, i32, i32),
    (a, lda): (&mut [T], i32),
    tau: &[T],
    (work, lwork): (&mut [T], i32),
) -> Outcome<i32> {
    decompose(
        name,
        form,
        m,
        n,
        a,
        lda,
        Task::Generate(k, tau),
        work,
        lwork,
    )
}

const NBMAX: i32 = 64;
pub(super) const LDT: i32 = NBMAX + 1;
const TSIZE: i32 = NBMAX * LDT;

pub(super) fn apply_plan(
    name: &[u8],
    form: Form,
    (SIDE, TRANS): (u8, u8),
    (M, N, K): (i32, i32, i32),
    nw: i32,
    LWORK: i32,
) -> Outcome<(i32, i32)> {
    let env = |spec| ILAENV(spec, name, &[SIDE, TRANS], M, N, K, -1);
    let mut nb = env(1)?.min(NBMAX);
    let empty = M == 0 || N == 0;
    // CUNMLQ in this revision handles an empty product before asking
    // ILAENV, unlike its double-complex counterpart ZUNMLQ.
    let optimum = if (form.trailing() && empty) || (name == b"CUNMLQ" && (empty || K == 0)) {
        1
    } else {
        product(nw, nb)?
            .checked_add(TSIZE)
            .ok_or(LapackError::IntegerOverflow)?
    };
    if LWORK == -1 || empty || K == 0 {
        return Ok((optimum, 0));
    }
    let mut minimum = 2;
    if nb > 1 && nb < K && LWORK < optimum {
        nb = (LWORK - TSIZE) / nw;
        minimum = env(2)?.max(2);
    }
    Ok((optimum, if nb < minimum || nb >= K { 0 } else { nb }))
}

pub(super) fn blocks(k: usize, nb: usize, ascending: bool) -> impl Iterator<Item = (usize, usize)> {
    let count = k.div_ceil(nb);
    (0..count).map(move |b| {
        let i = if ascending {
            b * nb
        } else {
            (count - 1 - b) * nb
        };
        (i, nb.min(k - i))
    })
}

pub(super) fn apply_blocks<T: Block>(
    name: &[u8],
    form: Form,
    (SIDE, TRANS): (u8, u8),
    (M, N, K): (i32, i32, i32),
    (A, LDA): (&[T], i32),
    TAU: &[T],
    (C, LDC): (&mut [T], i32),
    (WORK, LWORK): (&mut [T], i32),
) -> Outcome<i32> {
    let (left, normal, nq) =
        reflector::apply_args::<T>(name, form, SIDE, TRANS, M, N, K, LDA, LDC)?;
    let nw = if left { N } else { M }.max(1);
    work_check(name, WORK.len(), LWORK, nw, 12)?;
    let empty = M == 0 || N == 0;
    let (optimum, nb) = apply_plan(name, form, (SIDE, TRANS), (M, N, K), nw, LWORK)?;
    query(WORK, optimum)?;
    if LWORK == -1 {
        return Ok(0);
    }
    if empty || K == 0 {
        if !form.trailing() {
            query(WORK, 1)?;
        }
        return Ok(0);
    }
    if nb == 0 {
        reflector::apply_q(name, form, SIDE, TRANS, M, N, K, A, LDA, TAU, C, LDC, WORK)?;
    } else {
        let (k, nb) = (K as usize, nb as usize);
        reflector::apply_storage(form, nq, k, (A.len(), LDA), TAU.len(), (C.len(), LDC), M, N)?;
        let (scratch, t) = WORK.split_at_mut(nw as usize * nb);
        let trans = block::op::<T>(!normal ^ form.row());
        for (i, ib) in blocks(k, nb, form.ascending(left, normal)) {
            let (start, order) = if form.trailing() {
                (0, nq - k + i + ib)
            } else {
                (i, nq - i)
            };
            let v = &A[form.index(start, i, LDA as usize)..];
            block::factor(form, order as i32, ib as i32, v, LDA, &TAU[i..], t, LDT)?;
            let (m, n, offset) = if left {
                (order as i32, N, start)
            } else {
                (M, order as i32, start * LDC as usize)
            };
            block::apply(
                form,
                left,
                trans,
                (m, n, ib as i32),
                (v, LDA),
                (t, LDT),
                (&mut C[offset..], LDC),
                (scratch, nw),
            )?;
        }
    }
    query(WORK, optimum)?;
    Ok(0)
}

lapack! {
    pub fn SGEQRF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "sgeqrf.f", f32, i32, factor(Qr) }
    pub fn DGEQRF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "dgeqrf.f", f64, i32, factor(Qr) }
    pub fn CGEQRF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "cgeqrf.f", Complex32, i32, factor(Qr) }
    pub fn ZGEQRF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "zgeqrf.f", Complex64, i32, factor(Qr) }
    pub fn SORGQR(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "sorgqr.f", f32, i32, form_q(Qr) }
    pub fn DORGQR(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "dorgqr.f", f64, i32, form_q(Qr) }
    pub fn CUNGQR(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "cungqr.f", Complex32, i32, form_q(Qr) }
    pub fn ZUNGQR(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "zungqr.f", Complex64, i32, form_q(Qr) }
    pub fn SORMQR(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "sormqr.f", f32, i32, apply_q(Qr) }
    pub fn DORMQR(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "dormqr.f", f64, i32, apply_q(Qr) }
    pub fn CUNMQR(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "cunmqr.f", Complex32, i32, apply_q(Qr) }
    pub fn ZUNMQR(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "zunmqr.f", Complex64, i32, apply_q(Qr) }
    pub fn SGEQLF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "sgeqlf.f", f32, i32, factor(Ql) }
    pub fn DGEQLF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "dgeqlf.f", f64, i32, factor(Ql) }
    pub fn CGEQLF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "cgeqlf.f", Complex32, i32, factor(Ql) }
    pub fn ZGEQLF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "zgeqlf.f", Complex64, i32, factor(Ql) }
    pub fn SORGQL(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "sorgql.f", f32, i32, form_q(Ql) }
    pub fn DORGQL(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "dorgql.f", f64, i32, form_q(Ql) }
    pub fn CUNGQL(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "cungql.f", Complex32, i32, form_q(Ql) }
    pub fn ZUNGQL(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "zungql.f", Complex64, i32, form_q(Ql) }
    pub fn SORMQL(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "sormql.f", f32, i32, apply_q(Ql) }
    pub fn DORMQL(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "dormql.f", f64, i32, apply_q(Ql) }
    pub fn CUNMQL(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "cunmql.f", Complex32, i32, apply_q(Ql) }
    pub fn ZUNMQL(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "zunmql.f", Complex64, i32, apply_q(Ql) }
    pub fn SGELQF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "sgelqf.f", f32, i32, factor(Lq) }
    pub fn DGELQF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "dgelqf.f", f64, i32, factor(Lq) }
    pub fn CGELQF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "cgelqf.f", Complex32, i32, factor(Lq) }
    pub fn ZGELQF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "zgelqf.f", Complex64, i32, factor(Lq) }
    pub fn SORGLQ(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "sorglq.f", f32, i32, form_q(Lq) }
    pub fn DORGLQ(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "dorglq.f", f64, i32, form_q(Lq) }
    pub fn CUNGLQ(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "cunglq.f", Complex32, i32, form_q(Lq) }
    pub fn ZUNGLQ(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "zunglq.f", Complex64, i32, form_q(Lq) }
    pub fn SORMLQ(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "sormlq.f", f32, i32, apply_q(Lq) }
    pub fn DORMLQ(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "dormlq.f", f64, i32, apply_q(Lq) }
    pub fn CUNMLQ(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "cunmlq.f", Complex32, i32, apply_q(Lq) }
    pub fn ZUNMLQ(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "zunmlq.f", Complex64, i32, apply_q(Lq) }
    pub fn SGERQF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "sgerqf.f", f32, i32, factor(Rq) }
    pub fn DGERQF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "dgerqf.f", f64, i32, factor(Rq) }
    pub fn CGERQF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "cgerqf.f", Complex32, i32, factor(Rq) }
    pub fn ZGERQF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "zgerqf.f", Complex64, i32, factor(Rq) }
    pub fn SORGRQ(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "sorgrq.f", f32, i32, form_q(Rq) }
    pub fn DORGRQ(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "dorgrq.f", f64, i32, form_q(Rq) }
    pub fn CUNGRQ(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "cungrq.f", Complex32, i32, form_q(Rq) }
    pub fn ZUNGRQ(M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "zungrq.f", Complex64, i32, form_q(Rq) }
    pub fn SORMRQ(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "sormrq.f", f32, i32, apply_q(Rq) }
    pub fn DORMRQ(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "dormrq.f", f64, i32, apply_q(Rq) }
    pub fn CUNMRQ(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "cunmrq.f", Complex32, i32, apply_q(Rq) }
    pub fn ZUNMRQ(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "zunmrq.f", Complex64, i32, apply_q(Rq) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_order_workspace_queries_retain_the_source_conventions() {
        let mut w = [-1.];
        DGEQRF(0, 3, &mut [], 1, &mut [], &mut w, -1).unwrap();
        assert_eq!(w, [96.]);
        DGEQLF(0, 3, &mut [], 1, &mut [], &mut w, -1).unwrap();
        assert_eq!(w, [1.]);
        DORMQR(b'L', b'N', 1, 2, 1, &[], 1, &[], &mut [], 1, &mut w, -1).unwrap();
        assert_eq!(w, [4224.]);
        let mut single = [Complex32::default()];
        let mut double = [Complex64::default()];
        CUNMLQ(
            b'L',
            b'N',
            3,
            0,
            0,
            &[],
            1,
            &[],
            &mut [],
            3,
            &mut single,
            -1,
        )
        .unwrap();
        ZUNMLQ(
            b'L',
            b'N',
            3,
            0,
            0,
            &[],
            1,
            &[],
            &mut [],
            3,
            &mut double,
            -1,
        )
        .unwrap();
        assert_eq!(single[0].re, 1.);
        assert_eq!(double[0].re, 4192.);
    }

    #[test]
    fn blocked_factor_generation_and_application_agree_on_basis_columns() {
        // Cross the pinned GEQRF and ORGQR crossover at 128.
        const N: usize = 129;
        let n = N as i32;
        let mut a = vec![0.; N * N];
        for j in 0..N {
            a[j * (N + 1)] = 2.;
            if j + 1 < N {
                a[j * (N + 1) + 1] = 0.5;
            }
        }
        let mut tau = vec![0.; N];
        let mut work = vec![0.; 4224];
        let lwork = work.len() as i32;
        DGEQRF(n, n, &mut a, n, &mut tau, &mut work, lwork).unwrap();
        assert_eq!(work[0], (N * 32) as f64);
        let mut c = vec![0.; N * 2];
        c[0] = 1.;
        c[2 * N - 1] = 1.;
        DORMQR(
            b'L', b'N', n, 2, n, &a, n, &tau, &mut c, n, &mut work, lwork,
        )
        .unwrap();
        DORGQR(n, n, n, &mut a, n, &tau, &mut work, lwork).unwrap();
        for (i, x) in c.iter().enumerate() {
            let col = if i < N { 0 } else { N - 1 };
            assert!((x - a[col * N + i % N]).abs() < 1e-13);
        }
    }
}
