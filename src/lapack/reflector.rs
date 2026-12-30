// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Householder reflectors, unblocked QR, QL, LQ and RQ operations, Hessenberg
//! and bidiagonal reduction. Columns have Fortran leading dimensions. The
//! left and right multiplication paths use the original level-two BLAS.
#![allow(
    non_snake_case,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "Retain the reference interfaces and iteration order"
)]

use super::aux_matrix::matrix;
use super::linear::{Outcome, lapack, leading, nonnegative};
use super::orthogonal::{CLARFG, DLARFG, Gemm, SLARFG, ZLARFG};
use super::triangle_solve::{Factor, adjoint};
use super::{LapackError, illegal, storage};
use crate::blas::{
    self, Scalar,
    matrix::{LSAME, MatrixError},
};
use crate::dense::vector_layout;
use crate::fortran::{Complex32, Complex64, workspace};

type Gemv<T> =
    fn(u8, i32, i32, T, &[T], i32, &[T], i32, T, &mut [T], i32) -> Result<(), MatrixError>;
type Ger<T> = fn(i32, i32, T, &[T], i32, &[T], i32, &mut [T], i32) -> Result<(), MatrixError>;
type Generate<T> = fn(i32, &mut T, &mut [T], i32) -> Outcome<T>;
type Trmm<T> = fn(u8, u8, u8, u8, i32, i32, T, &[T], i32, &mut [T], i32) -> Result<(), MatrixError>;
type Trmv<T> = fn(u8, u8, u8, i32, &[T], i32, &mut [T], i32) -> Result<(), MatrixError>;

pub(super) trait Householder: Factor {
    const GEMV: Gemv<Self>;
    const GER: Ger<Self>;
    const GERU: Ger<Self>;
    const LARFG: Generate<Self>;
    const GEMM: Gemm<Self>;
    const TRMM: Trmm<Self>;
    const TRMV: Trmv<Self>;
}

macro_rules! families {
    ($($t:ty => $gemv:ident,$ger:ident,$geru:ident,$larfg:ident,$mm:ident,$tm:ident,$tv:ident;)+)=>{
        $(impl Householder for $t {
            const GEMV:Gemv<Self>=blas::$gemv;
            const GER:Ger<Self>=blas::$ger;
            const GERU:Ger<Self>=blas::$geru;
            const LARFG:Generate<Self>=$larfg;
            const GEMM:Gemm<Self>=blas::$mm;
            const TRMM:Trmm<Self>=blas::$tm;
            const TRMV:Trmv<Self>=blas::$tv;
        })+
    }
}
families! {
    f32=>SGEMV,SGER,SGER,SLARFG,SGEMM,STRMM,STRMV;
    f64=>DGEMV,DGER,DGER,DLARFG,DGEMM,DTRMM,DTRMV;
    Complex32=>CGEMV,CGERC,CGERU,CLARFG,CGEMM,CTRMM,CTRMV;
    Complex64=>ZGEMV,ZGERC,ZGERU,ZLARFG,ZGEMM,ZTRMM,ZTRMV;
}

fn last<T: Scalar>(_: &[u8], columns: bool, M: i32, N: i32, A: &[T], LDA: i32) -> Outcome<i32> {
    if M <= 0 || N <= 0 {
        return Ok(0);
    }
    matrix("A", M, N, LDA, A.len())?;
    let (m, n, ld) = (M as usize, N as usize, LDA as usize);
    let nonzero = |i: usize, j: usize| A[i + j * ld] != T::default();
    if columns {
        if nonzero(0, n - 1) || nonzero(m - 1, n - 1) {
            return Ok(N);
        }
        for j in (0..n).rev() {
            if (0..m).any(|i| nonzero(i, j)) {
                return Ok(j as i32 + 1);
            }
        }
        Ok(0)
    } else {
        if nonzero(m - 1, 0) || nonzero(m - 1, n - 1) {
            return Ok(M);
        }
        let mut last = 0;
        for j in 0..n {
            let mut i = m;
            while i > 0 && !nonzero(i - 1, j) {
                i -= 1;
            }
            last = last.max(i);
        }
        Ok(last as i32)
    }
}

fn larf<T: Householder>(
    _: &[u8],
    SIDE: u8,
    M: i32,
    N: i32,
    V: &[T],
    INCV: i32,
    TAU: T,
    C: &mut [T],
    LDC: i32,
    WORK: &mut [T],
) -> Outcome<()> {
    let left = LSAME(SIDE, b'L');
    if TAU == T::default() || M <= 0 || N <= 0 {
        return Ok(());
    }
    if INCV == 0 {
        return Err(LapackError::InvalidArgument("INCV"));
    }
    let mut lastv = if left { M } else { N };
    let (start, step) = vector_layout(lastv, INCV)?;
    let mut i = start + i64::from(lastv - 1) * step;
    storage("V", V.len(), start.max(i) as usize + 1)?;
    while lastv > 0 && V[i as usize] == T::default() {
        lastv -= 1;
        i -= step;
    }
    if lastv == 0 {
        return Ok(());
    }
    let (m, n) = if left {
        (lastv, last(b"", true, lastv, N, C, LDC)?)
    } else {
        (last(b"", false, M, lastv, C, LDC)?, lastv)
    };
    let op = if left { adjoint::<T>() } else { b'N' };
    (T::GEMV)(op, m, n, T::one(), C, LDC, V, INCV, T::default(), WORK, 1)?;
    let (x, dx, y, dy) = if left {
        (V, INCV, &*WORK, 1)
    } else {
        (&*WORK, 1, V, INCV)
    };
    (T::GER)(m, n, TAU.negative(), x, dx, y, dy, C, LDC)?;
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Form {
    Qr,
    Ql,
    Lq,
    Rq,
}
use Form::*;

impl Form {
    pub(super) fn row(self) -> bool {
        matches!(self, Lq | Rq)
    }
    pub(super) fn trailing(self) -> bool {
        matches!(self, Ql | Rq)
    }
    pub(super) fn shape(self, m: usize, n: usize) -> (usize, usize) {
        if self.row() { (n, m) } else { (m, n) }
    }
    pub(super) fn index(self, i: usize, j: usize, ld: usize) -> usize {
        let (row, col) = self.shape(i, j);
        row + col * ld
    }

    pub(super) fn ascending(self, left: bool, normal: bool) -> bool {
        left ^ normal ^ self.trailing() ^ self.row()
    }

    // Copy the active line into reusable scratch. For LQ and RQ the source
    // conjugates the stored row before treating it as a column reflector.
    fn read<'a, T: Scalar>(
        self,
        a: &[T],
        ld: usize,
        order: usize,
        lines: usize,
        k: usize,
        i: usize,
        scratch: &'a mut [T],
    ) -> (usize, Span, &'a mut [T]) {
        let line = if self.trailing() { lines - k + i } else { i };
        let span = Span::new(self, order, k, i);
        let v = &mut scratch[..span.length];
        for (p, value) in v.iter_mut().enumerate() {
            *value = a[self.index(span.start + p, line, ld)].conjugated(self.row());
        }
        (line, span, v)
    }

    // The matrix updated by a reflector excludes its storage row or column.
    fn update<T: Householder>(
        self,
        span: Span,
        line: usize,
        lines: usize,
        a: &mut [T],
        ld: usize,
        v: &[T],
        tau: T,
        work: &mut [T],
    ) -> Outcome<()> {
        let (start, count) = if self.trailing() {
            (0, line)
        } else {
            (line + 1, lines - line - 1)
        };
        if count == 0 {
            return Ok(());
        }
        let offset = self.index(span.start, start, ld);
        let (m, n) = self.shape(v.len(), count);
        larf(
            b"",
            if self.row() { b'R' } else { b'L' },
            m as i32,
            n as i32,
            v,
            1,
            tau,
            &mut a[offset..],
            ld as i32,
            work,
        )
    }
}

#[derive(Clone, Copy)]
struct Span {
    start: usize,
    length: usize,
    pivot: usize,
}

impl Span {
    fn new(form: Form, order: usize, k: usize, i: usize) -> Self {
        if form.trailing() {
            let pivot = order - k + i;
            Self {
                start: 0,
                length: pivot + 1,
                pivot,
            }
        } else {
            Self {
                start: i,
                length: order - i,
                pivot: 0,
            }
        }
    }
}

fn generate<T: Householder>(v: &mut [T], pivot: usize) -> Outcome<(T, T)> {
    let n = v.len() as i32;
    let (alpha, tail) = if pivot == 0 {
        v.split_first_mut()
    } else {
        v.split_last_mut()
    }
    .expect("nonempty reflector");
    let tau = (T::LARFG)(n, alpha, tail, 1)?;
    let beta = std::mem::replace(alpha, T::one());
    Ok((beta, tau))
}

fn factor_line<T: Householder>(
    form: Form,
    order: usize,
    lines: usize,
    k: usize,
    i: usize,
    a: &mut [T],
    ld: usize,
    v: &mut [T],
    work: &mut [T],
) -> Outcome<(T, T)> {
    let (line, span, v) = form.read(a, ld, order, lines, k, i, v);
    let (beta, tau) = generate(v, span.pivot)?;
    form.update(
        span,
        line,
        lines,
        a,
        ld,
        v,
        tau.conjugated(!form.row()),
        work,
    )?;
    // GERQ2 conjugates the part preceding the pivot. GELQ2 includes it.
    for (p, &value) in v.iter().enumerate() {
        a[form.index(span.start + p, line, ld)] = if p == span.pivot {
            beta.conjugated(form == Lq)
        } else {
            value.conjugated(form.row())
        };
    }
    Ok((beta, tau))
}

pub(super) fn dimensions(name: &[u8], M: i32, N: i32, LDA: i32) -> Outcome<(usize, usize, usize)> {
    let m = nonnegative(name, M, 1)?;
    let n = nonnegative(name, N, 2)?;
    Ok((m, n, leading(name, LDA, M, 4)?))
}

fn panel(
    name: &[u8],
    M: i32,
    N: i32,
    LDA: i32,
    actual: usize,
) -> Outcome<(usize, usize, usize, usize)> {
    let (m, n, ld) = dimensions(name, M, N, LDA)?;
    matrix("A", M, N, LDA, actual)?;
    Ok((m, n, ld, m.min(n)))
}

pub(super) fn factor<T: Householder>(
    name: &[u8],
    form: Form,
    M: i32,
    N: i32,
    A: &mut [T],
    LDA: i32,
    TAU: &mut [T],
    WORK: &mut [T],
) -> Outcome<i32> {
    let (m, n, ld, k) = panel(name, M, N, LDA, A.len())?;
    if k == 0 {
        return Ok(0);
    }
    storage("TAU", TAU.len(), k)?;
    let (order, lines) = form.shape(m, n);
    let mut v = workspace(order, LapackError::AllocationFailure)?;
    for step in 0..k {
        let i = if form.trailing() { k - 1 - step } else { step };
        TAU[i] = factor_line(form, order, lines, k, i, A, ld, &mut v, WORK)?.1;
    }
    Ok(0)
}

pub(super) fn generator_args(
    name: &[u8],
    form: Form,
    M: i32,
    N: i32,
    K: i32,
    LDA: i32,
) -> Outcome<(usize, usize, usize, usize)> {
    let m = nonnegative(name, M, 1)?;
    let n = nonnegative(name, N, 2)?;
    let (order, lines) = form.shape(m, n);
    if lines > order {
        return Err(illegal(name, -2));
    }
    let k = nonnegative(name, K, 3)?;
    if k > lines {
        return Err(illegal(name, -3));
    }
    let ld = leading(name, LDA, M, 5)?;
    Ok((order, lines, k, ld))
}

pub(super) fn form_q<T: Householder>(
    name: &[u8],
    form: Form,
    M: i32,
    N: i32,
    K: i32,
    A: &mut [T],
    LDA: i32,
    TAU: &[T],
    WORK: &mut [T],
) -> Outcome<i32> {
    let (order, lines, k, ld) = generator_args(name, form, M, N, K, LDA)?;
    if lines == 0 {
        return Ok(0);
    }
    matrix("A", M, N, LDA, A.len())?;
    storage("TAU", TAU.len(), k)?;
    let free = if form.trailing() {
        0..lines - k
    } else {
        k..lines
    };
    for j in free {
        let unit = if form.trailing() {
            order - lines + j
        } else {
            j
        };
        for i in 0..order {
            A[form.index(i, j, ld)] = if i == unit { T::one() } else { T::default() };
        }
    }
    if k == 0 {
        return Ok(0);
    }
    let mut scratch = workspace(order, LapackError::AllocationFailure)?;
    for step in 0..k {
        let i = if form.trailing() { step } else { k - 1 - step };
        let (line, span, v) = form.read(A, ld, order, lines, k, i, &mut scratch);
        v[span.pivot] = T::one();
        let tau = TAU[i].conjugated(form.row());
        form.update(span, line, lines, A, ld, v, tau, WORK)?;
        let tail = if form.trailing() {
            &mut v[..span.pivot]
        } else {
            &mut v[1..]
        };
        T::full_scale(tail, TAU[i].negative())?;
        for p in 0..order {
            let value = if p == span.start + span.pivot {
                T::one().minus(tau)
            } else if (span.start..span.start + span.length).contains(&p) {
                v[p - span.start].conjugated(form.row())
            } else {
                T::default()
            };
            A[form.index(p, line, ld)] = value;
        }
    }
    Ok(0)
}

pub(super) fn side<T: Scalar>(name: &[u8], SIDE: u8, TRANS: u8) -> Outcome<(bool, bool)> {
    let left = LSAME(SIDE, b'L');
    let normal = LSAME(TRANS, b'N');
    if !(left || LSAME(SIDE, b'R')) {
        return Err(illegal(name, -1));
    }
    if !(normal || LSAME(TRANS, adjoint::<T>())) {
        return Err(illegal(name, -2));
    }
    Ok((left, normal))
}

pub(super) fn apply_args<T: Scalar>(
    name: &[u8],
    form: Form,
    SIDE: u8,
    TRANS: u8,
    M: i32,
    N: i32,
    K: i32,
    LDA: i32,
    LDC: i32,
) -> Outcome<(bool, bool, usize)> {
    let (left, normal) = side::<T>(name, SIDE, TRANS)?;
    nonnegative(name, M, 3)?;
    nonnegative(name, N, 4)?;
    let nq = if left { M } else { N };
    if K < 0 || K > nq {
        return Err(illegal(name, -5));
    }
    leading(name, LDA, if form.row() { K } else { nq }, 7)?;
    leading(name, LDC, M, 10)?;
    Ok((left, normal, nq as usize))
}

pub(super) fn apply_storage(
    form: Form,
    nq: usize,
    k: usize,
    (a, lda): (usize, i32),
    tau: usize,
    (c, ldc): (usize, i32),
    m: i32,
    n: i32,
) -> Outcome<()> {
    let (rows, cols) = form.shape(nq, k);
    matrix("A", rows as i32, cols as i32, lda, a)?;
    matrix("C", m, n, ldc, c)?;
    storage("TAU", tau, k)
}

pub(super) fn apply_q<T: Householder>(
    name: &[u8],
    form: Form,
    SIDE: u8,
    TRANS: u8,
    M: i32,
    N: i32,
    K: i32,
    A: &[T],
    LDA: i32,
    TAU: &[T],
    C: &mut [T],
    LDC: i32,
    WORK: &mut [T],
) -> Outcome<i32> {
    let (left, normal, nq) = apply_args::<T>(name, form, SIDE, TRANS, M, N, K, LDA, LDC)?;
    if M == 0 || N == 0 || K == 0 {
        return Ok(0);
    }
    let k = K as usize;
    apply_storage(form, nq, k, (A.len(), LDA), TAU.len(), (C.len(), LDC), M, N)?;
    let ascending = form.ascending(left, normal);
    let mut scratch = workspace(nq, LapackError::AllocationFailure)?;
    for step in 0..k {
        let i = if ascending { step } else { k - 1 - step };
        let (_, span, v) = form.read(A, LDA as usize, nq, k, k, i, &mut scratch);
        v[span.pivot] = T::one();
        let tau = TAU[i].conjugated(!normal ^ form.row());
        let (m, n, offset) = if left {
            (span.length as i32, N, span.start)
        } else {
            (M, span.length as i32, span.start * LDC as usize)
        };
        larf(b"", SIDE, m, n, v, 1, tau, &mut C[offset..], LDC, WORK)?;
    }
    Ok(0)
}

pub(super) fn range(name: &[u8], N: i32, ILO: i32, IHI: i32, arg: i32) -> Outcome<()> {
    if ILO < 1 || ILO > N.max(1) {
        return Err(illegal(name, -arg));
    }
    if IHI < ILO.min(N) || IHI > N {
        return Err(illegal(name, -arg - 1));
    }
    Ok(())
}

pub(super) fn active(name: &[u8], N: i32, ILO: i32, IHI: i32, LDA: i32) -> Outcome<usize> {
    nonnegative(name, N, 1)?;
    range(name, N, ILO, IHI, 2)?;
    leading(name, LDA, N, 5)
}

pub(super) fn gehd2<T: Householder>(
    name: &[u8],
    N: i32,
    ILO: i32,
    IHI: i32,
    A: &mut [T],
    LDA: i32,
    TAU: &mut [T],
    WORK: &mut [T],
) -> Outcome<i32> {
    let ld = active(name, N, ILO, IHI, LDA)?;
    if IHI <= ILO {
        return Ok(0);
    }
    matrix("A", N, N, LDA, A.len())?;
    storage("TAU", TAU.len(), (IHI - 1) as usize)?;
    for i in (ILO - 1) as usize..(IHI - 1) as usize {
        let (old, panel) = A.split_at_mut((i + 1) * ld);
        let v = &mut old[i * ld + i + 1..i * ld + IHI as usize];
        let (beta, tau) = generate(v, 0)?;
        TAU[i] = tau;
        let order = v.len() as i32;
        larf(b"", b'R', IHI, order, v, 1, tau, panel, LDA, WORK)?;
        larf(
            b"",
            b'L',
            order,
            N - i as i32 - 1,
            v,
            1,
            tau.conjugated(true),
            &mut panel[i + 1..],
            LDA,
            WORK,
        )?;
        v[0] = beta;
    }
    Ok(0)
}

// Upper and lower bidiagonal reduction alternate a QR and an LQ step.
// In either direction the real D and E replace the temporary pivot entries.
pub(super) fn gebd2<T: Householder>(
    name: &[u8],
    M: i32,
    N: i32,
    A: &mut [T],
    LDA: i32,
    D: &mut [T::Kind],
    E: &mut [T::Kind],
    TAUQ: &mut [T],
    TAUP: &mut [T],
    WORK: &mut [T],
) -> Outcome<i32> {
    let (m, n, ld, k) = panel(name, M, N, LDA, A.len())?;
    for (label, len, required) in [
        ("D", D.len(), k),
        ("E", E.len(), k.saturating_sub(1)),
        ("TAUQ", TAUQ.len(), k),
        ("TAUP", TAUP.len(), k),
    ] {
        storage(label, len, required)?;
    }
    if k == 0 {
        return Ok(0);
    }
    let mut v = workspace(m.max(n), LapackError::AllocationFailure)?;
    let (first, second, t1, t2) = if m >= n {
        (Qr, Lq, TAUQ, TAUP)
    } else {
        (Lq, Qr, TAUP, TAUQ)
    };
    let mut reduce = |row: usize, col: usize, form: Form| -> Outcome<(T::Kind, T)> {
        let start = row + col * ld;
        let (order, lines) = form.shape(m - row, n - col);
        let (beta, tau) = factor_line(form, order, lines, 1, 0, &mut A[start..], ld, &mut v, WORK)?;
        let real = beta.real();
        A[start] = T::from_real(real);
        Ok((real, tau))
    };
    for i in 0..k {
        (D[i], t1[i]) = reduce(i, i, first)?;
        if i + 1 < k {
            let (row, col) = first.shape(i, i + 1);
            (E[i], t2[i]) = reduce(row, col, second)?;
        } else {
            t2[i] = T::default();
        }
    }
    Ok(0)
}

lapack! {
    pub fn ILASLC(M, N, A, LDA) { "ilaslc.f", f32, i32, last(true) }
    pub fn ILADLC(M, N, A, LDA) { "iladlc.f", f64, i32, last(true) }
    pub fn ILACLC(M, N, A, LDA) { "ilaclc.f", Complex32, i32, last(true) }
    pub fn ILAZLC(M, N, A, LDA) { "ilazlc.f", Complex64, i32, last(true) }
    pub fn ILASLR(M, N, A, LDA) { "ilaslr.f", f32, i32, last(false) }
    pub fn ILADLR(M, N, A, LDA) { "iladlr.f", f64, i32, last(false) }
    pub fn ILACLR(M, N, A, LDA) { "ilaclr.f", Complex32, i32, last(false) }
    pub fn ILAZLR(M, N, A, LDA) { "ilazlr.f", Complex64, i32, last(false) }
    pub fn SLARF(SIDE, M, N, V:read, INCV, TAU:f32, C:out, LDC, WORK:out) { "slarf.f", f32, (), larf }
    pub fn DLARF(SIDE, M, N, V:read, INCV, TAU:f64, C:out, LDC, WORK:out) { "dlarf.f", f64, (), larf }
    pub fn CLARF(SIDE, M, N, V:read, INCV, TAU:Complex32, C:out, LDC, WORK:out) { "clarf.f", Complex32, (), larf }
    pub fn ZLARF(SIDE, M, N, V:read, INCV, TAU:Complex64, C:out, LDC, WORK:out) { "zlarf.f", Complex64, (), larf }
    pub fn SGEQR2(M, N, A:out, LDA, TAU:out, WORK:out) { "sgeqr2.f", f32, i32, factor(Qr) }
    pub fn DGEQR2(M, N, A:out, LDA, TAU:out, WORK:out) { "dgeqr2.f", f64, i32, factor(Qr) }
    pub fn CGEQR2(M, N, A:out, LDA, TAU:out, WORK:out) { "cgeqr2.f", Complex32, i32, factor(Qr) }
    pub fn ZGEQR2(M, N, A:out, LDA, TAU:out, WORK:out) { "zgeqr2.f", Complex64, i32, factor(Qr) }
    pub fn SGEQL2(M, N, A:out, LDA, TAU:out, WORK:out) { "sgeql2.f", f32, i32, factor(Ql) }
    pub fn DGEQL2(M, N, A:out, LDA, TAU:out, WORK:out) { "dgeql2.f", f64, i32, factor(Ql) }
    pub fn CGEQL2(M, N, A:out, LDA, TAU:out, WORK:out) { "cgeql2.f", Complex32, i32, factor(Ql) }
    pub fn ZGEQL2(M, N, A:out, LDA, TAU:out, WORK:out) { "zgeql2.f", Complex64, i32, factor(Ql) }
    pub fn SGELQ2(M, N, A:out, LDA, TAU:out, WORK:out) { "sgelq2.f", f32, i32, factor(Lq) }
    pub fn DGELQ2(M, N, A:out, LDA, TAU:out, WORK:out) { "dgelq2.f", f64, i32, factor(Lq) }
    pub fn CGELQ2(M, N, A:out, LDA, TAU:out, WORK:out) { "cgelq2.f", Complex32, i32, factor(Lq) }
    pub fn ZGELQ2(M, N, A:out, LDA, TAU:out, WORK:out) { "zgelq2.f", Complex64, i32, factor(Lq) }
    pub fn SGERQ2(M, N, A:out, LDA, TAU:out, WORK:out) { "sgerq2.f", f32, i32, factor(Rq) }
    pub fn DGERQ2(M, N, A:out, LDA, TAU:out, WORK:out) { "dgerq2.f", f64, i32, factor(Rq) }
    pub fn CGERQ2(M, N, A:out, LDA, TAU:out, WORK:out) { "cgerq2.f", Complex32, i32, factor(Rq) }
    pub fn ZGERQ2(M, N, A:out, LDA, TAU:out, WORK:out) { "zgerq2.f", Complex64, i32, factor(Rq) }
    pub fn SORG2R(M, N, K, A:out, LDA, TAU:read, WORK:out) { "sorg2r.f", f32, i32, form_q(Qr) }
    pub fn DORG2R(M, N, K, A:out, LDA, TAU:read, WORK:out) { "dorg2r.f", f64, i32, form_q(Qr) }
    pub fn CUNG2R(M, N, K, A:out, LDA, TAU:read, WORK:out) { "cung2r.f", Complex32, i32, form_q(Qr) }
    pub fn ZUNG2R(M, N, K, A:out, LDA, TAU:read, WORK:out) { "zung2r.f", Complex64, i32, form_q(Qr) }
    pub fn SORM2R(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "sorm2r.f", f32, i32, apply_q(Qr) }
    pub fn DORM2R(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "dorm2r.f", f64, i32, apply_q(Qr) }
    pub fn CUNM2R(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "cunm2r.f", Complex32, i32, apply_q(Qr) }
    pub fn ZUNM2R(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "zunm2r.f", Complex64, i32, apply_q(Qr) }
    pub fn SORG2L(M, N, K, A:out, LDA, TAU:read, WORK:out) { "sorg2l.f", f32, i32, form_q(Ql) }
    pub fn DORG2L(M, N, K, A:out, LDA, TAU:read, WORK:out) { "dorg2l.f", f64, i32, form_q(Ql) }
    pub fn CUNG2L(M, N, K, A:out, LDA, TAU:read, WORK:out) { "cung2l.f", Complex32, i32, form_q(Ql) }
    pub fn ZUNG2L(M, N, K, A:out, LDA, TAU:read, WORK:out) { "zung2l.f", Complex64, i32, form_q(Ql) }
    pub fn SORM2L(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "sorm2l.f", f32, i32, apply_q(Ql) }
    pub fn DORM2L(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "dorm2l.f", f64, i32, apply_q(Ql) }
    pub fn CUNM2L(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "cunm2l.f", Complex32, i32, apply_q(Ql) }
    pub fn ZUNM2L(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "zunm2l.f", Complex64, i32, apply_q(Ql) }
    pub fn SORGL2(M, N, K, A:out, LDA, TAU:read, WORK:out) { "sorgl2.f", f32, i32, form_q(Lq) }
    pub fn DORGL2(M, N, K, A:out, LDA, TAU:read, WORK:out) { "dorgl2.f", f64, i32, form_q(Lq) }
    pub fn CUNGL2(M, N, K, A:out, LDA, TAU:read, WORK:out) { "cungl2.f", Complex32, i32, form_q(Lq) }
    pub fn ZUNGL2(M, N, K, A:out, LDA, TAU:read, WORK:out) { "zungl2.f", Complex64, i32, form_q(Lq) }
    pub fn SORML2(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "sorml2.f", f32, i32, apply_q(Lq) }
    pub fn DORML2(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "dorml2.f", f64, i32, apply_q(Lq) }
    pub fn CUNML2(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "cunml2.f", Complex32, i32, apply_q(Lq) }
    pub fn ZUNML2(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "zunml2.f", Complex64, i32, apply_q(Lq) }
    pub fn SORGR2(M, N, K, A:out, LDA, TAU:read, WORK:out) { "sorgr2.f", f32, i32, form_q(Rq) }
    pub fn DORGR2(M, N, K, A:out, LDA, TAU:read, WORK:out) { "dorgr2.f", f64, i32, form_q(Rq) }
    pub fn CUNGR2(M, N, K, A:out, LDA, TAU:read, WORK:out) { "cungr2.f", Complex32, i32, form_q(Rq) }
    pub fn ZUNGR2(M, N, K, A:out, LDA, TAU:read, WORK:out) { "zungr2.f", Complex64, i32, form_q(Rq) }
    pub fn SORMR2(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "sormr2.f", f32, i32, apply_q(Rq) }
    pub fn DORMR2(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "dormr2.f", f64, i32, apply_q(Rq) }
    pub fn CUNMR2(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "cunmr2.f", Complex32, i32, apply_q(Rq) }
    pub fn ZUNMR2(SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out) { "zunmr2.f", Complex64, i32, apply_q(Rq) }
    pub fn SGEHD2(N, ILO, IHI, A:out, LDA, TAU:out, WORK:out) { "sgehd2.f", f32, i32, gehd2 }
    pub fn DGEHD2(N, ILO, IHI, A:out, LDA, TAU:out, WORK:out) { "dgehd2.f", f64, i32, gehd2 }
    pub fn CGEHD2(N, ILO, IHI, A:out, LDA, TAU:out, WORK:out) { "cgehd2.f", Complex32, i32, gehd2 }
    pub fn ZGEHD2(N, ILO, IHI, A:out, LDA, TAU:out, WORK:out) { "zgehd2.f", Complex64, i32, gehd2 }
    pub fn SGEBD2(M, N, A:out, LDA, D:scales, E:scales, TAUQ:out, TAUP:out, WORK:out) { "sgebd2.f", f32, i32, gebd2 }
    pub fn DGEBD2(M, N, A:out, LDA, D:scales, E:scales, TAUQ:out, TAUP:out, WORK:out) { "dgebd2.f", f64, i32, gebd2 }
    pub fn CGEBD2(M, N, A:out, LDA, D:scales, E:scales, TAUQ:out, TAUP:out, WORK:out) { "cgebd2.f", Complex32, i32, gebd2 }
    pub fn ZGEBD2(M, N, A:out, LDA, D:scales, E:scales, TAUQ:out, TAUP:out, WORK:out) { "zgebd2.f", Complex64, i32, gebd2 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thin_q_times_the_saved_upper_factor_recovers_a_rectangular_matrix() {
        let original = [3., 4., 0., -9., 1., 2., 2., -8.];
        let mut a = original;
        let mut tau = [0.; 2];
        let mut work = [0.; 2];
        DGEQR2(3, 2, &mut a, 4, &mut tau, &mut work).unwrap();
        let [r11, r12, r22] = [a[0], a[4], a[5]];
        DORG2R(3, 2, 2, &mut a, 4, &tau, &mut work).unwrap();
        for i in 0..3 {
            assert!((a[i] * r11 - original[i]).abs() < 2e-14);
            assert!((a[i] * r12 + a[i + 4] * r22 - original[i + 4]).abs() < 2e-14);
        }
        assert_eq!((a[3], a[7]), (-9., -8.));
    }

    #[test]
    fn complex_lq_application_matches_the_explicit_rows() {
        let z = |re, im| Complex64 { re, im };
        let mut a = [
            z(1., 2.),
            z(0., 3.),
            z(1., -1.),
            z(-2., 3.),
            z(5., 1.),
            z(-4., -1.),
        ];
        let mut tau = [Complex64::default(); 2];
        let mut work = tau;
        ZGELQ2(2, 3, &mut a, 2, &mut tau, &mut work).unwrap();
        let mut c = [1., 0., 0., 1., 0., 0.].map(Complex64::from_real);
        ZUNML2(b'R', b'N', 2, 3, 2, &a, 2, &tau, &mut c, 2, &mut work).unwrap();
        ZUNGL2(2, 3, 2, &mut a, 2, &tau, &mut work).unwrap();
        for (x, y) in a.into_iter().zip(c) {
            assert!((x.re - y.re).hypot(x.im - y.im) < 2e-14);
        }
    }

    #[test]
    fn invalid_shape_precedes_storage_and_identity_reflectors_skip_reads() {
        assert_eq!(
            CUNGR2(3, 2, 2, &mut [], 1, &[], &mut []),
            Err(illegal(b"CUNGR2", -2))
        );
        SLARF(b'R', 5, 3, &[], 1, 0., &mut [], 5, &mut []).unwrap();
        assert_eq!(ILADLR(2, 2, &[1., 0., 2., -0.], 2).unwrap(), 1);
    }
}
