// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! RZ factorization of an upper trapezoid and application of Z. Each row
//! reflector has an implicit leading one, a zero gap and L stored entries.
#![allow(clippy::too_many_arguments, reason = "Keep LAPACK public interfaces")]

use super::{
    ILAENV, LapackError,
    aux_matrix::{Region, copy_matrix, matrix},
    block_reflector::op,
    illegal,
    linear::{Outcome, adapter, lapack, leading, nonnegative},
    positive_tridiagonal::Refine,
    reflector::{Form::Rq, Householder, side},
    storage,
    triangle_solve::adjoint,
    unitary::{self, apply_plan, blocks, panel_plan, product, query, work_check},
};
use crate::{
    blas::matrix::LSAME,
    fortran::{Complex32, Complex64, workspace},
};

trait Rz: Householder + Refine {}
impl<T: Householder + Refine> Rz for T {}

fn larz<T: Rz>(
    _: &[u8],
    SIDE: u8,
    M: i32,
    N: i32,
    L: i32,
    V: &[T],
    INCV: i32,
    TAU: T,
    C: &mut [T],
    LDC: i32,
    WORK: &mut [T],
) -> Outcome<()> {
    if TAU == T::default() || M <= 0 || N <= 0 {
        return Ok(());
    }
    let left = LSAME(SIDE, b'L');
    let (order, nw) = if left { (M, N) } else { (N, M) };
    if L < 0 || L > order {
        return Err(LapackError::InvalidArgument("L"));
    }
    matrix("C", M, N, LDC, C.len())?;
    storage("WORK", WORK.len(), nw as usize)?;
    let WORK = &mut WORK[..nw as usize];
    let step = if left { LDC as usize } else { 1 };
    let tail = if left {
        (M - L) as usize
    } else {
        (N - L) as usize * LDC as usize
    };
    let mut head = workspace(WORK.len(), LapackError::AllocationFailure)?;
    for j in 0..WORK.len() {
        head[j] = C[j * step];
        WORK[j] = head[j].conjugated(left);
    }
    if L > 0 {
        let (m, n) = if left { (L, N) } else { (M, L) };
        (T::GEMV)(
            op::<T>(left),
            m,
            n,
            T::one(),
            &C[tail..],
            LDC,
            V,
            INCV,
            T::one(),
            WORK,
            1,
        )?;
    }
    if left {
        T::conjugate(WORK)?;
    }
    T::axpy(TAU.negative(), WORK, &mut head)?;
    for (j, value) in head.into_iter().enumerate() {
        C[j * step] = value;
    }
    if L > 0 {
        if left {
            (T::GERU)(L, N, TAU.negative(), V, INCV, WORK, 1, &mut C[tail..], LDC)?;
        } else {
            (T::GER)(M, L, TAU.negative(), WORK, 1, V, INCV, &mut C[tail..], LDC)?;
        }
    }
    Ok(())
}

fn latrz<T: Rz>(
    name: &[u8],
    M: i32,
    N: i32,
    L: i32,
    A: &mut [T],
    LDA: i32,
    TAU: &mut [T],
    WORK: &mut [T],
) -> Outcome<()> {
    if M == 0 {
        return Ok(());
    }
    if M < 0 || N < M || !(0..=N - M).contains(&L) {
        return Err(LapackError::InvalidArgument("M/N/L"));
    }
    storage("TAU", TAU.len(), M as usize)?;
    if M == N {
        TAU[..M as usize].fill(T::default());
        return Ok(());
    }
    matrix("A", M, N, LDA, A.len())?;
    let ld = LDA as usize;
    let mut v = workspace(L as usize, LapackError::AllocationFailure)?;
    for i in (0..M as usize).rev() {
        let offset = i * (ld + 1);
        let mut alpha = A[offset].conjugated(true);
        let tail = i + (N - L) as usize * ld;
        for j in 0..v.len() {
            v[j] = A[tail + j * ld].conjugated(true);
        }
        let tau = (T::LARFG)(L + 1, &mut alpha, &mut v, 1)?;
        TAU[i] = tau.conjugated(true);
        for j in 0..v.len() {
            A[tail + j * ld] = v[j];
        }
        larz(
            name,
            b'R',
            i as i32,
            N - i as i32,
            L,
            &v,
            1,
            tau,
            &mut A[i * ld..],
            LDA,
            WORK,
        )?;
        A[offset] = alpha.conjugated(true);
    }
    Ok(())
}

fn direction(name: &[u8], DIRECT: u8, STOREV: u8, index: i32) -> Outcome<()> {
    if !LSAME(DIRECT, b'B') {
        return Err(illegal(name, -index));
    }
    if !LSAME(STOREV, b'R') {
        return Err(illegal(name, -index - 1));
    }
    Ok(())
}

adapter!(larzt<T:Householder>(direct:u8,storev:u8,n:i32,k:i32,v:&[T],ldv:i32,tau:&[T],t:&mut[T],ldt:i32) -> (),
    tails((direct,storev),(n,k),(v,ldv),tau,(t,ldt)));

fn tails<T: Householder>(
    name: &[u8],
    (DIRECT, STOREV): (u8, u8),
    (N, K): (i32, i32),
    (V, LDV): (&[T], i32),
    TAU: &[T],
    (t, LDT): (&mut [T], i32),
) -> Outcome<()> {
    direction(name, DIRECT, STOREV, 1)?;
    if K <= 0 {
        return Ok(());
    }
    matrix("V", K, N, LDV, V.len())?;
    matrix("T", K, K, LDT, t.len())?;
    let (k, ld, ldt) = (K as usize, LDV as usize, LDT as usize);
    storage("TAU", TAU.len(), k)?;
    let mut row = workspace(N.max(0) as usize, LapackError::AllocationFailure)?;
    for i in (0..k).rev() {
        let diag = i * (ldt + 1);
        let size = k - i - 1;
        if TAU[i] == T::default() {
            t[diag..=diag + size].fill(T::default());
            continue;
        }
        if size > 0 {
            let (current, block) = t.split_at_mut((i + 1) * ldt);
            let v = &mut current[diag + 1..diag + size + 1];
            if N > 0 {
                for j in 0..row.len() {
                    row[j] = V[i + j * ld].conjugated(true);
                }
                (T::GEMV)(
                    b'N',
                    size as i32,
                    N,
                    TAU[i].negative(),
                    &V[i + 1..],
                    LDV,
                    &row,
                    1,
                    T::default(),
                    v,
                    1,
                )?;
            }
            (T::TRMV)(b'L', b'N', b'N', size as i32, &block[i + 1..], LDT, v, 1)?;
        }
        t[diag] = TAU[i];
    }
    Ok(())
}

fn panel_copy<T: Householder>(
    part: Region,
    m: i32,
    n: i32,
    x: &[T],
    ld: i32,
    conjugate: bool,
) -> Outcome<Vec<T>> {
    let mut out = workspace(m as usize * n as usize, LapackError::AllocationFailure)?;
    copy_matrix(part, m, n, x, ld, &mut out, m, |v| {
        Some(v.conjugated(conjugate))
    })?;
    Ok(out)
}

adapter!(larzb<T:Householder>(side:u8,trans:u8,direct:u8,storev:u8,m:i32,n:i32,k:i32,l:i32,
    v:&[T],ldv:i32,t:&[T],ldt:i32,c:&mut[T],ldc:i32,work:&mut[T],ldwork:i32) -> (),
    block((side,trans,direct,storev),(m,n,k,l),(v,ldv),(t,ldt),(c,ldc),(work,ldwork)));

fn block<T: Householder>(
    name: &[u8],
    (SIDE, TRANS, DIRECT, STOREV): (u8, u8, u8, u8),
    (M, N, K, L): (i32, i32, i32, i32),
    vectors: (&[T], i32),
    triangular: (&[T], i32),
    target: (&mut [T], i32),
    scratch: (&mut [T], i32),
) -> Outcome<()> {
    let (V, LDV) = vectors;
    let (t, LDT) = triangular;
    let (C, LDC) = target;
    let (WORK, LDWORK) = scratch;
    if M <= 0 || N <= 0 {
        return Ok(());
    }
    direction(name, DIRECT, STOREV, 3)?;
    let left = LSAME(SIDE, b'L');
    if !left && !LSAME(SIDE, b'R') || K == 0 {
        return Ok(());
    }
    let (nq, nw) = if left { (M, N) } else { (N, M) };
    if K < 0 || K > nq || L < 0 || L > nq {
        return Err(LapackError::InvalidArgument("K/L"));
    }
    matrix("V", K, L, LDV, V.len())?;
    super::block_reflector::check_product(
        (M, N, K),
        nw,
        (LDT, t.len()),
        (LDC, C.len()),
        (LDWORK, WORK.len()),
    )?;
    let (ld, ldw) = (LDC as usize, LDWORK as usize);
    let pos = |i: usize, j: usize| if left { j + i * ld } else { i + j * ld };
    for j in 0..K as usize {
        for i in 0..nw as usize {
            WORK[i + j * ldw] = C[pos(i, j)];
        }
    }
    let tail = pos(0, (nq - L) as usize);
    if L > 0 {
        let (ta, tb) = if left {
            (b'T', adjoint::<T>())
        } else {
            (b'N', b'T')
        };
        (T::GEMM)(
            ta,
            tb,
            nw,
            K,
            L,
            T::one(),
            &C[tail..],
            LDC,
            V,
            LDV,
            T::one(),
            WORK,
            LDWORK,
        )?;
    }
    let trans = if left {
        op::<T>(LSAME(TRANS, b'N'))
    } else {
        TRANS
    };
    let conjugate = !left && T::COMPLEX;
    let tmp;
    let (tt, ldt) = if conjugate {
        tmp = panel_copy(Region::Lower, K, K, t, LDT, true)?;
        (&tmp[..], K)
    } else {
        (t, LDT)
    };
    (T::TRMM)(
        b'R',
        b'L',
        trans,
        b'N',
        nw,
        K,
        T::one(),
        tt,
        ldt,
        WORK,
        LDWORK,
    )?;
    let (rows, cols) = if left { (K, N) } else { (M, K) };
    for j in 0..cols as usize {
        for i in 0..rows as usize {
            let w = if left { j + i * ldw } else { i + j * ldw };
            C[i + j * ld] = C[i + j * ld].minus(WORK[w]);
        }
    }
    if L > 0 {
        if left {
            T::gemm(
                b'T',
                b'T',
                L,
                N,
                K,
                V,
                LDV,
                WORK,
                LDWORK,
                &mut C[tail..],
                LDC,
            )?;
        } else {
            let conjugated;
            let (v, ldv) = if conjugate {
                conjugated = panel_copy(Region::Full, K, L, V, LDV, true)?;
                (&conjugated[..], K)
            } else {
                (V, LDV)
            };
            T::gemm(
                b'N',
                b'N',
                M,
                L,
                K,
                WORK,
                LDWORK,
                v,
                ldv,
                &mut C[tail..],
                LDC,
            )?;
        }
    }
    Ok(())
}

fn tzrzf<T: Rz>(
    name: &[u8],
    M: i32,
    N: i32,
    A: &mut [T],
    LDA: i32,
    TAU: &mut [T],
    WORK: &mut [T],
    LWORK: i32,
) -> Outcome<i32> {
    let m = nonnegative(name, M, 1)?;
    if N < M {
        return Err(illegal(name, -2));
    }
    let ld = leading(name, LDA, M, 4)?;
    let routine = super::generalized_qr::routine(name, b"GERQF");
    let env = |spec| ILAENV(spec, &routine, b" ", M, N, -1, -1);
    let trivial = m == 0 || M == N;
    let nb = if trivial { 1 } else { env(1)? };
    let optimum = if trivial { 1 } else { product(M, nb)? };
    query(WORK, optimum)?;
    work_check(name, WORK.len(), LWORK, if trivial { 1 } else { M }, 7)?;
    if LWORK == -1 {
        return Ok(0);
    }
    if trivial {
        latrz(name, M, N, 0, A, LDA, TAU, WORK)?;
        return Ok(0);
    }
    matrix("A", M, N, LDA, A.len())?;
    storage("TAU", TAU.len(), m)?;
    let (nb, kk, _) = panel_plan(m, M, nb, LWORK, env)?;
    let L = N - M;
    let mu = m - kk;
    for (offset, size) in blocks(kk, nb, false) {
        let i = mu + offset;
        let ib = size as i32;
        let active = N - i as i32;
        latrz(
            name,
            ib,
            active,
            L,
            &mut A[i * (ld + 1)..],
            LDA,
            &mut TAU[i..],
            WORK,
        )?;
        if i > 0 {
            let v = panel_copy(Region::Full, ib, L, &A[i + m * ld..], LDA, false)?;
            larzt(name, b'B', b'R', L, ib, &v, ib, &TAU[i..], WORK, M)?;
            let t = panel_copy(Region::Lower, ib, ib, WORK, M, false)?;
            block(
                name,
                (b'R', b'N', b'B', b'R'),
                (i as i32, active, ib, L),
                (&v, ib),
                (&t, ib),
                (&mut A[i * ld..], LDA),
                (&mut WORK[size..], M),
            )?;
        }
    }
    if mu > 0 {
        latrz(name, mu as i32, N, L, A, LDA, TAU, WORK)?;
    }
    query(WORK, optimum)?;
    Ok(0)
}

fn apply<T: Rz>(
    name: &[u8],
    flags: (u8, u8),
    dims: (i32, i32, i32, i32),
    source: (&[T], i32),
    TAU: &[T],
    target: (&mut [T], i32),
    WORK: &mut [T],
    LWORK: Option<i32>,
) -> Outcome<i32> {
    let (SIDE, TRANS) = flags;
    let (M, N, K, L) = dims;
    let (A, LDA) = source;
    let (C, LDC) = target;
    let (left, normal) = side::<T>(name, SIDE, TRANS)?;
    nonnegative(name, M, 3)?;
    nonnegative(name, N, 4)?;
    let (nq, nw) = if left { (M, N) } else { (N, M) };
    if !(0..=nq).contains(&K) {
        return Err(illegal(name, -5));
    }
    if !(0..=nq).contains(&L) {
        return Err(illegal(name, -6));
    }
    let ld = leading(name, LDA, K, 8)?;
    let ldc = leading(name, LDC, M, 11)?;
    let (optimum, nb) = if let Some(lwork) = LWORK {
        work_check(name, WORK.len(), lwork, nw, 13)?;
        let routine = super::generalized_qr::apply_name(name, Rq);
        let plan = apply_plan(&routine, Rq, flags, (M, N, K), nw.max(1), lwork)?;
        query(WORK, plan.0)?;
        if lwork == -1 {
            return Ok(0);
        }
        plan
    } else {
        (0, 0)
    };
    if M == 0 || N == 0 || K == 0 {
        return Ok(0);
    }
    storage("TAU", TAU.len(), K as usize)?;
    matrix("A", K, nq, LDA, A.len())?;
    matrix("C", M, N, LDC, C.len())?;
    let ja = (nq - L) as usize * ld;
    for (i, size) in blocks(K as usize, nb.max(1) as usize, Rq.ascending(left, normal)) {
        let (mi, ni, start) = if left {
            (M - i as i32, N, i)
        } else {
            (M, N - i as i32, i * ldc)
        };
        let row = if L > 0 { &A[i + ja..] } else { &[] };
        if nb == 0 {
            larz(
                name,
                SIDE,
                mi,
                ni,
                L,
                row,
                LDA,
                TAU[i].conjugated(!normal),
                &mut C[start..],
                LDC,
                WORK,
            )?;
        } else {
            let ib = size as i32;
            let (w, t) = WORK.split_at_mut(product(nw, nb)? as usize);
            larzt(
                name,
                b'B',
                b'R',
                L,
                ib,
                row,
                LDA,
                &TAU[i..],
                t,
                unitary::LDT,
            )?;
            block(
                name,
                (SIDE, op::<T>(normal), b'B', b'R'),
                (mi, ni, ib, L),
                (row, LDA),
                (t, unitary::LDT),
                (&mut C[start..], LDC),
                (w, nw),
            )?;
        }
    }
    if LWORK.is_some() {
        query(WORK, optimum)?;
    }
    Ok(0)
}

lapack! {
    pub fn SLARZ(SIDE, M, N, L, V:read, INCV, TAU:f32, C:out, LDC, WORK:out) { "slarz.f", f32, (), larz }
    pub fn DLARZ(SIDE, M, N, L, V:read, INCV, TAU:f64, C:out, LDC, WORK:out) { "dlarz.f", f64, (), larz }
    pub fn CLARZ(SIDE, M, N, L, V:read, INCV, TAU:Complex32, C:out, LDC, WORK:out) { "clarz.f", Complex32, (), larz }
    pub fn ZLARZ(SIDE, M, N, L, V:read, INCV, TAU:Complex64, C:out, LDC, WORK:out) { "zlarz.f", Complex64, (), larz }
    pub fn SLATRZ(M, N, L, A:out, LDA, TAU:out, WORK:out) { "slatrz.f", f32, (), latrz }
    pub fn DLATRZ(M, N, L, A:out, LDA, TAU:out, WORK:out) { "dlatrz.f", f64, (), latrz }
    pub fn CLATRZ(M, N, L, A:out, LDA, TAU:out, WORK:out) { "clatrz.f", Complex32, (), latrz }
    pub fn ZLATRZ(M, N, L, A:out, LDA, TAU:out, WORK:out) { "zlatrz.f", Complex64, (), latrz }
    pub fn SLARZT(DIRECT:u8, STOREV:u8, N, K, V:read, LDV, TAU:read, T:out, LDT) { "slarzt.f", f32, (), larzt }
    pub fn DLARZT(DIRECT:u8, STOREV:u8, N, K, V:read, LDV, TAU:read, T:out, LDT) { "dlarzt.f", f64, (), larzt }
    pub fn CLARZT(DIRECT:u8, STOREV:u8, N, K, V:read, LDV, TAU:read, T:out, LDT) { "clarzt.f", Complex32, (), larzt }
    pub fn ZLARZT(DIRECT:u8, STOREV:u8, N, K, V:read, LDV, TAU:read, T:out, LDT) { "zlarzt.f", Complex64, (), larzt }
    pub fn SLARZB(SIDE, TRANS, DIRECT:u8, STOREV:u8, M, N, K, L, V:read, LDV, T:read, LDT, C:out, LDC, WORK:out, LDWORK) { "slarzb.f", f32, (), larzb }
    pub fn DLARZB(SIDE, TRANS, DIRECT:u8, STOREV:u8, M, N, K, L, V:read, LDV, T:read, LDT, C:out, LDC, WORK:out, LDWORK) { "dlarzb.f", f64, (), larzb }
    pub fn CLARZB(SIDE, TRANS, DIRECT:u8, STOREV:u8, M, N, K, L, V:read, LDV, T:read, LDT, C:out, LDC, WORK:out, LDWORK) { "clarzb.f", Complex32, (), larzb }
    pub fn ZLARZB(SIDE, TRANS, DIRECT:u8, STOREV:u8, M, N, K, L, V:read, LDV, T:read, LDT, C:out, LDC, WORK:out, LDWORK) { "zlarzb.f", Complex64, (), larzb }
    pub fn STZRZF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "stzrzf.f", f32, i32, tzrzf }
    pub fn DTZRZF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "dtzrzf.f", f64, i32, tzrzf }
    pub fn CTZRZF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "ctzrzf.f", Complex32, i32, tzrzf }
    pub fn ZTZRZF(M, N, A:out, LDA, TAU:out, WORK:out, LWORK) { "ztzrzf.f", Complex64, i32, tzrzf }
}

// MR3 and MRZ expose the same action. Only the latter takes LWORK and
// performs the workspace query and block-size selection.
macro_rules! applications {
    ($(pub fn $name:ident($side:ident,$trans:ident,[$($dim:ident),+],
        $a:ident,$lda:ident,$tau:ident,$c:ident,$ldc:ident,$work:ident $(,$lwork:ident)?)
        { $file:literal,$t:ty })+) => {
        $(#[doc=concat!("Reference LAPACK, SRC/",$file,".")]
        pub fn $name($side:u8,$trans:u8,$($dim:i32,)+$a:&[$t],$lda:i32,
            $tau:&[$t],$c:&mut[$t],$ldc:i32,$work:&mut[$t] $(,$lwork:i32)?)->Outcome<i32> {
            apply(stringify!($name).as_bytes(),($side,$trans),($($dim),+),($a,$lda),$tau,
                  ($c,$ldc),$work,None$(.or(Some($lwork)))?)
        })+
    };
}
applications! {
    pub fn SORMR3(SIDE, TRANS, [M, N, K, L], A, LDA, TAU, C, LDC, WORK) { "sormr3.f", f32 }
    pub fn DORMR3(SIDE, TRANS, [M, N, K, L], A, LDA, TAU, C, LDC, WORK) { "dormr3.f", f64 }
    pub fn CUNMR3(SIDE, TRANS, [M, N, K, L], A, LDA, TAU, C, LDC, WORK) { "cunmr3.f", Complex32 }
    pub fn ZUNMR3(SIDE, TRANS, [M, N, K, L], A, LDA, TAU, C, LDC, WORK) { "zunmr3.f", Complex64 }
    pub fn SORMRZ(SIDE, TRANS, [M, N, K, L], A, LDA, TAU, C, LDC, WORK, LWORK) { "sormrz.f", f32 }
    pub fn DORMRZ(SIDE, TRANS, [M, N, K, L], A, LDA, TAU, C, LDC, WORK, LWORK) { "dormrz.f", f64 }
    pub fn CUNMRZ(SIDE, TRANS, [M, N, K, L], A, LDA, TAU, C, LDC, WORK, LWORK) { "cunmrz.f", Complex32 }
    pub fn ZUNMRZ(SIDE, TRANS, [M, N, K, L], A, LDA, TAU, C, LDC, WORK, LWORK) { "zunmrz.f", Complex64 }
}
