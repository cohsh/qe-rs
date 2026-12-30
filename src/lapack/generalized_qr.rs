// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Generalized QR and RQ decompositions, the Gauss-Markov linear model
//! and equality-constrained least squares. Both solvers share the factor
//! storage and workspace partition of their two Householder sequences.
#![allow(clippy::too_many_arguments, reason = "Match the LAPACK call sequence")]

use super::{
    ILAENV, LapackError, illegal,
    linear::{Field, Outcome, Triangle, lapack, leading, nonnegative},
    positive_tridiagonal::Refine,
    reflector::{
        Form,
        Form::{Qr, Rq},
        Householder,
    },
    storage,
    triangle_solve::{adjoint, solve},
    unitary::{apply_blocks, factor, product, query, work_check},
};
use crate::{
    fortran::{Complex32, Complex64},
    precision::Real,
};

pub(super) fn routine(name: &[u8], op: &[u8; 5]) -> [u8; 6] {
    let mut id = [name[0]; 6];
    id[1..].copy_from_slice(op);
    id
}

pub(super) fn apply_name(name: &[u8], form: Form) -> [u8; 6] {
    let base = if matches!(name[0], b'S' | b'D') {
        b"ORMQR"
    } else {
        b"UNMQR"
    };
    super::reduction_q::child(&routine(name, base), form)
}

fn block_size(name: &[u8], form: Form, (m, n, p): (i32, i32, i32), both: bool) -> Outcome<i32> {
    let i = |id: [u8; 6], a, b, c| ILAENV(1, &id, b" ", a, b, c, -1);
    let mut nb = if form == Qr {
        let first = i(routine(name, b"GEQRF"), m, n, -1)?;
        first.max(i(routine(name, b"GERQF"), m, if both { n } else { p }, -1)?)
    } else {
        let first = i(routine(name, b"GERQF"), m, n, -1)?;
        first.max(i(routine(name, b"GEQRF"), p, n, -1)?)
    };
    nb = nb.max(i(apply_name(name, form), m, n, p)?);
    if both {
        nb = nb.max(i(apply_name(name, Rq), m, n, p)?);
    }
    Ok(nb)
}

fn returned<T: Field>(work: &[T]) -> Outcome<i32> {
    let v = work[0].real().to_f64();
    if !v.is_finite() || v < 0. || v > i32::MAX as f64 {
        return Err(LapackError::UndefinedIntegerConversion);
    }
    Ok(v as i32)
}

fn gq<T: Householder>(
    name: &[u8],
    form: Form,
    x: i32,
    y: i32,
    z: i32,
    A: &mut [T],
    LDA: i32,
    TAUA: &mut [T],
    B: &mut [T],
    LDB: i32,
    TAUB: &mut [T],
    WORK: &mut [T],
    LWORK: i32,
) -> Outcome<i32> {
    let qr = form == Qr;
    let (M, N, P) = if qr { (y, x, z) } else { (x, z, y) };
    let ((ma, na), (mb, nb)) = if qr {
        ((N, M), (N, P))
    } else {
        ((M, N), (P, N))
    };
    let NB = block_size(name, form, (ma, na, P), false)?;
    let len = N.max(M).max(P);
    query(WORK, product(len, NB)?)?;
    for (i, count) in [x, y, z].into_iter().enumerate() {
        nonnegative(name, count, i as i32 + 1)?;
    }
    leading(name, LDA, ma, 5)?;
    leading(name, LDB, mb, 8)?;
    work_check(name, WORK.len(), LWORK, len, 11)?;
    if LWORK == -1 {
        return Ok(0);
    }
    let (first, second, side, other) = if qr {
        (b"GEQRF", b"GERQF", b'L', Rq)
    } else {
        (b"GERQF", b"GEQRF", b'R', Qr)
    };
    factor(
        &routine(name, first),
        form,
        ma,
        na,
        A,
        LDA,
        TAUA,
        WORK,
        LWORK,
    )?;
    let mut LOPT = returned(WORK)?;
    let start = if !qr && N > 0 {
        (M - N).max(0) as usize
    } else {
        0
    };
    apply_blocks(
        &apply_name(name, form),
        form,
        (side, adjoint::<T>()),
        (mb, nb, M.min(N)),
        (&A[start..], LDA),
        TAUA,
        (B, LDB),
        (WORK, LWORK),
    )?;
    LOPT = LOPT.max(returned(WORK)?);
    factor(
        &routine(name, second),
        other,
        mb,
        nb,
        B,
        LDB,
        TAUB,
        WORK,
        LWORK,
    )?;
    LOPT = LOPT.max(returned(WORK)?);
    query(WORK, LOPT)?;
    Ok(0)
}

fn vector<T: Householder>(
    name: &[u8],
    form: Form,
    n: i32,
    k: i32,
    a: &[T],
    lda: i32,
    tau: &[T],
    v: &mut [T],
    work: &mut [T],
    lwork: i32,
) -> Outcome<()> {
    apply_blocks(
        &apply_name(name, form),
        form,
        (b'L', adjoint::<T>()),
        (n, 1, k),
        (a, lda),
        tau,
        (v, n.max(1)),
        (work, lwork),
    )?;
    Ok(())
}

fn triangle<T: Householder>(
    name: &[u8],
    n: i32,
    a: &[T],
    lda: i32,
    v: &mut [T],
    dst: &mut [T],
) -> Outcome<bool> {
    let info = solve(
        &routine(name, b"TRTRS"),
        b'U',
        Some((b'N', b'N')),
        n,
        1,
        Triangle::Dense(lda),
        a,
        v,
        n.max(1),
    )?;
    if info > 0 {
        return Ok(false);
    }
    dst[..n as usize].copy_from_slice(&v[..n as usize]);
    Ok(true)
}

fn plus(a: i32, b: i32) -> Outcome<i32> {
    a.checked_add(b).ok_or(LapackError::IntegerOverflow)
}

// Both drivers solve the two upper triangular blocks in reverse order,
// but GGLSE also retains the residual in C and overwrites its constraints D.
fn constrained<T: Householder + Refine>(
    name: &[u8],
    glm: bool,
    first: i32,
    second: i32,
    P: i32,
    A: &mut [T],
    LDA: i32,
    B: &mut [T],
    LDB: i32,
    lhs: &mut [T],
    rhs: &mut [T],
    result: &mut [T],
    WORK: &mut [T],
    LWORK: i32,
) -> Outcome<i32> {
    let (M, N) = if glm {
        (second, first)
    } else {
        (first, second)
    };
    nonnegative(name, first, 1)?;
    if second < 0 || (glm && M > N) {
        return Err(illegal(name, -2));
    }
    if P < 0 || P < N - M || (!glm && P > N) {
        return Err(illegal(name, -3));
    }
    leading(name, LDA, first, 5)?;
    leading(name, LDB, if glm { N } else { P }, 7)?;
    let (MN, NP) = (M.min(N), N.min(P));
    let offset = plus(MN, NP)?;
    let (LWKMIN, LWKOPT) = if N == 0 {
        (1, 1)
    } else {
        let NB = block_size(name, Qr, (first, second, P), true)?;
        (
            plus(plus(M, N)?, P)?,
            plus(offset, product(N.max(if glm { P } else { M }), NB)?)?,
        )
    };
    query(WORK, LWKOPT)?;
    work_check(name, WORK.len(), LWORK, LWKMIN, 12)?;
    if LWORK == -1 || N == 0 {
        return Ok(0);
    }
    storage(if glm { "D" } else { "C" }, lhs.len(), first as usize)?;
    storage(
        if glm { "X" } else { "D" },
        rhs.len(),
        if glm { M } else { P } as usize,
    )?;
    storage(
        if glm { "Y" } else { "X" },
        result.len(),
        if glm { P } else { N } as usize,
    )?;
    let (tau, work) = WORK.split_at_mut(offset as usize);
    let lwork = LWORK - offset;
    let (tq, tr) = if glm {
        let (tq, tr) = tau.split_at_mut(M as usize);
        gq(name, Qr, N, M, P, A, LDA, tq, B, LDB, tr, work, lwork)?;
        (tq, tr)
    } else {
        let (tr, tq) = tau.split_at_mut(P as usize);
        gq(name, Rq, P, M, N, B, LDB, tr, A, LDA, tq, work, lwork)?;
        (tq, tr)
    };
    let mut LOPT = returned(work)?;
    vector(name, Qr, first, MN, A, LDA, tq, lhs, work, lwork)?;
    LOPT = LOPT.max(returned(work)?);

    let (head, tail) = if glm { (M, N - M) } else { (N - P, P) };
    let rows = if glm { P } else { N };
    let start = (rows - tail) as usize;
    if tail > 0 {
        let base = start * LDB as usize + if glm { M as usize } else { 0 };
        let d = if glm {
            &mut lhs[head as usize..]
        } else {
            &mut *rhs
        };
        if !triangle(name, tail, &B[base..], LDB, d, &mut result[start..])? {
            return Ok(1);
        }
    }
    if glm {
        result[..start].fill(T::default());
    }
    if head > 0 {
        if tail > 0 {
            let (ab, ld) = if glm {
                (&B[start * LDB as usize..], LDB)
            } else {
                (&A[start * LDA as usize..], LDA)
            };
            let y = if glm { &result[start..] } else { &*rhs };
            T::gemv(b'N', head, tail, ab, ld, y, lhs)?;
        }
        let x = if glm { &mut *rhs } else { &mut *result };
        if !triangle(name, head, A, LDA, lhs, x)? {
            return Ok(2);
        }
    }
    if !glm {
        let NR = P - (N - M).max(0);
        if NR > 0 {
            let c = &mut lhs[head as usize..];
            if M < N {
                T::gemv(
                    b'N',
                    NR,
                    N - M,
                    &A[head as usize + M as usize * LDA as usize..],
                    LDA,
                    &rhs[NR as usize..],
                    c,
                )?;
            }
            (T::TRMV)(
                b'U',
                b'N',
                b'N',
                NR,
                &A[head as usize * (LDA as usize + 1)..],
                LDA,
                rhs,
                1,
            )?;
            T::axpy(T::one().negative(), &mut rhs[..NR as usize], c)?;
        }
    }
    let start_b = if glm && P > 0 {
        (N - P).max(0) as usize
    } else {
        0
    };
    vector(
        name,
        Rq,
        rows,
        NP,
        &B[start_b..],
        LDB,
        tr,
        result,
        work,
        lwork,
    )?;
    let optimum = plus(offset, LOPT.max(returned(work)?))?;
    query(WORK, optimum)?;
    Ok(0)
}

lapack! {
    pub fn SGGQRF(N,M,P,A:out,LDA,TAUA:out,B:out,LDB,TAUB:out,WORK:out,LWORK) { "sggqrf.f", f32, i32, gq(Qr) }
    pub fn DGGQRF(N,M,P,A:out,LDA,TAUA:out,B:out,LDB,TAUB:out,WORK:out,LWORK) { "dggqrf.f", f64, i32, gq(Qr) }
    pub fn CGGQRF(N,M,P,A:out,LDA,TAUA:out,B:out,LDB,TAUB:out,WORK:out,LWORK) { "cggqrf.f", Complex32, i32, gq(Qr) }
    pub fn ZGGQRF(N,M,P,A:out,LDA,TAUA:out,B:out,LDB,TAUB:out,WORK:out,LWORK) { "zggqrf.f", Complex64, i32, gq(Qr) }
    pub fn SGGRQF(M,P,N,A:out,LDA,TAUA:out,B:out,LDB,TAUB:out,WORK:out,LWORK) { "sggrqf.f", f32, i32, gq(Rq) }
    pub fn DGGRQF(M,P,N,A:out,LDA,TAUA:out,B:out,LDB,TAUB:out,WORK:out,LWORK) { "dggrqf.f", f64, i32, gq(Rq) }
    pub fn CGGRQF(M,P,N,A:out,LDA,TAUA:out,B:out,LDB,TAUB:out,WORK:out,LWORK) { "cggrqf.f", Complex32, i32, gq(Rq) }
    pub fn ZGGRQF(M,P,N,A:out,LDA,TAUA:out,B:out,LDB,TAUB:out,WORK:out,LWORK) { "zggrqf.f", Complex64, i32, gq(Rq) }
    pub fn SGGGLM(N,M,P,A:out,LDA,B:out,LDB,D:out,X:out,Y:out,WORK:out,LWORK) { "sggglm.f", f32, i32, constrained(true) }
    pub fn DGGGLM(N,M,P,A:out,LDA,B:out,LDB,D:out,X:out,Y:out,WORK:out,LWORK) { "dggglm.f", f64, i32, constrained(true) }
    pub fn CGGGLM(N,M,P,A:out,LDA,B:out,LDB,D:out,X:out,Y:out,WORK:out,LWORK) { "cggglm.f", Complex32, i32, constrained(true) }
    pub fn ZGGGLM(N,M,P,A:out,LDA,B:out,LDB,D:out,X:out,Y:out,WORK:out,LWORK) { "zggglm.f", Complex64, i32, constrained(true) }
    pub fn SGGLSE(M,N,P,A:out,LDA,B:out,LDB,C:out,D:out,X:out,WORK:out,LWORK) { "sgglse.f", f32, i32, constrained(false) }
    pub fn DGGLSE(M,N,P,A:out,LDA,B:out,LDB,C:out,D:out,X:out,WORK:out,LWORK) { "dgglse.f", f64, i32, constrained(false) }
    pub fn CGGLSE(M,N,P,A:out,LDA,B:out,LDB,C:out,D:out,X:out,WORK:out,LWORK) { "cgglse.f", Complex32, i32, constrained(false) }
    pub fn ZGGLSE(M,N,P,A:out,LDA,B:out,LDB,C:out,D:out,X:out,WORK:out,LWORK) { "zgglse.f", Complex64, i32, constrained(false) }
}
