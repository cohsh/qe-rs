// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Spectral separation, divide-and-conquer trees and tridiagonal bisection.
//! The eigenvalue and singular-value routines retain their one-based indices.
#![allow(
    clippy::too_many_arguments,
    reason = "Retain the original argument sequence"
)]

use super::{
    LapackError, illegal,
    linear::{Outcome, lapack, nonnegative, width},
    lu::machine,
    storage,
};
use crate::{
    blas::matrix::LSAME,
    precision::{Real, square},
};

fn lamrg<R: Real>(
    _: &[u8],
    N1: i32,
    N2: i32,
    A: &[R],
    STRD1: i32,
    STRD2: i32,
    INDEX: &mut [i32],
) -> Outcome<()> {
    if N1 < 0 || N2 < 0 || STRD1.unsigned_abs() != 1 || STRD2.unsigned_abs() != 1 {
        return Err(LapackError::InvalidArgument("merge length or order"));
    }
    let len = N1.checked_add(N2).ok_or(LapackError::IntegerOverflow)?;
    storage("A", A.len(), len as usize)?;
    storage("INDEX", INDEX.len(), len as usize)?;
    let (mut N1SV, mut N2SV) = (N1, N2);
    let mut IND1 = if STRD1 > 0 { 0 } else { N1 - 1 };
    let mut IND2 = if STRD2 > 0 { N1 } else { len - 1 };
    for dst in &mut INDEX[..len as usize] {
        if N2SV == 0 || (N1SV > 0 && A[IND1 as usize] <= A[IND2 as usize]) {
            *dst = IND1 + 1;
            IND1 += STRD1;
            N1SV -= 1;
        } else {
            *dst = IND2 + 1;
            IND2 += STRD2;
            N2SV -= 1;
        }
    }
    Ok(())
}

fn lasdt<R: Real>(
    _: &[u8],
    log: fn(R) -> R,
    N: i32,
    LVL: &mut i32,
    ND: &mut i32,
    INODE: &mut [i32],
    NDIML: &mut [i32],
    NDIMR: &mut [i32],
    MSUB: i32,
) -> Outcome<()> {
    if N < 0 || MSUB < 1 {
        return Err(LapackError::InvalidArgument("N/MSUB"));
    }
    let MAXN = N.max(1);
    let r = |x: i32| R::from_f64(x as f64);
    let TEMP = log(r(MAXN) / r(width(MSUB)?)) / log(r(2));
    *LVL = TEMP.to_f64() as i32 + 1;
    let len = (1usize
        .checked_shl((*LVL).max(1) as u32)
        .ok_or(LapackError::IntegerOverflow)?)
        - 1;
    for (label, actual) in [
        ("INODE", INODE.len()),
        ("NDIML", NDIML.len()),
        ("NDIMR", NDIMR.len()),
    ] {
        storage(label, actual, len)?;
    }
    INODE[0] = N / 2 + 1;
    NDIML[0] = N / 2;
    NDIMR[0] = N - N / 2 - 1;
    let mut LLST = 1;
    for _ in 1..*LVL {
        for NCRNT in LLST - 1..2 * LLST - 1 {
            let IL = 2 * NCRNT + 1;
            let IR = IL + 1;
            NDIML[IL] = NDIML[NCRNT] / 2;
            NDIMR[IL] = NDIML[NCRNT] - NDIML[IL] - 1;
            INODE[IL] = INODE[NCRNT] - NDIMR[IL] - 1;
            NDIML[IR] = NDIMR[NCRNT] / 2;
            NDIMR[IR] = NDIMR[NCRNT] - NDIML[IR] - 1;
            INODE[IR] = INODE[NCRNT] + NDIML[IR] + 1;
        }
        LLST *= 2;
    }
    *ND = i32::try_from(len).map_err(|_| LapackError::IntegerOverflow)?;
    Ok(())
}

fn disna<R: Real>(name: &[u8], JOB: u8, M: i32, N: i32, D: &[R], SEP: &mut [R]) -> Outcome<i32> {
    let (EIGEN, LEFT, RIGHT) = (LSAME(JOB, b'E'), LSAME(JOB, b'L'), LSAME(JOB, b'R'));
    if !EIGEN && !LEFT && !RIGHT {
        return Err(illegal(name, -1));
    }
    nonnegative(name, M, 2)?;
    let k = nonnegative(name, if EIGEN { M } else { M.min(N) }, 3)?;
    if k == 0 {
        return Ok(0);
    }
    storage("D", D.len(), k)?;
    let mut INCR = D[..k].windows(2).all(|d| d[0] <= d[1]);
    let mut DECR = D[..k].windows(2).all(|d| d[0] >= d[1]);
    if !EIGEN {
        INCR &= D[0] >= R::ZERO;
        DECR &= D[k - 1] >= R::ZERO;
    }
    if !INCR && !DECR {
        return Err(illegal(name, -4));
    }
    storage("SEP", SEP.len(), k)?;
    let min = |x: R, y: R| if x < y { x } else { y };
    if k == 1 {
        SEP[0] = machine::<R>(b'O');
    } else {
        let mut OLDGAP = (D[1] - D[0]).abs();
        SEP[0] = OLDGAP;
        for i in 1..k - 1 {
            let NEWGAP = (D[i + 1] - D[i]).abs();
            SEP[i] = min(OLDGAP, NEWGAP);
            OLDGAP = NEWGAP;
        }
        SEP[k - 1] = OLDGAP;
    }
    if (LEFT && M > N) || (RIGHT && M < N) {
        if INCR {
            SEP[0] = min(SEP[0], D[0]);
        }
        if DECR {
            SEP[k - 1] = min(SEP[k - 1], D[k - 1]);
        }
    }
    let EPS = machine::<R>(b'E');
    let ANORM = D[0].abs().max(D[k - 1].abs());
    let THRESH = if ANORM == R::ZERO {
        EPS
    } else {
        (EPS * ANORM).max(machine::<R>(b'S'))
    };
    for sep in &mut SEP[..k] {
        *sep = sep.max(THRESH);
    }
    Ok(0)
}

fn lasrt<R: Real>(name: &[u8], ID: u8, N: i32, D: &mut [R]) -> Outcome<i32> {
    let descending = LSAME(ID, b'D');
    if !descending && !LSAME(ID, b'I') {
        return Err(illegal(name, -1));
    }
    let n = nonnegative(name, N, 2)?;
    if n <= 1 {
        return Ok(0);
    }
    storage("D", D.len(), n)?;
    let before = |x: R, y: R| if descending { x > y } else { x < y };
    let mut STACK = [(0usize, 0usize); 32];
    STACK[0] = (0, n - 1);
    let mut STKPNT = 1;
    while STKPNT > 0 {
        STKPNT -= 1;
        let (START, ENDD) = STACK[STKPNT];
        if ENDD - START <= 20 {
            for i in START + 1..=ENDD {
                for j in (START + 1..=i).rev() {
                    if !before(D[j], D[j - 1]) {
                        break;
                    }
                    D.swap(j, j - 1);
                }
            }
        } else {
            let (D1, D2, D3) = (D[START], D[ENDD], D[(START + ENDD) / 2]);
            let (lo, hi) = if D1 < D2 { (D1, D2) } else { (D2, D1) };
            let DMNMX = if D3 < lo {
                lo
            } else if D3 < hi {
                D3
            } else {
                hi
            };
            let (mut I, mut J) = (START, ENDD);
            loop {
                while before(DMNMX, D[J]) {
                    J -= 1;
                }
                while before(D[I], DMNMX) {
                    I += 1;
                }
                if I >= J {
                    break;
                }
                D.swap(I, J);
                I += 1;
                J -= 1;
            }
            let (first, second) = ((START, J), (J + 1, ENDD));
            let order = if J - START > ENDD - J - 1 {
                [first, second]
            } else {
                [second, first]
            };
            STACK[STKPNT..STKPNT + 2].copy_from_slice(&order);
            STKPNT += 2;
        }
    }
    Ok(0)
}

fn tridiagonal<R>(N: i32, D: &[R], E: &[R]) -> Outcome<usize> {
    let n = N.max(0) as usize;
    storage("D", D.len(), n)?;
    storage("E", E.len(), n.saturating_sub(1))?;
    Ok(n)
}

fn larra<R: Real>(
    _: &[u8],
    N: i32,
    D: &[R],
    E: &mut [R],
    E2: &mut [R],
    SPLTOL: R,
    TNRM: R,
    NSPLIT: &mut i32,
    ISPLIT: &mut [i32],
) -> Outcome<i32> {
    let n = tridiagonal(N, D, E)?;
    if n == 0 {
        return Ok(0);
    }
    storage("E2", E2.len(), n - 1)?;
    storage("ISPLIT", ISPLIT.len(), n)?;
    *NSPLIT = 1;
    let TMP1 = SPLTOL.abs() * TNRM;
    for i in 0..n - 1 {
        let threshold = if SPLTOL < R::ZERO {
            TMP1
        } else {
            SPLTOL * D[i].abs().sqrt() * D[i + 1].abs().sqrt()
        };
        if E[i].abs() <= threshold {
            E[i] = R::ZERO;
            E2[i] = R::ZERO;
            ISPLIT[*NSPLIT as usize - 1] = i as i32 + 1;
            *NSPLIT += 1;
        }
    }
    ISPLIT[*NSPLIT as usize - 1] = N;
    Ok(0)
}

fn larrr<R: Real>(_: &[u8], N: i32, D: &[R], E: &[R]) -> Outcome<i32> {
    let n = tridiagonal(N, D, E)?;
    if n == 0 {
        return Ok(0);
    }
    let RMIN = (machine::<R>(b'S') / machine::<R>(b'P')).sqrt();
    let mut TMP = D[0].abs().sqrt();
    if TMP < RMIN {
        return Ok(1);
    }
    let mut OFFDIG = R::ZERO;
    for i in 1..n {
        let TMP2 = D[i].abs().sqrt();
        if TMP2 < RMIN {
            return Ok(1);
        }
        let OFFDIG2 = E[i - 1].abs() / (TMP * TMP2);
        if OFFDIG + OFFDIG2 >= R::from_f64(0.999) {
            return Ok(1);
        }
        TMP = TMP2;
        OFFDIG = OFFDIG2;
    }
    Ok(0)
}

fn larrc<R: Real>(
    _: &[u8],
    JOBT: u8,
    N: i32,
    VL: R,
    VU: R,
    D: &[R],
    E: &[R],
    _pivmin: R,
    EIGCNT: &mut i32,
    LCNT: &mut i32,
    RCNT: &mut i32,
) -> Outcome<i32> {
    let n = tridiagonal(N, D, E)?;
    if n == 0 {
        return Ok(0);
    }
    *LCNT = 0;
    *RCNT = 0;
    let mut LPIVOT = D[0] - VL;
    let mut RPIVOT = D[0] - VU;
    let MATT = LSAME(JOBT, b'T');
    let (mut SL, mut SU) = (-VL, -VU);
    for I in 0..n {
        if !MATT {
            LPIVOT = D[I] + SL;
            RPIVOT = D[I] + SU;
        } else if I > 0 {
            let TMP = square(E[I - 1]);
            LPIVOT = (D[I] - VL) - TMP / LPIVOT;
            RPIVOT = (D[I] - VU) - TMP / RPIVOT;
        }
        *LCNT += i32::from(LPIVOT <= R::ZERO);
        *RCNT += i32::from(RPIVOT <= R::ZERO);
        if !MATT && I + 1 < n {
            let TMP = E[I] * D[I] * E[I];
            for (shift, pivot, bound) in [(&mut SL, LPIVOT, VL), (&mut SU, RPIVOT, VU)] {
                let TMP2 = TMP / pivot;
                *shift = if TMP2 == R::ZERO {
                    TMP - bound
                } else {
                    *shift * TMP2 - bound
                };
            }
        }
    }
    *EIGCNT = *RCNT - *LCNT;
    Ok(0)
}

// Shared with the DLAEBZ rank and interval searches. Endpoint counts and
// bisection counts use different equality tests in that routine.
pub(super) fn sturm_count<R: Real>(d: &[R], e2: &[R], pivmin: R, x: R, endpoint: bool) -> i32 {
    let mut count = 0;
    let mut pivot = R::ZERO;
    for (i, &value) in d.iter().enumerate() {
        pivot = if i == 0 {
            value - x
        } else {
            value - e2[i - 1] / pivot - x
        };
        if endpoint {
            if pivot.abs() < pivmin {
                pivot = -pivmin;
            }
            count += i32::from(pivot <= R::ZERO);
        } else if pivot <= pivmin {
            count += 1;
            if pivot > -pivmin {
                pivot = -pivmin;
            }
        }
    }
    count
}

pub(super) fn bisection_limit<R: Real>(span: R, pivmin: R) -> usize {
    (((span + pivmin).ln() - pivmin.ln()) / R::from_f64(2.).ln()).to_f64() as usize + 2
}

fn larrk<R: Real>(
    _: &[u8],
    N: i32,
    IW: i32,
    GL: R,
    GU: R,
    D: &[R],
    E2: &[R],
    PIVMIN: R,
    RELTOL: R,
    W: &mut R,
    WERR: &mut R,
) -> Outcome<i32> {
    let n = tridiagonal(N, D, E2)?;
    if n == 0 {
        return Ok(0);
    }
    let TNORM = GL.abs().max(GU.abs());
    if PIVMIN <= R::ZERO || !PIVMIN.is_finite() || !(TNORM + PIVMIN).is_finite() {
        return Err(LapackError::InvalidArgument("bisection bounds"));
    }
    let two = R::from_f64(2.);
    let EPS = machine::<R>(b'P');
    let ATOLI = two * two * PIVMIN;
    let ITMAX = bisection_limit(TNORM, PIVMIN);
    let margin = two * TNORM * EPS * R::from_f64(N as f64);
    let (mut LEFT, mut RIGHT) = (GL - margin - ATOLI, GU + margin + ATOLI);
    let mut INFO = -1;
    for IT in 0..=ITMAX + 1 {
        let TMP1 = (RIGHT - LEFT).abs();
        let TMP2 = RIGHT.abs().max(LEFT.abs());
        if TMP1 < ATOLI.max(PIVMIN).max(RELTOL * TMP2) {
            INFO = 0;
            break;
        }
        if IT > ITMAX {
            break;
        }
        let MID = R::from_f64(0.5) * (LEFT + RIGHT);
        if sturm_count(&D[..n], E2, PIVMIN, MID, true) >= IW {
            RIGHT = MID;
        } else {
            LEFT = MID;
        }
    }
    *W = R::from_f64(0.5) * (LEFT + RIGHT);
    *WERR = R::from_f64(0.5) * (RIGHT - LEFT).abs();
    Ok(INFO)
}

lapack! {
    pub fn SLAMRG(N1,N2,A,STRD1,STRD2,INDEX:pivots) { "slamrg.f", f32, (), lamrg }
    pub fn DLAMRG(N1,N2,A,DTRD1,DTRD2,INDEX:pivots) { "dlamrg.f", f64, (), lamrg }
    pub fn SLASDT(N,LVL:flag,ND:flag,INODE:pivots,NDIML:pivots,NDIMR:pivots,MSUB) { "slasdt.f", f32, (), lasdt(f32::ln) }
    pub fn DLASDT(N,LVL:flag,ND:flag,INODE:pivots,NDIML:pivots,NDIMR:pivots,MSUB) { "dlasdt.f", f64, (), lasdt(f64::ln) }
    pub fn SLASRT(ID:u8,N,D:out) { "slasrt.f", f32, i32, lasrt }
    pub fn DLASRT(ID:u8,N,D:out) { "dlasrt.f", f64, i32, lasrt }
    pub fn SDISNA(JOB:u8,M,N,D:read,SEP:out) { "sdisna.f", f32, i32, disna }
    pub fn DDISNA(JOB:u8,M,N,D:read,SEP:out) { "ddisna.f", f64, i32, disna }
    pub fn SLARRA(N,D:read,E:out,E2:out,SPLTOL:real,TNRM:real,NSPLIT:flag,ISPLIT:pivots) { "slarra.f", f32, i32, larra }
    pub fn DLARRA(N,D:read,E:out,E2:out,SPLTOL:real,TNRM:real,NSPLIT:flag,ISPLIT:pivots) { "dlarra.f", f64, i32, larra }
    pub fn SLARRR(N,D:read,E:read) { "slarrr.f", f32, i32, larrr }
    pub fn DLARRR(N,D:read,E:read) { "dlarrr.f", f64, i32, larrr }
    pub fn SLARRC(JOBT:u8,N,VL:real,VU:real,D:read,E:read,PIVMIN:real,EIGCNT:flag,LCNT:flag,RCNT:flag) { "slarrc.f", f32, i32, larrc }
    pub fn DLARRC(JOBT:u8,N,VL:real,VU:real,D:read,E:read,PIVMIN:real,EIGCNT:flag,LCNT:flag,RCNT:flag) { "dlarrc.f", f64, i32, larrc }
    pub fn SLARRK(N,IW,GL:real,GU:real,D:read,E2:read,PIVMIN:real,RELTOL:real,W:value,WERR:value) { "slarrk.f", f32, i32, larrk }
    pub fn DLARRK(N,IW,GL:real,GU:real,D:read,E2:read,PIVMIN:real,RELTOL:real,W:value,WERR:value) { "dlarrk.f", f64, i32, larrk }
}
