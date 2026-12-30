// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Complete pivoting, reciprocal pivot growth and auxiliary error bounds.
//! Retain one-based pivot arrays, column padding and the two parts of the
//! compensated correction. Complex error bounds use abs(real)+abs(imag),
//! whereas complete pivoting compares the Euclidean magnitude.

#![allow(clippy::too_many_arguments, reason = "Preserve LAPACK argument order")]

use super::{
    LapackError,
    aux_matrix::{Region, matrix},
    illegal,
    indefinite::{Pivoted, View, row_update, swap_rows},
    linear::{Field, Outcome, Triangle, lapack, leading, nonnegative},
    lu::{laswp, machine},
    storage,
    triangle_solve::Factor,
};
use crate::{
    blas::{Scalar, matrix::LSAME},
    fortran::{Complex32, Complex64, workspace},
    precision::Real,
};

fn wwaddw<T: Scalar>(_: &[u8], N: i32, X: &mut [T], Y: &mut [T], W: &[T]) -> Outcome<()> {
    let n = N.max(0) as usize;
    storage("X", X.len(), n)?;
    storage("Y", Y.len(), n)?;
    storage("W", W.len(), n)?;
    for i in 0..n {
        let mut S = X[i].plus(W[i]);
        S = S.plus(S).minus(S);
        Y[i] = X[i].minus(S).plus(W[i]).plus(Y[i]);
        X[i] = S;
    }
    Ok(())
}

fn larscl2<T: Field>(
    _: &[u8],
    M: i32,
    N: i32,
    D: &[T::Kind],
    X: &mut [T],
    LDX: i32,
) -> Outcome<()> {
    super::aux_matrix::lascl2(M, N, D, X, LDX, T::divide_real)
}

fn lin_berr<T: Field>(
    _: &[u8],
    N: i32,
    NZ: i32,
    NRHS: i32,
    RES: &[T],
    AYB: &[T::Kind],
    BERR: &mut [T::Kind],
) -> Outcome<()> {
    let n = N.max(0) as usize;
    let nrhs = NRHS.max(0) as usize;
    storage("RES", RES.len(), n * nrhs)?;
    storage("AYB", AYB.len(), n * nrhs)?;
    storage("BERR", BERR.len(), nrhs)?;
    let SAFE1 = T::Kind::from_f64(f64::from(super::linear::width(NZ)?)) * machine::<T::Kind>(b'S');
    for J in 0..nrhs {
        BERR[J] = T::Kind::ZERO;
        for I in J * n..(J + 1) * n {
            if AYB[I] != T::Kind::ZERO {
                let TMP = (SAFE1 + RES[I].abs1()) / AYB[I];
                BERR[J] = BERR[J].max(TMP);
            }
        }
    }
    Ok(())
}

fn column_max<T: Field>(a: &[T], ld: usize, j: usize, rows: std::ops::Range<usize>) -> T::Kind {
    rows.fold(T::Kind::ZERO, |maximum, i| {
        a[i + j * ld].abs1().max(maximum)
    })
}

fn limit<R: Real>(RPVGRW: &mut R, AMAX: R, UMAX: R) {
    if UMAX != R::ZERO {
        let ratio = AMAX / UMAX;
        if ratio < *RPVGRW {
            *RPVGRW = ratio;
        }
    }
}

fn general_growth<T: Field>(
    N: i32,
    NCOLS: i32,
    band: Option<(i32, i32)>,
    A: &[T],
    LDA: i32,
    AF: &[T],
    LDAF: i32,
) -> Outcome<T::Kind> {
    if NCOLS <= 0 {
        return Ok(T::Kind::ONE);
    }
    if N < NCOLS {
        return Err(LapackError::InvalidArgument("NCOLS"));
    }
    let (rows, upper) = if let Some((KL, KU)) = band {
        if KL < 0 || KU < 0 {
            return Err(LapackError::InvalidArgument("bandwidth"));
        }
        let KD = super::linear::width(KU)?;
        (KL.checked_add(KD).ok_or(LapackError::IntegerOverflow)?, KD)
    } else {
        (N, NCOLS)
    };
    matrix("A", rows, NCOLS, LDA, A.len())?;
    matrix("AF", upper, NCOLS, LDAF, AF.len())?;
    let mut RPVGRW = T::Kind::ONE;
    for J in 0..NCOLS as usize {
        let (first, end, k) = if band.is_some() {
            let k = upper as usize;
            (
                (k - 1).saturating_sub(J),
                (rows as usize).min(N as usize + k - 1 - J),
                k,
            )
        } else {
            (0, N as usize, J + 1)
        };
        let AMAX = column_max(A, LDA as usize, J, first..end);
        let UMAX = column_max(AF, LDAF as usize, J, first..k);
        limit(&mut RPVGRW, AMAX, UMAX);
    }
    Ok(RPVGRW)
}

fn gerpvgrw<T: Field>(
    _: &[u8],
    N: i32,
    NCOLS: i32,
    A: &[T],
    LDA: i32,
    AF: &[T],
    LDAF: i32,
) -> Outcome<T::Kind> {
    general_growth(N, NCOLS, None, A, LDA, AF, LDAF)
}

fn gbrpvgrw<T: Field>(
    _: &[u8],
    N: i32,
    KL: i32,
    KU: i32,
    NCOLS: i32,
    AB: &[T],
    LDAB: i32,
    AFB: &[T],
    LDAFB: i32,
) -> Outcome<T::Kind> {
    general_growth(N, NCOLS, Some((KL, KU)), AB, LDAB, AFB, LDAFB)
}

fn porpvgrw<T: Field>(
    _: &[u8],
    UPLO: u8,
    NCOLS: i32,
    A: &[T],
    LDA: i32,
    AF: &[T],
    LDAF: i32,
    WORK: &mut [T::Kind],
) -> Outcome<T::Kind> {
    let n = NCOLS.max(0) as usize;
    let region = if LSAME(b'U', UPLO) {
        Region::Upper
    } else {
        Region::Lower
    };
    matrix("A", NCOLS, NCOLS, LDA, A.len())?;
    matrix("AF", NCOLS, NCOLS, LDAF, AF.len())?;
    storage("WORK", WORK.len(), 2 * n)?;
    WORK[..2 * n].fill(T::Kind::ZERO);
    for (values, ld, offset) in [(A, LDA, n), (AF, LDAF, 0)] {
        for J in 0..n {
            WORK[offset + J] = column_max(values, ld as usize, J, region.rows(J, n, n, false));
        }
    }
    let mut RPVGRW = T::Kind::ONE;
    for I in 0..n {
        limit(&mut RPVGRW, WORK[n + I], WORK[I]);
    }
    Ok(RPVGRW)
}

fn swapr<T: Field>(
    _: &[u8],
    hermitian: bool,
    UPLO: u8,
    N: i32,
    A: &mut [T],
    LDA: i32,
    I1: i32,
    I2: i32,
) -> Outcome<()> {
    if I1 < 1 || I1 > I2 || I2 > N {
        return Err(LapackError::InvalidArgument("I1/I2"));
    }
    matrix("A", N, N, LDA, A.len())?;
    let view = View {
        upper: LSAME(UPLO, b'U'),
        n: N as usize,
        form: Triangle::Dense(LDA),
    };
    let (p, q) = (I1 as usize - 1, I2 as usize - 1);
    let (i, j) = if view.upper { (p, q) } else { (q, p) };
    let pos = |a, b| {
        if view.upper {
            view.at(a, b)
        } else {
            view.at(b, a)
        }
    };
    for k in 0..p {
        A.swap(pos(k, p), pos(k, q));
    }
    A.swap(pos(p, p), pos(q, q));
    view.swap_cross(A, j, i, hermitian);
    for k in q + 1..view.n {
        A.swap(pos(p, k), pos(q, k));
    }
    Ok(())
}

fn back<T: Factor>(
    name: &[u8],
    JOB: u8,
    SIDE: u8,
    N: i32,
    ILO: i32,
    IHI: i32,
    LSCALE: &[T::Kind],
    RSCALE: Option<&[T::Kind]>,
    M: i32,
    V: &mut [T],
    LDV: i32,
) -> Outcome<i32> {
    let general = RSCALE.is_some();
    let RIGHTV = LSAME(SIDE, b'R');
    let LEFTV = LSAME(SIDE, b'L');
    let permute = LSAME(JOB, b'P') || LSAME(JOB, b'B');
    let scale = LSAME(JOB, b'S') || LSAME(JOB, b'B');
    if !permute && !scale && !LSAME(JOB, b'N') {
        return Err(illegal(name, -1));
    }
    if !LEFTV && !RIGHTV {
        return Err(illegal(name, -2));
    }
    let n = nonnegative(name, N, 3)?;
    if ILO < 1 || (!general && ILO > N.max(1)) || (general && N == 0 && IHI == 0 && ILO != 1) {
        return Err(illegal(name, -4));
    }
    if (!general && (IHI < ILO.min(N) || IHI > N))
        || (general && ((N > 0 && (IHI < ILO || IHI > N)) || (N == 0 && ILO == 1 && IHI != 0)))
    {
        return Err(illegal(name, -5));
    }
    let m = nonnegative(name, M, 7 + i32::from(general))?;
    let ld = leading(name, LDV, N, 9 + i32::from(general))?;
    if N == 0 || M == 0 || LSAME(JOB, b'N') {
        return Ok(0);
    }
    let SCALE = if RIGHTV {
        RSCALE.unwrap_or(LSCALE)
    } else {
        LSCALE
    };
    matrix("V", N, M, LDV, V.len())?;
    storage("SCALE", SCALE.len(), n)?;
    if scale && ILO != IHI {
        for I in ILO as usize - 1..IHI as usize {
            let S = if !general && LEFTV {
                T::Kind::ONE / SCALE[I]
            } else {
                SCALE[I]
            };
            T::scale_stride(M, &mut V[I..], S, LDV)?;
        }
    }
    if permute {
        for I in (0..ILO as usize - 1).rev().chain(IHI as usize..n) {
            let K = SCALE[I].to_f64() as i32;
            if !(1..=N).contains(&K) {
                return Err(LapackError::InvalidArgument("SCALE"));
            }
            swap_rows(V, I, K as usize - 1, m, ld);
        }
    }
    Ok(0)
}

fn gebak<T: Factor>(
    name: &[u8],
    JOB: u8,
    SIDE: u8,
    N: i32,
    ILO: i32,
    IHI: i32,
    SCALE: &[T::Kind],
    M: i32,
    V: &mut [T],
    LDV: i32,
) -> Outcome<i32> {
    back(name, JOB, SIDE, N, ILO, IHI, SCALE, None, M, V, LDV)
}
fn ggbak<T: Factor>(
    name: &[u8],
    JOB: u8,
    SIDE: u8,
    N: i32,
    ILO: i32,
    IHI: i32,
    LSCALE: &[T::Kind],
    RSCALE: &[T::Kind],
    M: i32,
    V: &mut [T],
    LDV: i32,
) -> Outcome<i32> {
    back(
        name,
        JOB,
        SIDE,
        N,
        ILO,
        IHI,
        LSCALE,
        Some(RSCALE),
        M,
        V,
        LDV,
    )
}

// Both complete-pivoting routines apply LABAD to these same limits.
fn pivot_limits<R: Real>(name: &[u8], log10: fn(R) -> R) -> Outcome<(R, R)> {
    let EPS = machine::<R>(b'P');
    let mut SMLNUM = machine::<R>(b'S') / EPS;
    let mut BIGNUM = R::ONE / SMLNUM;
    super::auxiliary::adjust(name, log10, &mut SMLNUM, &mut BIGNUM)?;
    Ok((EPS, SMLNUM))
}

fn complete_shape<T>(N: i32, A: &[T], LDA: i32) -> Outcome<(usize, usize)> {
    if N <= 0 {
        return Err(LapackError::InvalidArgument("N"));
    }
    matrix("A", N, N, LDA, A.len())?;
    Ok((N as usize, LDA as usize))
}

fn getc2<T: Pivoted>(
    name: &[u8],
    log10: fn(T::Kind) -> T::Kind,
    N: i32,
    A: &mut [T],
    LDA: i32,
    IPIV: &mut [i32],
    JPIV: &mut [i32],
) -> Outcome<i32> {
    if N == 0 {
        return Ok(0);
    }
    let (n, ld) = complete_shape(N, A, LDA)?;
    storage("IPIV", IPIV.len(), n)?;
    storage("JPIV", JPIV.len(), n)?;
    let (EPS, SMLNUM) = pivot_limits(name, log10)?;
    let mut SMIN = SMLNUM;
    let mut INFO = 0;
    let mut row = workspace(n - 1, LapackError::AllocationFailure)?;
    for I in 0..n {
        let (mut IPV, mut JPV) = (I, I);
        let mut XMAX = T::Kind::ZERO;
        if I + 1 < n {
            for IP in I..n {
                for JP in I..n {
                    let value = A[IP + JP * ld].magnitude();
                    if value >= XMAX {
                        XMAX = value;
                        IPV = IP;
                        JPV = JP;
                    }
                }
            }
            if I == 0 {
                SMIN = (EPS * XMAX).max(SMLNUM)
            }
            swap_rows(A, I, IPV, n, ld);
            if JPV != I {
                let (left, right) = A.split_at_mut(JPV * ld);
                left[I * ld..I * ld + n].swap_with_slice(&mut right[..n]);
            }
        }
        IPIV[I] = IPV as i32 + 1;
        JPIV[I] = JPV as i32 + 1;
        let offset = I + I * ld;
        if A[offset].magnitude() < SMIN {
            INFO = I as i32 + 1;
            A[offset] = T::from_real(SMIN);
        }
        if I + 1 < n {
            let (left, right) = A.split_at_mut((I + 1) * ld);
            let diag = left[offset];
            let column = &mut left[offset + 1..I * ld + n];
            for element in &mut *column {
                *element = element.over(diag);
            }
            row_update(b'N', column, I, I + 1, right, ld, &mut row[..n - I - 1])?;
        }
    }
    Ok(INFO)
}

fn gesc2<T: Pivoted>(
    name: &[u8],
    log10: fn(T::Kind) -> T::Kind,
    N: i32,
    A: &[T],
    LDA: i32,
    RHS: &mut [T],
    IPIV: &[i32],
    JPIV: &[i32],
    SCALE: &mut T::Kind,
) -> Outcome<()> {
    let (n, ld) = complete_shape(N, A, LDA)?;
    storage("RHS", RHS.len(), n)?;
    let (_, SMLNUM) = pivot_limits(name, log10)?;
    laswp(1, RHS, LDA, 1, N - 1, IPIV, 1)?;
    for I in 0..n - 1 {
        for J in I + 1..n {
            RHS[J] = RHS[J].minus(A[J + I * ld].times(RHS[I]));
        }
    }
    *SCALE = T::Kind::ONE;
    let i = T::iamax(&RHS[..n])?;
    let x = RHS[i].magnitude();
    if T::Kind::from_f64(2.) * SMLNUM * x > A[n - 1 + (n - 1) * ld].magnitude() {
        let TEMP = T::from_real(T::Kind::from_f64(0.5)).divide_real(x);
        T::full_scale(&mut RHS[..n], TEMP)?;
        *SCALE *= TEMP.real();
    }
    for I in (0..n).rev() {
        let TEMP = T::one().over(A[I + I * ld]);
        RHS[I] = RHS[I].times(TEMP);
        for J in I + 1..n {
            RHS[I] = RHS[I].minus(RHS[J].times(A[I + J * ld].times(TEMP)));
        }
    }
    laswp(1, RHS, LDA, 1, N - 1, JPIV, -1)
}

lapack! {
    pub fn SLA_WWADDW(N, X:out, Y:out, W:read) { "sla_wwaddw.f", f32, (), wwaddw }
    pub fn DLA_WWADDW(N, X:out, Y:out, W:read) { "dla_wwaddw.f", f64, (), wwaddw }
    pub fn CLA_WWADDW(N, X:out, Y:out, W:read) { "cla_wwaddw.f", Complex32, (), wwaddw }
    pub fn ZLA_WWADDW(N, X:out, Y:out, W:read) { "zla_wwaddw.f", Complex64, (), wwaddw }
    pub fn SLARSCL2(M, N, D:factors, X:out, LDX) { "slarscl2.f", f32, (), larscl2 }
    pub fn DLARSCL2(M, N, D:factors, X:out, LDX) { "dlarscl2.f", f64, (), larscl2 }
    pub fn CLARSCL2(M, N, D:factors, X:out, LDX) { "clarscl2.f", Complex32, (), larscl2 }
    pub fn ZLARSCL2(M, N, D:factors, X:out, LDX) { "zlarscl2.f", Complex64, (), larscl2 }
    pub fn SLA_GERPVGRW(N, NCOLS, A, LDA, AF:read, LDAF) { "sla_gerpvgrw.f", f32, f32, gerpvgrw }
    pub fn DLA_GERPVGRW(N, NCOLS, A, LDA, AF:read, LDAF) { "dla_gerpvgrw.f", f64, f64, gerpvgrw }
    pub fn CLA_GERPVGRW(N, NCOLS, A, LDA, AF:read, LDAF) { "cla_gerpvgrw.f", Complex32, f32, gerpvgrw }
    pub fn ZLA_GERPVGRW(N, NCOLS, A, LDA, AF:read, LDAF) { "zla_gerpvgrw.f", Complex64, f64, gerpvgrw }
    pub fn SLA_GBRPVGRW(N, KL, KU, NCOLS, AB:read, LDAB, AFB:read, LDAFB) { "sla_gbrpvgrw.f", f32, f32, gbrpvgrw }
    pub fn DLA_GBRPVGRW(N, KL, KU, NCOLS, AB:read, LDAB, AFB:read, LDAFB) { "dla_gbrpvgrw.f", f64, f64, gbrpvgrw }
    pub fn CLA_GBRPVGRW(N, KL, KU, NCOLS, AB:read, LDAB, AFB:read, LDAFB) { "cla_gbrpvgrw.f", Complex32, f32, gbrpvgrw }
    pub fn ZLA_GBRPVGRW(N, KL, KU, NCOLS, AB:read, LDAB, AFB:read, LDAFB) { "zla_gbrpvgrw.f", Complex64, f64, gbrpvgrw }
    pub fn SLA_PORPVGRW(UPLO, NCOLS, A, LDA, AF:read, LDAF, WORK:scales) { "sla_porpvgrw.f", f32, f32, porpvgrw }
    pub fn DLA_PORPVGRW(UPLO, NCOLS, A, LDA, AF:read, LDAF, WORK:scales) { "dla_porpvgrw.f", f64, f64, porpvgrw }
    pub fn CLA_PORPVGRW(UPLO, NCOLS, A, LDA, AF:read, LDAF, WORK:scales) { "cla_porpvgrw.f", Complex32, f32, porpvgrw }
    pub fn ZLA_PORPVGRW(UPLO, NCOLS, A, LDA, AF:read, LDAF, WORK:scales) { "zla_porpvgrw.f", Complex64, f64, porpvgrw }
    pub fn SLA_LIN_BERR(N, NZ, NRHS, RES:read, AYB:factors, BERR:scales) { "sla_lin_berr.f", f32, (), lin_berr }
    pub fn DLA_LIN_BERR(N, NZ, NRHS, RES:read, AYB:factors, BERR:scales) { "dla_lin_berr.f", f64, (), lin_berr }
    pub fn CLA_LIN_BERR(N, NZ, NRHS, RES:read, AYB:factors, BERR:scales) { "cla_lin_berr.f", Complex32, (), lin_berr }
    pub fn ZLA_LIN_BERR(N, NZ, NRHS, RES:read, AYB:factors, BERR:scales) { "zla_lin_berr.f", Complex64, (), lin_berr }
    pub fn SSYSWAPR(UPLO, N, A:out, LDA, I1, I2) { "ssyswapr.f", f32, (), swapr(false) }
    pub fn DSYSWAPR(UPLO, N, A:out, LDA, I1, I2) { "dsyswapr.f", f64, (), swapr(false) }
    pub fn CSYSWAPR(UPLO, N, A:out, LDA, I1, I2) { "csyswapr.f", Complex32, (), swapr(false) }
    pub fn ZSYSWAPR(UPLO, N, A:out, LDA, I1, I2) { "zsyswapr.f", Complex64, (), swapr(false) }
    pub fn CHESWAPR(UPLO, N, A:out, LDA, I1, I2) { "cheswapr.f", Complex32, (), swapr(true) }
    pub fn ZHESWAPR(UPLO, N, A:out, LDA, I1, I2) { "zheswapr.f", Complex64, (), swapr(true) }
    pub fn SGEBAK(JOB:u8, SIDE, N, ILO, IHI, SCALE:factors, M, V:out, LDV) { "sgebak.f", f32, i32, gebak }
    pub fn DGEBAK(JOB:u8, SIDE, N, ILO, IHI, SCALE:factors, M, V:out, LDV) { "dgebak.f", f64, i32, gebak }
    pub fn CGEBAK(JOB:u8, SIDE, N, ILO, IHI, SCALE:factors, M, V:out, LDV) { "cgebak.f", Complex32, i32, gebak }
    pub fn ZGEBAK(JOB:u8, SIDE, N, ILO, IHI, SCALE:factors, M, V:out, LDV) { "zgebak.f", Complex64, i32, gebak }
    pub fn SGGBAK(JOB:u8, SIDE, N, ILO, IHI, LSCALE:factors, RSCALE:factors, M, V:out, LDV) { "sggbak.f", f32, i32, ggbak }
    pub fn DGGBAK(JOB:u8, SIDE, N, ILO, IHI, LSCALE:factors, RSCALE:factors, M, V:out, LDV) { "dggbak.f", f64, i32, ggbak }
    pub fn CGGBAK(JOB:u8, SIDE, N, ILO, IHI, LSCALE:factors, RSCALE:factors, M, V:out, LDV) { "cggbak.f", Complex32, i32, ggbak }
    pub fn ZGGBAK(JOB:u8, SIDE, N, ILO, IHI, LSCALE:factors, RSCALE:factors, M, V:out, LDV) { "zggbak.f", Complex64, i32, ggbak }
    pub fn SGETC2(N, A:out, LDA, IPIV:pivots, JPIV:pivots) { "sgetc2.f", f32, i32, getc2(f32::log10) }
    pub fn DGETC2(N, A:out, LDA, IPIV:pivots, JPIV:pivots) { "dgetc2.f", f64, i32, getc2(f64::log10) }
    pub fn CGETC2(N, A:out, LDA, IPIV:pivots, JPIV:pivots) { "cgetc2.f", Complex32, i32, getc2(f32::log10) }
    pub fn ZGETC2(N, A:out, LDA, IPIV:pivots, JPIV:pivots) { "zgetc2.f", Complex64, i32, getc2(f64::log10) }
    pub fn SGESC2(N, A, LDA, RHS:out, IPIV:indices, JPIV:indices, SCALE:value) { "sgesc2.f", f32, (), gesc2(f32::log10) }
    pub fn DGESC2(N, A, LDA, RHS:out, IPIV:indices, JPIV:indices, SCALE:value) { "dgesc2.f", f64, (), gesc2(f64::log10) }
    pub fn CGESC2(N, A, LDA, RHS:out, IPIV:indices, JPIV:indices, SCALE:value) { "cgesc2.f", Complex32, (), gesc2(f32::log10) }
    pub fn ZGESC2(N, A, LDA, RHS:out, IPIV:indices, JPIV:indices, SCALE:value) { "zgesc2.f", Complex64, (), gesc2(f64::log10) }
}
