// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Generate or apply the orthogonal and unitary factors stored by
//! Hessenberg, tridiagonal and bidiagonal reductions.
#![allow(
    non_snake_case,
    clippy::too_many_arguments,
    reason = "Keep the LAPACK interfaces"
)]

use super::{
    ILAENV,
    aux_matrix::matrix,
    block_reflector::op,
    illegal,
    linear::{Outcome, Triangle, adapter, lapack, leading, nonnegative, upper},
    reflector::{self, Form, Form::*, Householder},
    storage,
    unitary::{apply_blocks, generate, product, query, work_check},
};
use crate::{
    blas::{Scalar, matrix::LSAME},
    fortran::{Complex32, Complex64},
};

#[derive(Clone, Copy)]
enum Reduction {
    Hessenberg(i32, i32),
    Tridiagonal(u8),
    Bidiagonal(u8, i32),
}
use Reduction::*;

fn vector(name: &[u8], vect: u8) -> Outcome<bool> {
    if LSAME(vect, b'Q') {
        Ok(true)
    } else if LSAME(vect, b'P') {
        Ok(false)
    } else {
        Err(illegal(name, -1))
    }
}

// Keep the underlying driver identity when looking up its block size.
pub(super) fn child(name: &[u8], form: Form) -> [u8; 6] {
    let mut code: [u8; 6] = name.try_into().expect("six-character LAPACK name");
    code[4..].copy_from_slice(match form {
        Qr => b"QR",
        Ql => b"QL",
        Lq => b"LQ",
        Rq => b"RQ",
    });
    code
}

// Upper tridiagonal reduction and packed Hermitian reduction place the
// reflectors one column to the left and append the final identity column.
pub(super) fn shift_upper<T: Scalar>(n: usize, ld: usize, packed: Option<&[T]>, a: &mut [T]) {
    for j in 0..n - 1 {
        if let Some(ap) = packed {
            let first = Triangle::Packed.position(true, n, 0, j + 1);
            a[j * ld..j * ld + j].copy_from_slice(&ap[first..first + j]);
        } else {
            a.copy_within((j + 1) * ld..(j + 1) * ld + j, j * ld);
        }
        a[j * ld + n - 1] = T::default();
    }
    a[(n - 1) * ld..(n - 1) * ld + n - 1].fill(T::default());
    a[(n - 1) * ld + n - 1] = T::one();
}

// A lower tridiagonal reduction, a Hessenberg interval and the short
// side of a bidiagonal reduction all shift vectors towards the far end.
fn shift_forward<T: Scalar>(form: Form, n: usize, ld: usize, lo: usize, hi: usize, a: &mut [T]) {
    for j in (lo..hi).rev() {
        for i in 0..n {
            let dst = form.index(i, j, ld);
            if i < j || i >= hi {
                a[dst] = T::default();
            } else if i > j {
                a[dst] = a[form.index(i, j - 1, ld)];
            }
        }
    }
    for j in (0..lo).chain(hi..n) {
        for i in 0..n {
            a[form.index(i, j, ld)] = if i == j { T::one() } else { T::default() };
        }
    }
}

fn generate_reduction<T: Householder>(
    name: &[u8],
    kind: Reduction,
    (m, n): (i32, i32),
    (a, lda): (&mut [T], i32),
    tau: &[T],
    (work, lwork): (&mut [T], i32),
) -> Outcome<i32> {
    let (form, lo, hi, dims, lwkopt) = match kind {
        Hessenberg(ilo, ihi) => {
            reflector::active(name, n, ilo, ihi, lda)?;
            let nh = ihi - ilo;
            work_check(name, work.len(), lwork, nh, 8)?;
            let nb = ILAENV(1, &child(name, Qr), b" ", nh, nh, nh, -1)?;
            (Qr, ilo, ihi, (nh, nh, nh), product(1.max(nh), nb)?)
        }
        Tridiagonal(uplo) => {
            let form = if upper(name, uplo, 1)? { Ql } else { Qr };
            nonnegative(name, n, 2)?;
            leading(name, lda, n, 4)?;
            work_check(name, work.len(), lwork, n - 1, 7)?;
            let nh = n - 1;
            let nb = ILAENV(1, &child(name, form), b" ", nh, nh, nh, -1)?;
            (form, 1, n, (nh, nh, nh), product(1.max(nh), nb)?)
        }
        Bidiagonal(vect, k) => {
            let wantq = vector(name, vect)?;
            nonnegative(name, m, 2)?;
            let form = if wantq { Qr } else { Lq };
            let (order, lines) = if wantq { (m, n) } else { (n, m) };
            if n < 0 || lines > order || lines < order.min(k) {
                return Err(illegal(name, -3));
            }
            nonnegative(name, k, 4)?;
            leading(name, lda, m, 6)?;
            work_check(name, work.len(), lwork, lines, 9)?;
            let direct = if wantq { m >= k } else { n > k };
            let (lo, dims) = if direct {
                (0, (m, n, k))
            } else {
                (1, (order - 1, order - 1, order - 1))
            };
            let lwkopt = if direct || order > 1 {
                let nb = ILAENV(1, &child(name, form), b" ", dims.0, dims.1, dims.2, -1)?;
                product(dims.0.min(dims.1).max(1), nb)?.max(lines)
            } else {
                1
            };
            (form, lo, order, dims, lwkopt)
        }
    };
    query(work, lwkopt)?;
    if lwork == -1 {
        return Ok(0);
    }
    if m == 0 || n == 0 {
        query(work, 1)?;
        return Ok(0);
    }
    matrix("A", m, n, lda, a.len())?;
    let ld = lda as usize;
    let first = if form == Ql {
        shift_upper(n as usize, ld, None, a);
        0
    } else if lo > 0 {
        shift_forward(form, m as usize, ld, lo as usize, hi as usize, a);
        lo as usize * (ld + 1)
    } else {
        0
    };
    if dims.0 > 0 && dims.1 > 0 {
        let offset = lo.saturating_sub(1).max(0) as usize;
        storage("TAU", tau.len(), offset + dims.2 as usize)?;
        generate(
            &child(name, form),
            form,
            dims,
            (&mut a[first..], lda),
            &tau[offset..],
            (work, lwork),
        )?;
    }
    query(work, lwkopt)?;
    Ok(0)
}

fn apply_reduction<T: Householder>(
    name: &[u8],
    kind: Reduction,
    (side, trans): (u8, u8),
    (m, n): (i32, i32),
    (a, lda, tau): (&[T], i32, &[T]),
    (c, ldc): (&mut [T], i32),
    (work, lwork): (&mut [T], i32),
) -> Outcome<i32> {
    let br = matches!(kind, Bidiagonal(..));
    let tr = matches!(kind, Tridiagonal(_));
    let wantq = match kind {
        Bidiagonal(vect, _) => vector(name, vect)?,
        _ => true,
    };
    let left = LSAME(side, b'L');
    if !left && !LSAME(side, b'R') {
        return Err(illegal(name, if br { -2 } else { -1 }));
    }
    let upper = match kind {
        Tridiagonal(uplo) => upper(name, uplo, 2)?,
        _ => false,
    };
    let normal = LSAME(trans, b'N');
    let arg = if tr || br { 3 } else { 2 };
    if !normal && !LSAME(trans, op::<T>(true)) {
        return Err(illegal(name, -arg));
    }
    nonnegative(name, m, arg + 1)?;
    nonnegative(name, n, arg + 2)?;
    let (nq, mut nw) = if left { (m, n) } else { (n, m) };
    let empty = m == 0 || n == 0;
    let (lo, nh, k, ldmin) = match kind {
        Hessenberg(ilo, ihi) => {
            reflector::range(name, nq, ilo, ihi, 5)?;
            (ilo, ihi - ilo, ihi - ilo, nq)
        }
        Tridiagonal(_) => (i32::from(!upper), nq - 1, nq - 1, nq),
        Bidiagonal(_, k) => {
            nonnegative(name, k, 6)?;
            if T::COMPLEX && empty {
                nw = 0;
            }
            let ldmin = if wantq { nq } else { nq.min(k) };
            if (wantq && nq >= k) || (!wantq && nq > k) {
                (0, nq, k, ldmin)
            } else {
                (1, nq - 1, nq - 1, ldmin)
            }
        }
    };
    let base = if tr { 7 } else { 8 };
    let ld = leading(name, lda, ldmin, base)?;
    let ldc_sz = leading(name, ldc, m, base + 3)?;
    work_check(name, work.len(), lwork, nw, base + 5)?;
    let form = if upper {
        Ql
    } else if wantq {
        Qr
    } else {
        Lq
    };
    let child = child(name, form);
    let dims = |order| if left { (order, n) } else { (m, order) };
    let query_order = if br { nq - 1 } else { nh };
    let (qm, qn) = dims(query_order);
    let nb = ILAENV(1, &child, &[side, trans], qm, qn, query_order, -1)?;
    let lwkopt = if br && T::COMPLEX && empty {
        1
    } else {
        product(nw.max(1), nb)?
    };
    query(work, lwkopt)?;
    if lwork == -1 {
        return Ok(0);
    }
    if empty || (!br && nh == 0) {
        query(work, 1)?;
        return Ok(0);
    }
    if nh > 0 && k > 0 {
        let (mi, ni) = dims(nh);
        let (offset, start) = if upper || (!wantq && lo == 1) {
            (ld, 0)
        } else {
            let start = (lo - 1).max(0) as usize;
            (lo as usize + start * ld, start)
        };
        let ct = lo as usize * if left { 1 } else { ldc_sz };
        storage("A", a.len(), offset)?;
        storage("TAU", tau.len(), start + k as usize)?;
        storage("C", c.len(), ct)?;
        let actual_trans = if wantq { trans } else { op::<T>(normal) };
        apply_blocks(
            &child,
            form,
            (side, actual_trans),
            (mi, ni, k),
            (&a[offset..], lda),
            &tau[start..],
            (&mut c[ct..], ldc),
            (work, lwork),
        )?;
    }
    query(work, lwkopt)?;
    Ok(0)
}

// Match the three control lists to one set of generator operands and
// one set of application operands. The LAPACK entry points below retain
// their own argument order, including UPLO before TRANS for ORMTR.
macro_rules! bind {
    (generate $entry:ident($($arg:ident:$ty:ty),+) => $kind:expr,$shape:expr) => {
        adapter!($entry<T:Householder>($($arg:$ty,)+a:&mut[T],ld:i32,tau:&[T],w:&mut[T],lw:i32)
            -> i32,generate_reduction($kind,$shape,(a,ld),tau,(w,lw)));
    };
    (apply $entry:ident($($arg:ident:$ty:ty),+) => $kind:expr,$op:expr,$shape:expr) => {
        adapter!($entry<T:Householder>($($arg:$ty,)+a:&[T],ld:i32,tau:&[T],c:&mut[T],lc:i32,w:&mut[T],lw:i32)
            -> i32,apply_reduction($kind,$op,$shape,(a,ld,tau),(c,lc),(w,lw)));
    };
}
bind!(generate ghr(n:i32,ilo:i32,ihi:i32) => Hessenberg(ilo,ihi),(n,n));
bind!(generate gtr(u:u8,n:i32) => Tridiagonal(u),(n,n));
bind!(generate gbr(v:u8,m:i32,n:i32,k:i32) => Bidiagonal(v,k),(m,n));
bind!(apply mhr(s:u8,t:u8,m:i32,n:i32,ilo:i32,ihi:i32) => Hessenberg(ilo,ihi),(s,t),(m,n));
bind!(apply mtr(s:u8,u:u8,t:u8,m:i32,n:i32) => Tridiagonal(u),(s,t),(m,n));
bind!(apply mbr(v:u8,s:u8,t:u8,m:i32,n:i32,k:i32) => Bidiagonal(v,k),(s,t),(m,n));

lapack! {
    pub fn SORGHR(N, ILO, IHI, A:out, LDA, TAU:read, WORK:out, LWORK) { "sorghr.f", f32, i32, ghr }
    pub fn DORGHR(N, ILO, IHI, A:out, LDA, TAU:read, WORK:out, LWORK) { "dorghr.f", f64, i32, ghr }
    pub fn CUNGHR(N, ILO, IHI, A:out, LDA, TAU:read, WORK:out, LWORK) { "cunghr.f", Complex32, i32, ghr }
    pub fn ZUNGHR(N, ILO, IHI, A:out, LDA, TAU:read, WORK:out, LWORK) { "zunghr.f", Complex64, i32, ghr }
    pub fn SORGTR(UPLO, N, A:out, LDA, TAU:read, WORK:out, LWORK) { "sorgtr.f", f32, i32, gtr }
    pub fn DORGTR(UPLO, N, A:out, LDA, TAU:read, WORK:out, LWORK) { "dorgtr.f", f64, i32, gtr }
    pub fn CUNGTR(UPLO, N, A:out, LDA, TAU:read, WORK:out, LWORK) { "cungtr.f", Complex32, i32, gtr }
    pub fn ZUNGTR(UPLO, N, A:out, LDA, TAU:read, WORK:out, LWORK) { "zungtr.f", Complex64, i32, gtr }
    pub fn SORGBR(VECT:u8, M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "sorgbr.f", f32, i32, gbr }
    pub fn DORGBR(VECT:u8, M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "dorgbr.f", f64, i32, gbr }
    pub fn CUNGBR(VECT:u8, M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "cungbr.f", Complex32, i32, gbr }
    pub fn ZUNGBR(VECT:u8, M, N, K, A:out, LDA, TAU:read, WORK:out, LWORK) { "zungbr.f", Complex64, i32, gbr }
    pub fn SORMHR(SIDE, TRANS, M, N, ILO, IHI, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "sormhr.f", f32, i32, mhr }
    pub fn DORMHR(SIDE, TRANS, M, N, ILO, IHI, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "dormhr.f", f64, i32, mhr }
    pub fn CUNMHR(SIDE, TRANS, M, N, ILO, IHI, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "cunmhr.f", Complex32, i32, mhr }
    pub fn ZUNMHR(SIDE, TRANS, M, N, ILO, IHI, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "zunmhr.f", Complex64, i32, mhr }
    pub fn SORMTR(SIDE, UPLO, TRANS, M, N, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "sormtr.f", f32, i32, mtr }
    pub fn DORMTR(SIDE, UPLO, TRANS, M, N, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "dormtr.f", f64, i32, mtr }
    pub fn CUNMTR(SIDE, UPLO, TRANS, M, N, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "cunmtr.f", Complex32, i32, mtr }
    pub fn ZUNMTR(SIDE, UPLO, TRANS, M, N, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "zunmtr.f", Complex64, i32, mtr }
    pub fn SORMBR(VECT:u8, SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "sormbr.f", f32, i32, mbr }
    pub fn DORMBR(VECT:u8, SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "dormbr.f", f64, i32, mbr }
    pub fn CUNMBR(VECT:u8, SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "cunmbr.f", Complex32, i32, mbr }
    pub fn ZUNMBR(VECT:u8, SIDE, TRANS, M, N, K, A, LDA, TAU:read, C:out, LDC, WORK:out, LWORK) { "zunmbr.f", Complex64, i32, mbr }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hessenberg_active_interval_matches_application_to_the_identity() {
        let mut a = [0.; 20];
        for j in 0..4 {
            for i in 0..4 {
                a[i + 5 * j] = (i * 5 + j + 1) as f64;
            }
            a[4 + 5 * j] = -7.;
        }
        let mut tau = [0.; 3];
        let mut work = [0.; 4];
        reflector::DGEHD2(4, 1, 3, &mut a, 5, &mut tau, &mut work).unwrap();
        let mut c = [0.; 16];
        for i in 0..4 {
            c[5 * i] = 1.;
        }
        DORMHR(b'L', b'N', 4, 4, 1, 3, &a, 5, &tau, &mut c, 4, &mut work, 4).unwrap();
        DORGHR(4, 1, 3, &mut a, 5, &tau, &mut work, 4).unwrap();
        for j in 0..4 {
            assert_eq!(a[4 + 5 * j], -7.);
            for i in 0..4 {
                assert!((a[i + 5 * j] - c[i + 4 * j]).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn invalid_triangle_has_priority_over_transposition() {
        let error = DORMTR(
            b'L',
            b'?',
            b'?',
            0,
            0,
            &[],
            1,
            &[],
            &mut [],
            1,
            &mut [0.],
            1,
        )
        .unwrap_err();
        assert_eq!(error, illegal(b"DORMTR", -2));
    }
}
