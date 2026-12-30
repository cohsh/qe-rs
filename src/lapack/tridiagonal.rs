// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! General tridiagonal multiplication, pivoted factorization and solves.
//! A recorded factorization stores the multipliers and a separate second
//! superdiagonal. GTSV instead updates B immediately and reuses DL.

#![allow(
    clippy::too_many_arguments,
    reason = "Preserve the LAPACK argument lists"
)]

use super::aux_matrix::matrix;
use super::linear::{Field, Outcome, lapack, leading, nonnegative};
use super::{ILAENV, LapackError, storage};
use crate::blas::{Scalar, matrix::LSAME};
use crate::fortran::{Complex32, Complex64};
use crate::precision::Real;

pub(super) fn diagonals<T>(n: usize, dl: &[T], d: &[T], du: &[T]) -> Outcome<()> {
    storage("DL", dl.len(), n.saturating_sub(1))?;
    storage("D", d.len(), n)?;
    storage("DU", du.len(), n.saturating_sub(1))
}

pub(super) fn lagtm<T: Field>(
    _: &[u8],
    TRANS: u8,
    N: i32,
    NRHS: i32,
    ALPHA: T::Kind,
    DL: &[T],
    D: &[T],
    DU: &[T],
    X: &[T],
    LDX: i32,
    BETA: T::Kind,
    B: &mut [T],
    LDB: i32,
) -> Outcome<()> {
    if N <= 0 || NRHS <= 0 {
        return Ok(());
    }
    let n = N as usize;
    let one = T::Kind::ONE;
    let normal = LSAME(TRANS, b'N');
    let adjoint = LSAME(TRANS, b'C');
    let scale = BETA == T::Kind::ZERO || BETA == -one;
    let update =
        (ALPHA == one || ALPHA == -one) && (!T::COMPLEX || normal || adjoint || LSAME(TRANS, b'T'));
    if !scale && !update {
        return Ok(());
    }
    matrix("B", N, NRHS, LDB, B.len())?;
    if scale {
        for column in B.chunks_mut(LDB as usize).take(NRHS as usize) {
            for v in &mut column[..n] {
                *v = if BETA == T::Kind::ZERO {
                    T::default()
                } else {
                    v.negative()
                };
            }
        }
    }
    if !update {
        return Ok(());
    }
    matrix("X", N, NRHS, LDX, X.len())?;
    diagonals(n, DL, D, DU)?;
    let (left, right) = if normal { (DL, DU) } else { (DU, DL) };
    let add = |v: T, a: T, x: T| {
        let product = a.conjugated(adjoint).times(x);
        if ALPHA == one {
            v.plus(product)
        } else {
            v.minus(product)
        }
    };
    for j in 0..NRHS as usize {
        let x = &X[j * LDX as usize..];
        let b = &mut B[j * LDB as usize..];
        // The two boundary rows precede all interior rows.
        for i in std::iter::once(0)
            .chain((n > 1).then_some(n - 1))
            .chain(1..n - 1)
        {
            let mut v = b[i];
            if i > 0 {
                v = add(v, left[i - 1], x[i - 1]);
            }
            v = add(v, D[i], x[i]);
            if i + 1 < n {
                v = add(v, right[i], x[i + 1]);
            }
            b[i] = v;
        }
    }
    Ok(())
}

enum Destination<'a, T> {
    Factors(&'a mut [T], &'a mut [i32]),
    Panel(&'a mut [T], usize, usize),
}

// Apply the lower bidiagonal factor, with a possible adjacent interchange.
pub(super) fn forward<T: Scalar>(b: &mut [T], i: usize, swap: bool, fact: T) {
    if swap {
        let temp = b[i];
        b[i] = b[i + 1];
        b[i + 1] = temp.minus(fact.times(b[i]));
    } else {
        b[i + 1] = b[i + 1].minus(fact.times(b[i]));
    }
}

// The caller selects the pivot and passes the active diagonal without
// padding. GTSV overwrites DL instead of saving a separate DU2.
pub(super) fn pivot<T: Field>(
    i: usize,
    dl: &mut [T],
    d: &mut [T],
    du: &mut [T],
    du2: Option<&mut [T]>,
) -> T {
    let record = du2.is_some();
    let fact = d[i].over(dl[i]);
    d[i] = dl[i];
    let temp = d[i + 1];
    if record {
        dl[i] = fact;
    }
    let saved = du[i];
    if record {
        du[i] = temp;
    }
    d[i + 1] = saved.minus(fact.times(temp));
    if i + 2 < d.len() {
        if let Some(second) = du2 {
            second[i] = du[i + 1];
        } else {
            dl[i] = du[i + 1];
        }
        du[i + 1] = fact.negative().times(du[i + 1]);
    }
    if !record {
        du[i] = temp;
    }
    fact
}

fn eliminate<T: Field>(
    n: usize,
    DL: &mut [T],
    D: &mut [T],
    DU: &mut [T],
    mut output: Destination<'_, T>,
) -> Outcome<i32> {
    diagonals(n, DL, D, DU)?;
    let record = matches!(output, Destination::Factors(..));
    if let Destination::Factors(du2, ipiv) = &mut output {
        storage("DU2", du2.len(), n.saturating_sub(2))?;
        storage("IPIV", ipiv.len(), n)?;
        for (i, p) in ipiv[..n].iter_mut().enumerate() {
            *p = i as i32 + 1;
        }
        du2[..n.saturating_sub(2)].fill(T::default());
    }
    for i in 0..n.saturating_sub(1) {
        // CGTSV and ZGTSV skip a zero subdiagonal before forming MULT.
        if !record && T::COMPLEX && DL[i] == T::default() {
            if D[i] == T::default() {
                return Ok(i as i32 + 1);
            }
            continue;
        }
        let no_swap = D[i].abs1() >= DL[i].abs1();
        let fact;
        if no_swap {
            if D[i] == T::default() {
                if record {
                    continue;
                }
                return Ok(i as i32 + 1);
            }
            fact = DL[i].over(D[i]);
            if record {
                DL[i] = fact;
            }
            D[i + 1] = D[i + 1].minus(fact.times(DU[i]));
        } else if let Destination::Factors(du2, ipiv) = &mut output {
            fact = pivot(i, DL, &mut D[..n], DU, Some(du2));
            ipiv[i] = i as i32 + 2;
        } else {
            fact = pivot(i, DL, &mut D[..n], DU, None);
        }
        if let Destination::Panel(b, ld, count) = &mut output {
            for column in b.chunks_mut(*ld).take(*count) {
                forward(column, i, !no_swap, fact);
            }
            if no_swap && i + 2 < n {
                DL[i] = T::default();
            }
        }
    }
    if record {
        if let Some(i) = D[..n].iter().position(|&v| v.abs1() == T::Kind::ZERO) {
            return Ok(i as i32 + 1);
        }
    } else if n > 0 && D[n - 1] == T::default() {
        return Ok(n as i32);
    }
    Ok(0)
}

pub(super) fn gttrf<T: Field>(
    name: &[u8],
    N: i32,
    DL: &mut [T],
    D: &mut [T],
    DU: &mut [T],
    DU2: &mut [T],
    IPIV: &mut [i32],
) -> Outcome<i32> {
    let n = nonnegative(name, N, 1)?;
    eliminate(n, DL, D, DU, Destination::Factors(DU2, IPIV))
}

fn substitute<T: Scalar>(itrans: i32, n: usize, d: &[T], du: &[T], du2: &[T], b: &mut [T]) {
    substitute_with(itrans, n, d, du, du2, b, Scalar::over);
}

// The diagonal solve has one or two preceding terms, depending on position.
// The operands of each subtraction remain in source order.
pub(super) fn substitute_with<T: Scalar>(
    itrans: i32,
    n: usize,
    d: &[T],
    du: &[T],
    du2: &[T],
    b: &mut [T],
    mut divide: impl FnMut(T, T) -> T,
) {
    let transpose = itrans != 0;
    let coefficient = |v: T| v.conjugated(itrans != 0 && itrans != 1);
    for k in 0..n {
        let i = if transpose { k } else { n - k - 1 };
        let mut v = b[i];
        if k > 0 {
            let j = if transpose { i - 1 } else { i + 1 };
            v = v.minus(coefficient(du[i.min(j)]).times(b[j]));
        }
        if k > 1 {
            let j = if transpose { i - 2 } else { i + 2 };
            v = v.minus(coefficient(du2[i.min(j)]).times(b[j]));
        }
        b[i] = divide(v, coefficient(d[i]));
    }
}

fn gtsv<T: Field>(
    name: &[u8],
    N: i32,
    NRHS: i32,
    DL: &mut [T],
    D: &mut [T],
    DU: &mut [T],
    B: &mut [T],
    LDB: i32,
) -> Outcome<i32> {
    let n = nonnegative(name, N, 1)?;
    let nrhs = nonnegative(name, NRHS, 2)?;
    let ld = leading(name, LDB, N, 7)?;
    if n == 0 {
        return Ok(0);
    }
    matrix("B", N, NRHS, LDB, B.len())?;
    let info = eliminate(n, DL, D, DU, Destination::Panel(B, ld, nrhs))?;
    if info != 0 {
        return Ok(info);
    }
    // SGTSV/DGTSV enter the J=1 backsolve for NRHS<=2, even for zero
    // right-hand sides. Their complex counterparts use a counted loop.
    let count = if T::COMPLEX { nrhs } else { nrhs.max(1) };
    if nrhs == 0 && count > 0 {
        storage("B", B.len(), n)?;
    }
    for column in B.chunks_mut(ld).take(count) {
        substitute(0, n, D, DU, DL, column);
    }
    Ok(0)
}

fn gtts2<T: Scalar>(
    _: &[u8],
    ITRANS: i32,
    N: i32,
    NRHS: i32,
    DL: &[T],
    D: &[T],
    DU: &[T],
    DU2: &[T],
    IPIV: &[i32],
    B: &mut [T],
    LDB: i32,
) -> Outcome<()> {
    if N <= 0 || NRHS <= 0 {
        return Ok(());
    }
    let n = N as usize;
    diagonals(n, DL, D, DU)?;
    storage("DU2", DU2.len(), n.saturating_sub(2))?;
    storage("IPIV", IPIV.len(), n - 1)?;
    matrix("B", N, NRHS, LDB, B.len())?;
    let single = !T::COMPLEX && NRHS == 1;
    for b in B.chunks_mut(LDB as usize).take(NRHS as usize) {
        if ITRANS == 0 {
            for i in 0..n - 1 {
                let swap = IPIV[i] != i as i32 + 1;
                if single {
                    let ip = i + usize::from(swap);
                    if IPIV[i] != ip as i32 + 1 {
                        return Err(LapackError::InvalidArgument("IPIV"));
                    }
                    let temp = b[i + usize::from(!swap)].minus(DL[i].times(b[ip]));
                    b[i] = b[ip];
                    b[i + 1] = temp;
                } else {
                    forward(b, i, swap, DL[i]);
                }
            }
        }
        substitute(ITRANS, n, D, DU, DU2, b);
        if ITRANS != 0 {
            for i in (0..n - 1).rev() {
                let swap = IPIV[i] != i as i32 + 1;
                let temp = b[i + 1];
                let value = b[i].minus(DL[i].conjugated(ITRANS != 1).times(temp));
                if single {
                    let ip = i + usize::from(swap);
                    if IPIV[i] != ip as i32 + 1 {
                        return Err(LapackError::InvalidArgument("IPIV"));
                    }
                    b[i] = b[ip];
                    b[ip] = value;
                } else if swap {
                    b[i + 1] = value;
                    b[i] = temp;
                } else {
                    b[i] = value;
                }
            }
        }
    }
    Ok(())
}

pub(super) fn gttrs<T: Field>(
    name: &[u8],
    TRANS: u8,
    N: i32,
    NRHS: i32,
    DL: &[T],
    D: &[T],
    DU: &[T],
    DU2: &[T],
    IPIV: &[i32],
    B: &mut [T],
    LDB: i32,
) -> Outcome<i32> {
    let itrans = match super::linear::operation(name, TRANS, 1)? {
        b'N' => 0,
        b'C' if T::COMPLEX => 2,
        _ => 1,
    };
    nonnegative(name, N, 2)?;
    let nrhs = nonnegative(name, NRHS, 3)?;
    let ld = leading(name, LDB, N, 10)?;
    if N == 0 || nrhs == 0 {
        return Ok(0);
    }
    let nb = if nrhs == 1 {
        1
    } else {
        ILAENV(1, name, &[TRANS], N, NRHS, -1, -1)?.max(1) as usize
    };
    matrix("B", N, NRHS, LDB, B.len())?;
    for j in (0..nrhs).step_by(nb) {
        let jb = nb.min(nrhs - j);
        gtts2(
            name,
            itrans,
            N,
            jb as i32,
            DL,
            D,
            DU,
            DU2,
            IPIV,
            &mut B[j * ld..],
            LDB,
        )?;
    }
    Ok(0)
}

lapack! {
    pub fn SGTTRF(N, DL:out, D:out, DU:out, DU2:out, IPIV:pivots) { "sgttrf.f", f32, i32, gttrf }
    pub fn DGTTRF(N, DL:out, D:out, DU:out, DU2:out, IPIV:pivots) { "dgttrf.f", f64, i32, gttrf }
    pub fn CGTTRF(N, DL:out, D:out, DU:out, DU2:out, IPIV:pivots) { "cgttrf.f", Complex32, i32, gttrf }
    pub fn ZGTTRF(N, DL:out, D:out, DU:out, DU2:out, IPIV:pivots) { "zgttrf.f", Complex64, i32, gttrf }
    pub fn SGTTRS(TRANS, N, NRHS, DL:read, D:read, DU:read, DU2:read, IPIV:indices, B:out, LDB) { "sgttrs.f", f32, i32, gttrs }
    pub fn DGTTRS(TRANS, N, NRHS, DL:read, D:read, DU:read, DU2:read, IPIV:indices, B:out, LDB) { "dgttrs.f", f64, i32, gttrs }
    pub fn CGTTRS(TRANS, N, NRHS, DL:read, D:read, DU:read, DU2:read, IPIV:indices, B:out, LDB) { "cgttrs.f", Complex32, i32, gttrs }
    pub fn ZGTTRS(TRANS, N, NRHS, DL:read, D:read, DU:read, DU2:read, IPIV:indices, B:out, LDB) { "zgttrs.f", Complex64, i32, gttrs }
    pub fn SGTTS2(ITRANS, N, NRHS, DL:read, D:read, DU:read, DU2:read, IPIV:indices, B:out, LDB) { "sgtts2.f", f32, (), gtts2 }
    pub fn DGTTS2(ITRANS, N, NRHS, DL:read, D:read, DU:read, DU2:read, IPIV:indices, B:out, LDB) { "dgtts2.f", f64, (), gtts2 }
    pub fn CGTTS2(ITRANS, N, NRHS, DL:read, D:read, DU:read, DU2:read, IPIV:indices, B:out, LDB) { "cgtts2.f", Complex32, (), gtts2 }
    pub fn ZGTTS2(ITRANS, N, NRHS, DL:read, D:read, DU:read, DU2:read, IPIV:indices, B:out, LDB) { "zgtts2.f", Complex64, (), gtts2 }
    pub fn SGTSV(N, NRHS, DL:out, D:out, DU:out, B:out, LDB) { "sgtsv.f", f32, i32, gtsv }
    pub fn DGTSV(N, NRHS, DL:out, D:out, DU:out, B:out, LDB) { "dgtsv.f", f64, i32, gtsv }
    pub fn CGTSV(N, NRHS, DL:out, D:out, DU:out, B:out, LDB) { "cgtsv.f", Complex32, i32, gtsv }
    pub fn ZGTSV(N, NRHS, DL:out, D:out, DU:out, B:out, LDB) { "zgtsv.f", Complex64, i32, gtsv }
    pub fn SLAGTM(TRANS, N, NRHS, ALPHA:real, DL:read, D:read, DU:read, X, LDX, BETA:real, B:out, LDB) { "slagtm.f", f32, (), lagtm }
    pub fn DLAGTM(TRANS, N, NRHS, ALPHA:real, DL:read, D:read, DU:read, X, LDX, BETA:real, B:out, LDB) { "dlagtm.f", f64, (), lagtm }
    pub fn CLAGTM(TRANS, N, NRHS, ALPHA:real, DL:read, D:read, DU:read, X, LDX, BETA:real, B:out, LDB) { "clagtm.f", Complex32, (), lagtm }
    pub fn ZLAGTM(TRANS, N, NRHS, ALPHA:real, DL:read, D:read, DU:read, X, LDX, BETA:real, B:out, LDB) { "zlagtm.f", Complex64, (), lagtm }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pivot_records_the_second_superdiagonal() {
        let (mut dl, mut d, mut du) = ([4., 0.], [1., 3., 6.], [2., 5.]);
        let (mut du2, mut ipiv) = ([0.], [0; 3]);
        assert_eq!(
            DGTTRF(3, &mut dl, &mut d, &mut du, &mut du2, &mut ipiv),
            Ok(0)
        );
        assert_eq!(du2, [5.]);
        assert_eq!(ipiv, [2, 2, 3]);
        assert_eq!(du, [3., -1.25]);
    }

    #[test]
    fn direct_solve_stops_before_back_substitution_on_a_singular_pivot() {
        let mut b = [3., 4.];
        assert_eq!(
            SGTSV(2, 1, &mut [1.], &mut [2., 1.], &mut [2.], &mut b, 2),
            Ok(2)
        );
        assert_eq!(b, [3., 2.5]);
    }
}
