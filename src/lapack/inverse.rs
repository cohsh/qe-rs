// LAPACK TRTI2, TRTRI, GETRI, LAUU2, LAUUM and POTRI at
// 12d825396fcef1e0a1b27be9f119f9e554621e55, version 3.7.0.
// Additional Rust translations, 2026-12-30.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation; 2000-2017 University of California Berkeley; 2006-2017
// University of Colorado Denver. See licenses/lapack-LICENSE.

//! In-place triangular and LU-factor inverse kernels. Source argument checks,
//! WORK(1) updates, traversal and partial mutations are retained. Safe storage
//! and default-INTEGER overflow errors are separate from original INFO/STOP.
//! Unit diagonals and the opposite triangle are not read or changed.
#![allow(clippy::too_many_arguments, reason = "Retain LAPACK argument order")]

use super::{
    ILAENV, LapackError,
    aux_matrix::Region,
    cholesky::Layout,
    factor_ops::{inverse_columns, triangular_arguments},
    illegal,
    linear::{Outcome, Triangle, lapack, leading, nonnegative, upper},
    reflector::Householder,
    storage,
    triangle_solve::adjoint,
};
use crate::fortran::{Complex32, Complex64};
use crate::precision::Real;

fn block_size(name: &[u8], mut routine: [u8; 6], opts: &[u8], n: i32) -> Outcome<usize> {
    routine[0] = name[0];
    Ok(ILAENV(1, &routine, opts, n, -1, -1, -1)?.max(1) as usize)
}

fn triangular<T: Householder>(
    name: &[u8],
    blocked: bool,
    UPLO: u8,
    DIAG: u8,
    N: i32,
    A: &mut [T],
    LDA: i32,
) -> Outcome<i32> {
    let (upper, nounit, n) = triangular_arguments(name, UPLO, DIAG, N)?;
    let ld = leading(name, LDA, N, 5)?;
    if n == 0 || (!nounit && n == 1) {
        return Ok(0);
    }
    let form = Triangle::Dense(LDA);
    if blocked
        && nounit
        && let Some(info) = form.singular(upper, N, A)?
    {
        return Ok(info);
    }
    let nb = if blocked {
        block_size(name, *b"DTRTRI", &[UPLO, DIAG], N)?
    } else {
        1
    };
    if nb <= 1 || nb >= n {
        return inverse_columns(form, upper, n, nounit, A);
    }
    form.extent(N, A.len())?;
    let copy = Layout { upper: true, ld };
    let steps = n.div_ceil(nb);
    for step in 0..steps {
        let j = if upper { step } else { steps - 1 - step } * nb;
        let jb = nb.min(n - j);
        let below = j + jb;
        let diagonal = j * (ld + 1);
        let (first, rows) = if upper { (0, j) } else { (below, n - below) };
        if rows > 0 {
            let offset = first + j * ld;
            let mut panel = copy.panel(&A[offset..], rows, jb, Region::Full)?;
            let m = rows as i32;
            (T::TRMM)(
                b'L',
                UPLO,
                b'N',
                DIAG,
                m,
                jb as i32,
                T::one(),
                &A[first * (ld + 1)..],
                LDA,
                &mut panel,
                m,
            )?;
            (T::TRSM)(
                b'R',
                UPLO,
                b'N',
                DIAG,
                m,
                jb as i32,
                T::one().negative(),
                &A[diagonal..],
                LDA,
                &mut panel,
                m,
            )?;
            copy.install(&mut A[offset..], rows, jb, Region::Full, &panel)?;
        }
        inverse_columns(form, upper, jb, nounit, &mut A[diagonal..])?;
    }
    Ok(0)
}

// Form U*U^H or L^H*L. Only the final row or column uses a single
// scaling call. Earlier iterations form the diagonal before GEMV.
fn unblocked<T: Householder>(layout: Layout, n: usize, a: &mut [T]) -> Outcome<()> {
    let ld = layout.ld as i32;
    for i in 0..n {
        let diag = layout.index(i, i);
        let aii = a[diag].real();
        let rest = n - i - 1;
        let head = layout.index(0, i);
        if rest == 0 {
            let mut y = layout.panel(&a[head..], i + 1, 1, Region::Full)?;
            T::scale(&mut y, aii)?;
            layout.install(&mut a[head..], i + 1, 1, Region::Full, &y)?;
        } else {
            let mut x = layout.panel(&a[layout.index(i, i + 1)..], 1, rest, Region::Full)?;
            // Real LAUU2 starts DOT at the diagonal. Complex LAUU2 adds the
            // squared real diagonal after DOTC on the remaining entries.
            a[diag] = if T::COMPLEX {
                T::from_real(aii * aii + T::square_norm(&x)?)
            } else {
                let inc = if layout.upper { ld } else { 1 };
                T::dot_stride((rest + 1) as i32, &a[diag..], inc, &a[diag..], inc)?
            };
            if i > 0 {
                let mut y = layout.panel(&a[head..], i, 1, Region::Full)?;
                let (rows, cols) = layout.axes(i, rest);
                T::conjugate(if layout.upper { &mut x } else { &mut y })?;
                (T::GEMV)(
                    if layout.upper { b'N' } else { adjoint::<T>() },
                    rows as i32,
                    cols as i32,
                    T::one(),
                    &a[layout.index(0, i + 1)..],
                    ld,
                    &x,
                    1,
                    T::from_real(aii),
                    &mut y,
                    1,
                )?;
                T::conjugate(if layout.upper { &mut x } else { &mut y })?;
                layout.install(&mut a[head..], i, 1, Region::Full, &y)?;
            }
        }
    }
    Ok(())
}

fn blocked_product<T: Householder>(
    layout: Layout,
    n: usize,
    nb: usize,
    a: &mut [T],
) -> Outcome<()> {
    if nb <= 1 || nb >= n {
        return unblocked(layout, n, a);
    }
    let ld = layout.ld as i32;
    let uplo = layout.uplo();
    let trans = adjoint::<T>();
    for i in (0..n).step_by(nb) {
        let ib = nb.min(n - i);
        let next = i + ib;
        let diagonal = layout.index(i, i);
        let offset = layout.index(0, i);
        let mut panel = layout.panel(&a[offset..], i, ib, Region::Full)?;
        let (rows, cols) = layout.axes(i, ib);
        let lda = rows.max(1) as i32;
        if i > 0 {
            (T::TRMM)(
                if layout.upper { b'R' } else { b'L' },
                uplo,
                trans,
                b'N',
                rows as i32,
                cols as i32,
                T::one(),
                &a[diagonal..],
                ld,
                &mut panel,
                lda,
            )?;
        }
        unblocked(layout, ib, &mut a[diagonal..])?;
        if next < n {
            let rest = n - next;
            let first = layout.index(0, next);
            let second = layout.index(i, next);
            let (left, right) = layout.axes(first, second);
            let (ta, tb) = if layout.upper {
                (b'N', trans)
            } else {
                (trans, b'N')
            };
            if i > 0 {
                (T::GEMM)(
                    ta,
                    tb,
                    rows as i32,
                    cols as i32,
                    rest as i32,
                    T::one(),
                    &a[left..],
                    ld,
                    &a[right..],
                    ld,
                    T::one(),
                    &mut panel,
                    lda,
                )?;
            }
            let tail = layout.panel(&a[second..], ib, rest, Region::Full)?;
            T::rank_k(
                T::Kind::ONE,
                (uplo, ta),
                (ib as i32, rest as i32),
                &tail,
                layout.axes(ib, rest).0 as i32,
                &mut a[diagonal..],
                ld,
            )?;
        }
        layout.install(&mut a[offset..], i, ib, Region::Full, &panel)?;
    }
    Ok(())
}

enum Product {
    LevelTwo,
    Blocked,
    Inverse,
}
fn product<T: Householder>(
    name: &[u8],
    mode: Product,
    UPLO: u8,
    N: i32,
    A: &mut [T],
    LDA: i32,
) -> Outcome<i32> {
    let upper = upper(name, UPLO, 1)?;
    let n = nonnegative(name, N, 2)?;
    let ld = leading(name, LDA, N, 4)?;
    if n == 0 {
        return Ok(0);
    }
    Triangle::Dense(LDA).extent(N, A.len())?;
    if matches!(mode, Product::Inverse) {
        let info = triangular(name, true, UPLO, b'N', N, A, LDA)?;
        if info != 0 {
            return Ok(info);
        }
    }
    let nb = if matches!(mode, Product::LevelTwo) {
        1
    } else {
        block_size(name, *b"DLAUUM", &[UPLO], N)?
    };
    blocked_product(Layout { upper, ld }, n, nb, A)?;
    Ok(0)
}

// GETRI writes the workspace query before validating its arguments.
// The final pivot is never accessed.
fn getri<T: Householder>(
    name: &[u8],
    N: i32,
    A: &mut [T],
    LDA: i32,
    IPIV: &[i32],
    WORK: &mut [T],
    LWORK: i32,
) -> Outcome<i32> {
    let mut nb = ILAENV(1, name, b" ", N, -1, -1, -1)?;
    let optimal = N.checked_mul(nb).ok_or(LapackError::IntegerOverflow)?;
    storage("work", WORK.len(), 1)?;
    WORK[0] = T::from_real(T::Kind::from_f64(optimal as f64));
    let n = nonnegative(name, N, 1)?;
    let ld = leading(name, LDA, N, 3)?;
    if LWORK < N.max(1) && LWORK != -1 {
        return Err(illegal(name, -6));
    }
    if LWORK == -1 || n == 0 {
        return Ok(0);
    }
    let info = triangular(name, true, b'U', b'N', N, A, LDA)?;
    if info != 0 {
        return Ok(info);
    }
    let mut minimum = 2;
    let mut iws = N;
    if nb > 1 && nb < N {
        iws = optimal.max(1);
        if LWORK < iws {
            nb = LWORK / N;
            minimum = ILAENV(2, name, b" ", N, -1, -1, -1)?.max(2);
        }
    }
    let blocked = nb >= minimum && nb < N;
    let step = if blocked { nb as usize } else { 1 };
    for j in (0..n).step_by(step).rev() {
        let jb = step.min(n - j);
        let below = j + jb;
        for jj in j..below {
            for i in jj + 1..n {
                let index = (jj - j) * n + i;
                if index >= i32::MAX as usize {
                    return Err(LapackError::IntegerOverflow);
                }
                storage("work", WORK.len(), index + 1)?;
                WORK[index] = A[i + jj * ld];
                A[i + jj * ld] = T::default();
            }
        }
        if below < n {
            let (head, tail) = A.split_at_mut(below * ld);
            let output = &mut head[j * ld..];
            if blocked {
                T::gemm(
                    b'N',
                    b'N',
                    N,
                    jb as i32,
                    (n - below) as i32,
                    tail,
                    LDA,
                    &WORK[below..],
                    N,
                    output,
                    LDA,
                )?;
            } else {
                T::gemv(
                    b'N',
                    N,
                    (n - below) as i32,
                    tail,
                    LDA,
                    &WORK[below..],
                    output,
                )?;
            }
        }
        if blocked {
            storage("work", WORK.len(), j)?;
            T::trsm(
                b'R',
                b'L',
                b'N',
                b'U',
                N,
                jb as i32,
                &WORK[j..],
                N,
                &mut A[j * ld..],
                LDA,
            )?;
        }
    }
    for j in (0..n - 1).rev() {
        storage("ipiv", IPIV.len(), j + 1)?;
        let jp = IPIV[j].checked_sub(1).ok_or(LapackError::IntegerOverflow)?;
        if jp < 0 || jp as usize >= n {
            return Err(LapackError::InvalidArgument("IPIV"));
        }
        let jp = jp as usize;
        if j != jp {
            super::indefinite::swap_rows(A, j * ld, jp * ld, n, 1);
        }
    }
    WORK[0] = T::from_real(T::Kind::from_f64(iws as f64));
    Ok(0)
}

lapack! {
    pub fn STRTI2(UPLO, DIAG, N, A:out, LDA) { "strti2.f", f32, i32, triangular(false) }
    pub fn DTRTI2(UPLO, DIAG, N, A:out, LDA) { "dtrti2.f", f64, i32, triangular(false) }
    pub fn CTRTI2(UPLO, DIAG, N, A:out, LDA) { "ctrti2.f", Complex32, i32, triangular(false) }
    pub fn ZTRTI2(UPLO, DIAG, N, A:out, LDA) { "ztrti2.f", Complex64, i32, triangular(false) }
    pub fn STRTRI(UPLO, DIAG, N, A:out, LDA) { "strtri.f", f32, i32, triangular(true) }
    pub fn DTRTRI(UPLO, DIAG, N, A:out, LDA) { "dtrtri.f", f64, i32, triangular(true) }
    pub fn CTRTRI(UPLO, DIAG, N, A:out, LDA) { "ctrtri.f", Complex32, i32, triangular(true) }
    pub fn ZTRTRI(UPLO, DIAG, N, A:out, LDA) { "ztrtri.f", Complex64, i32, triangular(true) }
    pub fn SGETRI(N, A:out, LDA, IPIV:indices, WORK:out, LWORK) { "sgetri.f", f32, i32, getri }
    pub fn DGETRI(N, A:out, LDA, IPIV:indices, WORK:out, LWORK) { "dgetri.f", f64, i32, getri }
    pub fn CGETRI(N, A:out, LDA, IPIV:indices, WORK:out, LWORK) { "cgetri.f", Complex32, i32, getri }
    pub fn ZGETRI(N, A:out, LDA, IPIV:indices, WORK:out, LWORK) { "zgetri.f", Complex64, i32, getri }
    pub fn SLAUU2(UPLO, N, A:out, LDA) { "slauu2.f", f32, i32, product(Product::LevelTwo) }
    pub fn DLAUU2(UPLO, N, A:out, LDA) { "dlauu2.f", f64, i32, product(Product::LevelTwo) }
    pub fn CLAUU2(UPLO, N, A:out, LDA) { "clauu2.f", Complex32, i32, product(Product::LevelTwo) }
    pub fn ZLAUU2(UPLO, N, A:out, LDA) { "zlauu2.f", Complex64, i32, product(Product::LevelTwo) }
    pub fn SLAUUM(UPLO, N, A:out, LDA) { "slauum.f", f32, i32, product(Product::Blocked) }
    pub fn DLAUUM(UPLO, N, A:out, LDA) { "dlauum.f", f64, i32, product(Product::Blocked) }
    pub fn CLAUUM(UPLO, N, A:out, LDA) { "clauum.f", Complex32, i32, product(Product::Blocked) }
    pub fn ZLAUUM(UPLO, N, A:out, LDA) { "zlauum.f", Complex64, i32, product(Product::Blocked) }
    pub fn SPOTRI(UPLO, N, A:out, LDA) { "spotri.f", f32, i32, product(Product::Inverse) }
    pub fn DPOTRI(UPLO, N, A:out, LDA) { "dpotri.f", f64, i32, product(Product::Inverse) }
    pub fn CPOTRI(UPLO, N, A:out, LDA) { "cpotri.f", Complex32, i32, product(Product::Inverse) }
    pub fn ZPOTRI(UPLO, N, A:out, LDA) { "zpotri.f", Complex64, i32, product(Product::Inverse) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn diagonal_rounding_depends_on_the_native_dot_range() {
        let mut real = [4096., 0., 0., 1., 2., 0., 1., 0., 3.];
        let mut complex = real.map(Complex32::from_real);
        SLAUU2(b'U', 3, &mut real, 3).unwrap();
        CLAUU2(b'U', 3, &mut complex, 3).unwrap();
        assert_eq!(real[0], 16_777_216.);
        assert_eq!(complex[0].re, 16_777_218.);
    }

    #[test]
    fn triangular_product_keeps_the_lower_guard() {
        let mut a = [2., -19., 1., 3.];
        assert_eq!(SLAUUM(b'U', 2, &mut a, 2), Ok(0));
        assert_eq!(a, [5., -19., 3., 9.]);
    }
}
