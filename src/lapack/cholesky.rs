// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Dense recursive and blocked Cholesky, band Cholesky and direct solves.
//! The lower-storage path reverses the two block axes. Only rectangular
//! panels whose source and destination views can overlap require a copy.

#![allow(
    clippy::too_many_arguments,
    reason = "Retain LAPACK and BLAS argument order"
)]

use super::aux_matrix::{Region, copy_matrix};
use super::linear::{Outcome, Triangle, lapack, leading, nonnegative, upper, width};
use super::triangle_solve::{Factor, adjoint, solve, system};
use super::{ILAENV, LapackError};
use crate::fortran::{Complex32, Complex64, workspace};
use crate::precision::Real;

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub(super) upper: bool,
    pub(super) ld: usize,
}

impl Layout {
    pub(super) fn uplo(self) -> u8 {
        if self.upper { b'U' } else { b'L' }
    }
    pub(super) fn axes(self, a: usize, b: usize) -> (usize, usize) {
        if self.upper { (a, b) } else { (b, a) }
    }
    pub(super) fn index(self, i: usize, j: usize) -> usize {
        let (row, column) = self.axes(i, j);
        row + column * self.ld
    }

    pub(super) fn panel<T: Factor>(
        self,
        a: &[T],
        m: usize,
        n: usize,
        region: Region,
    ) -> Outcome<Vec<T>> {
        let (rows, cols) = self.axes(m, n);
        let mut data = workspace(rows * cols, LapackError::AllocationFailure)?;
        copy_matrix(
            region,
            rows as i32,
            cols as i32,
            a,
            self.ld as i32,
            &mut data,
            rows as i32,
            Some,
        )?;
        Ok(data)
    }

    pub(super) fn install<T: Factor>(
        self,
        a: &mut [T],
        m: usize,
        n: usize,
        region: Region,
        data: &[T],
    ) -> Outcome<()> {
        let (rows, cols) = self.axes(m, n);
        copy_matrix(
            region,
            rows as i32,
            cols as i32,
            data,
            rows as i32,
            a,
            self.ld as i32,
            Some,
        )?;
        Ok(())
    }

    fn solve_panel<T: Factor>(
        self,
        diagonal: &[T],
        m: usize,
        n: usize,
        panel: &mut [T],
    ) -> Outcome<()> {
        let (rows, cols) = self.axes(m, n);
        T::trsm(
            if self.upper { b'L' } else { b'R' },
            self.uplo(),
            adjoint::<T>(),
            b'N',
            rows as i32,
            cols as i32,
            diagonal,
            self.ld as i32,
            panel,
            rows as i32,
        )
    }

    fn update<T: Factor>(self, n: usize, k: usize, panel: &[T], a: &mut [T]) -> Outcome<()> {
        let trans = if self.upper { adjoint::<T>() } else { b'N' };
        T::rank_k(
            -T::Kind::ONE,
            (self.uplo(), trans),
            (n as i32, k as i32),
            panel,
            self.axes(k, n).0.max(1) as i32,
            a,
            self.ld as i32,
        )
    }

    fn cross<T: Factor>(
        self,
        m: usize,
        n: usize,
        k: usize,
        x: &[T],
        y: &[T],
        c: &mut [T],
    ) -> Outcome<()> {
        let (a, b) = if self.upper { (x, y) } else { (y, x) };
        let (rows, cols) = self.axes(m, n);
        let (ta, tb) = if self.upper {
            (adjoint::<T>(), b'N')
        } else {
            (b'N', adjoint::<T>())
        };
        T::gemm(
            ta,
            tb,
            rows as i32,
            cols as i32,
            k as i32,
            a,
            self.axes(k, rows).0.max(1) as i32,
            b,
            self.axes(k, cols).0.max(1) as i32,
            c,
            self.ld as i32,
        )
    }

    // The same TRSM step serves recursive POTRF2 and the near band block.
    fn factor_panel<T: Factor>(self, a: &mut [T], m: usize, n: usize) -> Outcome<Vec<T>> {
        let p = self.index(0, m);
        let mut x = self.panel(&a[p..], m, n, Region::Full)?;
        self.solve_panel(a, m, n, &mut x)?;
        self.install(&mut a[p..], m, n, Region::Full, &x)?;
        Ok(x)
    }
    fn solve_update<T: Factor>(self, a: &mut [T], m: usize, n: usize) -> Outcome<Vec<T>> {
        let x = self.factor_panel(a, m, n)?;
        self.update(n, m, &x, &mut a[self.index(m, m)..])?;
        Ok(x)
    }
}

fn recursive<T: Factor>(layout: Layout, n: usize, a: &mut [T]) -> Outcome<i32> {
    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        let ajj = a[0].real();
        if ajj <= T::Kind::ZERO || ajj.is_nan() {
            return Ok(1);
        }
        a[0] = T::from_real(ajj.sqrt());
        return Ok(0);
    }
    let n1 = n / 2;
    let n2 = n - n1;
    let info = recursive(layout, n1, a)?;
    if info != 0 {
        return Ok(info);
    }
    layout.solve_update(a, n1, n2)?;
    let info = recursive(layout, n2, &mut a[layout.index(n1, n1)..])?;
    Ok(if info == 0 { 0 } else { info + n1 as i32 })
}

fn unblocked<T: Factor>(layout: Layout, n: usize, a: &mut [T]) -> Outcome<i32> {
    for j in 0..n {
        let mut x = layout.panel(&a[layout.index(0, j)..], j, 1, Region::Full)?;
        let diagonal = layout.index(j, j);
        let ajj = a[diagonal].real() - T::square_norm(&x)?;
        if ajj <= T::Kind::ZERO || ajj.is_nan() {
            a[diagonal] = T::from_real(ajj);
            return Ok(j as i32 + 1);
        }
        let ajj = ajj.sqrt();
        a[diagonal] = T::from_real(ajj);
        let rest = n - j - 1;
        if rest > 0 {
            let start = layout.index(j, j + 1);
            let mut y = layout.panel(&a[start..], 1, rest, Region::Full)?;
            T::conjugate(&mut x)?;
            let (m, k) = layout.axes(j, rest);
            T::gemv(
                if layout.upper { b'T' } else { b'N' },
                m as i32,
                k as i32,
                &a[layout.index(0, j + 1)..],
                layout.ld as i32,
                &x,
                &mut y,
            )?;
            T::conjugate(&mut x)?;
            T::scale(&mut y, T::Kind::ONE / ajj)?;
            layout.install(&mut a[start..], 1, rest, Region::Full, &y)?;
        }
    }
    Ok(0)
}

fn dense_blocks<T: Factor>(layout: Layout, n: usize, nb: usize, a: &mut [T]) -> Outcome<i32> {
    if nb <= 1 || nb >= n {
        return recursive(layout, n, a);
    }
    for j in (0..n).step_by(nb) {
        let jb = nb.min(n - j);
        let origin = layout.index(j, j);
        let x = layout.panel(&a[layout.index(0, j)..], j, jb, Region::Full)?;
        layout.update(jb, j, &x, &mut a[origin..])?;
        let info = recursive(layout, jb, &mut a[origin..])?;
        if info != 0 {
            return Ok(info + j as i32);
        }
        let rest = n - j - jb;
        if rest > 0 {
            let y = layout.panel(&a[layout.index(0, j + jb)..], j, rest, Region::Full)?;
            let offset = layout.index(j, j + jb);
            layout.cross(jb, rest, j, &x, &y, &mut a[offset..])?;
            layout.factor_panel(&mut a[origin..], jb, rest)?;
        }
    }
    Ok(0)
}

fn band_steps<T: Factor>(layout: Layout, n: usize, kd: usize, a: &mut [T]) -> Outcome<i32> {
    for j in 0..n {
        let p = layout.index(j, j);
        let ajj = a[p].real();
        if ajj <= T::Kind::ZERO {
            a[p] = T::from_real(ajj);
            return Ok(j as i32 + 1);
        }
        let ajj = ajj.sqrt();
        a[p] = T::from_real(ajj);
        let kn = kd.min(n - j - 1);
        if kn > 0 {
            let start = layout.index(j, j + 1);
            let mut x = layout.panel(&a[start..], 1, kn, Region::Full)?;
            T::scale(&mut x, T::Kind::ONE / ajj)?;
            if layout.upper {
                T::conjugate(&mut x)?;
            }
            T::rank_one(
                layout.uplo(),
                -T::Kind::ONE,
                &x,
                &mut a[layout.index(j + 1, j + 1)..],
                layout.ld as i32,
            )?;
            if layout.upper {
                T::conjugate(&mut x)?;
            }
            layout.install(&mut a[start..], 1, kn, Region::Full, &x)?;
        }
    }
    Ok(0)
}

fn band_blocks<T: Factor>(
    layout: Layout,
    n: usize,
    kd: usize,
    nb: usize,
    a: &mut [T],
) -> Outcome<i32> {
    if nb <= 1 || nb > kd {
        return band_steps(layout, n, kd, a);
    }
    // The far corner is triangular in WORK, with zeros outside the band.
    let part = if layout.upper {
        Region::Lower
    } else {
        Region::Upper
    };
    for i in (0..n).step_by(nb) {
        let ib = nb.min(n - i);
        let a = &mut a[layout.index(i, i)..];
        let info = unblocked(layout, ib, a)?;
        if info != 0 {
            return Ok(info + i as i32);
        }
        let i2 = (kd - ib).min(n - i - ib);
        let i3 = ib.min((n - i).saturating_sub(kd));
        let x = if i2 > 0 {
            layout.solve_update(a, ib, i2)?
        } else {
            Vec::new()
        };
        if i3 > 0 {
            let offset = layout.index(0, kd);
            let mut work = layout.panel(&a[offset..], ib, i3, part)?;
            layout.solve_panel(a, ib, i3, &mut work)?;
            if i2 > 0 {
                layout.cross(i2, i3, ib, &x, &work, &mut a[layout.index(ib, kd)..])?;
            }
            layout.update(i3, ib, &work, &mut a[layout.index(kd, kd)..])?;
            layout.install(&mut a[offset..], ib, i3, part, &work)?;
        }
    }
    Ok(0)
}

#[derive(Clone, Copy)]
enum Algorithm {
    Unblocked,
    Recursive,
    Blocked,
}

fn cholesky<T: Factor>(
    name: &[u8],
    algorithm: Algorithm,
    UPLO: u8,
    N: i32,
    KD: Option<i32>,
    A: &mut [T],
    LDA: i32,
) -> Outcome<i32> {
    let upper = upper(name, UPLO, 1)?;
    let n = nonnegative(name, N, 2)?;
    let mut routine = *b"DPOTRF";
    routine[0] = name[0];
    if let Some(k) = KD {
        let kd = nonnegative(name, k, 3)?;
        leading(name, LDA, width(k)?, 5)?;
        Triangle::Band(k, LDA).extent(N, A.len())?;
        if n == 0 {
            return Ok(0);
        }
        routine[2] = b'B';
        let nb = if matches!(algorithm, Algorithm::Blocked) {
            ILAENV(1, &routine, &[UPLO], N, k, -1, -1)?.clamp(1, 32) as usize
        } else {
            1
        };
        // Removing one row of skew from the band leading dimension gives
        // the dense coordinate stride. With KD=0 the diagonal alone is used.
        let layout = Layout {
            upper,
            ld: LDA as usize - 1,
        };
        band_blocks(layout, n, kd, nb, &mut A[if upper { kd } else { 0 }..])
    } else {
        let ld = leading(name, LDA, N, 4)?;
        Triangle::Dense(LDA).extent(N, A.len())?;
        if n == 0 {
            return Ok(0);
        }
        let layout = Layout { upper, ld };
        match algorithm {
            Algorithm::Unblocked => unblocked(layout, n, A),
            Algorithm::Recursive => recursive(layout, n, A),
            Algorithm::Blocked => dense_blocks(
                layout,
                n,
                ILAENV(1, &routine, &[UPLO], N, -1, -1, -1)?.max(1) as usize,
                A,
            ),
        }
    }
}

fn direct<T: Factor>(
    name: &[u8],
    UPLO: u8,
    N: i32,
    KD: Option<i32>,
    NRHS: i32,
    A: &mut [T],
    LDA: i32,
    B: &mut [T],
    LDB: i32,
) -> Outcome<i32> {
    let layout = KD.map_or(Triangle::Dense(LDA), |k| Triangle::Band(k, LDA));
    system(name, UPLO, None, N, NRHS, layout, LDB)?;
    let info = cholesky(name, Algorithm::Blocked, UPLO, N, KD, A, LDA)?;
    if info != 0 {
        return Ok(info);
    }
    solve(name, UPLO, None, N, NRHS, layout, A, B, LDB)
}

fn dense<T: Factor>(
    name: &[u8],
    algorithm: Algorithm,
    UPLO: u8,
    N: i32,
    A: &mut [T],
    LDA: i32,
) -> Outcome<i32> {
    cholesky(name, algorithm, UPLO, N, None, A, LDA)
}
fn band<T: Factor>(
    name: &[u8],
    algorithm: Algorithm,
    UPLO: u8,
    N: i32,
    KD: i32,
    AB: &mut [T],
    LDAB: i32,
) -> Outcome<i32> {
    cholesky(name, algorithm, UPLO, N, Some(KD), AB, LDAB)
}
fn posv<T: Factor>(
    name: &[u8],
    UPLO: u8,
    N: i32,
    NRHS: i32,
    A: &mut [T],
    LDA: i32,
    B: &mut [T],
    LDB: i32,
) -> Outcome<i32> {
    direct(name, UPLO, N, None, NRHS, A, LDA, B, LDB)
}
fn pbsv<T: Factor>(
    name: &[u8],
    UPLO: u8,
    N: i32,
    KD: i32,
    NRHS: i32,
    AB: &mut [T],
    LDAB: i32,
    B: &mut [T],
    LDB: i32,
) -> Outcome<i32> {
    direct(name, UPLO, N, Some(KD), NRHS, AB, LDAB, B, LDB)
}

lapack! {
    pub fn SPOTRF2(UPLO, N, A:out, LDA) { "spotrf2.f", f32, i32, dense(Algorithm::Recursive) }
    pub fn DPOTRF2(UPLO, N, A:out, LDA) { "dpotrf2.f", f64, i32, dense(Algorithm::Recursive) }
    pub fn CPOTRF2(UPLO, N, A:out, LDA) { "cpotrf2.f", Complex32, i32, dense(Algorithm::Recursive) }
    pub fn ZPOTRF2(UPLO, N, A:out, LDA) { "zpotrf2.f", Complex64, i32, dense(Algorithm::Recursive) }
    pub fn SPOTF2(UPLO, N, A:out, LDA) { "spotf2.f", f32, i32, dense(Algorithm::Unblocked) }
    pub fn DPOTF2(UPLO, N, A:out, LDA) { "dpotf2.f", f64, i32, dense(Algorithm::Unblocked) }
    pub fn CPOTF2(UPLO, N, A:out, LDA) { "cpotf2.f", Complex32, i32, dense(Algorithm::Unblocked) }
    pub fn ZPOTF2(UPLO, N, A:out, LDA) { "zpotf2.f", Complex64, i32, dense(Algorithm::Unblocked) }
    pub fn SPOTRF(UPLO, N, A:out, LDA) { "spotrf.f", f32, i32, dense(Algorithm::Blocked) }
    pub fn DPOTRF(UPLO, N, A:out, LDA) { "dpotrf.f", f64, i32, dense(Algorithm::Blocked) }
    pub fn CPOTRF(UPLO, N, A:out, LDA) { "cpotrf.f", Complex32, i32, dense(Algorithm::Blocked) }
    pub fn ZPOTRF(UPLO, N, A:out, LDA) { "zpotrf.f", Complex64, i32, dense(Algorithm::Blocked) }
    pub fn SPBTF2(UPLO, N, KD, AB:out, LDAB) { "spbtf2.f", f32, i32, band(Algorithm::Unblocked) }
    pub fn DPBTF2(UPLO, N, KD, AB:out, LDAB) { "dpbtf2.f", f64, i32, band(Algorithm::Unblocked) }
    pub fn CPBTF2(UPLO, N, KD, AB:out, LDAB) { "cpbtf2.f", Complex32, i32, band(Algorithm::Unblocked) }
    pub fn ZPBTF2(UPLO, N, KD, AB:out, LDAB) { "zpbtf2.f", Complex64, i32, band(Algorithm::Unblocked) }
    pub fn SPBTRF(UPLO, N, KD, AB:out, LDAB) { "spbtrf.f", f32, i32, band(Algorithm::Blocked) }
    pub fn DPBTRF(UPLO, N, KD, AB:out, LDAB) { "dpbtrf.f", f64, i32, band(Algorithm::Blocked) }
    pub fn CPBTRF(UPLO, N, KD, AB:out, LDAB) { "cpbtrf.f", Complex32, i32, band(Algorithm::Blocked) }
    pub fn ZPBTRF(UPLO, N, KD, AB:out, LDAB) { "zpbtrf.f", Complex64, i32, band(Algorithm::Blocked) }
    pub fn SPOSV(UPLO, N, NRHS, A:out, LDA, B:out, LDB) { "sposv.f", f32, i32, posv }
    pub fn DPOSV(UPLO, N, NRHS, A:out, LDA, B:out, LDB) { "dposv.f", f64, i32, posv }
    pub fn CPOSV(UPLO, N, NRHS, A:out, LDA, B:out, LDB) { "cposv.f", Complex32, i32, posv }
    pub fn ZPOSV(UPLO, N, NRHS, A:out, LDA, B:out, LDB) { "zposv.f", Complex64, i32, posv }
    pub fn SPBSV(UPLO, N, KD, NRHS, AB:out, LDAB, B:out, LDB) { "spbsv.f", f32, i32, pbsv }
    pub fn DPBSV(UPLO, N, KD, NRHS, AB:out, LDAB, B:out, LDB) { "dpbsv.f", f64, i32, pbsv }
    pub fn CPBSV(UPLO, N, KD, NRHS, AB:out, LDAB, B:out, LDB) { "cpbsv.f", Complex32, i32, pbsv }
    pub fn ZPBSV(UPLO, N, KD, NRHS, AB:out, LDAB, B:out, LDB) { "zpbsv.f", Complex64, i32, pbsv }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failing_trailing_block_leaves_the_rhs_unchanged() {
        let mut a = [4.0, -17.0, 2.0, 0.0];
        let mut b = [1.0, 2.0];
        assert_eq!(DPOSV(b'U', 2, 1, &mut a, 2, &mut b, 2), Ok(2));
        assert_eq!(a, [2.0, -17.0, 1.0, -1.0]);
        assert_eq!(b, [1.0, 2.0]);
    }

    #[test]
    fn diagonal_band_and_unit_stride_reach_every_column() {
        let mut a = [4., 9., 16.];
        assert_eq!(SPBTRF(b'U', 3, 0, &mut a, 1), Ok(0));
        assert_eq!(a, [2., 3., 4.]);
    }
}
