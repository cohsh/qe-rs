// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! General band LU with partial pivoting and one-based pivot indices.
//! Keep the leading fill rows and the skewed panel addressing of GBTRF.

#![allow(clippy::too_many_arguments, reason = "Preserve LAPACK argument order")]

use super::aux_matrix::{Region, copy_matrix};
use super::indefinite::{Pivoted, row_update, swap_rows};
use super::linear::{Outcome, Triangle, adapter, lapack, leading, nonnegative, operation, width};
use super::lu::{laswp, multipliers};
use super::{ILAENV, LapackError, matrix_storage_for, storage};
use crate::fortran::{Complex32, Complex64, workspace};

#[derive(Clone, Copy)]
struct Band {
    m: usize,
    n: usize,
    kl: usize,
    ku: usize,
    kv: usize,
    ld: usize,
}

impl Band {
    fn checked(
        name: &[u8],
        m: i32,
        n: i32,
        kl: i32,
        ku: i32,
        ld: i32,
        solve_args: Option<(i32, i32, bool)>,
    ) -> Outcome<Self> {
        let first = if solve_args.is_some_and(|s| s.2) {
            2
        } else {
            1
        };
        nonnegative(name, m, first)?;
        if solve_args.is_none() {
            nonnegative(name, n, 2)?;
        }
        let index = if solve_args.is_some() { first + 1 } else { 3 };
        let lower = nonnegative(name, kl, index)?;
        let upper = nonnegative(name, ku, index + 1)?;
        if let Some((nrhs, _, _)) = solve_args {
            nonnegative(name, nrhs, index + 2)?;
        }
        let kv = kl.checked_add(ku).ok_or(LapackError::IntegerOverflow)?;
        let rows = width(kl.checked_add(kv).ok_or(LapackError::IntegerOverflow)?)?;
        let arg = index + if solve_args.is_some() { 4 } else { 3 };
        let ld = leading(name, ld, rows, arg)?;
        if let Some((_, ldb, _)) = solve_args {
            leading(name, ldb, n, arg + 3)?;
        }
        Ok(Self {
            m: m as usize,
            n: n as usize,
            kl: lower,
            ku: upper,
            kv: kv as usize,
            ld,
        })
    }
    fn at(self, i: usize, j: usize) -> usize {
        self.kv + i + j * (self.ld - 1)
    }
    fn extent(self, length: usize) -> Outcome<()> {
        matrix_storage_for(
            "AB",
            (self.kl + self.kv + 1) as i32,
            self.n as i32,
            self.ld as i32,
            length,
        )
    }

    fn factor<T: Pivoted>(
        self,
        name: &[u8],
        blocked: bool,
        ab: &mut [T],
        ipiv: &mut [i32],
    ) -> Outcome<i32> {
        let order = self.m.min(self.n);
        if order == 0 {
            return Ok(0);
        }
        self.extent(ab.len())?;
        storage("IPIV", ipiv.len(), order)?;
        let mut routine = *b"DGBTRF";
        routine[0] = name[0];
        let mut nb = if blocked {
            ILAENV(
                1,
                &routine,
                b" ",
                self.m as i32,
                self.n as i32,
                self.kl as i32,
                self.ku as i32,
            )?
            .clamp(1, 64) as usize
        } else {
            1
        };
        if nb > self.kl {
            nb = 1;
        }
        if order + self.kv > i32::MAX as usize {
            return Err(LapackError::IntegerOverflow);
        }
        let mut info = 0;
        let mut ju = 1;
        let mut row = workspace(self.n.min(self.kv + 1), LapackError::AllocationFailure)?;
        let mut work31 = workspace(
            if nb == 1 { 0 } else { 65 * nb },
            LapackError::AllocationFailure,
        )?;
        for j in self.ku + 1..self.kv.min(self.n) {
            ab[j * self.ld + self.kv - j..j * self.ld + self.kl].fill(T::default());
        }
        for first in (0..order).step_by(nb) {
            let jb = nb.min(order - first);
            let end = first + jb;
            let i3 = jb.min(self.m.saturating_sub(first + self.kl));
            for j in first..end {
                if j + self.kv < self.n {
                    let begin = (j + self.kv) * self.ld;
                    ab[begin..begin + self.kl].fill(T::default());
                }
                let km = self.kl.min(self.m - j - 1);
                let d = self.at(j, j);
                let jp = T::iamax(&ab[d..=d + km])?;
                ipiv[j] = (jp + j - first + 1) as i32;
                if ab[d + jp] != T::default() {
                    ju = ju.max(self.n.min(j + self.ku + jp + 1));
                    if jp != 0 {
                        if nb == 1 {
                            swap_rows(ab, d + jp, d, ju - j, self.ld - 1);
                        } else {
                            self.pivot_prefix(ab, &mut work31, first, j, j + jp);
                            swap_rows(ab, d, d + jp, end - j, self.ld - 1);
                        }
                    }
                    let stop = if nb == 1 { ju } else { ju.min(end) };
                    if km > 0 {
                        multipliers(ab[d], &mut ab[d + 1..=d + km], false)?;
                        if stop > j + 1 {
                            let (left, right) = ab.split_at_mut((j + 1) * self.ld);
                            row_update(
                                b'N',
                                &left[d + 1..=d + km],
                                self.kv - 1,
                                self.kv,
                                right,
                                self.ld - 1,
                                &mut row[..stop - j - 1],
                            )?;
                        }
                    }
                } else if info == 0 {
                    info = j as i32 + 1;
                }
                if nb > 1 {
                    self.corner(ab, &mut work31, first, j, i3, true);
                }
            }
            if nb == 1 {
                ipiv[first] += first as i32;
            } else {
                self.finish_panel(ab, ipiv, &mut work31, first, jb, ju, i3)?;
            }
        }
        Ok(info)
    }

    fn pivot_prefix<T>(self, ab: &mut [T], work: &mut [T], first: usize, j: usize, p: usize) {
        let i = self.at(j, first);
        if p < first + self.kl {
            swap_rows(ab, i, self.at(p, first), j - first, self.ld - 1);
        } else {
            for col in 0..j - first {
                std::mem::swap(
                    &mut ab[i + col * (self.ld - 1)],
                    &mut work[p - first - self.kl + col * 65],
                );
            }
        }
    }

    fn corner<T: Copy>(
        self,
        ab: &mut [T],
        work: &mut [T],
        first: usize,
        j: usize,
        i3: usize,
        save: bool,
    ) {
        let nw = i3.min(j - first + 1);
        if nw != 0 {
            let start = self.at(first + self.kl, j);
            let offset = (j - first) * 65;
            let (a, w) = (&mut ab[start..start + nw], &mut work[offset..offset + nw]);
            if save {
                w.copy_from_slice(a);
            } else {
                a.copy_from_slice(w);
            }
        }
    }

    fn finish_panel<T: Pivoted>(
        self,
        ab: &mut [T],
        ipiv: &mut [i32],
        work31: &mut [T],
        first: usize,
        jb: usize,
        ju: usize,
        i3: usize,
    ) -> Outcome<()> {
        let end = first + jb;
        let skew = self.ld - 1;
        let j2 = ju.min(first + self.kv).saturating_sub(end);
        let j3 = ju.saturating_sub(first + self.kv);
        if j2 != 0 {
            laswp(
                j2 as i32,
                &mut ab[self.at(first, end)..],
                skew as i32,
                1,
                jb as i32,
                &ipiv[first..end],
                1,
            )?;
        }
        for p in &mut ipiv[first..end] {
            *p += first as i32;
        }
        for k in 0..j3 {
            let col = first + self.kv + k;
            for (i, &p) in ipiv.iter().enumerate().take(end).skip(first + k) {
                ab.swap(self.at(i, col), self.at(p as usize - 1, col));
            }
        }
        let i2 = (self.kl - jb).min(self.m - end);
        for (column, count, part) in [
            (end, j2, Region::Full),
            (first + self.kv, j3, Region::Lower),
        ] {
            if count == 0 {
                continue;
            }
            let mut panel = workspace(jb * count, LapackError::AllocationFailure)?;
            let (left, right) = ab.split_at_mut(column * self.ld);
            let start = self.kv + first - column;
            copy_matrix(
                part,
                jb as i32,
                count as i32,
                &right[start..],
                skew as i32,
                &mut panel,
                jb as i32,
                Some,
            )?;
            T::trsm(
                b'L',
                b'L',
                b'N',
                b'U',
                jb as i32,
                count as i32,
                &left[self.at(first, first)..],
                skew as i32,
                &mut panel,
                jb as i32,
            )?;
            for (offset, rows, input, ld) in [
                (jb, i2, &left[self.at(end, first)..], skew),
                (self.kl, i3, &*work31, 65),
            ] {
                if rows > 0 {
                    T::gemm(
                        b'N',
                        b'N',
                        rows as i32,
                        count as i32,
                        jb as i32,
                        input,
                        ld as i32,
                        &panel,
                        jb as i32,
                        &mut right[start + offset..],
                        skew as i32,
                    )?;
                }
            }
            copy_matrix(
                part,
                jb as i32,
                count as i32,
                &panel,
                jb as i32,
                &mut right[start..],
                skew as i32,
                Some,
            )?;
        }
        for j in (first..end).rev() {
            let pivot = ipiv[j] as usize - 1;
            if pivot != j {
                self.pivot_prefix(ab, work31, first, j, pivot);
            }
            self.corner(ab, work31, first, j, i3, false);
        }
        Ok(())
    }

    fn solve<T: Pivoted>(
        self,
        trans: u8,
        count: i32,
        ab: &[T],
        ipiv: &[i32],
        b: &mut [T],
        ldb: i32,
    ) -> Outcome<i32> {
        if self.n == 0 || count == 0 {
            return Ok(0);
        }
        self.extent(ab.len())?;
        matrix_storage_for("B", self.n as i32, count, ldb, b.len())?;
        if self.kl > 0 {
            storage("IPIV", ipiv.len(), self.n - 1)?;
        }
        let normal = trans == b'N';
        let mut row = workspace(count as usize, LapackError::AllocationFailure)?;
        for matrix in [normal, !normal] {
            if !matrix {
                for x in b.chunks_mut(ldb as usize).take(count as usize) {
                    T::substitute(
                        Triangle::Band(self.kv as i32, self.ld as i32),
                        b'U',
                        trans,
                        b'N',
                        self.n as i32,
                        1,
                        ab,
                        x,
                        ldb,
                    )?;
                }
            } else if self.kl > 0 {
                for k in 0..self.n - 1 {
                    let j = if normal { k } else { self.n - 2 - k };
                    let l = ipiv[j];
                    if l < 1 || l as usize > self.n {
                        return Err(LapackError::InvalidArgument("IPIV"));
                    }
                    let p = l as usize - 1;
                    if normal {
                        swap_rows(b, j, p, count as usize, ldb as usize);
                    }
                    let lm = self.kl.min(self.n - 1 - j);
                    let start = self.at(j + 1, j);
                    row_update(
                        trans,
                        &ab[start..start + lm],
                        j,
                        j + 1,
                        b,
                        ldb as usize,
                        &mut row,
                    )?;
                    if !normal {
                        swap_rows(b, j, p, count as usize, ldb as usize);
                    }
                }
            }
        }
        Ok(0)
    }
}

fn factor<T: Pivoted>(
    name: &[u8],
    blocked: bool,
    M: i32,
    N: i32,
    KL: i32,
    KU: i32,
    AB: &mut [T],
    LDAB: i32,
    IPIV: &mut [i32],
) -> Outcome<i32> {
    Band::checked(name, M, N, KL, KU, LDAB, None)?.factor(name, blocked, AB, IPIV)
}

pub(super) fn factored<T: Pivoted>(
    name: &[u8],
    TRANS: u8,
    (n, kl, ku, nrhs): (i32, i32, i32, i32),
    (ab, ldab): (&[T], i32),
    ipiv: &[i32],
    (b, ldb): (&mut [T], i32),
) -> Outcome<i32> {
    let trans = operation(name, TRANS, 1)?;
    Band::checked(name, n, n, kl, ku, ldab, Some((nrhs, ldb, true)))?
        .solve(trans, nrhs, ab, ipiv, b, ldb)
}

fn system<T: Pivoted>(
    name: &[u8],
    (n, kl, ku, nrhs): (i32, i32, i32, i32),
    (ab, ldab): (&mut [T], i32),
    ipiv: &mut [i32],
    (b, ldb): (&mut [T], i32),
) -> Outcome<i32> {
    let layout = Band::checked(name, n, n, kl, ku, ldab, Some((nrhs, ldb, false)))?;
    let info = layout.factor(name, true, ab, ipiv)?;
    if info != 0 {
        return Ok(info);
    }
    layout.solve(b'N', nrhs, ab, ipiv, b, ldb)
}

adapter!(solve<T:Pivoted>(t:u8,n:i32,l:i32,u:i32,r:i32,a:&[T],ld:i32,p:&[i32],b:&mut[T],lb:i32) -> i32,
    factored(t,(n,l,u,r),(a,ld),p,(b,lb)));
adapter!(direct<T:Pivoted>(n:i32,l:i32,u:i32,r:i32,a:&mut[T],ld:i32,p:&mut[i32],b:&mut[T],lb:i32) -> i32,
    system((n,l,u,r),(a,ld),p,(b,lb)));

lapack! {
    pub fn SGBTF2(M, N, KL, KU, AB:out, LDAB, IPIV:pivots) { "sgbtf2.f", f32, i32, factor(false) }
    pub fn DGBTF2(M, N, KL, KU, AB:out, LDAB, IPIV:pivots) { "dgbtf2.f", f64, i32, factor(false) }
    pub fn CGBTF2(M, N, KL, KU, AB:out, LDAB, IPIV:pivots) { "cgbtf2.f", Complex32, i32, factor(false) }
    pub fn ZGBTF2(M, N, KL, KU, AB:out, LDAB, IPIV:pivots) { "zgbtf2.f", Complex64, i32, factor(false) }
    pub fn SGBTRF(M, N, KL, KU, AB:out, LDAB, IPIV:pivots) { "sgbtrf.f", f32, i32, factor(true) }
    pub fn DGBTRF(M, N, KL, KU, AB:out, LDAB, IPIV:pivots) { "dgbtrf.f", f64, i32, factor(true) }
    pub fn CGBTRF(M, N, KL, KU, AB:out, LDAB, IPIV:pivots) { "cgbtrf.f", Complex32, i32, factor(true) }
    pub fn ZGBTRF(M, N, KL, KU, AB:out, LDAB, IPIV:pivots) { "zgbtrf.f", Complex64, i32, factor(true) }
    pub fn SGBTRS(TRANS, N, KL, KU, NRHS, AB:read, LDAB, IPIV:indices, B:out, LDB) { "sgbtrs.f", f32, i32, solve }
    pub fn DGBTRS(TRANS, N, KL, KU, NRHS, AB:read, LDAB, IPIV:indices, B:out, LDB) { "dgbtrs.f", f64, i32, solve }
    pub fn CGBTRS(TRANS, N, KL, KU, NRHS, AB:read, LDAB, IPIV:indices, B:out, LDB) { "cgbtrs.f", Complex32, i32, solve }
    pub fn ZGBTRS(TRANS, N, KL, KU, NRHS, AB:read, LDAB, IPIV:indices, B:out, LDB) { "zgbtrs.f", Complex64, i32, solve }
    pub fn SGBSV(N, KL, KU, NRHS, AB:out, LDAB, IPIV:pivots, B:out, LDB) { "sgbsv.f", f32, i32, direct }
    pub fn DGBSV(N, KL, KU, NRHS, AB:out, LDAB, IPIV:pivots, B:out, LDB) { "dgbsv.f", f64, i32, direct }
    pub fn CGBSV(N, KL, KU, NRHS, AB:out, LDAB, IPIV:pivots, B:out, LDB) { "cgbsv.f", Complex32, i32, direct }
    pub fn ZGBSV(N, KL, KU, NRHS, AB:out, LDAB, IPIV:pivots, B:out, LDB) { "zgbsv.f", Complex64, i32, direct }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singular_general_band_keeps_the_right_hand_side() {
        let mut a = [1., 0., 3.];
        let mut b = [4., 5., 6.];
        assert_eq!(DGBSV(3, 0, 0, 1, &mut a, 1, &mut [0; 3], &mut b, 3), Ok(2));
        assert_eq!(b, [4., 5., 6.]);
    }
}
