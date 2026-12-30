// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Bunch-Kaufman factorization, substitution and inversion.
//! The full and packed forms operate directly on their respective storage.
//! The full TRF entries currently cover the unblocked workspace path.

#![allow(clippy::too_many_arguments, reason = "Keep LAPACK argument order")]

use super::linear::{Field, Outcome, Triangle, adapter, lapack, leading, nonnegative, upper};
use super::triangle_solve::{Factor, adjoint};
use super::{ILAENV, LapackError, illegal, matrix_storage_for, storage};
use crate::blas::{self, Scalar};
use crate::fortran::{Complex, Complex32, Complex64, workspace};
use crate::precision::Real;
use std::ops::Range;

pub(super) fn swap_rows<T>(a: &mut [T], i: usize, j: usize, n: usize, ld: usize) {
    if i != j {
        for c in 0..n {
            a.swap(i + c * ld, j + c * ld);
        }
    }
}

// A single row of right-hand sides is disjoint from the updated matrix.
// Gather it so both GER and the transposed GEMV can borrow ordinary slices.
pub(super) fn row_update<T: Pivoted>(
    trans: u8,
    x: &[T],
    j: usize,
    start: usize,
    b: &mut [T],
    ld: usize,
    row: &mut [T],
) -> Outcome<()> {
    let nrhs = row.len();
    for c in 0..nrhs {
        row[c] = b[j + c * ld];
    }
    if trans == b'N' {
        T::subtract(x, row, &mut b[start..], ld as i32)?;
    } else {
        if trans == b'C' {
            T::conjugate(row)?;
        }
        T::gemv(
            trans,
            x.len() as i32,
            nrhs as i32,
            &b[start..],
            ld as i32,
            x,
            row,
        )?;
        if trans == b'C' {
            T::conjugate(row)?;
        }
        for c in 0..nrhs {
            b[j + c * ld] = row[c];
        }
    }
    Ok(())
}

pub(super) trait Pivoted: Factor {
    fn pivot_scale(self) -> Self::Kind;
    fn iamax(values: &[Self]) -> Outcome<usize>;
    fn product(
        form: Triangle,
        uplo: u8,
        a: &[Self],
        x: &[Self],
        beta: Self,
        y: &mut [Self],
    ) -> Outcome<()>;
    fn subtract(x: &[Self], y: &[Self], b: &mut [Self], ldb: i32) -> Outcome<()>;
}

macro_rules! indefinite {
    (@scale real,$v:ident)=>{$v};
    (@scale complex,$v:ident)=>{super::norms::lapy2($v.re,$v.im)};
    ($ty:ty,$mode:ident,$iamax:ident,$dense:ident,$packed:ident,$band:ident,$ger:ident)=>{
        impl Pivoted for $ty{
            fn pivot_scale(self)->Self::Kind{indefinite!(@scale $mode,self)}
            fn iamax(values:&[Self])->Outcome<usize>{
                Ok(blas::$iamax(values.len() as i32,values,1)? as usize-1)
            }
            fn product(form:Triangle,uplo:u8,a:&[Self],x:&[Self],beta:Self,y:&mut[Self])->Outcome<()>{
                let n=x.len() as i32;
                match form{
                    Triangle::Dense(ld)=>blas::$dense(uplo,n,Self::one().negative(),a,ld,x,1,beta,y,1)?,
                    Triangle::Packed=>blas::$packed(uplo,n,Self::one().negative(),a,x,1,beta,y,1)?,
                    Triangle::Band(k,ld)=>blas::$band(uplo,n,k,Self::one().negative(),a,ld,x,1,beta,y,1)?,
                }
                Ok(())
            }
            fn subtract(x:&[Self],y:&[Self],b:&mut[Self],ldb:i32)->Outcome<()>{
                blas::$ger(x.len() as i32,y.len() as i32,Self::one().negative(),x,1,y,1,b,ldb)?;
                Ok(())
            }
        }
    };
}
indefinite!(f32, real, ISAMAX, SSYMV, SSPMV, SSBMV, SGER);
indefinite!(f64, real, IDAMAX, DSYMV, DSPMV, DSBMV, DGER);
indefinite!(Complex<f32>, complex, ICAMAX, CHEMV, CHPMV, CHBMV, CGERU);
indefinite!(Complex<f64>, complex, IZAMAX, ZHEMV, ZHPMV, ZHBMV, ZGERU);

#[derive(Clone, Copy)]
pub(super) struct View {
    pub(super) n: usize,
    pub(super) upper: bool,
    pub(super) form: Triangle,
}
impl View {
    pub(super) fn new(name: &[u8], UPLO: u8, N: i32, form: Triangle) -> Outcome<Self> {
        let upper = upper(name, UPLO, 1)?;
        let n = nonnegative(name, N, 2)?;
        form.check(name, N, 4)?;
        Ok(Self { n, upper, form })
    }
    pub(super) fn part(self) -> u8 {
        if self.upper { b'U' } else { b'L' }
    }
    pub(super) fn at(self, i: usize, j: usize) -> usize {
        self.form.position(self.upper, self.n, i, j)
    }
    fn edge(self, step: usize) -> usize {
        if self.upper { self.n - 1 - step } else { step }
    }
    fn outside(self, k: usize) -> Range<usize> {
        if self.upper { 0..k } else { k + 1..self.n }
    }
    fn col(self, range: Range<usize>, j: usize) -> Range<usize> {
        let first = self.at(range.start, j);
        first..first + range.len()
    }
    fn check(self, actual: usize, ipiv: &[i32]) -> Outcome<()> {
        if matches!(self.form, Triangle::Packed) {
            let n = self.n as i32;
            n.checked_mul(super::linear::width(n)?)
                .ok_or(LapackError::IntegerOverflow)?;
        }
        self.form.extent(self.n as i32, actual)?;
        storage("IPIV", ipiv.len(), self.n)
    }

    pub(super) fn swap_cross<T: Field>(self, a: &mut [T], k: usize, kp: usize, hermitian: bool) {
        for j in k.min(kp) + 1..k.max(kp) {
            let x = self.at(j, k);
            let y = self.at(kp, j);
            let temp = a[x].conjugated(hermitian);
            a[x] = a[y].conjugated(hermitian);
            a[y] = temp;
        }
        let cross = self.at(kp, k);
        a[cross] = a[cross].conjugated(hermitian);
    }

    fn interchange<T: Field>(self, a: &mut [T], k: usize, kp: usize, paired: Option<usize>) {
        if kp == k {
            return;
        }
        for i in self.outside(kp) {
            a.swap(self.at(i, k), self.at(i, kp));
        }
        self.swap_cross(a, k, kp, true);
        a.swap(self.at(k, k), self.at(kp, kp));
        if let Some(other) = paired {
            a.swap(self.at(k, other), self.at(kp, other));
        }
    }

    fn pivot<T: Pivoted>(self, a: &[T], k: usize, alpha: T::Kind) -> Outcome<(usize, usize, bool)> {
        let absakk = a[self.at(k, k)].real().abs();
        let range = self.outside(k);
        let (imax, colmax) = if range.is_empty() {
            (k, T::Kind::ZERO)
        } else {
            let x = &a[self.col(range.clone(), k)];
            let i = T::iamax(x)?;
            (range.start + i, x[i].abs1())
        };
        if absakk.max(colmax) == T::Kind::ZERO
            || (matches!(self.form, Triangle::Dense(_)) && absakk.is_nan())
        {
            return Ok((k, 1, true));
        }
        if absakk >= alpha * colmax {
            return Ok((k, 1, false));
        }
        let mut rowmax = T::Kind::ZERO;
        for j in if self.upper { imax + 1..k + 1 } else { k..imax } {
            rowmax = rowmax.max(a[self.at(imax, j)].abs1());
        }
        let outside = self.outside(imax);
        if !outside.is_empty() {
            let x = &a[self.col(outside, imax)];
            rowmax = rowmax.max(x[T::iamax(x)?].abs1());
        }
        Ok(if absakk >= alpha * colmax * (colmax / rowmax) {
            (k, 1, false)
        } else if a[self.at(imax, imax)].real().abs() >= alpha * rowmax {
            (imax, 1, false)
        } else {
            (imax, 2, false)
        })
    }

    fn rank_one<T: Pivoted>(self, a: &mut [T], k: usize) -> Outcome<()> {
        let range = self.outside(k);
        if range.is_empty() {
            return Ok(());
        }
        let inv = T::Kind::ONE / a[self.at(k, k)].real();
        let source = self.col(range.clone(), k);
        let head = self.at(range.start, range.start);
        let (x, block) = if self.upper {
            let (block, column) = a.split_at_mut(source.start);
            (&mut column[..range.len()], block)
        } else {
            let (column, block) = a.split_at_mut(head);
            (&mut column[source], block)
        };
        match self.form {
            Triangle::Packed => T::packed_rank(self.part(), x, -inv, block)?,
            Triangle::Dense(ld) => T::rank_one(self.part(), -inv, x, block, ld)?,
            Triangle::Band(..) => unreachable!(),
        }
        T::scale(x, inv)
    }

    fn rank_two<T: Pivoted>(self, a: &mut [T], k: usize, kk: usize) {
        let range = self.outside(kk);
        if range.is_empty() {
            return;
        }
        let off = a[self.at(kk, k)];
        let d = off.pivot_scale();
        let d11 = a[self.at(k.max(kk), k.max(kk))].real() / d;
        let d22 = a[self.at(k.min(kk), k.min(kk))].real() / d;
        let t = T::Kind::ONE / (d11 * d22 - T::Kind::ONE);
        let scaled = off.divide_real(d);
        let factor = T::from_real(t / d);
        let weight = |x: T, y: T, m: T::Kind, conjg: bool| {
            let side = if T::COMPLEX {
                scaled.conjugated(conjg).times(y)
            } else {
                y
            };
            factor.times(T::from_real(m).times(x).minus(side))
        };
        for q in 0..range.len() {
            let j = if self.upper {
                range.end - 1 - q
            } else {
                range.start + q
            };
            let x = a[self.at(j, k)];
            let y = a[self.at(j, kk)];
            let wk = weight(x, y, if self.upper { d22 } else { d11 }, false);
            let other = weight(y, x, if self.upper { d11 } else { d22 }, true);
            for ii in 0..range.len() - q {
                let i = if self.upper { j - ii } else { j + ii };
                let p = self.at(i, j);
                a[p] = a[p]
                    .minus(a[self.at(i, k)].times(wk.conjugated(true)))
                    .minus(a[self.at(i, kk)].times(other.conjugated(true)));
            }
            let diag = self.at(j, j);
            a[diag] = T::from_real(a[diag].real());
            a[self.at(j, k)] = wk;
            a[self.at(j, kk)] = other;
        }
    }

    pub(super) fn factor<T: Pivoted>(self, a: &mut [T], ipiv: &mut [i32]) -> Outcome<i32> {
        self.check(a.len(), ipiv)?;
        let alpha = (T::Kind::ONE + T::Kind::from_f64(17.).sqrt()) / T::Kind::from_f64(8.);
        let mut info = 0;
        let mut done = 0;
        while done < self.n {
            let k = self.edge(done);
            let (kp, step, singular) = self.pivot(a, k, alpha)?;
            let kk = self.edge(done + step - 1);
            if singular {
                if info == 0 {
                    info = k as i32 + 1;
                }
            } else {
                self.interchange(a, kk, kp, (step == 2).then_some(k));
            }
            for j in [k, kk, kp] {
                let diag = self.at(j, j);
                a[diag] = T::from_real(a[diag].real());
            }
            if !singular {
                if step == 1 {
                    self.rank_one(a, k)?;
                } else {
                    self.rank_two(a, k, kk);
                }
            }
            let index = kp as i32 + 1;
            ipiv[k] = if step == 1 { index } else { -index };
            if step == 2 {
                ipiv[kk] = -index;
            }
            done += step;
        }
        Ok(info)
    }
}

fn factor<T: Pivoted>(
    name: &[u8],
    UPLO: u8,
    N: i32,
    A: &mut [T],
    LDA: i32,
    IPIV: &mut [i32],
) -> Outcome<i32> {
    View::new(name, UPLO, N, Triangle::Dense(LDA))?.factor(A, IPIV)
}
fn packed_factor<T: Pivoted>(
    name: &[u8],
    UPLO: u8,
    N: i32,
    AP: &mut [T],
    IPIV: &mut [i32],
) -> Outcome<i32> {
    View::new(name, UPLO, N, Triangle::Packed)?.factor(AP, IPIV)
}

pub(super) fn trf<T: Pivoted>(
    name: &[u8],
    UPLO: u8,
    N: i32,
    A: &mut [T],
    LDA: i32,
    IPIV: &mut [i32],
    WORK: &mut [T],
    LWORK: i32,
) -> Outcome<i32> {
    let view = View::new(name, UPLO, N, Triangle::Dense(LDA))?;
    if LWORK < 1 && LWORK != -1 {
        return Err(illegal(name, -7));
    }
    let mut nb = ILAENV(1, name, &[UPLO], N, -1, -1, -1)?;
    let optimal = N.checked_mul(nb).ok_or(LapackError::IntegerOverflow)?;
    storage("WORK", WORK.len(), 1)?;
    WORK[0] = T::from_real(T::Kind::from_f64(optimal as f64));
    if LWORK == -1 {
        return Ok(0);
    }
    if nb > 1 && nb < N && LWORK < optimal {
        nb = (LWORK / N).max(1);
        if nb < ILAENV(2, name, &[UPLO], N, -1, -1, -1)?.max(2) {
            nb = N;
        }
    }
    if nb > 1 && nb < N {
        return Err(LapackError::InvalidArgument(
            "blocked indefinite factorization",
        ));
    }
    view.factor(A, IPIV)
}

impl View {
    fn block(
        self,
        ipiv: &[i32],
        done: usize,
        reverse: bool,
    ) -> Outcome<(usize, usize, usize, usize)> {
        let index = |step| self.edge(if reverse { self.n - 1 - step } else { step });
        let k = index(done);
        let step = if ipiv[k] < 0 { 2 } else { 1 };
        if done + step > self.n {
            return Err(LapackError::InvalidArgument("IPIV"));
        }
        let kk = index(done + step - 1);
        let kp = ipiv[k].unsigned_abs() as usize;
        let pivot = if reverse { k } else { kk };
        if kp == 0
            || kp > self.n
            || ipiv[k] != ipiv[kk]
            || (self.upper && kp > pivot + 1)
            || (!self.upper && kp <= pivot)
        {
            return Err(LapackError::InvalidArgument("IPIV"));
        }
        Ok((k, kk, kp - 1, step))
    }

    fn invert_column<T: Pivoted>(
        self,
        a: &mut [T],
        j: usize,
        range: Range<usize>,
        work: &mut [T],
    ) -> Outcome<()> {
        let column = self.col(range.clone(), j);
        let block = self.at(range.start, range.start);
        let work = &mut work[..range.len()];
        work.copy_from_slice(&a[column.clone()]);
        let (matrix, out) = if self.upper {
            let (head, tail) = a.split_at_mut(column.start);
            (&*head, &mut tail[..range.len()])
        } else {
            let (head, tail) = a.split_at_mut(block);
            (&*tail, &mut head[column])
        };
        T::product(self.form, self.part(), matrix, work, T::default(), out)?;
        let delta = T::dot(work, out)?.real();
        let d = self.at(j, j);
        a[d] = a[d].minus(T::from_real(delta));
        Ok(())
    }

    pub(super) fn singular<T: Pivoted>(self, a: &[T], ipiv: &[i32]) -> Outcome<i32> {
        self.check(a.len(), ipiv)?;
        for q in 0..self.n {
            let i = self.edge(q);
            if ipiv[i] > 0 && a[self.at(i, i)] == T::default() {
                return Ok(i as i32 + 1);
            }
        }
        Ok(0)
    }

    fn inverse<T: Pivoted>(self, a: &mut [T], ipiv: &[i32], work: &mut [T]) -> Outcome<i32> {
        let info = self.singular(a, ipiv)?;
        if info != 0 {
            return Ok(info);
        }
        storage("WORK", work.len(), self.n.saturating_sub(1))?;
        let mut done = 0;
        while done < self.n {
            let (k, kk, kp, step) = self.block(ipiv, done, true)?;
            let d = self.at(k, k);
            let off = self.at(k, kk);
            if step == 1 {
                a[d] = T::from_real(T::Kind::ONE / a[d].real());
            } else {
                let first = self.at(k.min(kk), k.min(kk));
                let second = self.at(k.max(kk), k.max(kk));
                let t = a[off].magnitude();
                let ak = a[first].real() / t;
                let akp1 = a[second].real() / t;
                let akkp1 = a[off].divide_real(t);
                let denominator = t * (ak * akp1 - T::Kind::ONE);
                a[first] = T::from_real(akp1 / denominator);
                a[second] = T::from_real(ak / denominator);
                a[off] = akkp1.negative().divide_real(denominator);
            }
            let range = self.outside(k);
            if !range.is_empty() {
                self.invert_column(a, k, range.clone(), work)?;
                if step == 2 {
                    let x = self.col(range.clone(), k);
                    let y = self.col(range.clone(), kk);
                    a[off] = a[off].minus(T::dot(&a[x], &a[y])?);
                    self.invert_column(a, kk, range, work)?;
                }
            }
            self.interchange(a, k, kp, (step == 2).then_some(kk));
            done += step;
        }
        Ok(0)
    }

    pub(super) fn solve<T: Pivoted>(
        self,
        nrhs: usize,
        a: &[T],
        ipiv: &[i32],
        b: &mut [T],
        ldb: usize,
    ) -> Outcome<i32> {
        if self.n == 0 || nrhs == 0 {
            return Ok(0);
        }
        self.check(a.len(), ipiv)?;
        matrix_storage_for("B", self.n as i32, nrhs as i32, ldb as i32, b.len())?;
        let mut row = workspace(nrhs, LapackError::AllocationFailure)?;
        for reverse in [false, true] {
            let mut done = 0;
            while done < self.n {
                let (k, kk, kp, step) = self.block(ipiv, done, reverse)?;
                let range = self.outside(if reverse { k } else { kk });
                if !reverse {
                    swap_rows(b, kk, kp, nrhs, ldb);
                }
                if !range.is_empty() {
                    for &j in &[k, kk][..step] {
                        let x = &a[self.col(range.clone(), j)];
                        row_update(
                            if reverse { adjoint::<T>() } else { b'N' },
                            x,
                            j,
                            range.start,
                            b,
                            ldb,
                            &mut row,
                        )?;
                    }
                }
                if reverse {
                    swap_rows(b, k, kp, nrhs, ldb);
                } else if step == 1 {
                    let scale = T::Kind::ONE / a[self.at(k, k)].real();
                    for c in 0..nrhs {
                        row[c] = b[k + c * ldb];
                    }
                    T::scale(&mut row, scale)?;
                    for c in 0..nrhs {
                        b[k + c * ldb] = row[c];
                    }
                } else {
                    let i = k.min(kk);
                    let j = k.max(kk);
                    let off = a[self.at(kk, k)];
                    let left = off.conjugated(!self.upper);
                    let right = off.conjugated(self.upper);
                    let akm1 = a[self.at(i, i)].over(left);
                    let ak = a[self.at(j, j)].over(right);
                    let denom = akm1.times(ak).minus(T::one());
                    for c in 0..nrhs {
                        let bkm1 = b[i + c * ldb].over(left);
                        let bk = b[j + c * ldb].over(right);
                        b[i + c * ldb] = ak.times(bkm1).minus(bk).over(denom);
                        b[j + c * ldb] = akm1.times(bk).minus(bkm1).over(denom);
                    }
                }
                done += step;
            }
        }
        Ok(0)
    }
}

fn inverse<T: Pivoted>(
    name: &[u8],
    UPLO: u8,
    N: i32,
    A: &mut [T],
    LDA: i32,
    IPIV: &[i32],
    WORK: &mut [T],
) -> Outcome<i32> {
    View::new(name, UPLO, N, Triangle::Dense(LDA))?.inverse(A, IPIV, WORK)
}
fn packed_inverse<T: Pivoted>(
    name: &[u8],
    UPLO: u8,
    N: i32,
    AP: &mut [T],
    IPIV: &[i32],
    WORK: &mut [T],
) -> Outcome<i32> {
    View::new(name, UPLO, N, Triangle::Packed)?.inverse(AP, IPIV, WORK)
}

fn system(name: &[u8], uplo: u8, n: i32, nrhs: i32, form: Triangle, ldb: i32) -> Outcome<View> {
    let upper = upper(name, uplo, 1)?;
    let n = nonnegative(name, n, 2)?;
    nonnegative(name, nrhs, 3)?;
    form.check(name, n as i32, 5)?;
    leading(
        name,
        ldb,
        n as i32,
        if matches!(form, Triangle::Packed) {
            7
        } else {
            8
        },
    )?;
    Ok(View { n, upper, form })
}

fn substitute<T: Pivoted>(
    name: &[u8],
    uplo: u8,
    n: i32,
    nrhs: i32,
    form: Triangle,
    a: &[T],
    ipiv: &[i32],
    b: &mut [T],
    ldb: i32,
) -> Outcome<i32> {
    system(name, uplo, n, nrhs, form, ldb)?.solve(nrhs as usize, a, ipiv, b, ldb as usize)
}
adapter!(solve<T:Pivoted>(u:u8,n:i32,r:i32,a:&[T],ld:i32,p:&[i32],b:&mut[T],lb:i32) -> i32,
    substitute(u,n,r,Triangle::Dense(ld),a,p,b,lb));
adapter!(packed_solve<T:Pivoted>(u:u8,n:i32,r:i32,a:&[T],p:&[i32],b:&mut[T],lb:i32) -> i32,
    substitute(u,n,r,Triangle::Packed,a,p,b,lb));
fn direct<T: Pivoted>(
    name: &[u8],
    UPLO: u8,
    N: i32,
    NRHS: i32,
    AP: &mut [T],
    IPIV: &mut [i32],
    B: &mut [T],
    LDB: i32,
) -> Outcome<i32> {
    let view = system(name, UPLO, N, NRHS, Triangle::Packed, LDB)?;
    let info = view.factor(AP, IPIV)?;
    if info != 0 {
        return Ok(info);
    }
    view.solve(NRHS as usize, AP, IPIV, B, LDB as usize)
}

lapack! {
    pub fn SSYTF2(UPLO, N, A:out, LDA, IPIV:pivots) { "ssytf2.f", f32, i32, factor }
    pub fn DSYTF2(UPLO, N, A:out, LDA, IPIV:pivots) { "dsytf2.f", f64, i32, factor }
    pub fn SSYTRF(UPLO, N, A:out, LDA, IPIV:pivots, WORK:out, LWORK) { "ssytrf.f", f32, i32, trf }
    pub fn DSYTRF(UPLO, N, A:out, LDA, IPIV:pivots, WORK:out, LWORK) { "dsytrf.f", f64, i32, trf }
    pub fn SSYTRI(UPLO, N, A:out, LDA, IPIV:indices, WORK:out) { "ssytri.f", f32, i32, inverse }
    pub fn DSYTRI(UPLO, N, A:out, LDA, IPIV:indices, WORK:out) { "dsytri.f", f64, i32, inverse }
    pub fn SSYTRS(UPLO, N, NRHS, A, LDA, IPIV:indices, B:out, LDB) { "ssytrs.f", f32, i32, solve }
    pub fn DSYTRS(UPLO, N, NRHS, A, LDA, IPIV:indices, B:out, LDB) { "dsytrs.f", f64, i32, solve }
    pub fn SSPTRF(UPLO, N, AP:out, IPIV:pivots) { "ssptrf.f", f32, i32, packed_factor }
    pub fn DSPTRF(UPLO, N, AP:out, IPIV:pivots) { "dsptrf.f", f64, i32, packed_factor }
    pub fn SSPTRI(UPLO, N, AP:out, IPIV:indices, WORK:out) { "ssptri.f", f32, i32, packed_inverse }
    pub fn DSPTRI(UPLO, N, AP:out, IPIV:indices, WORK:out) { "dsptri.f", f64, i32, packed_inverse }
    pub fn SSPTRS(UPLO, N, NRHS, AP, IPIV:indices, B:out, LDB) { "ssptrs.f", f32, i32, packed_solve }
    pub fn DSPTRS(UPLO, N, NRHS, AP, IPIV:indices, B:out, LDB) { "dsptrs.f", f64, i32, packed_solve }
    pub fn SSPSV(UPLO, N, NRHS, AP:out, IPIV:pivots, B:out, LDB) { "sspsv.f", f32, i32, direct }
    pub fn DSPSV(UPLO, N, NRHS, AP:out, IPIV:pivots, B:out, LDB) { "dspsv.f", f64, i32, direct }
    pub fn CHETF2(UPLO, N, A:out, LDA, IPIV:pivots) { "chetf2.f", Complex32, i32, factor }
    pub fn ZHETF2(UPLO, N, A:out, LDA, IPIV:pivots) { "zhetf2.f", Complex64, i32, factor }
    pub fn CHETRF(UPLO, N, A:out, LDA, IPIV:pivots, WORK:out, LWORK) { "chetrf.f", Complex32, i32, trf }
    pub fn ZHETRF(UPLO, N, A:out, LDA, IPIV:pivots, WORK:out, LWORK) { "zhetrf.f", Complex64, i32, trf }
    pub fn CHETRI(UPLO, N, A:out, LDA, IPIV:indices, WORK:out) { "chetri.f", Complex32, i32, inverse }
    pub fn ZHETRI(UPLO, N, A:out, LDA, IPIV:indices, WORK:out) { "zhetri.f", Complex64, i32, inverse }
    pub fn CHETRS(UPLO, N, NRHS, A, LDA, IPIV:indices, B:out, LDB) { "chetrs.f", Complex32, i32, solve }
    pub fn ZHETRS(UPLO, N, NRHS, A, LDA, IPIV:indices, B:out, LDB) { "zhetrs.f", Complex64, i32, solve }
    pub fn CHPTRF(UPLO, N, AP:out, IPIV:pivots) { "chptrf.f", Complex32, i32, packed_factor }
    pub fn ZHPTRF(UPLO, N, AP:out, IPIV:pivots) { "zhptrf.f", Complex64, i32, packed_factor }
    pub fn CHPTRI(UPLO, N, AP:out, IPIV:indices, WORK:out) { "chptri.f", Complex32, i32, packed_inverse }
    pub fn ZHPTRI(UPLO, N, AP:out, IPIV:indices, WORK:out) { "zhptri.f", Complex64, i32, packed_inverse }
    pub fn CHPTRS(UPLO, N, NRHS, AP, IPIV:indices, B:out, LDB) { "chptrs.f", Complex32, i32, packed_solve }
    pub fn ZHPTRS(UPLO, N, NRHS, AP, IPIV:indices, B:out, LDB) { "zhptrs.f", Complex64, i32, packed_solve }
    pub fn CHPSV(UPLO, N, NRHS, AP:out, IPIV:pivots, B:out, LDB) { "chpsv.f", Complex32, i32, direct }
    pub fn ZHPSV(UPLO, N, NRHS, AP:out, IPIV:pivots, B:out, LDB) { "zhpsv.f", Complex64, i32, direct }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scalar_mix_query_and_inverse() {
        let mut work = [0.];
        let mut a = [-4.];
        let mut piv = [0];
        assert_eq!(DSYTRF(b'U', 1, &mut [], 1, &mut [], &mut work, -1), Ok(0));
        assert_eq!(work, [64.]);
        DSYTRF(b'U', 1, &mut a, 1, &mut piv, &mut work, 1).unwrap();
        assert_eq!(piv, [1]);
        DSYTRI(b'U', 1, &mut a, 1, &piv, &mut work).unwrap();
        assert_eq!(a, [-0.25]);
    }
    #[test]
    fn two_by_two_block_uses_paired_negative_pivots() {
        let mut a = [0., 77., 2., 0.];
        let mut piv = [0; 2];
        DSYTF2(b'U', 2, &mut a, 2, &mut piv).unwrap();
        assert_eq!(piv, [-1, -1]);
        DSYTRI(b'U', 2, &mut a, 2, &piv, &mut [0.; 2]).unwrap();
        assert_eq!(a, [0., 77., 0.5, 0.]);
    }
}
