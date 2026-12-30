// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Triangle storage conversion and in-place row or column permutations.
//! The full, packed and rectangular full packed layouts share coordinate
//! handling. Only the stored triangle is transferred, including its diagonal.

#![allow(clippy::too_many_arguments, reason = "Keep LAPACK argument order")]

use super::aux_matrix::{Region, matrix};
use super::norms::Entry;
use super::storage_norms::packed_size;
use super::{LapackError, illegal, storage};
use crate::blas::{Scalar, matrix::LSAME};
use crate::fortran::{Complex, Complex32, Complex64};
use crate::precision::Real;

pub(super) type Outcome<T> = Result<T, LapackError>;

// Reuse BLAS scalar, character and slice roles. LAPACK also passes integer
// work arrays and real scale factors, including for complex coefficients.
macro_rules! lapack {
    (@kind Complex32) => { f32 };
    (@kind Complex64) => { f64 };
    (@kind $r:ident) => { $r };
    (@type $t:ident,$a:ident,read) => { &[$t] };
    (@type $t:ident,$a:ident,flag) => { &mut i32 };
    (@type $t:ident,$a:ident,indices) => { &[i32] };
    (@type $t:ident,$a:ident,pivots) => { &mut [i32] };
    (@type $t:ident,$a:ident,factors) => { &[lapack!(@kind $t)] };
    (@type $t:ident,$a:ident,scales) => { &mut [lapack!(@kind $t)] };
    (@type $t:ident,$a:ident,real) => { lapack!(@kind $t) };
    (@type $t:ident,$a:ident,value) => { &mut lapack!(@kind $t) };
    (@type $t:ident,$a:ident $(,$role:ident)?) => {
        $crate::blas::access::matrix_arg!($t,$a $(,$role)?)
    };
    ($(pub fn $name:ident($($arg:ident $(:$role:ident)?),+) {
        $source:literal,$t:ident,$out:ty,$kernel:ident $(($mode:expr))?
    })+) => {
        $(#[doc=concat!("Reference LAPACK, SRC/",$source,".")]
        pub fn $name($($arg:lapack!(@type $t,$arg $(,$role)?)),+) -> Outcome<$out> {
            $kernel(stringify!($name).as_bytes(), $($mode,)? $($arg),+)
        })+
    };
}
pub(super) use lapack;

pub(super) trait Field: Scalar + Entry<<Self as Scalar>::Kind> {
    fn from_real(value: Self::Kind) -> Self;
    fn negative(self) -> Self;
    fn divide_real(self, x: Self::Kind) -> Self;
    fn abs1(self) -> Self::Kind;
}

impl<R: Real> Field for R {
    fn divide_real(self, x: R) -> Self {
        self / x
    }
    fn negative(self) -> Self {
        -self
    }
    fn from_real(value: R) -> R {
        value
    }
    fn abs1(self) -> R {
        self.abs()
    }
}

impl<R: Real> Field for Complex<R> {
    fn divide_real(self, x: R) -> Self {
        crate::blas::rotations::divide(self, x)
    }
    fn negative(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
    fn from_real(value: R) -> Self {
        Complex::from_real(value)
    }
    fn abs1(self) -> R {
        crate::blas::complex_vector::abs1(&self)
    }
}

pub(super) fn upper(name: &[u8], UPLO: u8, arg: i32) -> Outcome<bool> {
    match Region::triangle(UPLO) {
        Region::Upper => Ok(true),
        Region::Lower => Ok(false),
        _ => Err(illegal(name, -arg)),
    }
}

pub(super) fn packed_factor<T>(
    name: &[u8],
    kernel: fn(bool, usize, &mut [T]) -> Outcome<i32>,
    UPLO: u8,
    N: i32,
    AP: &mut [T],
) -> Outcome<i32> {
    let upper = upper(name, UPLO, 1)?;
    let n = nonnegative(name, N, 2)?;
    Triangle::Packed.extent(N, AP.len())?;
    kernel(upper, n, AP)
}

pub(super) fn operation(name: &[u8], TRANS: u8, arg: i32) -> Outcome<u8> {
    [b'N', b'T', b'C']
        .into_iter()
        .find(|&t| LSAME(TRANS, t))
        .ok_or_else(|| illegal(name, -arg))
}

pub(super) fn nonnegative(name: &[u8], value: i32, arg: i32) -> Outcome<usize> {
    usize::try_from(value).map_err(|_| illegal(name, -arg))
}

pub(super) fn leading(name: &[u8], ld: i32, rows: i32, arg: i32) -> Outcome<usize> {
    if ld < rows.max(1) {
        Err(illegal(name, -arg))
    } else {
        Ok(ld as usize)
    }
}

pub(super) fn width(k: i32) -> Outcome<i32> {
    k.checked_add(1).ok_or(LapackError::IntegerOverflow)
}

/// The same logical diagonal is addressed by the solve and equilibration paths.
#[derive(Clone, Copy)]
pub(super) enum Triangle {
    Dense(i32),
    Packed,
    Band(i32, i32),
}

impl Triangle {
    pub(super) fn system_shape(
        self,
        name: &[u8],
        N: i32,
        NRHS: i32,
        n_arg: i32,
    ) -> Outcome<(usize, i32)> {
        let n = nonnegative(name, N, n_arg)?;
        let rhs_arg = if let Self::Band(k, _) = self {
            nonnegative(name, k, n_arg + 1)?;
            n_arg + 2
        } else {
            n_arg + 1
        };
        nonnegative(name, NRHS, rhs_arg)?;
        self.check(name, N, rhs_arg + 2)?;
        Ok((n, rhs_arg))
    }
    pub(super) fn check(self, name: &[u8], N: i32, ld_arg: i32) -> Outcome<()> {
        match self {
            Self::Dense(ld) => {
                leading(name, ld, N, ld_arg)?;
            }
            Self::Band(kd, ld) => {
                leading(name, ld, width(kd)?, ld_arg)?;
            }
            Self::Packed => {}
        }
        Ok(())
    }
    pub(super) fn extent(self, N: i32, len: usize) -> Outcome<()> {
        match self {
            Self::Dense(ld) => matrix("A", N, N, ld, len),
            Self::Band(kd, ld) => matrix("AB", width(kd)?, N, ld, len),
            Self::Packed => storage("AP", len, packed_size(N)?),
        }
    }
    pub(super) fn singular<T: Scalar>(self, upper: bool, N: i32, a: &[T]) -> Outcome<Option<i32>> {
        self.extent(N, a.len())?;
        let n = N as usize;
        Ok((0..n)
            .find(|&j| a[self.position(upper, n, j, j)] == T::default())
            .map(|j| j as i32 + 1))
    }
    pub(super) fn position(self, upper: bool, n: usize, i: usize, j: usize) -> usize {
        match self {
            Self::Dense(ld) => i + j * ld as usize,
            Self::Band(kd, ld) => j * ld as usize + if upper { kd as usize + i - j } else { i - j },
            Self::Packed if upper => j * (j + 1) / 2 + i,
            Self::Packed => j * n - j * (j + 1) / 2 + i,
        }
    }
}

// The packed order is always by columns. In rectangular full packed (RFP)
// storage the smaller triangle folds across the opposite edge. The even
// order case has one extra row. TRANSR interchanges the two rectangle axes.
#[derive(Clone, Copy)]
struct Rectangle {
    n: usize,
    upper: bool,
    transpose: bool,
}

pub(super) fn rectangle_shape(n: usize) -> (usize, usize) {
    (n + usize::from(n % 2 == 0), n.div_ceil(2))
}

impl Rectangle {
    fn shape(self) -> (usize, usize) {
        rectangle_shape(self.n)
    }
    fn address(self, i: usize, j: usize) -> (usize, bool) {
        let (rows, cols) = self.shape();
        let split = self.n / 2;
        let extra = rows - self.n;
        let (row, col, folded) = if self.upper {
            if j < split {
                (cols + extra + j, i, true)
            } else {
                (i, j - split, false)
            }
        } else if j < cols {
            (i + extra, j, false)
        } else {
            (j - cols, i - split, true)
        };
        let index = if self.transpose {
            col + row * cols
        } else {
            row + col * rows
        };
        (index, folded != self.transpose)
    }

    // TRTTF and TFTTR follow the rectangle, including descending columns
    // for normal upper storage. The inverse map gives the dense coordinates.
    fn visit(self, mut emit: impl FnMut(usize, usize, usize, bool)) {
        let (rows, cols) = self.shape();
        let split = self.n / 2;
        let extra = rows - self.n;
        let (height, width) = if self.transpose {
            (cols, rows)
        } else {
            (rows, cols)
        };
        for block in 0..width {
            let column = if self.upper && !self.transpose {
                width - 1 - block
            } else {
                block
            };
            for offset in 0..height {
                let (row, col) = if self.transpose {
                    (column, offset)
                } else {
                    (offset, column)
                };
                let (i, j, folded) = if self.upper {
                    if row <= col + split {
                        (row, col + split, false)
                    } else {
                        (col, row - cols - extra, true)
                    }
                } else if row >= col + extra {
                    (row - extra, col, false)
                } else {
                    (col + split, row + cols, true)
                };
                emit(i, j, column * height + offset, folded != self.transpose);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Form {
    Dense(i32),
    Packed,
    Rectangle(u8),
}

fn convert<T: Scalar>(
    name: &[u8],
    UPLO: u8,
    N: i32,
    source: Form,
    X: &[T],
    target: Form,
    Y: &mut [T],
) -> Outcome<i32> {
    let transr = match (source, target) {
        (Form::Rectangle(t), _) | (_, Form::Rectangle(t)) => Some(t),
        _ => None,
    };
    let transpose = transr.is_some_and(|t| !LSAME(t, b'N'));
    if transpose && !LSAME(transr.unwrap(), if T::COMPLEX { b'C' } else { b'T' }) {
        return Err(illegal(name, -1));
    }
    let first = if transr.is_some() { 2 } else { 1 };
    let upper = upper(name, UPLO, first)?;
    let n = nonnegative(name, N, first + 1)?;
    let lda = match (source, target) {
        (Form::Dense(lda), _) => leading(name, lda, N, first + 3)?,
        (_, Form::Dense(lda)) => leading(name, lda, N, first + 4)?,
        _ => 0,
    };
    if transr.is_some() {
        N.checked_mul(width(N)?)
            .ok_or(LapackError::IntegerOverflow)?;
    }
    let nt = packed_size(N)?;
    let check = |form, len| match form {
        Form::Dense(ld) => matrix("A", N, N, ld, len),
        Form::Packed => storage("AP", len, nt),
        Form::Rectangle(_) => storage("ARF", len, nt),
    };
    check(source, X.len())?;
    check(target, Y.len())?;
    let rectangle = Rectangle {
        n,
        upper,
        transpose,
    };
    if !matches!(source, Form::Packed) && !matches!(target, Form::Packed) {
        rectangle.visit(|i, j, ij, conjugate| {
            let dense = i + j * lda;
            let (from, to) = if matches!(source, Form::Dense(_)) {
                (dense, ij)
            } else {
                (ij, dense)
            };
            Y[to] = X[from].conjugated(conjugate);
        });
    } else {
        let mut ijp = 0;
        let region = Region::triangle(UPLO);
        for j in 0..n {
            for i in region.rows(j, n, n, false) {
                let (other, conjugate) = if transr.is_some() {
                    rectangle.address(i, j)
                } else {
                    (i + j * lda, false)
                };
                let (from, to) = if matches!(source, Form::Packed) {
                    (ijp, other)
                } else {
                    (other, ijp)
                };
                Y[to] = X[from].conjugated(conjugate);
                ijp += 1;
            }
        }
    }
    Ok(0)
}

// The source places LDA immediately after A even when the full matrix
// is the destination. Keep those positions in the public interfaces.
macro_rules! adapter {
    ($vis:vis $name:ident<$t:ident:$bound:ident>($($arg:ident:$ty:ty),+) -> $out:ty, $core:ident($($value:expr),+))=>{
        $vis fn $name<$t:$bound>(name:&[u8],$($arg:$ty),+)->Outcome<$out>{
            $core(name,$($value),+)
        }
    };
}
pub(super) use adapter;
adapter!(trttp<T:Scalar>(u:u8,n:i32,a:&[T],ld:i32,p:&mut[T]) -> i32, convert(u,n,Form::Dense(ld),a,Form::Packed,p));
adapter!(tpttr<T:Scalar>(u:u8,n:i32,p:&[T],a:&mut[T],ld:i32) -> i32, convert(u,n,Form::Packed,p,Form::Dense(ld),a));
adapter!(trttf<T:Scalar>(t:u8,u:u8,n:i32,a:&[T],ld:i32,f:&mut[T]) -> i32, convert(u,n,Form::Dense(ld),a,Form::Rectangle(t),f));
adapter!(tfttr<T:Scalar>(t:u8,u:u8,n:i32,f:&[T],a:&mut[T],ld:i32) -> i32, convert(u,n,Form::Rectangle(t),f,Form::Dense(ld),a));
fn packed_conversion<T: Scalar>(
    name: &[u8],
    to_rectangle: bool,
    TRANSR: u8,
    UPLO: u8,
    N: i32,
    x: &[T],
    y: &mut [T],
) -> Outcome<i32> {
    let (p, r) = (Form::Packed, Form::Rectangle(TRANSR));
    let (source, target) = if to_rectangle { (p, r) } else { (r, p) };
    convert(name, UPLO, N, source, x, target, y)
}

// LAPMR and LAPMT mark visited cycles with the sign of the one-based
// permutation. Validate the bijection before any in-place changes.
fn permute<T>(
    _: &[u8],
    rows: bool,
    FORWRD: bool,
    M: i32,
    N: i32,
    X: &mut [T],
    LDX: i32,
    K: &mut [i32],
) -> Outcome<()> {
    let (count, span) = if rows { (M, N) } else { (N, M) };
    if count <= 1 {
        return Ok(());
    }
    matrix("X", M, N, LDX, X.len())?;
    storage("K", K.len(), count as usize)?;
    let K = &mut K[..count as usize];
    let mut seen = vec![false; K.len()];
    for &index in K.iter() {
        if index < 1 || index > count || std::mem::replace(&mut seen[index as usize - 1], true) {
            return Err(LapackError::InvalidArgument("K"));
        }
    }
    for index in K.iter_mut() {
        *index = -*index;
    }
    let mut interchange = |i: usize, j: usize| {
        let ld = LDX as usize;
        for k in 0..span.max(0) as usize {
            if rows {
                X.swap(i + k * ld, j + k * ld);
            } else {
                X.swap(k + i * ld, k + j * ld);
            }
        }
    };
    for i in 0..K.len() {
        if K[i] > 0 {
            continue;
        }
        K[i] = -K[i];
        let mut j = i;
        let mut next = K[i] as usize - 1;
        while K[next] < 0 {
            interchange(j, next);
            K[next] = -K[next];
            if FORWRD {
                j = next;
            }
            next = K[next] as usize - 1;
        }
    }
    Ok(())
}

lapack! {
    pub fn STRTTP(UPLO, N, A, LDA, AP:out) { "strttp.f", f32, i32, trttp }
    pub fn DTRTTP(UPLO, N, A, LDA, AP:out) { "dtrttp.f", f64, i32, trttp }
    pub fn CTRTTP(UPLO, N, A, LDA, AP:out) { "ctrttp.f", Complex32, i32, trttp }
    pub fn ZTRTTP(UPLO, N, A, LDA, AP:out) { "ztrttp.f", Complex64, i32, trttp }
    pub fn STPTTR(UPLO, N, AP, A:out, LDA) { "stpttr.f", f32, i32, tpttr }
    pub fn DTPTTR(UPLO, N, AP, A:out, LDA) { "dtpttr.f", f64, i32, tpttr }
    pub fn CTPTTR(UPLO, N, AP, A:out, LDA) { "ctpttr.f", Complex32, i32, tpttr }
    pub fn ZTPTTR(UPLO, N, AP, A:out, LDA) { "ztpttr.f", Complex64, i32, tpttr }
    pub fn STRTTF(TRANSR:u8, UPLO, N, A, LDA, ARF:out) { "strttf.f", f32, i32, trttf }
    pub fn DTRTTF(TRANSR:u8, UPLO, N, A, LDA, ARF:out) { "dtrttf.f", f64, i32, trttf }
    pub fn CTRTTF(TRANSR:u8, UPLO, N, A, LDA, ARF:out) { "ctrttf.f", Complex32, i32, trttf }
    pub fn ZTRTTF(TRANSR:u8, UPLO, N, A, LDA, ARF:out) { "ztrttf.f", Complex64, i32, trttf }
    pub fn STFTTR(TRANSR:u8, UPLO, N, ARF:read, A:out, LDA) { "stfttr.f", f32, i32, tfttr }
    pub fn DTFTTR(TRANSR:u8, UPLO, N, ARF:read, A:out, LDA) { "dtfttr.f", f64, i32, tfttr }
    pub fn CTFTTR(TRANSR:u8, UPLO, N, ARF:read, A:out, LDA) { "ctfttr.f", Complex32, i32, tfttr }
    pub fn ZTFTTR(TRANSR:u8, UPLO, N, ARF:read, A:out, LDA) { "ztfttr.f", Complex64, i32, tfttr }
    pub fn STPTTF(TRANSR:u8, UPLO, N, AP, ARF:out) { "stpttf.f", f32, i32, packed_conversion(true) }
    pub fn DTPTTF(TRANSR:u8, UPLO, N, AP, ARF:out) { "dtpttf.f", f64, i32, packed_conversion(true) }
    pub fn CTPTTF(TRANSR:u8, UPLO, N, AP, ARF:out) { "ctpttf.f", Complex32, i32, packed_conversion(true) }
    pub fn ZTPTTF(TRANSR:u8, UPLO, N, AP, ARF:out) { "ztpttf.f", Complex64, i32, packed_conversion(true) }
    pub fn STFTTP(TRANSR:u8, UPLO, N, ARF:read, AP:out) { "stfttp.f", f32, i32, packed_conversion(false) }
    pub fn DTFTTP(TRANSR:u8, UPLO, N, ARF:read, AP:out) { "dtfttp.f", f64, i32, packed_conversion(false) }
    pub fn CTFTTP(TRANSR:u8, UPLO, N, ARF:read, AP:out) { "ctfttp.f", Complex32, i32, packed_conversion(false) }
    pub fn ZTFTTP(TRANSR:u8, UPLO, N, ARF:read, AP:out) { "ztfttp.f", Complex64, i32, packed_conversion(false) }
    pub fn SLAPMT(FORWRD:bool, M, N, X:out, LDX, K:pivots) { "slapmt.f", f32, (), permute(false) }
    pub fn DLAPMT(FORWRD:bool, M, N, X:out, LDX, K:pivots) { "dlapmt.f", f64, (), permute(false) }
    pub fn CLAPMT(FORWRD:bool, M, N, X:out, LDX, K:pivots) { "clapmt.f", Complex32, (), permute(false) }
    pub fn ZLAPMT(FORWRD:bool, M, N, X:out, LDX, K:pivots) { "zlapmt.f", Complex64, (), permute(false) }
    pub fn SLAPMR(FORWRD:bool, M, N, X:out, LDX, K:pivots) { "slapmr.f", f32, (), permute(true) }
    pub fn DLAPMR(FORWRD:bool, M, N, X:out, LDX, K:pivots) { "dlapmr.f", f64, (), permute(true) }
    pub fn CLAPMR(FORWRD:bool, M, N, X:out, LDX, K:pivots) { "clapmr.f", Complex32, (), permute(true) }
    pub fn ZLAPMR(FORWRD:bool, M, N, X:out, LDX, K:pivots) { "zlapmr.f", Complex64, (), permute(true) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complex_rfp_preserves_unstored_entries_and_conjugates_folded_triangle() {
        let t = |re, im| Complex32 { re, im };
        let a = [t(1., 2.), t(3., 4.), t(9., 9.), t(5., 6.)];
        let mut rect = [Complex32::default(); 3];
        assert_eq!(CTRTTF(b'N', b'L', 2, &a, 2, &mut rect), Ok(0));
        assert_eq!(rect, [t(5., -6.), a[0], a[1]]);
        let mut b = [a[2]; 4];
        CTFTTR(b'N', b'L', 2, &rect, &mut b, 2).unwrap();
        assert_eq!(b, a);
        assert_eq!(
            CTRTTF(b'T', b'?', -1, &[], 0, &mut []),
            Err(illegal(b"CTRTTF", -1))
        );
    }

    #[test]
    fn permutations_restore_indices_and_reject_nonbijective_input() {
        let mut x = [2., 4., 6.];
        let mut k = [3, 1, 2];
        DLAPMT(true, 1, 3, &mut x, 1, &mut k).unwrap();
        assert_eq!(x, [6., 2., 4.]);
        assert_eq!(k, [3, 1, 2]);
        DLAPMT(false, 1, 3, &mut x, 1, &mut k).unwrap();
        assert_eq!(x, [2., 4., 6.]);
        assert_eq!(
            DLAPMT(true, 1, 3, &mut x, 1, &mut [3, 3, 1]),
            Err(LapackError::InvalidArgument("K"))
        );
    }
}
