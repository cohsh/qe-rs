// LAPACK SRC, commit 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. All rights reserved. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Absolute-value matrix products for componentwise error bounds. Each
//! non-symbolic zero receives the signed SAFE1 correction, even when the
//! floating-point result vanishes by cancellation.
#![allow(clippy::too_many_arguments, reason = "Match LAPACK interfaces")]

use super::{
    LapackError,
    aux_matrix::matrix,
    illegal,
    linear::{Field, Outcome, lapack, leading, nonnegative, width},
    lu::machine,
    storage,
};
use crate::{
    blas::matrix::LSAME,
    dense::vector_layout,
    fortran::{Complex32, Complex64},
    precision::Real,
};

const BLAS_NO_TRANS: i32 = 111;
const BLAS_TRANS: i32 = 112;
const BLAS_CONJ_TRANS: i32 = 113;
const BLAS_UPPER: i32 = 121;
const BLAS_LOWER: i32 = 122;
const TRANSPOSE: [(u8, i32); 3] = [
    (b'N', BLAS_NO_TRANS),
    (b'T', BLAS_TRANS),
    (b'C', BLAS_CONJ_TRANS),
];

fn code(input: u8, flags: &[(u8, i32)]) -> i32 {
    flags
        .iter()
        .find(|(flag, _)| LSAME(input, *flag))
        .map_or(-1, |&(_, number)| number)
}

pub fn ILATRANS(TRANS: u8) -> i32 {
    code(TRANS, &TRANSPOSE)
}

pub fn CHLA_TRANSTYPE(TRANS: i32) -> u8 {
    TRANSPOSE
        .iter()
        .find(|(_, n)| *n == TRANS)
        .map_or(b'X', |&(letter, _)| letter)
}

pub fn ILAUPLO(UPLO: u8) -> i32 {
    code(UPLO, &[(b'U', BLAS_UPPER), (b'L', BLAS_LOWER)])
}

pub fn ILADIAG(DIAG: u8) -> i32 {
    const BLAS_NON_UNIT_DIAG: i32 = 131;
    const BLAS_UNIT_DIAG: i32 = 132;
    code(DIAG, &[(b'N', BLAS_NON_UNIT_DIAG), (b'U', BLAS_UNIT_DIAG)])
}

pub fn ILAPREC(PREC: u8) -> i32 {
    const BLAS_PREC_SINGLE: i32 = 211;
    const BLAS_PREC_DOUBLE: i32 = 212;
    const BLAS_PREC_INDIGENOUS: i32 = 213;
    const BLAS_PREC_EXTRA: i32 = 214;
    code(
        PREC,
        &[
            (b'S', BLAS_PREC_SINGLE),
            (b'D', BLAS_PREC_DOUBLE),
            (b'I', BLAS_PREC_INDIGENOUS),
            (b'X', BLAS_PREC_EXTRA),
            (b'E', BLAS_PREC_EXTRA),
        ],
    )
}

#[derive(Clone, Copy)]
enum Storage {
    Dense,
    Band(i32, i32),
    Symmetric,
}

fn amv<T: Field>(
    name: &[u8],
    kind: Storage,
    mode: i32,
    M: i32,
    N: i32,
    (ALPHA, BETA): (T::Kind, T::Kind),
    (A, LDA): (&[T], i32),
    (X, INCX): (&[T], i32),
    (Y, INCY): (&mut [T::Kind], i32),
) -> Outcome<()> {
    let symmetric = matches!(kind, Storage::Symmetric);
    let rows = if symmetric {
        if !matches!(mode, BLAS_UPPER | BLAS_LOWER) {
            return Err(illegal(name, -1));
        }
        nonnegative(name, N, 2)?;
        N
    } else {
        if CHLA_TRANSTYPE(mode) == b'X' {
            return Err(illegal(name, -1));
        }
        nonnegative(name, M, 2)?;
        nonnegative(name, N, 3)?;
        if let Storage::Band(KL, KU) = kind {
            if !(0..M).contains(&KL) {
                return Err(illegal(name, -4));
            }
            if !(0..N).contains(&KU) {
                return Err(illegal(name, -5));
            }
            width(KL.checked_add(KU).ok_or(LapackError::IntegerOverflow)?)?
        } else {
            M
        }
    };
    let shift = i32::from(symmetric);
    let ld = leading(name, LDA, rows, 6 - shift)?;
    if INCX == 0 {
        return Err(illegal(name, -(8 - shift)));
    }
    if INCY == 0 {
        return Err(illegal(name, -(11 - shift)));
    }
    if M == 0 || N == 0 || (ALPHA == T::Kind::ZERO && BETA == T::Kind::ONE) {
        return Ok(());
    }
    let normal = mode == BLAS_NO_TRANS;
    let (LENX, LENY) = if normal { (N, M) } else { (M, N) };
    let (KX, dx) = vector_layout(LENX, INCX)?;
    let (KY, dy) = vector_layout(LENY, INCY)?;
    let end = |n: i32, inc: i64| ((n - 1) as i64 * inc).unsigned_abs() as usize + 1;
    storage("Y", Y.len(), end(LENY, dy))?;
    if ALPHA != T::Kind::ZERO {
        storage("X", X.len(), end(LENX, dx))?;
        matrix("A", rows, N, LDA, A.len())?;
    }
    let SAFE1 = T::Kind::from_f64(f64::from(width(N)?)) * machine::<T::Kind>(b'S');
    for I in 0..LENY as usize {
        let IY = (KY + I as i64 * dy) as usize;
        let mut SYMB_ZERO = true;
        if BETA == T::Kind::ZERO {
            Y[IY] = T::Kind::ZERO;
        } else if Y[IY] != T::Kind::ZERO {
            SYMB_ZERO = false;
            Y[IY] = BETA * Y[IY].abs();
        }
        if ALPHA != T::Kind::ZERO {
            let range = match kind {
                Storage::Band(KL, KU) => {
                    I.saturating_sub(KL as usize)..(I + KU as usize + 1).min(LENX as usize)
                }
                _ => 0..LENX as usize,
            };
            let mut JX = KX;
            for J in range {
                let pos = match kind {
                    Storage::Dense if normal => I + J * ld,
                    Storage::Dense => J + I * ld,
                    Storage::Symmetric if (mode == BLAS_UPPER) == (I <= J) => I + J * ld,
                    Storage::Symmetric => J + I * ld,
                    Storage::Band(_, KU) if normal => KU as usize + I - J + J * ld,
                    Storage::Band(KL, _) => KL as usize + J - I + I * ld,
                };
                let TEMP = A[pos].abs1();
                // The band routine restarts JX at KX for each restricted
                // row. Only unit stride indexes X by the original column J.
                let x = X[if INCX == 1 { J } else { JX as usize }];
                SYMB_ZERO &= x == T::default() || TEMP == T::Kind::ZERO;
                Y[IY] += ALPHA * x.abs1() * TEMP;
                JX += dx;
            }
        }
        if !SYMB_ZERO {
            Y[IY] += SAFE1.copysign(Y[IY]);
        }
    }
    Ok(())
}

macro_rules! product_entry {
    ($entry:ident($mode:ident,$($size:ident),+),$kind:expr,$rows:ident,$cols:ident,$a:ident,$ld:ident) => {
        fn $entry<T:Field>(name:&[u8],$mode:i32,$($size:i32,)+
            ALPHA:T::Kind,$a:&[T],$ld:i32,X:&[T],INCX:i32,
            BETA:T::Kind,Y:&mut[T::Kind],INCY:i32)->Outcome<()> {
            let error_name:&[u8]=match name {
                b"CLA_HEAMV"=>b"CHEMV", b"ZLA_HEAMV"=>b"ZHEMV", _=>name,
            };
            amv(error_name,$kind,$mode,$rows,$cols,(ALPHA,BETA),($a,$ld),(X,INCX),(Y,INCY))
        }
    }
}

product_entry!(geamv(TRANS, M, N), Storage::Dense, M, N, A, LDA);
product_entry!(
    gbamv(TRANS, M, N, KL, KU),
    Storage::Band(KL, KU),
    M,
    N,
    AB,
    LDAB
);
product_entry!(symmetric(UPLO, N), Storage::Symmetric, N, N, A, LDA);

lapack! {
    pub fn SLA_GEAMV(TRANS:i32, M, N, ALPHA:real, A, LDA, X, INCX, BETA:real, Y:scales, INCY) { "sla_geamv.f", f32, (), geamv }
    pub fn DLA_GEAMV(TRANS:i32, M, N, ALPHA:real, A, LDA, X, INCX, BETA:real, Y:scales, INCY) { "dla_geamv.f", f64, (), geamv }
    pub fn CLA_GEAMV(TRANS:i32, M, N, ALPHA:real, A, LDA, X, INCX, BETA:real, Y:scales, INCY) { "cla_geamv.f", Complex32, (), geamv }
    pub fn ZLA_GEAMV(TRANS:i32, M, N, ALPHA:real, A, LDA, X, INCX, BETA:real, Y:scales, INCY) { "zla_geamv.f", Complex64, (), geamv }
    pub fn SLA_GBAMV(TRANS:i32, M, N, KL, KU, ALPHA:real, AB:read, LDAB, X, INCX, BETA:real, Y:scales, INCY) { "sla_gbamv.f", f32, (), gbamv }
    pub fn DLA_GBAMV(TRANS:i32, M, N, KL, KU, ALPHA:real, AB:read, LDAB, X, INCX, BETA:real, Y:scales, INCY) { "dla_gbamv.f", f64, (), gbamv }
    pub fn CLA_GBAMV(TRANS:i32, M, N, KL, KU, ALPHA:real, AB:read, LDAB, X, INCX, BETA:real, Y:scales, INCY) { "cla_gbamv.f", Complex32, (), gbamv }
    pub fn ZLA_GBAMV(TRANS:i32, M, N, KL, KU, ALPHA:real, AB:read, LDAB, X, INCX, BETA:real, Y:scales, INCY) { "zla_gbamv.f", Complex64, (), gbamv }
    pub fn SLA_SYAMV(UPLO:i32, N, ALPHA:real, A, LDA, X, INCX, BETA:real, Y:scales, INCY) { "sla_syamv.f", f32, (), symmetric }
    pub fn DLA_SYAMV(UPLO:i32, N, ALPHA:real, A, LDA, X, INCX, BETA:real, Y:scales, INCY) { "dla_syamv.f", f64, (), symmetric }
    pub fn CLA_SYAMV(UPLO:i32, N, ALPHA:real, A, LDA, X, INCX, BETA:real, Y:scales, INCY) { "cla_syamv.f", Complex32, (), symmetric }
    pub fn ZLA_SYAMV(UPLO:i32, N, ALPHA:real, A, LDA, X, INCX, BETA:real, Y:scales, INCY) { "zla_syamv.f", Complex64, (), symmetric }
    pub fn CLA_HEAMV(UPLO:i32, N, ALPHA:real, A, LDA, X, INCX, BETA:real, Y:scales, INCY) { "cla_heamv.f", Complex32, (), symmetric }
    pub fn ZLA_HEAMV(UPLO:i32, N, ALPHA:real, A, LDA, X, INCX, BETA:real, Y:scales, INCY) { "zla_heamv.f", Complex64, (), symmetric }
}
