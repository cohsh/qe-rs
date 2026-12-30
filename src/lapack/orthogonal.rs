// Translated 2026-12-30 from external/lapack/SRC at
// 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. See licenses/lapack-LICENSE.

//! LAPACK plane rotations, elementary reflectors and order-two decompositions.
//! Output-only scalars are returned in source argument order. Vector strides
//! are positive, matrix storage is column major and array arguments are
//! disjoint. The scaling loops require finite magnitudes.
#![allow(
    non_snake_case,
    clippy::too_many_arguments,
    reason = "Preserve LAPACK interfaces"
)]

use super::aux_matrix::{Region, copy_matrix, matrix};
use super::complex_division::complex_ladiv;
use super::lu::machine;
use super::norms::{Entry, lapy2, lapy3};
use super::{LapackError, illegal, storage};
use crate::blas::matrix::{LSAME, MatrixError};
use crate::blas::rotations::components;
use crate::blas::{self, Dnrm2Error, Scalar, VectorError};
use crate::fortran::{Complex, Complex32, Complex64};
use crate::precision::{
    Real, complex_difference, complex_product, complex_quotient, complex_real_product, complex_sum,
    positive_extent, precision_entries, real_complex_product, square,
};
use std::cell::Cell;

type Outcome<V> = Result<V, LapackError>;

// The shared LAE2/LAEV2 path ends just before the eigenvector calculation.
struct Roots<T> {
    RT1: T,
    RT2: T,
    RT: T,
    DF: T,
    TB: T,
    AB: T,
    SGN1: i32,
}

fn roots<T: Real>(A: T, B: T, C: T) -> Roots<T> {
    let HALF = T::from_f64(0.5);
    let SM = A + C;
    let DF = A - C;
    let ADF = DF.abs();
    let TB = B + B;
    let AB = TB.abs();
    let (ACMX, ACMN) = if A.abs() > C.abs() { (A, C) } else { (C, A) };
    let RT = if ADF > AB {
        ADF * (T::ONE + square(AB / ADF)).sqrt()
    } else if ADF < AB {
        AB * (T::ONE + square(ADF / AB)).sqrt()
    } else {
        AB * T::from_f64(2.0).sqrt()
    };
    let (RT1, SGN1) = if SM < T::ZERO {
        (HALF * (SM - RT), -1)
    } else if SM > T::ZERO {
        (HALF * (SM + RT), 1)
    } else {
        (HALF * RT, 1)
    };
    let RT2 = if SM < T::ZERO || SM > T::ZERO {
        (ACMX / RT1) * ACMN - (B / RT1) * B
    } else {
        -HALF * RT
    };
    Roots {
        RT1,
        RT2,
        RT,
        DF,
        TB,
        AB,
        SGN1,
    }
}

fn lae2<T: Real>(A: T, B: T, C: T) -> (T, T) {
    let Roots { RT1, RT2, .. } = roots(A, B, C);
    (RT1, RT2)
}

fn laev2<T: Real>(A: T, B: T, C: T) -> (T, T, T, T) {
    let Roots {
        RT1,
        RT2,
        RT,
        DF,
        TB,
        AB,
        SGN1,
    } = roots(A, B, C);
    let (CS, SGN2) = if DF >= T::ZERO {
        (DF + RT, 1)
    } else {
        (DF - RT, -1)
    };
    let ACS = CS.abs();
    let (CS1, SN1) = if ACS > AB {
        let CT = -TB / CS;
        let SN1 = T::ONE / (T::ONE + CT * CT).sqrt();
        (CT * SN1, SN1)
    } else if AB == T::ZERO {
        (T::ONE, T::ZERO)
    } else {
        let TN = -CS / TB;
        let CS1 = T::ONE / (T::ONE + TN * TN).sqrt();
        (CS1, TN * CS1)
    };
    if SGN1 == SGN2 {
        (RT1, RT2, -SN1, CS1)
    } else {
        (RT1, RT2, CS1, SN1)
    }
}

fn hermitian_laev2<T: Real>(A: Complex<T>, B: Complex<T>, C: Complex<T>) -> (T, T, T, Complex<T>) {
    let AB = B.magnitude();
    let W = if AB == T::ZERO {
        Complex::from_real(T::ONE)
    } else {
        complex_quotient(B.conj(), Complex::from_real(AB))
    };
    let (RT1, RT2, CS1, S) = laev2(A.re, AB, C.re);
    (RT1, RT2, CS1, complex_real_product(W, S))
}

pub(super) fn las2<T: Real>(F: T, G: T, H: T) -> SingularValues<T> {
    let (FA, GA, HA) = (F.abs(), G.abs(), H.abs());
    let (FHMN, FHMX) = if FA < HA { (FA, HA) } else { (HA, FA) };
    if FHMN == T::ZERO {
        let SSMAX = if FHMX == T::ZERO { GA } else { lapy2(FHMX, GA) };
        return (T::ZERO, SSMAX);
    }
    let AS = T::ONE + FHMN / FHMX;
    let AT = (FHMX - FHMN) / FHMX;
    if GA < FHMX {
        let AU = square(GA / FHMX);
        let C = T::from_f64(2.0) / ((AS * AS + AU).sqrt() + (AT * AT + AU).sqrt());
        (FHMN * C, FHMX / C)
    } else {
        let AU = FHMX / GA;
        if AU == T::ZERO {
            return ((FHMN * FHMX) / GA, GA);
        }
        let C = T::ONE / ((T::ONE + square(AS * AU)).sqrt() + (T::ONE + square(AT * AU)).sqrt());
        let SSMIN = (FHMN * C) * AU;
        (SSMIN + SSMIN, GA / (C + C))
    }
}

fn lasv2<R: Real>(F: R, G: R, H: R) -> SingularSystem<R> {
    let (ZERO, ONE, TWO) = (R::ZERO, R::ONE, R::from_f64(2.0));
    let (mut FT, mut FA, mut HT, mut HA) = (F, F.abs(), H, H.abs());
    let SWAP = HA > FA;
    let mut PMAX = 1;
    if SWAP {
        PMAX = 3;
        std::mem::swap(&mut FT, &mut HT);
        std::mem::swap(&mut FA, &mut HA);
    }
    let GT = G;
    let GA = GT.abs();
    if GA > FA {
        PMAX = 2;
    }
    let (SSMIN, SSMAX, CLT, CRT, SLT, SRT) = if GA == ZERO {
        (HA, FA, ONE, ONE, ZERO, ZERO)
    } else if GA > FA && FA / GA < machine::<R>(b'E') {
        let SSMIN = if HA > ONE {
            FA / (GA / HA)
        } else {
            (FA / GA) * HA
        };
        (SSMIN, GA, ONE, FT / GT, HT / GT, ONE)
    } else {
        let D = FA - HA;
        let L = if D == FA { ONE } else { D / FA };
        let M = GT / FT;
        let T = TWO - L;
        let MM = M * M;
        let TT = T * T;
        let S = (TT + MM).sqrt();
        let R = if L == ZERO {
            M.abs()
        } else {
            (L * L + MM).sqrt()
        };
        let A = R::from_f64(0.5) * (S + R);
        let SSMIN = HA / A;
        let SSMAX = FA * A;
        let T = if MM == ZERO {
            if L == ZERO {
                TWO.copysign(FT) * ONE.copysign(GT)
            } else {
                GT / D.copysign(FT) + M / T
            }
        } else {
            (M / (S + T) + M / (R + L)) * (ONE + A)
        };
        let L = (T * T + R::from_f64(4.0)).sqrt();
        let CRT = TWO / L;
        let SRT = T / L;
        let CLT = (CRT + SRT * M) / A;
        let SLT = (HT / FT) * SRT / A;
        (SSMIN, SSMAX, CLT, CRT, SLT, SRT)
    };
    let (CSL, SNL, CSR, SNR) = if SWAP {
        (SRT, CRT, SLT, CLT)
    } else {
        (CLT, SLT, CRT, SRT)
    };
    let (X, Y, Z) = match PMAX {
        1 => (CSR, CSL, F),
        2 => (SNR, CSL, G),
        _ => (SNR, SNL, H),
    };
    let TSIGN = ONE.copysign(X) * ONE.copysign(Y) * ONE.copysign(Z);
    let SSMAX = SSMAX.copysign(TSIGN);
    let SSMIN = SSMIN.copysign(TSIGN * ONE.copysign(F) * ONE.copysign(H));
    (SSMIN, SSMAX, SNR, CSR, SNL, CSL)
}

// The singular values and optional right and left rotations are returned
// in ascending order of the source argument positions (SSMIN first).
type SingularValues<T> = (T, T);
type SingularSystem<T> = (T, T, T, T, T, T);
precision_entries! {
    pub fn SLAE2(A:f32,B:f32,C:f32) -> (f32,f32) { lae2 }
    pub fn DLAE2(A:f64,B:f64,C:f64) -> (f64,f64) { lae2 }
    pub fn SLAEV2(A:f32,B:f32,C:f32) -> (f32,f32,f32,f32) { laev2 }
    pub fn DLAEV2(A:f64,B:f64,C:f64) -> (f64,f64,f64,f64) { laev2 }
    pub fn CLAEV2(A:Complex32,B:Complex32,C:Complex32) -> (f32,f32,f32,Complex32) { hermitian_laev2 }
    pub fn ZLAEV2(A:Complex64,B:Complex64,C:Complex64) -> (f64,f64,f64,Complex64) { hermitian_laev2 }
    pub fn SLAS2(F:f32,G:f32,H:f32) -> SingularValues<f32> { las2 }
    pub fn DLAS2(F:f64,G:f64,H:f64) -> SingularValues<f64> { las2 }
    pub fn SLASV2(F:f32,G:f32,H:f32) -> SingularSystem<f32> { lasv2 }
    pub fn DLASV2(F:f64,G:f64,H:f64) -> SingularSystem<f64> { lasv2 }
}

// Precision-specific intrinsics and existing BLAS bindings. Compute SAFMN2
// in the working precision before converting its exponent to INTEGER.
trait Kernel: Real {
    fn safmn2() -> Self;
    const NRM2: fn(i32, &[Self], i32) -> Result<Self, Dnrm2Error>;
    const SCAL: fn(i32, Self, &mut [Self], i32) -> Result<(), VectorError>;
    const CNRM2: fn(i32, &[Complex<Self>], i32) -> Result<Self, VectorError>;
    const CSCAL: ComplexScale<Self, Complex<Self>>;
    const RSCAL: ComplexScale<Self, Self>;
    const GEMM: Gemm<Self>;
}
type ComplexScale<T, V> = fn(i32, &Cell<V>, &[Cell<Complex<T>>], i32) -> Result<(), VectorError>;
pub(super) type Gemm<T> =
    fn(u8, u8, i32, i32, i32, T, &[T], i32, &[T], i32, T, &mut [T], i32) -> Result<(), MatrixError>;

macro_rules! kernels {
    ($r:ty,$n:ident,$s:ident,$cn:ident,$cs:ident,$rs:ident,$gemm:ident) => {
        impl Kernel for $r {
            fn safmn2() -> Self {
                let (SAFMIN, EPS, BASE) = (
                    machine::<Self>(b'S'),
                    machine::<Self>(b'E'),
                    machine::<Self>(b'B'),
                );
                BASE.powi(((SAFMIN / EPS).ln() / BASE.ln() / 2.0) as i32)
            }
            const NRM2: fn(i32, &[Self], i32) -> Result<Self, Dnrm2Error> = blas::$n;
            const SCAL: fn(i32, Self, &mut [Self], i32) -> Result<(), VectorError> = blas::$s;
            const CNRM2: fn(i32, &[Complex<Self>], i32) -> Result<Self, VectorError> =
                blas::complex_vector::$cn;
            const CSCAL: ComplexScale<Self, Complex<Self>> = blas::complex_update::$cs;
            const RSCAL: ComplexScale<Self, Self> = blas::complex_update::$rs;
            const GEMM: Gemm<Self> = blas::matrix::$gemm;
        }
    };
}
kernels!(f32, SNRM2, SSCAL, SCNRM2, CSCAL, CSSCAL, SGEMM);
kernels!(f64, DNRM2, DSCAL, DZNRM2, ZSCAL, ZDSCAL, DGEMM);

// Real rotations recompute the magnitude after each pass. Complex rotations
// multiply SCALE directly. Keep the inverse factor and the number of passes
// so R can be restored by the original sequence of multiplications.
struct Scaled<V, T> {
    F: V,
    G: V,
    COUNT: usize,
    factor: T,
}

fn scale_pair<T: Kernel, V: Copy>(
    mut F: V,
    mut G: V,
    mut SCALE: T,
    SAFMN2: T,
    multiply: impl Fn(V, T) -> V,
    measure: impl Fn(V, V, T, T) -> T,
) -> Outcome<Scaled<V, T>> {
    let SAFMX2 = T::ONE / SAFMN2;
    if !SCALE.is_finite() || SCALE == T::ZERO {
        return Err(LapackError::InvalidArgument("rotation scale"));
    }
    let down = SCALE >= SAFMX2;
    let (step, factor) = if down {
        (SAFMN2, SAFMX2)
    } else {
        (SAFMX2, SAFMN2)
    };
    let mut COUNT = 0;
    while if down {
        SCALE >= SAFMX2
    } else {
        SCALE <= SAFMN2
    } {
        COUNT += 1;
        F = multiply(F, step);
        G = multiply(G, step);
        SCALE = measure(F, G, SCALE, step);
    }
    Ok(Scaled {
        F,
        G,
        COUNT,
        factor,
    })
}

fn real_rotation<T: Kernel>(F: T, G: T, positive: bool) -> Outcome<(T, T, T)> {
    if G == T::ZERO {
        return Ok(if positive {
            (T::ONE.copysign(F), T::ZERO, F.abs())
        } else {
            (T::ONE, T::ZERO, F)
        });
    }
    if F == T::ZERO {
        return Ok(if positive {
            (T::ZERO, T::ONE.copysign(G), G.abs())
        } else {
            (T::ZERO, T::ONE, G)
        });
    }
    let Scaled {
        F: F1,
        G: G1,
        COUNT,
        factor,
    } = scale_pair(
        F,
        G,
        F.abs().max(G.abs()),
        T::safmn2(),
        |x, y| x * y,
        |x, y, _, _| x.abs().max(y.abs()),
    )?;
    let mut R = (square(F1) + square(G1)).sqrt();
    let CS = F1 / R;
    let SN = G1 / R;
    for _ in 0..COUNT {
        R *= factor;
    }
    let reverse = if positive {
        R < T::ZERO
    } else {
        F.abs() > G.abs() && CS < T::ZERO
    };
    Ok(if reverse { (-CS, -SN, -R) } else { (CS, SN, R) })
}

fn lartgs<T: Kernel>(X: T, Y: T, SIGMA: T) -> Outcome<(T, T)> {
    let THRESH = machine::<T>(b'E');
    let (Z, W) = if (SIGMA == T::ZERO && X.abs() < THRESH) || (X.abs() == SIGMA && Y == T::ZERO) {
        (T::ZERO, T::ZERO)
    } else if SIGMA == T::ZERO {
        if X >= T::ZERO { (X, Y) } else { (-X, -Y) }
    } else if X.abs() < THRESH {
        (-SIGMA * SIGMA, T::ZERO)
    } else {
        let S = if X >= T::ZERO { T::ONE } else { -T::ONE };
        (S * (X.abs() - SIGMA) * (S + SIGMA / X), S * Y)
    };
    let (SN, CS, _) = real_rotation(W, Z, true)?;
    Ok((CS, SN))
}

type ComplexRotation<T> = (T, Complex<T>, Complex<T>);

// CLARGV/ZLARGV use this same kernel, except for LARTG's tiny NaN test.
fn complex_lartg<T: Kernel>(
    F: Complex<T>,
    G: Complex<T>,
    single: bool,
) -> Outcome<ComplexRotation<T>> {
    use crate::blas::rotations::divide;
    let ABS1 = |x: Complex<T>| x.re.abs().max(x.im.abs());
    let ABSSQ = |x: Complex<T>| square(x.re) + square(x.im);
    let SAFMIN = machine::<T>(b'S');
    let SAFMN2 = T::safmn2();
    let SAFMX2 = T::ONE / SAFMN2;
    let SCALE = ABS1(F).max(ABS1(G));
    let CZERO = Complex::from_real(T::ZERO);
    if SCALE <= SAFMN2 && (G == CZERO || (single && G.magnitude().is_nan())) {
        return Ok((T::ONE, CZERO, F));
    }
    let Scaled {
        F: FS,
        G: GS,
        COUNT,
        factor,
    } = scale_pair(F, G, SCALE, SAFMN2, complex_real_product, |_, _, s, t| {
        s * t
    })?;
    let F2 = ABSSQ(FS);
    let G2 = ABSSQ(GS);
    if F2 <= G2.max(T::ONE) * SAFMIN {
        if F == CZERO {
            let R = Complex::from_real(lapy2(G.re, G.im));
            let D = lapy2(GS.re, GS.im);
            return Ok((T::ZERO, divide(GS.conj(), D), R));
        }
        let F2S = lapy2(FS.re, FS.im);
        let G2S = G2.sqrt();
        let CS = F2S / G2S;
        let FF = if ABS1(F) > T::ONE {
            F
        } else {
            Complex {
                re: SAFMX2 * F.re,
                im: SAFMX2 * F.im,
            }
        };
        let D = lapy2(FF.re, FF.im);
        let FF = divide(FF, D);
        let SN = complex_product(FF, divide(GS.conj(), G2S));
        let R = complex_sum(real_complex_product(CS, F), complex_product(SN, G));
        Ok((CS, SN, R))
    } else {
        let F2S = (T::ONE + G2 / F2).sqrt();
        let mut R = Complex {
            re: F2S * FS.re,
            im: F2S * FS.im,
        };
        let CS = T::ONE / F2S;
        let D = F2 + G2;
        let SN = complex_product(divide(R, D), GS.conj());
        for _ in 0..COUNT {
            R = complex_real_product(R, factor);
        }
        Ok((CS, SN, R))
    }
}

fn unitary_lartg<T: Kernel>(F: Complex<T>, G: Complex<T>) -> Outcome<ComplexRotation<T>> {
    complex_lartg(F, G, true)
}

// The positive-radius option changes both the zero cases and the sign test.
macro_rules! real_generators {
    ($(pub fn $name:ident($f:ident,$g:ident:$r:ty) { $positive:literal })+) => {
        $(pub fn $name($f:$r,$g:$r) -> Outcome<($r,$r,$r)> {
            real_rotation($f,$g,$positive)
        })+
    }
}
real_generators! {
    pub fn SLARTG(F,G:f32) { false }
    pub fn DLARTG(F,G:f64) { false }
    pub fn SLARTGP(F,G:f32) { true }
    pub fn DLARTGP(F,G:f64) { true }
}
precision_entries! {
    pub fn CLARTG(F:Complex32,G:Complex32) -> Outcome<ComplexRotation<f32>> { unitary_lartg }
    pub fn ZLARTG(F:Complex64,G:Complex64) -> Outcome<ComplexRotation<f64>> { unitary_lartg }
    pub fn SLARTGS(X:f32,Y:f32,SIGMA:f32) -> Outcome<(f32,f32)> { lartgs }
    pub fn DLARTGS(X:f64,Y:f64,SIGMA:f64) -> Outcome<(f64,f64)> { lartgs }
}

// The real vector generator chooses a different sign convention from LARTG.
// A complex plane can have a complex sine, while LASR always has a real sine.
trait Plane<T: Kernel>: Scalar<Kind = T> {
    const LASR: &'static [u8];
    fn generate(F: Self, G: Self) -> Outcome<(T, Self, Self)>;
    fn apply(C: T, S: Self, X: Self, Y: Self) -> (Self, Self);
    fn both(CI: T, SI: Self, XI: Self, YI: Self, ZI: Self) -> (Self, Self, Self);
    fn coefficient(value: T) -> Self;
}

impl<R: Kernel> Plane<R> for R {
    const LASR: &'static [u8] = if size_of::<R>() == 4 {
        b"SLASR "
    } else {
        b"DLASR "
    };
    fn generate(F: R, G: R) -> Outcome<(R, R, R)> {
        if G == R::ZERO {
            return Ok((R::ONE, G, F));
        }
        if F == R::ZERO {
            return Ok((R::ZERO, R::ONE, G));
        }
        let larger = F.abs() > G.abs();
        let (small, large) = if larger { (G, F) } else { (F, G) };
        let T = small / large;
        let TT = (R::ONE + T * T).sqrt();
        let U = R::ONE / TT;
        let V = T * U;
        let X = large * TT;
        Ok(if larger { (U, V, X) } else { (V, U, X) })
    }
    fn apply(C: R, S: R, X: R, Y: R) -> (R, R) {
        components(C, S, X, Y)
    }
    fn both(CI: R, SI: R, XI: R, YI: R, ZI: R) -> (R, R, R) {
        let T1 = SI * ZI;
        let T2 = CI * ZI;
        let T3 = T2 - SI * XI;
        let T4 = T2 + SI * YI;
        let T5 = CI * XI + T1;
        let T6 = CI * YI - T1;
        (CI * T5 + SI * T4, CI * T6 - SI * T3, CI * T4 - SI * T5)
    }
    fn coefficient(value: R) -> R {
        value
    }
}

impl<R: Kernel> Plane<R> for Complex<R> {
    const LASR: &'static [u8] = if size_of::<R>() == 4 {
        b"CLASR "
    } else {
        b"ZLASR "
    };
    fn generate(F: Self, G: Self) -> Outcome<ComplexRotation<R>> {
        complex_lartg(F, G, false)
    }
    fn apply(C: R, S: Self, X: Self, Y: Self) -> (Self, Self) {
        (
            complex_sum(real_complex_product(C, X), complex_product(S, Y)),
            complex_difference(real_complex_product(C, Y), complex_product(S.conj(), X)),
        )
    }
    fn both(CI: R, SI: Self, XI: Self, YI: Self, ZI: Self) -> (Self, Self, Self) {
        let (XI, YI) = (XI.re, YI.re);
        let (SIR, SII) = (SI.re, SI.im);
        let Complex { re: T1R, im: T1I } = complex_product(SI, ZI);
        let T2 = real_complex_product(CI, ZI);
        let T3 = complex_difference(T2, complex_real_product(SI.conj(), XI));
        let T4 = complex_sum(T2.conj(), complex_real_product(SI, YI));
        let T5 = CI * XI + T1R;
        let T6 = CI * YI - T1R;
        let X = CI * T5 + (SIR * T4.re + SII * T4.im);
        let Y = CI * T6 - (SIR * T3.re - SII * T3.im);
        let Z = complex_sum(
            real_complex_product(CI, T3),
            complex_product(SI.conj(), Complex { re: T6, im: T1I }),
        );
        (Self::from_real(X), Self::from_real(Y), Z)
    }
    fn coefficient(value: R) -> Self {
        Self::from_real(value)
    }
}

// Each source loop increments the index once more after its final access.
pub(super) fn stride(name: &'static str, N: i32, inc: i32, len: usize) -> Outcome<usize> {
    if N <= 0 {
        return Ok(0);
    }
    if inc <= 0 {
        return Err(LapackError::InvalidArgument(name));
    }
    let last = positive_extent(N, inc).ok_or(LapackError::IntegerOverflow)?;
    storage(name, len, last)?;
    N.checked_mul(inc)
        .and_then(|i| i.checked_add(1))
        .ok_or(LapackError::IntegerOverflow)?;
    Ok(inc as usize)
}

fn indices(
    N: i32,
    X: (i32, usize),
    Y: (i32, usize),
    C: (i32, usize),
) -> Outcome<impl Iterator<Item = (usize, usize, usize)>> {
    let dx = stride("x", N, X.0, X.1)?;
    let dy = stride("y", N, Y.0, Y.1)?;
    let dc = stride("c", N, C.0, C.1)?;
    Ok((0..N.max(0) as usize).map(move |i| (i * dx, i * dy, i * dc)))
}

fn largv<R: Kernel, V: Plane<R>>(
    N: i32,
    X: &mut [V],
    INCX: i32,
    Y: &mut [V],
    INCY: i32,
    C: &mut [R],
    INCC: i32,
) -> Outcome<()> {
    for (IX, IY, IC) in indices(N, (INCX, X.len()), (INCY, Y.len()), (INCC, C.len()))? {
        (C[IC], Y[IY], X[IX]) = V::generate(X[IX], Y[IY])?;
    }
    Ok(())
}

fn lartv<R: Kernel, V: Plane<R>>(
    N: i32,
    X: &mut [V],
    INCX: i32,
    Y: &mut [V],
    INCY: i32,
    C: &[R],
    S: &[V],
    INCC: i32,
) -> Outcome<()> {
    let positions = indices(N, (INCX, X.len()), (INCY, Y.len()), (INCC, C.len()))?;
    stride("s", N, INCC, S.len())?;
    for (IX, IY, IC) in positions {
        (X[IX], Y[IY]) = V::apply(C[IC], S[IC], X[IX], Y[IY]);
    }
    Ok(())
}

fn lar2v<R: Kernel, V: Plane<R>>(
    N: i32,
    X: &mut [V],
    Y: &mut [V],
    Z: &mut [V],
    INCX: i32,
    C: &[R],
    S: &[V],
    INCC: i32,
) -> Outcome<()> {
    let dx = stride("x", N, INCX, X.len())?;
    stride("y", N, INCX, Y.len())?;
    stride("z", N, INCX, Z.len())?;
    let dc = stride("c", N, INCC, C.len())?;
    stride("s", N, INCC, S.len())?;
    for i in 0..N.max(0) as usize {
        let (IX, IC) = (i * dx, i * dc);
        (X[IX], Y[IX], Z[IX]) = V::both(C[IC], S[IC], X[IX], Y[IX], Z[IX]);
    }
    Ok(())
}

fn lasr<R: Kernel, V: Plane<R>>(
    SIDE: u8,
    PIVOT: u8,
    DIRECT: u8,
    M: i32,
    N: i32,
    C: &[R],
    S: &[R],
    A: &mut [V],
    LDA: i32,
) -> Outcome<()> {
    let left = LSAME(SIDE, b'L');
    let top = LSAME(PIVOT, b'T');
    let bottom = LSAME(PIVOT, b'B');
    let forward = LSAME(DIRECT, b'F');
    let INFO = if !(left || LSAME(SIDE, b'R')) {
        1
    } else if !(LSAME(PIVOT, b'V') || top || bottom) {
        2
    } else if !(forward || LSAME(DIRECT, b'B')) {
        3
    } else if M < 0 {
        4
    } else if N < 0 {
        5
    } else if LDA < M.max(1) {
        9
    } else {
        0
    };
    if INFO != 0 {
        return Err(illegal(V::LASR, -INFO));
    }
    if M == 0 || N == 0 {
        return Ok(());
    }
    let (order, lines, step, pitch) = if left {
        (M as usize, N as usize, 1, LDA as usize)
    } else {
        (N as usize, M as usize, LDA as usize, 1)
    };
    if order == 1 {
        return Ok(());
    }
    storage("c", C.len(), order - 1)?;
    storage("s", S.len(), order - 1)?;
    matrix("a", M, N, LDA, A.len())?;
    for k in 0..order - 1 {
        let J = if forward { k } else { order - 2 - k };
        let (CTEMP, STEMP) = (C[J], S[J]);
        if CTEMP == R::ONE && STEMP == R::ZERO {
            continue;
        }
        // CLASR and ZLASR promote each real coefficient to complex before
        // multiplication. The zero cross terms affect signed zeros.
        let CTEMP = V::coefficient(CTEMP);
        let STEMP = V::coefficient(STEMP);
        let first = if top { 0 } else { J };
        let second = if bottom { order - 1 } else { J + 1 };
        for I in 0..lines {
            let x = first * step + I * pitch;
            let y = second * step + I * pitch;
            let (X, Y) = (A[x], A[y]);
            let upper = || STEMP.times(Y).plus(CTEMP.times(X));
            let lower = || CTEMP.times(Y).minus(STEMP.times(X));
            if bottom {
                A[x] = upper();
                A[y] = lower();
            } else {
                A[y] = lower();
                A[x] = upper();
            }
        }
    }
    Ok(())
}

precision_entries! {
    pub fn SLARGV(N:i32,X:&mut [f32],INCX:i32,Y:&mut [f32],INCY:i32,C:&mut [f32],INCC:i32) -> Outcome<()> { largv }
    pub fn DLARGV(N:i32,X:&mut [f64],INCX:i32,Y:&mut [f64],INCY:i32,C:&mut [f64],INCC:i32) -> Outcome<()> { largv }
    pub fn CLARGV(N:i32,X:&mut [Complex32],INCX:i32,Y:&mut [Complex32],INCY:i32,C:&mut [f32],INCC:i32) -> Outcome<()> { largv }
    pub fn ZLARGV(N:i32,X:&mut [Complex64],INCX:i32,Y:&mut [Complex64],INCY:i32,C:&mut [f64],INCC:i32) -> Outcome<()> { largv }
    pub fn SLARTV(N:i32,X:&mut [f32],INCX:i32,Y:&mut [f32],INCY:i32,C:&[f32],S:&[f32],INCC:i32) -> Outcome<()> { lartv }
    pub fn DLARTV(N:i32,X:&mut [f64],INCX:i32,Y:&mut [f64],INCY:i32,C:&[f64],S:&[f64],INCC:i32) -> Outcome<()> { lartv }
    pub fn CLARTV(N:i32,X:&mut [Complex32],INCX:i32,Y:&mut [Complex32],INCY:i32,C:&[f32],S:&[Complex32],INCC:i32) -> Outcome<()> { lartv }
    pub fn ZLARTV(N:i32,X:&mut [Complex64],INCX:i32,Y:&mut [Complex64],INCY:i32,C:&[f64],S:&[Complex64],INCC:i32) -> Outcome<()> { lartv }
    pub fn SLAR2V(N:i32,X:&mut [f32],Y:&mut [f32],Z:&mut [f32],INCX:i32,C:&[f32],S:&[f32],INCC:i32) -> Outcome<()> { lar2v }
    pub fn DLAR2V(N:i32,X:&mut [f64],Y:&mut [f64],Z:&mut [f64],INCX:i32,C:&[f64],S:&[f64],INCC:i32) -> Outcome<()> { lar2v }
    pub fn CLAR2V(N:i32,X:&mut [Complex32],Y:&mut [Complex32],Z:&mut [Complex32],INCX:i32,C:&[f32],S:&[Complex32],INCC:i32) -> Outcome<()> { lar2v }
    pub fn ZLAR2V(N:i32,X:&mut [Complex64],Y:&mut [Complex64],Z:&mut [Complex64],INCX:i32,C:&[f64],S:&[Complex64],INCC:i32) -> Outcome<()> { lar2v }
}
macro_rules! rotate_matrices {
    ($(pub fn $name:ident($side:ident,$pivot:ident,$direct:ident,$m:ident,$n:ident,$c:ident,$s:ident:&[$r:ty],$a:ident:&mut [$t:ty],$ld:ident) {$kernel:ident})+) => {
        $(pub fn $name($side:u8,$pivot:u8,$direct:u8,$m:i32,$n:i32,$c:&[$r],$s:&[$r],$a:&mut [$t],$ld:i32) -> Outcome<()> {
            $kernel($side,$pivot,$direct,$m,$n,$c,$s,$a,$ld)
        })+
    }
}
rotate_matrices! {
    pub fn SLASR(SIDE,PIVOT,DIRECT,M,N,C,S:&[f32],A:&mut [f32],LDA) { lasr }
    pub fn DLASR(SIDE,PIVOT,DIRECT,M,N,C,S:&[f64],A:&mut [f64],LDA) { lasr }
    pub fn CLASR(SIDE,PIVOT,DIRECT,M,N,C,S:&[f32],A:&mut [Complex32],LDA) { lasr }
    pub fn ZLASR(SIDE,PIVOT,DIRECT,M,N,C,S:&[f64],A:&mut [Complex64],LDA) { lasr }
}

// LARFG uses a real BETA even in the complex case. Keep the scaling and
// the 20-pass bound together, dispatching only the type-specific BLAS calls.
trait Reflector<R: Kernel>: Entry<R> {
    const QUICK: i32;
    fn pack(re: R, im: R) -> Self;
    fn imaginary(self) -> R;
    fn norm(N: i32, X: &[Self], INCX: i32) -> Outcome<R>;
    fn length(ALPHR: R, ALPHI: R, XNORM: R) -> R;
    fn rescale(N: i32, RSAFMN: R, X: &mut [Self], INCX: i32) -> Result<(), VectorError>;
    fn finish(
        N: i32,
        ALPHR: R,
        ALPHI: R,
        BETA: R,
        X: &mut [Self],
        INCX: i32,
    ) -> Result<(), VectorError>;
}

impl<R: Kernel> Reflector<R> for R {
    const QUICK: i32 = 1;
    fn pack(re: R, _: R) -> R {
        re
    }
    fn imaginary(self) -> R {
        R::ZERO
    }
    fn norm(N: i32, X: &[R], INCX: i32) -> Outcome<R> {
        (R::NRM2)(N, X, INCX).map_err(|e| match e {
            Dnrm2Error::IndexOverflow { .. } => LapackError::IntegerOverflow,
            Dnrm2Error::Bounds { required, actual } => LapackError::InsufficientStorage {
                array: "x",
                required,
                actual,
            },
        })
    }
    fn length(ALPHR: R, _: R, XNORM: R) -> R {
        lapy2(ALPHR, XNORM)
    }
    fn rescale(N: i32, RSAFMN: R, X: &mut [R], INCX: i32) -> Result<(), VectorError> {
        (R::SCAL)(N, RSAFMN, X, INCX)
    }
    fn finish(N: i32, ALPHR: R, _: R, BETA: R, X: &mut [R], INCX: i32) -> Result<(), VectorError> {
        (R::SCAL)(N, R::ONE / (ALPHR - BETA), X, INCX)
    }
}

impl<R: Kernel> Reflector<R> for Complex<R> {
    const QUICK: i32 = 0;
    fn pack(re: R, im: R) -> Self {
        Self { re, im }
    }
    fn imaginary(self) -> R {
        self.im
    }
    fn norm(N: i32, X: &[Self], INCX: i32) -> Outcome<R> {
        Ok((R::CNRM2)(N, X, INCX)?)
    }
    fn length(ALPHR: R, ALPHI: R, XNORM: R) -> R {
        lapy3(ALPHR, ALPHI, XNORM)
    }
    fn rescale(N: i32, RSAFMN: R, X: &mut [Self], INCX: i32) -> Result<(), VectorError> {
        (R::RSCAL)(
            N,
            &Cell::new(RSAFMN),
            Cell::from_mut(X).as_slice_of_cells(),
            INCX,
        )
    }
    fn finish(
        N: i32,
        ALPHR: R,
        ALPHI: R,
        BETA: R,
        X: &mut [Self],
        INCX: i32,
    ) -> Result<(), VectorError> {
        let ALPHA = complex_ladiv(
            Self::from_real(R::ONE),
            Self {
                re: ALPHR - BETA,
                im: ALPHI,
            },
        );
        (R::CSCAL)(
            N,
            &Cell::new(ALPHA),
            Cell::from_mut(X).as_slice_of_cells(),
            INCX,
        )
    }
}

fn larfg<R: Kernel, V: Reflector<R>>(N: i32, ALPHA: &mut V, X: &mut [V], INCX: i32) -> Outcome<V> {
    let zero = V::pack(R::ZERO, R::ZERO);
    if N <= V::QUICK {
        return Ok(zero);
    }
    if INCX <= 0 {
        return Err(LapackError::InvalidArgument("INCX"));
    }
    let mut XNORM = V::norm(N - 1, X, INCX)?;
    let (mut ALPHR, mut ALPHI) = (ALPHA.real(), ALPHA.imaginary());
    if XNORM == R::ZERO && ALPHI == R::ZERO {
        return Ok(zero);
    }
    let beta = |x, y, norm| -V::length(x, y, norm).copysign(x);
    let mut BETA = beta(ALPHR, ALPHI, XNORM);
    let SAFMIN = machine::<R>(b'S') / machine::<R>(b'E');
    let mut KNT = 0;
    if BETA.abs() < SAFMIN {
        let RSAFMN = R::ONE / SAFMIN;
        while BETA.abs() < SAFMIN && KNT < 20 {
            KNT += 1;
            V::rescale(N - 1, RSAFMN, X, INCX)?;
            BETA *= RSAFMN;
            ALPHI *= RSAFMN;
            ALPHR *= RSAFMN;
        }
        XNORM = V::norm(N - 1, X, INCX)?;
        BETA = beta(ALPHR, ALPHI, XNORM);
    }
    let TAU = V::pack((BETA - ALPHR) / BETA, -ALPHI / BETA);
    V::finish(N - 1, ALPHR, ALPHI, BETA, X, INCX)?;
    for _ in 0..KNT {
        BETA *= SAFMIN;
    }
    *ALPHA = V::pack(BETA, R::ZERO);
    Ok(TAU)
}

precision_entries! {
    pub fn SLARFG(N:i32,ALPHA:&mut f32,X:&mut [f32],INCX:i32) -> Outcome<f32> { larfg }
    pub fn DLARFG(N:i32,ALPHA:&mut f64,X:&mut [f64],INCX:i32) -> Outcome<f64> { larfg }
    pub fn CLARFG(N:i32,ALPHA:&mut Complex32,X:&mut [Complex32],INCX:i32) -> Outcome<Complex32> { larfg }
    pub fn ZLARFG(N:i32,ALPHA:&mut Complex64,X:&mut [Complex64],INCX:i32) -> Outcome<Complex64> { larfg }
}

fn lacp2<T: Real>(
    UPLO: u8,
    M: i32,
    N: i32,
    A: &[T],
    LDA: i32,
    B: &mut [Complex<T>],
    LDB: i32,
) -> Outcome<()> {
    copy_matrix(Region::triangle(UPLO), M, N, A, LDA, B, LDB, |x| {
        Some(Complex::from_real(x))
    })?;
    Ok(())
}

// LACRM and LARCM pack one complex component at a time into RWORK.
// Their real multiplier is square, of order N on the right or M on the left.
fn mixed_product<T: Kernel>(
    M: i32,
    N: i32,
    (Z, LDZ): (&[Complex<T>], i32),
    (D, LDD): (&[T], i32),
    C: &mut [Complex<T>],
    LDC: i32,
    RWORK: &mut [T],
    left: bool,
) -> Outcome<()> {
    if M == 0 || N == 0 {
        return Ok(());
    }
    if M < 0 || N < 0 {
        return Err(LapackError::InvalidArgument("matrix extent"));
    }
    let K = if left { M } else { N };
    matrix(if left { "b" } else { "a" }, M, N, LDZ, Z.len())?;
    matrix(if left { "a" } else { "b" }, K, K, LDD, D.len())?;
    matrix("c", M, N, LDC, C.len())?;
    let L = M.checked_mul(N).ok_or(LapackError::IntegerOverflow)?;
    let required = L.checked_mul(2).ok_or(LapackError::IntegerOverflow)?;
    storage("rwork", RWORK.len(), required as usize)?;
    let (packed, product) = RWORK.split_at_mut(L as usize);
    let entries =
        || (0..N as usize).flat_map(|J| (0..M as usize).map(move |I| (I, J, I + J * M as usize)));
    for imaginary in [false, true] {
        for (I, J, k) in entries() {
            let value = Z[I + J * LDZ as usize];
            packed[k] = if imaginary { value.im } else { value.re };
        }
        let (A, LDA, B, LDB) = if left {
            (D, LDD, &*packed, M)
        } else {
            (&*packed, M, D, LDD)
        };
        (T::GEMM)(
            b'N',
            b'N',
            M,
            N,
            K,
            T::ONE,
            A,
            LDA,
            B,
            LDB,
            T::ZERO,
            product,
            M,
        )?;
        for (I, J, k) in entries() {
            let value = &mut C[I + J * LDC as usize];
            if imaginary {
                value.im = product[k];
            } else {
                *value = Complex::from_real(product[k]);
            }
        }
    }
    Ok(())
}

fn lacrm<T: Kernel>(
    M: i32,
    N: i32,
    A: &[Complex<T>],
    LDA: i32,
    B: &[T],
    LDB: i32,
    C: &mut [Complex<T>],
    LDC: i32,
    RWORK: &mut [T],
) -> Outcome<()> {
    mixed_product(M, N, (A, LDA), (B, LDB), C, LDC, RWORK, false)
}
fn larcm<T: Kernel>(
    M: i32,
    N: i32,
    A: &[T],
    LDA: i32,
    B: &[Complex<T>],
    LDB: i32,
    C: &mut [Complex<T>],
    LDC: i32,
    RWORK: &mut [T],
) -> Outcome<()> {
    mixed_product(M, N, (B, LDB), (A, LDA), C, LDC, RWORK, true)
}

precision_entries! {
    pub fn CLACP2(UPLO:u8,M:i32,N:i32,A:&[f32],LDA:i32,B:&mut [Complex32],LDB:i32) -> Outcome<()> { lacp2 }
    pub fn ZLACP2(UPLO:u8,M:i32,N:i32,A:&[f64],LDA:i32,B:&mut [Complex64],LDB:i32) -> Outcome<()> { lacp2 }
    pub fn CLACRM(M:i32,N:i32,A:&[Complex32],LDA:i32,B:&[f32],LDB:i32,C:&mut [Complex32],LDC:i32,RWORK:&mut [f32]) -> Outcome<()> { lacrm }
    pub fn ZLACRM(M:i32,N:i32,A:&[Complex64],LDA:i32,B:&[f64],LDB:i32,C:&mut [Complex64],LDC:i32,RWORK:&mut [f64]) -> Outcome<()> { lacrm }
    pub fn CLARCM(M:i32,N:i32,A:&[f32],LDA:i32,B:&[Complex32],LDB:i32,C:&mut [Complex32],LDC:i32,RWORK:&mut [f32]) -> Outcome<()> { larcm }
    pub fn ZLARCM(M:i32,N:i32,A:&[f64],LDA:i32,B:&[Complex64],LDB:i32,C:&mut [Complex64],LDC:i32,RWORK:&mut [f64]) -> Outcome<()> { larcm }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigenvalues_and_signed_singular_values_keep_their_source_order() {
        let (rt1, rt2, cs, sn) = DLAEV2(4., 3., -4.);
        assert_eq!((rt1, rt2), (5., -5.));
        assert_eq!(DLAE2(4., 3., -4.), (rt1, rt2));
        assert!((4. * cs + 3. * sn - rt1 * cs).abs() < 2e-15);
        assert_eq!(SLAS2(0., 3., 4.), (0., 5.));
        let (small, large, ..) = SLASV2(2., 0., -4.);
        assert_eq!((small, large), (2., -4.));
    }

    #[test]
    fn rotation_signs_and_scaling_cover_both_extremes() {
        assert_eq!(DLARTG(-4., 3.).unwrap(), (0.8, -0.6, -5.));
        assert_eq!(DLARTGP(-4., 3.).unwrap(), (-0.8, 0.6, 5.));
        assert_eq!(SLARTGS(3., 0., 3.).unwrap(), (0., 1.));
        assert_eq!(SLARTGP(-0., 0.).unwrap().0, -1.);
        for scale in [2f64.powi(-1010), 2f64.powi(1000)] {
            let (c, s, r) = DLARTG(3. * scale, 4. * scale).unwrap();
            assert_eq!((c, s, r), (0.6, 0.8, 5. * scale));
        }
        assert!(DLARTG(f64::INFINITY, 1.).is_err());
    }

    #[test]
    fn reflectors_preserve_stride_gaps_and_remove_complex_phase() {
        let mut alpha = 3.;
        let mut x = [4., -9., 0.];
        assert_eq!(DLARFG(3, &mut alpha, &mut x, 2).unwrap(), 1.6);
        assert_eq!((alpha, x), (-5., [0.5, -9., 0.]));
        let mut z = Complex64 { re: 3., im: 4. };
        let tau = ZLARFG(1, &mut z, &mut [], 1).unwrap();
        assert_eq!(z, Complex64::from_real(-5.));
        assert_eq!(tau, Complex64 { re: 1.6, im: 0.8 });
    }

    #[test]
    fn matrix_rotation_checks_arguments_before_quick_return() {
        let error = SLASR(b'L', b'V', b'F', 0, 0, &[], &[], &mut [], 0).unwrap_err();
        assert_eq!(error, illegal(b"SLASR ", -9));
        let mut a = [1., 2., 3., -9., 4., 5., 6., -8.];
        DLASR(b'l', b'B', b'f', 3, 2, &[0., 1.], &[1., 0.], &mut a, 4).unwrap();
        assert_eq!(a, [3., 2., -1., -9., 6., 5., -4., -8.]);
        let mut y = [1.];
        assert!(DLARGV(2, &mut a, 1, &mut y, 2, &mut [0.; 2], 1).is_err());
        assert_eq!(y, [1.]);
    }

    #[test]
    fn complex_lasr_preserves_the_signs_from_coefficient_promotion() {
        let mut column = [Complex32::from_real(-0.0); 3];
        CLASR(
            b'L',
            b'V',
            b'F',
            3,
            1,
            &[-0.0; 2],
            &[-0.0; 2],
            &mut column,
            3,
        )
        .unwrap();
        assert_eq!(column.map(|z| z.im.to_bits()), [1 << 31, 0, 1 << 31]);

        let mut row = [Complex64::from_real(-1.0), Complex64 { re: 1.0, im: -0.0 }];
        ZLASR(b'R', b'B', b'B', 1, 2, &[0.0], &[1.0], &mut row, 1).unwrap();
        assert_eq!(row.map(|z| z.re), [1.0, 1.0]);
        assert_eq!(row.map(|z| z.im.to_bits()), [0, 0]);
    }

    #[test]
    fn imaginary_component_product_remains_in_workspace() {
        let a = [Complex32 { re: 1., im: -2. }, Complex32 { re: 3., im: 4. }];
        let mut c = [Complex32::default(); 2];
        let mut work = [-9.; 5];
        CLACRM(2, 1, &a, 2, &[2.], 1, &mut c, 2, &mut work).unwrap();
        assert_eq!(c[1], Complex32 { re: 6., im: 8. });
        assert_eq!(work, [-2., 4., -4., 8., -9.]);
    }
}
