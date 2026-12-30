// LAPACK SRC at 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Hermitian eigenproblems for serial Davidson and Wannier interpolation.
//! The upper-triangle eigenvector paths share the unblocked reduction.
//! Generalized problems use ITYPE=1. The packed solver uses RANGE='A'.
#![allow(
    non_snake_case,
    clippy::needless_range_loop,
    reason = "Follow LAPACK's indexed updates"
)]

use super::aux_matrix::{DLASCL, ZLACGV, ZLASCL};
use super::cholesky::ZPOTRF2;
use super::linear::{Field, Triangle};
use super::lu::DLAMCH;
use super::norms::{DLANST, DLAPY2, ZLANHE};
use super::orthogonal::{DLAEV2, DLARTG, ZLARFG, ZLASR};
use super::other_norms::ZLANHP;
use super::selected_eigen::{ZHEEVX, ZUPMTR, inverse_iteration};
use super::storage_norms::packed_size;
use super::{LapackError, storage};
use crate::blas::{
    DSCAL, ZAXPY, ZDOTC, ZDSCAL, ZGEMV, ZGERC, ZHEMV, ZHER2, ZHPMV, ZHPR2, ZSCAL, ZSWAP, ZTRSM,
    ZTRSV,
};
use crate::fortran::{Complex64 as Z, workspace};
use crate::precision::{complex_difference, complex_product, square};
use std::cell::Cell;

type Result<T = ()> = std::result::Result<T, LapackError>;
const ZERO: Z = Z { re: 0.0, im: 0.0 };
const ONE: Z = Z { re: 1.0, im: 0.0 };

fn cells(values: &mut [Z]) -> &[Cell<Z>] {
    Cell::from_mut(values).as_slice_of_cells()
}

// Form inv(U^H) A inv(U). The two row slices used in ZHER2 are disjoint
// from its matrix but have the same leading dimension as that matrix.
fn ZHEGS2(N: usize, A: &mut [Z], B: &[Z]) -> Result {
    let ld = N as i32;
    let mut x = workspace(N, LapackError::AllocationFailure)?;
    let mut y = workspace(N, LapackError::AllocationFailure)?;
    for K in 0..N {
        let diag = K + K * N;
        let BKK = B[diag].re;
        let AKK = A[diag].re / square(BKK);
        A[diag] = Z::from_real(AKK);
        let len = N - K - 1;
        if len == 0 {
            break;
        }
        let n = len as i32;
        let offset = diag + N;
        for j in 0..len {
            x[j] = A[offset + j * N];
            y[j] = B[offset + j * N];
        }
        ZDSCAL(n, &Cell::new(1. / BKK), cells(&mut x), 1)?;
        let CT = Cell::new(Z::from_real(-0.5 * AKK));
        ZLACGV(n, &mut x, 1)?;
        ZLACGV(n, &mut y, 1)?;
        let trailing = offset + 1;
        ZAXPY(n, &CT, cells(&mut y), 1, cells(&mut x), 1)?;
        ZHER2(
            b'U',
            n,
            ONE.negative(),
            &x,
            1,
            &y,
            1,
            &mut A[trailing..],
            ld,
        )?;
        ZAXPY(n, &CT, cells(&mut y), 1, cells(&mut x), 1)?;
        ZTRSV(b'U', b'C', b'N', n, &B[trailing..], ld, &mut x, 1)?;
        ZLACGV(n, &mut x, 1)?;
        for j in 0..len {
            A[offset + j * N] = x[j];
        }
    }
    Ok(())
}

fn ZHETD2(N: usize, A: &mut [Z], D: &mut [f64], E: &mut [f64], TAU: &mut [Z]) -> Result {
    tridiagonalize(Triangle::Dense(N as i32), A, D, E, TAU)
}

fn ZHPTRD(AP: &mut [Z], D: &mut [f64], E: &mut [f64], TAU: &mut [Z]) -> Result {
    tridiagonalize(Triangle::Packed, AP, D, E, TAU)
}

// The upper tridiagonal reduction stores the reflectors above the first
// superdiagonal. TAU doubles as the matrix-vector product workspace.
fn tridiagonalize(
    layout: Triangle,
    A: &mut [Z],
    D: &mut [f64],
    E: &mut [f64],
    TAU: &mut [Z],
) -> Result {
    let N = D.len();
    let packed = matches!(layout, Triangle::Packed);
    A[layout.position(true, N, N - 1, N - 1)].im = 0.;
    for I in (1..N).rev() {
        let (leading, column) = A.split_at_mut(layout.position(true, N, 0, I));
        let mut ALPHA = column[I - 1];
        let n = I as i32;
        let TAUI = ZLARFG(n, &mut ALPHA, &mut column[..I - 1], 1)?;
        E[I - 1] = ALPHA.re;
        if TAUI != ZERO {
            column[I - 1] = ONE;
            if packed {
                ZHPMV(b'U', n, TAUI, leading, column, 1, ZERO, TAU, 1)?;
            } else {
                ZHEMV(b'U', n, TAUI, leading, N as i32, column, 1, ZERO, TAU, 1)?;
            }
            ALPHA = complex_product(
                complex_product(Z::from_real(0.5).negative(), TAUI),
                ZDOTC(n, TAU, 1, column, 1)?,
            );
            ZAXPY(n, &Cell::new(ALPHA), cells(column), 1, cells(TAU), 1)?;
            if packed {
                ZHPR2(b'U', n, ONE.negative(), column, 1, TAU, 1, leading)?;
            } else {
                ZHER2(
                    b'U',
                    n,
                    ONE.negative(),
                    column,
                    1,
                    TAU,
                    1,
                    leading,
                    N as i32,
                )?;
            }
        } else if !packed {
            leading[(I - 1) * (N + 1)].im = 0.;
        }
        column[I - 1] = Z::from_real(E[I - 1]);
        D[I] = column[I].re;
        TAU[I - 1] = TAUI;
    }
    D[0] = A[0].re;
    Ok(())
}

// Left reflector with unit stride and the last component set to one.
pub(super) fn ZLARF(V: &[Z], TAU: Z, C: &mut [Z], LDC: usize, WORK: &mut [Z]) -> Result {
    if TAU == ZERO || C.is_empty() {
        return Ok(());
    }
    let LASTV = V.len();
    let LASTC = C
        .chunks_exact(LDC)
        .rposition(|col| col[..LASTV].iter().any(|&x| x != ZERO))
        .map_or(0, |j| j + 1);
    let (m, n, ld) = (LASTV as i32, LASTC as i32, LDC as i32);
    ZGEMV(b'C', m, n, ONE, C, ld, V, 1, ZERO, WORK, 1)?;
    ZGERC(m, n, TAU.negative(), V, 1, WORK, 1, C, ld)?;
    Ok(())
}

fn ZUNG2L(N: usize, A: &mut [Z], LDA: usize, TAU: &[Z]) -> Result {
    let mut work = workspace(N, LapackError::AllocationFailure)?;
    for I in 0..N {
        let (preceding, column) = A.split_at_mut(I * LDA);
        column[I] = ONE;
        ZLARF(&column[..=I], TAU[I], preceding, LDA, &mut work)?;
        ZSCAL(I as i32, &Cell::new(TAU[I].negative()), cells(column), 1)?;
        column[I] = complex_difference(ONE, TAU[I]);
        column[I + 1..N].fill(ZERO);
    }
    Ok(())
}

fn ZUNGTR(N: usize, A: &mut [Z], TAU: &[Z]) -> Result {
    generate_upper(N, None, TAU, A)
}

fn ZUPGTR(N: usize, AP: &[Z], TAU: &[Z], Q: &mut [Z]) -> Result {
    generate_upper(N, Some(AP), TAU, Q)
}

fn generate_upper(N: usize, packed: Option<&[Z]>, TAU: &[Z], A: &mut [Z]) -> Result {
    for J in 0..N - 1 {
        if let Some(ap) = packed {
            let start = Triangle::Packed.position(true, N, 0, J + 1);
            A[J * N..J * N + J].copy_from_slice(&ap[start..start + J]);
        } else {
            A.copy_within((J + 1) * N..(J + 1) * N + J, J * N);
        }
        A[(J + 1) * N - 1] = ZERO;
    }
    A[(N - 1) * N..N * N - 1].fill(ZERO);
    A[N * N - 1] = ONE;
    ZUNG2L(N - 1, A, N, TAU)
}

fn rescale(D: &mut [f64], E: &mut [f64], from: f64, to: f64) -> Result {
    for values in [D, E] {
        let n = values.len() as i32;
        DLASCL(b'G', 0, 0, from, to, n, 1, values, n)?;
    }
    Ok(())
}

// ZSTEQR's QL and QR sweeps differ only in the traversal direction,
// the sign of the stored sine, and the order of right plane rotations.
fn sweep(D: &mut [f64], E: &mut [f64], Z: &mut [Z], N: usize, remaining: &mut usize) -> Result {
    let count = D.len();
    let EPS2 = square(DLAMCH(b'E'));
    let SAFMIN = DLAMCH(b'S');
    let qr = D[count - 1].abs() < D[0].abs();
    let index = |k: usize| if qr { count - 1 - k } else { k };
    let edge = |k: usize| if qr { count - 2 - k } else { k };
    let direct = if qr { b'F' } else { b'B' };
    let mut cosines = workspace(count - 1, LapackError::AllocationFailure)?;
    let mut sines = workspace(count - 1, LapackError::AllocationFailure)?;
    let mut L = 0;
    while L < count {
        let mut M = L;
        while M + 1 < count {
            let TST = square(E[edge(M)].abs());
            if TST <= (EPS2 * D[index(M)].abs()) * D[index(M + 1)].abs() + SAFMIN {
                E[edge(M)] = 0.;
                break;
            }
            M += 1;
        }
        if M == L {
            L += 1;
            continue;
        }
        let first = index(L).min(index(M));
        let n = N as i32;
        if M == L + 1 {
            let (RT1, RT2, C, S) = DLAEV2(D[first], E[first], D[first + 1]);
            ZLASR(b'R', b'V', direct, n, 2, &[C], &[S], &mut Z[first * N..], n)?;
            D[first] = RT1;
            D[first + 1] = RT2;
            E[first] = 0.;
            L += 2;
            continue;
        }
        if *remaining == 0 {
            break;
        }
        *remaining -= 1;
        let mut P = D[index(L)];
        let mut G = (D[index(L + 1)] - P) / (2. * E[edge(L)]);
        let R = DLAPY2(G, 1.);
        G = D[index(M)] - P + E[edge(L)] / (G + R.copysign(G));
        let (mut S, mut C) = (1., 1.);
        P = 0.;
        for I in (L..M).rev() {
            let j = edge(I);
            let F = S * E[j];
            let B = C * E[j];
            let R;
            (C, S, R) = DLARTG(G, F)?;
            if I + 1 < M {
                E[edge(I + 1)] = R;
            }
            G = D[index(I + 1)] - P;
            let R = (D[index(I)] - G) * S + 2. * C * B;
            P = S * R;
            D[index(I + 1)] = G + P;
            G = C * R - B;
            cosines[j] = C;
            sines[j] = if qr { S } else { -S };
        }
        ZLASR(
            b'R',
            b'V',
            direct,
            n,
            (M - L + 1) as i32,
            &cosines[first..],
            &sines[first..],
            &mut Z[first * N..],
            n,
        )?;
        D[index(L)] -= P;
        E[edge(L)] = G;
    }
    Ok(())
}

fn ZSTEQR(D: &mut [f64], E: &mut [f64], Z: &mut [Z]) -> Result<usize> {
    let N = D.len();
    let EPS = DLAMCH(b'E');
    let SAFMIN = DLAMCH(b'S');
    let SSFMAX = (1. / SAFMIN).sqrt() / 3.;
    let SSFMIN = SAFMIN.sqrt() / square(EPS);
    let mut remaining = N.checked_mul(30).ok_or(LapackError::IntegerOverflow)?;
    let mut L1 = 0;
    while L1 < N {
        let L = L1;
        let mut M = L;
        while M + 1 < N {
            let TST = E[M].abs();
            if TST == 0. || TST <= (D[M].abs().sqrt() * D[M + 1].abs().sqrt()) * EPS {
                E[M] = 0.;
                break;
            }
            M += 1;
        }
        L1 = M + 1;
        if L == M {
            continue;
        }
        let diagonal = &mut D[L..=M];
        let off = &mut E[L..M];
        let ANORM = DLANST(b'I', diagonal.len() as i32, diagonal, off)?;
        if ANORM == 0. {
            continue;
        }
        let target = ANORM.clamp(SSFMIN, SSFMAX);
        if target != ANORM {
            rescale(diagonal, off, ANORM, target)?;
        }
        sweep(diagonal, off, &mut Z[L * N..], N, &mut remaining)?;
        if target != ANORM {
            rescale(diagonal, off, target, ANORM)?;
        }
        if remaining == 0 {
            return Ok(E.iter().filter(|&&v| v != 0.).count());
        }
    }
    order_pairs(N, D, Z)?;
    Ok(0)
}

// Selection sort minimizes the number of eigenvector exchanges.
fn order_pairs(N: usize, D: &mut [f64], Z: &mut [Z]) -> Result {
    let vectors = cells(Z);
    for I in 0..D.len().saturating_sub(1) {
        let mut K = I;
        for J in I + 1..D.len() {
            if D[J] < D[K] {
                K = J;
            }
        }
        if K != I {
            D.swap(I, K);
            ZSWAP(N as i32, &vectors[I * N..], 1, &vectors[K * N..], 1)?;
        }
    }
    Ok(())
}

fn scale_factor(ANRM: f64, expert: bool) -> f64 {
    let safmin = DLAMCH(b'S');
    let SMLNUM = safmin / DLAMCH(b'P');
    let RMIN = SMLNUM.sqrt();
    let mut RMAX = (1. / SMLNUM).sqrt();
    if expert {
        RMAX = RMAX.min(1. / safmin.sqrt().sqrt());
    }
    if ANRM > 0. && ANRM < RMIN {
        RMIN / ANRM
    } else if ANRM > RMAX {
        RMAX / ANRM
    } else {
        1.
    }
}

fn finish(
    N: usize,
    W: &mut [f64],
    A: &mut [Z],
    SIGMA: f64,
    INFO: usize,
    expert: bool,
) -> Result<usize> {
    if SIGMA != 1. {
        let IMAX = if INFO == 0 { W.len() } else { INFO - 1 };
        DSCAL(IMAX as i32, 1. / SIGMA, W, 1)?;
    }
    if expert {
        order_pairs(N, W, A)?;
    }
    Ok(INFO)
}

// A shorter W requests the first W.len() eigenpairs through ZHEEVX.
fn ZHEEV(N: usize, A: &mut [Z], W: &mut [f64]) -> Result<usize> {
    if N == 0 {
        return Ok(0);
    }
    if N == 1 {
        W[0] = A[0].re;
        A[0] = ONE;
        return Ok(0);
    }
    let n = N as i32;
    let selected = W.len() < N;
    let SIGMA = scale_factor(ZLANHE(b'M', b'U', n, A, n, &mut [])?, selected);
    if SIGMA != 1. {
        if selected {
            for (j, column) in A.chunks_exact_mut(N).enumerate() {
                ZDSCAL((j + 1) as i32, &Cell::new(SIGMA), cells(column), 1)?;
            }
        } else {
            ZLASCL(b'U', 0, 0, 1., SIGMA, n, n, A, n)?;
        }
    }
    let mut E = workspace(N - 1, LapackError::AllocationFailure)?;
    let mut TAU = workspace(N - 1, LapackError::AllocationFailure)?;
    let mut diagonal = workspace(if selected { N } else { 0 }, LapackError::AllocationFailure)?;
    ZHETD2(
        N,
        A,
        if selected { &mut diagonal } else { W },
        &mut E,
        &mut TAU,
    )?;
    let INFO = if selected {
        ZHEEVX(A, &diagonal, &E, &TAU, W)?
    } else {
        ZUNGTR(N, A, &TAU)?;
        ZSTEQR(W, &mut E, A)?
    };
    finish(N, W, A, SIGMA, INFO, selected)
}

/// Wannier90's ZHPEVX('V','A','U') with ABSTOL=-1 and LDZ=N.
/// AP stores the upper triangle by columns. On success W is ascending
/// and each corresponding column of Z is a normalized eigenvector.
/// Return the LAPACK convergence count without exposing the IFAIL array.
pub fn ZHPEVX(N: usize, AP: &mut [Z], W: &mut [f64], Z: &mut [Z]) -> Result<usize> {
    let n = i32::try_from(N).map_err(|_| LapackError::IntegerOverflow)?;
    let len = packed_size(n)?;
    let square = N.checked_mul(N).ok_or(LapackError::IntegerOverflow)?;
    storage("AP", AP.len(), len)?;
    storage("W", W.len(), N)?;
    storage("Z", Z.len(), square)?;
    if N == 0 {
        return Ok(0);
    }
    let (AP, W, Z) = (&mut AP[..len], &mut W[..N], &mut Z[..square]);
    if N == 1 {
        W[0] = AP[0].re;
        Z[0] = ONE;
        return Ok(0);
    }
    let SIGMA = scale_factor(ZLANHP(b'M', b'U', n, AP, &mut [])?, true);
    if SIGMA != 1. {
        ZDSCAL(len as i32, &Cell::new(SIGMA), cells(AP), 1)?;
    }
    let mut D = workspace(N, LapackError::AllocationFailure)?;
    let mut E = workspace(N - 1, LapackError::AllocationFailure)?;
    let mut TAU = workspace(N - 1, LapackError::AllocationFailure)?;
    ZHPTRD(AP, &mut D, &mut E, &mut TAU)?;
    W.copy_from_slice(&D);
    ZUPGTR(N, AP, &TAU, Z)?;
    // Keep the original tridiagonal matrix intact for the fallback.
    let mut trial = workspace(E.len(), LapackError::AllocationFailure)?;
    trial.copy_from_slice(&E);
    let mut INFO = ZSTEQR(W, &mut trial, Z)?;
    if INFO != 0 {
        INFO = packed_iteration(AP, &D, &E, &TAU, W, Z)?;
    }
    finish(N, W, Z, SIGMA, INFO, true)
}

fn packed_iteration(
    AP: &mut [Z],
    D: &[f64],
    E: &[f64],
    TAU: &[Z],
    W: &mut [f64],
    Z: &mut [Z],
) -> Result<usize> {
    let info = inverse_iteration(D, E, W, Z)?;
    ZUPMTR(D.len(), AP, TAU, Z)?;
    Ok(info)
}

/// Solve A v = lambda B v in dense column-major storage (LDA=LDB=N).
/// On success A holds B-normalized eigenvectors and B its upper Cholesky
/// factor. INFO>N identifies the failing positive-definiteness test.
pub fn ZHEGV(N: usize, A: &mut [Z], B: &mut [Z], W: &mut [f64]) -> Result<usize> {
    generalized(N, N, A, B, W)
}

/// First M eigenpairs of the dense upper ITYPE=1 problem. As in the
/// Davidson caller, RANGE='I', IL=1 and ABSTOL=0. Store the selected
/// eigenvectors in the first M columns of A and leave W[M..] untouched.
pub fn ZHEGVX(N: usize, M: usize, A: &mut [Z], B: &mut [Z], W: &mut [f64]) -> Result<usize> {
    if M > N || (N > 0 && M == 0) {
        return Err(LapackError::InvalidArgument("IU"));
    }
    generalized(N, M, A, B, W)
}

fn generalized(N: usize, M: usize, A: &mut [Z], B: &mut [Z], W: &mut [f64]) -> Result<usize> {
    let n = i32::try_from(N).map_err(|_| LapackError::IntegerOverflow)?;
    let len = N.checked_mul(N).ok_or(LapackError::IntegerOverflow)?;
    storage("A", A.len(), len)?;
    storage("B", B.len(), len)?;
    storage("W", W.len(), M)?;
    if N == 0 {
        return Ok(0);
    }
    let (A, B, W) = (&mut A[..len], &mut B[..len], &mut W[..M]);
    let INFO = ZPOTRF2(b'U', n, B, n)? as usize;
    if INFO != 0 {
        return Ok(N + INFO);
    }
    ZHEGS2(N, A, B)?;
    let INFO = ZHEEV(N, A, W)?;
    let NEIG = if INFO == 0 { M } else { INFO - 1 };
    ZTRSM(b'L', b'U', b'N', b'N', n, NEIG as i32, ONE, B, n, A, n)?;
    Ok(INFO)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::precision::real_complex_product;

    #[test]
    fn upper_packed_reflectors_work_with_qr_and_inverse_iteration() {
        let imaginary = Z { re: 0., im: 1. };
        let two = Z::from_real(2.);
        let original = [
            Z::from_real(3.),
            imaginary.negative(),
            two,
            imaginary,
            ZERO,
            two,
        ];
        for fallback in [false, true] {
            let mut ap = original;
            let mut z = [ZERO; 9];
            let mut w = [0.; 3];
            let info = if fallback {
                let mut d = [0.; 3];
                let mut e = [0.; 2];
                let mut tau = [ZERO; 2];
                ZHPTRD(&mut ap, &mut d, &mut e, &mut tau).unwrap();
                let count = packed_iteration(&mut ap, &d, &e, &tau, &mut w, &mut z).unwrap();
                finish(3, &mut w, &mut z, 1., count, true).unwrap()
            } else {
                ZHPEVX(3, &mut ap, &mut w, &mut z).unwrap()
            };
            assert_eq!(info, 0);
            for (j, lambda) in [1., 2., 4.].into_iter().enumerate() {
                assert!((w[j] - lambda).abs() < 1e-13);
                let v = &z[3 * j..][..3];
                let mut hv = [ZERO; 3];
                ZHPMV(b'U', 3, ONE, &original, v, 1, ZERO, &mut hv, 1).unwrap();
                assert!((ZDOTC(3, v, 1, v, 1).unwrap().re - 1.).abs() < 1e-13);
                for i in 0..3 {
                    let delta = complex_difference(hv[i], real_complex_product(lambda, v[i]));
                    assert!(delta.re.hypot(delta.im) < 1e-13);
                }
            }
        }
    }

    #[test]
    fn packed_scaling_preserves_the_output_suffix() {
        for scale in [1.0e-200, 1.0e160] {
            let mut ap = [Z::from_real(3. * scale), ZERO, Z::from_real(-scale)];
            let mut w = [-7.; 3];
            let mut z = [ONE; 5];
            assert_eq!(ZHPEVX(2, &mut ap, &mut w, &mut z).unwrap(), 0);
            assert!((w[0] / scale + 1.).abs() < 1.0e-14);
            assert!((w[1] / scale - 3.).abs() < 1.0e-14);
            assert_eq!((w[2], z[4]), (-7., ONE));
        }
    }

    #[test]
    fn upper_triangle_and_metric_control_the_normalization() {
        let mut a = [
            Z::from_real(4.),
            Z::from_real(f64::NAN),
            Z { re: 0., im: 2. },
            Z::from_real(2.),
        ];
        let mut b = [Z::from_real(4.), ZERO, ZERO, ONE];
        let mut w = [0.; 2];
        assert_eq!(ZHEGV(2, &mut a, &mut b, &mut w).unwrap(), 0);
        for (i, &lambda) in w.iter().enumerate() {
            let root = (3. + if i == 0 { -5f64.sqrt() } else { 5f64.sqrt() }) / 2.;
            assert!((lambda - root).abs() < 1e-14);
            let norm = |z: Z| square(z.re) + square(z.im);
            assert!((4. * norm(a[2 * i]) + norm(a[2 * i + 1]) - 1.).abs() < 1e-14);
        }
    }

    #[test]
    fn dependent_basis_reports_the_failing_minor() {
        let mut a = [ONE, ZERO, ZERO, ONE];
        assert_eq!(ZHEGV(2, &mut a, &mut [ONE; 4], &mut [0.; 2]).unwrap(), 4);
    }

    #[test]
    fn selected_spectrum_is_normalized_in_the_original_metric() {
        let two = Z::from_real(2.);
        let imaginary = Z { re: 0., im: 2. };
        let mut a = [
            two,
            ZERO,
            ZERO,
            imaginary,
            Z::from_real(12.),
            ZERO,
            ZERO,
            imaginary,
            two,
        ];
        let mut b = [
            ONE,
            ZERO,
            ZERO,
            ZERO,
            Z::from_real(4.),
            ZERO,
            ZERO,
            ZERO,
            ONE,
        ];
        let mut w = [-9.; 3];
        assert_eq!(ZHEGVX(3, 2, &mut a, &mut b, &mut w).unwrap(), 0);
        assert_eq!(w[2], -9.);
        for (j, expected) in [1., 2.].into_iter().enumerate() {
            assert!((w[j] - expected).abs() < 1.0e-13);
            let v = &a[j * 3..][..3];
            let norm = |z: Z| square(z.re) + square(z.im);
            assert!((norm(v[0]) + 4. * norm(v[1]) + norm(v[2]) - 1.).abs() < 1.0e-13);
            let rhs = real_complex_product(w[j] - 2., v[0]);
            assert!(norm(complex_difference(complex_product(imaginary, v[1]), rhs)) < 1.0e-25);
        }
    }
}
