//! Serial CPU Davidson iteration from Quantum ESPRESSO 7.6.
//! KS_Solvers/Davidson/cegterg.f90 and PW/src/g_psi.f90,
//! Copyright (C) 2001-2024 Quantum ESPRESSO Foundation.
//! LAXlib/cdiaghg.f90, Copyright (C) 2001-2013 Quantum ESPRESSO group.
//! UtilXlib/device_helper.f90, Copyright (C) 2003-2020 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! One spin component, general complex k, with an overlap operator S for
//! augmentation charges. The nonorthogonal subspace has its own Hermitian
//! overlap matrix also when S is the identity. The reduced solver selects
//! the lowest bands after each basis extension.
#![allow(
    clippy::too_many_arguments,
    reason = "Keep the original solver dimensions and operators"
)]

use super::{PwKernelError, fft_scalar_FFTW::storage};
use crate::blas::{DDOT, VectorError, ZGEMM, matrix::MatrixError, rotations::divide};
use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, Complex64 as Z, workspace};
use crate::lapack::{
    LapackError,
    aux_matrix::ZLACPY,
    hermitian::{ZHEGV, ZHEGVX},
};
use crate::precision::real_complex_product;
use crate::w90_matrix::dimension;
use std::fmt::{Display, Formatter};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DavidsonError {
    Pw(PwKernelError),
    Array(ArrayError),
    Matrix(MatrixError),
    Vector(VectorError),
    Lapack(LapackError),
    Qe(QeError),
    InvalidDimensions,
    UndefinedCorrection { iteration: usize, column: usize },
}
crate::diagnostics::wrap_errors!(
    DavidsonError,
    Pw(PwKernelError),
    Array(ArrayError),
    Matrix(MatrixError),
    Vector(VectorError),
    Lapack(LapackError),
    Qe(QeError)
);

impl Display for DavidsonError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Qe(error) => write!(f, "{} ({}): {}", error.routine, error.code, error.message),
            Self::UndefinedCorrection { iteration, column } => write!(
                f,
                "Undefined Davidson correction at iteration {iteration}, column {column}"
            ),
            _ => write!(f, "Davidson: {self:?}"),
        }
    }
}
impl std::error::Error for DavidsonError {}

#[derive(Clone, Debug, PartialEq)]
pub struct DavidsonOutput {
    pub e: Vec<f64>,
    pub notcnv: usize,
    pub dav_iter: usize,
    pub nhpsi: usize,
}

type Result<T = ()> = std::result::Result<T, DavidsonError>;

const ZERO: Z = Z { re: 0., im: 0. };
const ONE: Z = Z { re: 1., im: 0. };

fn count(rows: usize, columns: usize) -> Result<usize> {
    Ok(rows.checked_mul(columns).ok_or(ArrayError::SizeOverflow)?)
}

fn buffer<T: Default + Clone>(size: usize) -> Result<Vec<T>> {
    Ok(workspace(size, ArrayError::AllocationFailure)?)
}

// Preserve the CPU DDOT over interleaved real and imaginary components.
// The scratch copy avoids relying on a Rust complex storage representation.
#[allow(non_snake_case)]
fn MYDDOT_VECTOR_GPU(column: &[Z], work: &mut [f64]) -> Result<f64> {
    for (pair, value) in work.chunks_exact_mut(2).zip(column) {
        pair.copy_from_slice(&[value.re, value.im]);
    }
    Ok(DDOT(dimension(work.len())?, work, 1, work, 1)?)
}

/// The active TEST_NEW_PRECONDITIONING branch, with the diagonals of H and
/// S. Only the first n coefficients of each correction are updated.
pub fn g_psi(
    lda: usize,
    n: usize,
    m: usize,
    psi: &mut [Z],
    e: &[f64],
    h_diag: &[f64],
    s_diag: &[f64],
) -> Result {
    if n == 0 || lda < n || h_diag.len() < n || s_diag.len() < n || e.len() < m {
        return Err(DavidsonError::InvalidDimensions);
    }
    storage(psi.len(), count(lda, m)?)?;
    let scala = 1.;
    for (k, band) in psi.chunks_exact_mut(lda).enumerate() {
        for i in 0..n {
            let x = (h_diag[i] - e[k] * s_diag[i]) * scala;
            let denm = 0.5 * (1. + x + (1. + (x - 1.) * (x - 1.)).sqrt()) / scala;
            band[i] = divide(band[i], denm);
        }
    }
    Ok(())
}

// The lower triangle is authoritative. Rebuild only newly added columns
// after a basis extension, or the entire matrix after diagonalization.
fn complete(matrix: &mut [Z], ld: usize, n: usize, first: usize) {
    for j in first..n {
        matrix[j + j * ld].im = 0.;
        for i in 0..j {
            matrix[i + j * ld] = matrix[j + i * ld].conj();
        }
    }
}

/// CPU root of LAXlib's complex generalized eigensolver. Work on compact
/// copies so the input lower triangles survive. Use the full QR path for
/// the initial square problem and bisection with inverse iteration for m<n.
pub fn laxlib_cdiaghg(
    n: usize,
    m: usize,
    h: &mut [Z],
    s: &mut [Z],
    ldh: usize,
    e: &mut [f64],
    v: &mut [Z],
) -> Result {
    if m == 0
        || m > n
        || ldh < n
        || e.len() < n
        || h.len() < count(ldh, n)?
        || s.len() < count(ldh, n)?
        || v.len() < count(ldh, m)?
    {
        return Err(DavidsonError::InvalidDimensions);
    }
    let (order, leading) = (dimension(n)?, dimension(ldh)?);
    let mut a = buffer(count(n, n)?)?;
    let mut b = buffer(a.len())?;
    ZLACPY(b'U', order, order, h, leading, &mut a, order)?;
    ZLACPY(b'U', order, order, s, leading, &mut b, order)?;
    let info = if m == n {
        ZHEGV(n, &mut a, &mut b, e)?
    } else {
        ZHEGVX(n, m, &mut a, &mut b, e)?
    };
    if info != 0 {
        let message = if info > n {
            "S matrix not positive definite"
        } else {
            "eigenvectors failed to converge"
        };
        return Err(QeError {
            routine: "cdiaghg",
            message,
            code: dimension(info)?,
        }
        .into());
    }
    ZLACPY(b'A', order, dimension(m)?, &a, order, v, leading)?;
    for matrix in [Some(s), (m < n).then_some(h)].into_iter().flatten() {
        complete(matrix, ldh, n, 0);
        for col in matrix.chunks_exact_mut(ldh).take(n) {
            col[n..].fill(ZERO);
        }
    }
    Ok(())
}

/// Serial rotation from PW/src/rotate_wfc.f90 and
/// KS_Solvers/DENSE/rotate_wfc_k.f90. Copyright (C) 2001-2025
/// Quantum ESPRESSO Foundation. Both matrices use the computed upper half.
/// hpsi and spsi are H and S applied to the nstart columns psi. Returns the
/// nbnd lowest states in their span and the energies.
pub(super) fn rotate_wfc_k(
    npwx: usize,
    npw: usize,
    nstart: usize,
    nbnd: usize,
    psi: &[Z],
    [hpsi, spsi]: [&[Z]; 2],
) -> Result<(Vec<Z>, Vec<f64>)> {
    let basis = Basis {
        kdim: dimension(npw)?,
        kdmx: dimension(npwx)?,
        nvecx: dimension(nstart)?,
    };
    let size = count(nstart, nstart)?;
    let mut hc = buffer(size)?;
    let mut sc = buffer(size)?;
    let mut vc = buffer(count(nstart, nbnd)?)?;
    let mut en = buffer(nstart)?;
    basis.overlap(0, nstart, psi, [hpsi, spsi], [&mut hc, &mut sc], false)?;
    laxlib_cdiaghg(nstart, nbnd, &mut hc, &mut sc, nstart, &mut en, &mut vc)?;
    let mut evc = buffer(count(npwx, nbnd)?)?;
    basis.multiply(nstart, nbnd, psi, &vc, ZERO, &mut evc)?;
    en.truncate(nbnd);
    Ok((evc, en))
}

struct Basis {
    kdim: i32,
    kdmx: i32,
    nvecx: i32,
}

impl Basis {
    // The matrices of H and S from Hpsi and Spsi. Initial Hc is psi^H Hpsi.
    // Extension computes the bottom rows as (Hpsi_new)^H psi, which differs
    // in operation order from the initial call.
    fn overlap(
        &self,
        old: usize,
        total: usize,
        psi: &[Z],
        applied: [&[Z]; 2],
        matrices: [&mut [Z]; 2],
        hermitize: bool,
    ) -> Result {
        let rows = dimension(total - old)?;
        let cols = dimension(total)?;
        let offset = old * self.kdmx as usize;
        for (applied, matrix) in applied.into_iter().zip(matrices) {
            let (a, b) = if old == 0 {
                (psi, applied)
            } else {
                (&applied[offset..], psi)
            };
            ZGEMM(
                b'C',
                b'N',
                rows,
                cols,
                self.kdim,
                ONE,
                a,
                self.kdmx,
                b,
                self.kdmx,
                ZERO,
                &mut matrix[old..],
                self.nvecx,
            )?;
            if hermitize {
                complete(matrix, self.nvecx as usize, total, old);
            }
        }
        Ok(())
    }

    fn multiply(
        &self,
        nbase: usize,
        m: usize,
        vectors: &[Z],
        vc: &[Z],
        beta: Z,
        out: &mut [Z],
    ) -> Result {
        ZGEMM(
            b'N',
            b'N',
            self.kdim,
            dimension(m)?,
            dimension(nbase)?,
            ONE,
            vectors,
            self.kdmx,
            vc,
            self.nvecx,
            beta,
            out,
            self.kdmx,
        )?;
        Ok(())
    }
}

fn diagonal(matrix: &mut [Z], ld: usize, n: usize, entry: impl Fn(usize) -> Z) {
    for (j, col) in matrix.chunks_exact_mut(ld).take(n).enumerate() {
        col[..n].fill(ZERO);
        col[j] = entry(j);
    }
}

/// Compute the lowest nvec bands. The operator receives the leading dimension,
/// the number of columns, the input and disjoint destinations for H psi and,
/// with uspp, for S psi. Without uspp S is the identity. A return with
/// notcnv>0 retains the last Ritz vectors at the source iteration limit.
pub fn cegterg(
    mut h_psi_ptr: impl FnMut(
        usize,
        usize,
        &[Z],
        &mut [Z],
        Option<&mut [Z]>,
    ) -> std::result::Result<(), PwKernelError>,
    uspp: bool,
    npw: usize,
    npwx: usize,
    nvec: usize,
    nvecx: usize,
    evc: &mut [Z],
    ethr: f64,
    btype: &[i32],
    lrot: bool,
    h_diag: &[f64],
    s_diag: &[f64],
) -> Result<DavidsonOutput> {
    let maxter = 20;
    if nvec > nvecx / 2 {
        return Err(QeError {
            routine: "cegterg",
            message: "nvecx is too small",
            code: 1,
        }
        .into());
    }
    if nvec == 0
        || npw < nvec
        || npwx < npw
        || btype.len() < nvec
        || h_diag.len() < npw
        || s_diag.len() < npw
    {
        return Err(DavidsonError::InvalidDimensions);
    }
    let empty_ethr = (ethr * 5.).max(1.0e-5);
    let basis = Basis {
        kdim: dimension(npw)?,
        kdmx: dimension(npwx)?,
        nvecx: dimension(nvecx)?,
    };
    let size = count(npwx, nvec)?;
    storage(evc.len(), size)?;
    let mut psi = buffer(count(npwx, nvecx)?)?;
    let mut hpsi = buffer(psi.len())?;
    let mut spsi = buffer(if uspp { psi.len() } else { 0 })?;
    let mut sc = buffer(count(nvecx, nvecx)?)?;
    let mut hc = buffer(sc.len())?;
    let mut vc = buffer(sc.len())?;
    let mut ew = buffer(nvecx)?;
    let mut e = buffer(nvec)?;
    let mut conv = buffer::<bool>(nvec)?;
    let mut work = buffer(count(2, npw)?)?;
    let mut notcnv = nvec;
    let mut nbase = nvec;
    psi[..size].copy_from_slice(evc);
    let target = uspp.then(|| &mut spsi[..size]);
    h_psi_ptr(npwx, nvec, &psi[..size], &mut hpsi[..size], target)?;
    let mut nhpsi = nvec;
    let applied = [&hpsi[..], if uspp { &spsi[..] } else { &psi[..] }];
    basis.overlap(0, nbase, &psi, applied, [&mut hc, &mut sc], true)?;
    if lrot {
        diagonal(&mut vc, nvecx, nbase, |_| ONE);
        for n in 0..nbase {
            e[n] = hc[n + n * nvecx].re;
        }
    } else {
        laxlib_cdiaghg(nbase, nvec, &mut hc, &mut sc, nvecx, &mut ew, &mut vc)?;
        e.copy_from_slice(&ew[..nvec]);
    }
    for dav_iter in 1..=maxter {
        let mut np = 0;
        for n in 0..nvec {
            if !conv[n] {
                if np != n {
                    vc.copy_within(n * nvecx..(n + 1) * nvecx, np * nvecx);
                }
                ew[nbase + np] = e[n];
                np += 1;
            }
        }
        let next = nbase + notcnv;
        let start = nbase * npwx;
        let end = next * npwx;
        let (old, correction) = psi[..end].split_at_mut(start);
        let vectors = if uspp { &spsi[..start] } else { &*old };
        basis.multiply(nbase, notcnv, vectors, &vc, ZERO, correction)?;
        for (i, col) in correction.chunks_exact_mut(npwx).enumerate() {
            for value in &mut col[..npw] {
                *value = real_complex_product(-ew[nbase + i], *value);
            }
        }
        basis.multiply(nbase, notcnv, &hpsi[..start], &vc, ONE, correction)?;
        for col in correction.chunks_exact_mut(npwx) {
            col[npw..].fill(ZERO);
        }
        let eigenvalues = &ew[nbase..next];
        g_psi(npwx, npw, notcnv, correction, eigenvalues, h_diag, s_diag)?;
        for (i, col) in correction.chunks_exact(npwx).enumerate() {
            ew[i] = MYDDOT_VECTOR_GPU(&col[..npw], &mut work)?;
        }
        for (i, col) in correction.chunks_exact_mut(npwx).enumerate() {
            let norm = ew[i].sqrt();
            if norm == 0. || !norm.is_finite() {
                return Err(DavidsonError::UndefinedCorrection {
                    iteration: dav_iter,
                    column: i + 1,
                });
            }
            for value in &mut col[..npw] {
                *value = divide(*value, norm);
            }
        }
        let target = uspp.then(|| &mut spsi[start..end]);
        h_psi_ptr(npwx, notcnv, correction, &mut hpsi[start..end], target)?;
        nhpsi += notcnv;
        let applied = [&hpsi[..], if uspp { &spsi[..] } else { &psi[..] }];
        basis.overlap(nbase, next, &psi, applied, [&mut hc, &mut sc], true)?;
        nbase = next;
        laxlib_cdiaghg(nbase, nvec, &mut hc, &mut sc, nvecx, &mut ew, &mut vc)?;
        for i in 0..nvec {
            let threshold = if btype[i] == 1 { ethr } else { empty_ethr };
            conv[i] = (ew[i] - e[i]).abs() < threshold;
        }
        notcnv = conv.iter().filter(|&&done| !done).count();
        e.copy_from_slice(&ew[..nvec]);
        if notcnv == 0 || nbase + notcnv > nvecx || dav_iter == maxter {
            basis.multiply(nbase, nvec, &psi, &vc, ZERO, evc)?;
            if notcnv == 0 || dav_iter == maxter {
                return Ok(DavidsonOutput {
                    e,
                    notcnv,
                    dav_iter,
                    nhpsi,
                });
            }
            psi[..size].copy_from_slice(evc);
            let temp = &mut psi[size..2 * size];
            let applied = [uspp.then_some(&mut spsi), Some(&mut hpsi)];
            for applied in applied.into_iter().flatten() {
                basis.multiply(nbase, nvec, applied, &vc, ZERO, temp)?;
                applied[..size].copy_from_slice(temp);
            }
            nbase = nvec;
            diagonal(&mut hc, nvecx, nbase, |i| Z::from_real(e[i]));
            for a in [&mut sc, &mut vc] {
                diagonal(a, nvecx, nbase, |_| ONE);
            }
        }
    }
    unreachable!("the final Davidson step always returns")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_expansion_preserves_padding_and_counts_operator_columns() {
        let h = [
            ONE,
            Z { re: 0., im: -1. },
            Z { re: 0., im: 1. },
            Z::from_real(3.),
        ];
        let guard = Z::from_real(-7.);
        let mut evc = [ONE, ZERO, guard];
        let mut calls = Vec::new();
        let result = cegterg(
            |lda, m, psi, out, overlap| {
                assert!(overlap.is_none());
                calls.push((lda, m));
                ZGEMM(
                    b'N', b'N', 2, m as i32, 2, ONE, &h, 2, psi, lda as i32, ZERO, out, lda as i32,
                )
                .unwrap();
                Ok(())
            },
            false,
            2,
            3,
            1,
            2,
            &mut evc,
            0.5,
            &[1],
            false,
            &[1., 3.],
            &[1.; 2],
        )
        .unwrap();
        assert_eq!(calls, [(3, 1), (3, 1)]);
        assert_eq!((result.notcnv, result.dav_iter, result.nhpsi), (0, 1, 2));
        assert!((result.e[0] - (2. - 2f64.sqrt())).abs() < 1e-14);
        assert_eq!(evc[2], guard);
    }

    #[test]
    fn empty_basis_capacity_check_precedes_the_operator() {
        let err = cegterg(
            |_, _, _, _, _| panic!("unexpected H psi"),
            false,
            2,
            2,
            1,
            1,
            &mut [ONE, ZERO],
            1.0e-9,
            &[1],
            false,
            &[1., 3.],
            &[1.; 2],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            DavidsonError::Qe(QeError {
                routine: "cegterg",
                code: 1,
                ..
            })
        ));
    }

    #[test]
    fn zero_residual_cannot_be_normalized() {
        let err = cegterg(
            |_, _, x, y, _| {
                y.copy_from_slice(x);
                Ok(())
            },
            false,
            2,
            2,
            1,
            2,
            &mut [ONE, ZERO],
            1.0e-8,
            &[1],
            true,
            &[1., 1.],
            &[1.; 2],
        )
        .unwrap_err();
        assert_eq!(
            err,
            DavidsonError::UndefinedCorrection {
                iteration: 1,
                column: 1
            }
        );
    }

    #[test]
    fn an_overlap_operator_gives_the_generalized_eigenvalues() {
        // H and S are diagonal in the same basis. The energies are the
        // ratios of the elements, and the states have unit S norm. A small
        // subspace makes the iteration restart.
        let h = [4., 1.5, 9., 2., 8., 7.5];
        let s = [2., 0.5, 1.5, 1.6, 2.5, 1.2];
        let mut evc = vec![Z::from_real(0.3); 7];
        for (i, z) in evc.iter_mut().enumerate() {
            z.im = 0.05 * i as f64;
        }
        let mut largest = 0;
        let out = cegterg(
            |lda, m, psi, hpsi, spsi| {
                largest = largest.max(m);
                let spsi = spsi.expect("overlap requested");
                for (j, z) in psi[..lda * m].iter().enumerate() {
                    let i = j % lda;
                    let factor = |d: &[f64]| d.get(i).copied().unwrap_or(0.);
                    hpsi[j] = real_complex_product(factor(&h), *z);
                    spsi[j] = real_complex_product(factor(&s), *z);
                }
                Ok(())
            },
            true,
            6,
            7,
            1,
            3,
            &mut evc,
            1.0e-13,
            &[1],
            false,
            &h,
            &s,
        )
        .unwrap();
        assert_eq!((out.notcnv, largest), (0, 1));
        assert!(out.dav_iter > 2);
        assert!((out.e[0] - 1.25).abs() < 1.0e-12);
        let norm: f64 = evc
            .iter()
            .zip(s)
            .map(|(z, s)| s * (z.re * z.re + z.im * z.im))
            .sum();
        assert!((norm - 1.).abs() < 1.0e-12);
        assert!((evc[3].re.hypot(evc[3].im) - 1.6_f64.sqrt().recip()).abs() < 1.0e-6);
    }

    #[test]
    fn rotation_of_a_larger_start_keeps_the_lowest_states() {
        // Three nonorthogonal columns span the whole space of a diagonal
        // Hamiltonian. The fourth row is padding.
        let energies = [3., 1., 2.];
        let pad = Z::from_real(7.);
        let half = Z::from_real(0.5);
        let psi = [
            [ONE, half, ZERO, pad],
            [ZERO, ONE, Z { re: 0., im: 0.25 }, pad],
            [half, ZERO, ONE, pad],
        ]
        .concat();
        let mut aux = psi.clone();
        for column in aux.chunks_exact_mut(4) {
            for (z, &e) in column.iter_mut().zip(&energies) {
                *z = real_complex_product(e, *z);
            }
        }
        let (evc, e) = rotate_wfc_k(4, 3, 3, 2, &psi, [&aux, &psi]).unwrap();
        assert_eq!((evc.len(), e.len()), (8, 2));
        for (band, (column, row)) in evc.chunks_exact(4).zip([1, 2]).enumerate() {
            assert!((e[band] - energies[row]).abs() < 1.0e-12);
            for (i, z) in column[..3].iter().enumerate() {
                let expected = if i == row { 1. } else { 0. };
                assert!((z.re.hypot(z.im) - expected).abs() < 1.0e-12);
            }
            assert_eq!(column[3], ZERO);
        }
        let (square, all) = rotate_wfc_k(4, 3, 3, 3, &psi, [&aux, &psi]).unwrap();
        assert_eq!(square.len(), 12);
        for (energy, expected) in all.iter().zip([1., 2., 3.]) {
            assert!((energy - expected).abs() < 1.0e-12);
        }
    }

    #[test]
    fn reduced_solver_restores_the_lower_triangle_and_clears_padding() {
        let guard = Z::from_real(99.);
        let mut h = [ONE, ZERO, guard, ZERO, Z::from_real(3.), guard];
        let mut s = [ONE, ZERO, guard, ZERO, ONE, guard];
        let mut e = [0.; 2];
        let mut v = [guard; 3];
        laxlib_cdiaghg(2, 1, &mut h, &mut s, 3, &mut e, &mut v).unwrap();
        assert_eq!(e[0], 1.);
        assert_eq!(&v[..2], &[ONE, ZERO]);
        for matrix in [h, s] {
            assert_eq!((matrix[2], matrix[5]), (ZERO, ZERO));
        }
    }
}
