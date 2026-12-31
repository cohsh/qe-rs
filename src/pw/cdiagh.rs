//! Dense Hermitian eigenproblem of QE 7.6 PW/src/cdiagh.f90.
//! Copyright (C) 2001-2007 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The eigensolver chooses its own workspace, so the block-size query is
//! not needed, and there is no band group to broadcast to.

use super::electrons::Result;
use super::fft_scalar_FFTW::storage;
use super::nonlocal::product;
use crate::fortran::Complex64 as Z;
use crate::lapack::hermitian::ZHEEV;

/// All eigenvalues e(n), in ascending order, and eigenvectors v(ldh,n) of
/// the Hermitian matrix h(ldh,n), which is read from its upper triangle.
pub fn cdiagh(n: usize, h: &[Z], ldh: usize, e: &mut [f64], v: &mut [Z]) -> Result<()> {
    if ldh != n {
        return Err("cdiagh: the leading dimension must equal the order".into());
    }
    let size = product(ldh, n)?;
    storage(h.len(), size)?;
    storage(v.len(), size)?;
    storage(e.len(), n)?;
    v.copy_from_slice(h);
    let info = ZHEEV(n, v, e)?;
    if info != 0 {
        return Err(format!("cdiagh: diagonalization (ZHEEV) failed ({info})").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_upper_triangle_gives_ascending_values_and_orthonormal_vectors() {
        // [[2, -i], [i, 2]] has the eigenvalues 1 and 3. The lower entry
        // is wrong on purpose and must be ignored.
        let h = [
            Z { re: 2.0, im: 0.0 },
            Z { re: 9.0, im: 9.0 },
            Z { re: 0.0, im: -1.0 },
            Z { re: 2.0, im: 0.0 },
        ];
        let mut e = [0.0; 2];
        let mut v = [Z::default(); 4];
        cdiagh(2, &h, 2, &mut e, &mut v).unwrap();
        assert!((e[0] - 1.0).abs() < 1.0e-14 && (e[1] - 3.0).abs() < 1.0e-14);
        for column in v.chunks_exact(2) {
            let norm: f64 = column.iter().map(|z| z.re * z.re + z.im * z.im).sum();
            assert!((norm - 1.0).abs() < 1.0e-14);
        }
        // H v = e v for the first pair, with H(2,1) = conj(H(1,2)) = i.
        let (a, b) = (v[0], v[1]);
        let first = Z {
            re: 2.0 * a.re + b.im,
            im: 2.0 * a.im - b.re,
        };
        let second = Z {
            re: -a.im + 2.0 * b.re,
            im: a.re + 2.0 * b.im,
        };
        assert!((first.re - a.re).abs() < 1.0e-14 && (first.im - a.im).abs() < 1.0e-14);
        assert!((second.re - b.re).abs() < 1.0e-14 && (second.im - b.im).abs() < 1.0e-14);
    }

    #[test]
    fn a_padded_leading_dimension_and_short_storage_are_rejected() {
        let h = [Z::default(); 6];
        let mut v = [Z::default(); 6];
        assert!(cdiagh(2, &h, 3, &mut [0.0; 2], &mut v).is_err());
        assert!(cdiagh(2, &h[..4], 2, &mut [0.0; 1], &mut v[..4]).is_err());
    }
}
