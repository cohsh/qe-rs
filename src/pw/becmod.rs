//! QE 7.6 Modules/becmod.f90. Copyright (C) 2001-2024 Quantum ESPRESSO
//! Foundation. GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Serial collinear complex projections. A process owns its bec_type and
//! can reuse the allocated matrix across calls. MPI reductions are absent.
#![allow(non_camel_case_types, reason = "Keep the original type name")]

use super::nonlocal::{ProjectorError, dimension, product};
use crate::blas::{ZGEMM, ZGEMV};
use crate::diagnostics::QeError;
use crate::fortran::{Complex64, FArray, allocate};

#[derive(Default, Debug)]
pub struct bec_type {
    pub r: Option<FArray<f64, 2>>,
    pub k: Option<FArray<Complex64, 2>>,
    pub nc: Option<FArray<Complex64, 3>>,
    pub nbnd: Option<i32>,
}

pub fn is_allocated_bec_type(bec: &bec_type) -> bool {
    bec.r.is_some() || bec.nc.is_some() || bec.k.is_some()
}

pub fn allocate_bec_type(
    nkb: usize,
    nbnd: usize,
    bec: &mut bec_type,
) -> Result<(), ProjectorError> {
    bec.nbnd = Some(dimension(nbnd)?);
    allocate(
        &mut bec.k,
        [nkb, nbnd],
        [1; 2],
        "bec%k",
        ProjectorError::Input,
    )?;
    bec.k
        .as_mut()
        .expect("allocated above")
        .fill(Complex64::default());
    Ok(())
}

pub fn deallocate_bec_type(bec: &mut bec_type) {
    bec.nbnd = Some(0);
    bec.r = None;
    bec.nc = None;
    bec.k = None;
}

fn mismatch(code: i32) -> ProjectorError {
    QeError {
        routine: "calbec",
        message: "size mismatch",
        code,
    }
    .into()
}

/// beta has npwx rows. The band count defaults to the number of complete
/// columns in psi. Only columns 1 through m are defined for npw > 0.
pub fn calbec_k(
    npw: usize,
    beta: &[Complex64],
    psi: &[Complex64],
    betapsi: &mut FArray<Complex64, 2>,
    nbnd: Option<usize>,
    npwx: usize,
) -> Result<(), ProjectorError> {
    betapsi.undefine();
    if beta.is_empty() {
        return Ok(());
    }
    if npwx == 0 || beta.len() % npwx != 0 || psi.len() % npwx != 0 {
        return Err(mismatch(1));
    }
    let nkb = beta.len() / npwx;
    if npw == 0 {
        betapsi.fill(Complex64::default());
    }
    if npwx < npw {
        return Err(mismatch(2));
    }
    let m = nbnd.unwrap_or(psi.len() / npwx);
    if nkb != betapsi.shape()[0] || m > betapsi.shape()[1] {
        return Err(mismatch(3));
    }
    if m > psi.len() / npwx {
        return Err(mismatch(1));
    }
    let active = product(nkb, m)?;
    let (n, ld, k) = (dimension(npw)?, dimension(npwx)?, dimension(nkb)?);
    let one = Complex64::from_real(1.0);
    let zero = Complex64::default();
    for i in 0..active {
        betapsi.set_linear(i, zero)?;
    }
    let values = betapsi.defined_prefix_mut(active)?;
    if m == 1 {
        ZGEMV(b'C', n, k, one, beta, ld, psi, 1, zero, values, 1)?;
    } else {
        ZGEMM(
            b'C',
            b'N',
            k,
            dimension(m)?,
            n,
            one,
            beta,
            ld,
            psi,
            ld,
            zero,
            values,
            k,
        )?;
    }
    Ok(())
}

pub fn calbec_bec_type(
    npw: usize,
    beta: &[Complex64],
    psi: &[Complex64],
    betapsi: &mut bec_type,
    nbnd: Option<usize>,
    npwx: usize,
) -> Result<(), ProjectorError> {
    let k = betapsi
        .k
        .as_mut()
        .ok_or(ProjectorError::Input("unallocated bec%k"))?;
    calbec_k(npw, beta, psi, k, nbnd, npwx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_band_count_and_empty_plane_wave_set_define_different_regions() {
        let mut bec = bec_type::default();
        allocate_bec_type(1, 3, &mut bec).unwrap();
        let wave = [Complex64::from_real(2.0)];
        for npw in [1, 0] {
            calbec_bec_type(npw, &wave, &wave, &mut bec, Some(1), 1).unwrap();
            let values = bec.k.as_ref().unwrap();
            assert_eq!(values.defined(), &[true, npw == 0, npw == 0]);
            assert_eq!(
                values.get([1, 1]).unwrap().re,
                if npw == 0 { 0.0 } else { 4.0 }
            );
        }
        deallocate_bec_type(&mut bec);
        assert!(!is_allocated_bec_type(&bec));
    }
}
