//! QE 7.6 `EPW/src/wannier2bloch.f90`.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2010-2016 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

//! Serial CPU transforms for position, dipole and electron-phonon matrices.
//! The caller supplies the phase factors and Bloch rotation matrices.

use super::interpolation::{InterpolationError, Result, Z, require};
use crate::blas::{ZGEMM, ZGEMV, rotations::divide};
use crate::constants::eps4;
use crate::fortran::{ArrayError, Complex64, FArray, workspace};
use crate::ph::geometry::pattern_products;
use crate::precision::{complex_product, complex_real_product, complex_sum};
use crate::w90_matrix::dimension;

// The first index varies fastest. Allocate defined CPU outputs once and
// expose the flat storage to the same ZGEMV/ZGEMM routines used elsewhere.
pub(super) fn zeros<T: Default + Clone, const N: usize>(shape: [usize; N]) -> Result<FArray<T, N>> {
    let mut array = FArray::uninitialized(shape, [1; N])?;
    array.fill(T::default());
    Ok(array)
}

fn packed_rows(nbnd: usize, npol: usize) -> Result<usize> {
    let rows = nbnd
        .checked_mul(nbnd)
        .and_then(|n| n.checked_mul(npol))
        .ok_or(ArrayError::SizeOverflow)?;
    require(rows > 0, "nbnd")?;
    dimension(rows)?;
    Ok(rows)
}

fn fourier(
    rows: usize,
    nrr: usize,
    a: &[Complex64],
    cfac: &[Complex64],
    beta: f64,
    out: &mut [Complex64],
) -> Result {
    let m = dimension(rows)?;
    ZGEMV(
        b'n',
        m,
        dimension(nrr)?,
        Complex64::from_real(1.),
        a,
        m,
        cfac,
        1,
        Complex64::from_real(beta),
        out,
        1,
    )?;
    Ok(())
}

fn position_shape(crrw: &Z<4>) -> Result<(usize, usize, usize)> {
    let [npol, nbnd, n2, nrr] = crrw.shape();
    require(npol == 3 && nbnd == n2 && nrr > 0, "position matrix")?;
    Ok((nbnd, nrr, packed_rows(nbnd, npol)?))
}

pub fn rrwan2bloch(crrw: &Z<4>, cfac: &Z<1>) -> Result<Z<3>> {
    let (nbnd, nrr, rows) = position_shape(crrw)?;
    require(cfac.len() == nrr, "cfac")?;
    let mut rrf = zeros([3, nbnd, nbnd])?;
    fourier(
        rows,
        nrr,
        crrw.as_defined_slice()?,
        cfac.as_defined_slice()?,
        0.,
        rrf.defined_prefix_mut(rows)?,
    )?;
    Ok(rrf)
}

fn pairs(cfac: &Z<2>, nrr: usize) -> Result<usize> {
    let [nr, nk] = cfac.shape();
    require(nr == nrr && nk % 2 == 0 && nk > 0, "paired cfac")?;
    dimension(nk)?;
    Ok(nk)
}

pub fn rrwan2bloch_batch(crrw: &Z<4>, cfac: &Z<2>) -> Result<Z<4>> {
    let (nbnd, nrr, rows) = position_shape(crrw)?;
    let nk = pairs(cfac, nrr)?;
    let mut rrf = zeros([3, nbnd, nbnd, nk])?;
    let (m, k) = (dimension(rows)?, dimension(nrr)?);
    ZGEMM(
        b'n',
        b'n',
        m,
        dimension(nk)?,
        k,
        Complex64::from_real(1.),
        crrw.as_defined_slice()?,
        m,
        cfac.as_defined_slice()?,
        k,
        Complex64::default(),
        rrf.defined_prefix_mut(rrf.len())?,
        m,
    )?;
    Ok(rrf)
}

/// Select momentum or dipole data. Providing the band energies enables
/// the eig_read rescaling with the original strict gap test.
pub fn dmewan2bloch(
    cdmew: &Z<4>,
    cpmew: &Z<4>,
    cuf: &Z<2>,
    cfac: &Z<1>,
    use_momentum: Option<bool>,
    energies: Option<(&[f64], &[f64])>,
) -> Result<Z<3>> {
    let source = if use_momentum.unwrap_or(false) {
        cpmew
    } else {
        cdmew
    };
    let (nbnd, nrr, rows) = position_shape(source)?;
    require(
        cuf.shape() == [nbnd, nbnd] && cfac.len() == nrr,
        "dipole dimensions",
    )?;
    let mut cdmef = workspace(rows, ArrayError::AllocationFailure)?;
    fourier(
        rows,
        nrr,
        source.as_defined_slice()?,
        cfac.as_defined_slice()?,
        1.,
        &mut cdmef,
    )?;
    let mut dmef = zeros([3, nbnd, nbnd])?;
    let result = dmef.defined_prefix_mut(rows)?;
    let mut plane = workspace(rows / 3, ArrayError::AllocationFailure)?;
    let mut rotated = workspace(rows / 3, ArrayError::AllocationFailure)?;
    let u = cuf.as_defined_slice()?;
    for ipol in 0..3 {
        for (value, &entry) in plane.iter_mut().zip(cdmef[ipol..].iter().step_by(3)) {
            *value = entry;
        }
        // Here the right product is evaluated first, as for a dynamical matrix.
        pattern_products(nbnd, u, &plane, &mut rotated, false)?;
        for (value, &entry) in result[ipol..].iter_mut().step_by(3).zip(&rotated) {
            *value = entry;
        }
    }
    if let Some((etf, etf_ks)) = energies {
        require(etf.len() >= nbnd && etf_ks.len() >= nbnd, "band energies")?;
        for ibnd in 0..nbnd {
            for jbnd in 0..nbnd {
                let gap = etf_ks[ibnd] - etf_ks[jbnd];
                if gap.abs() > eps4 {
                    let p = 3 * (ibnd + jbnd * nbnd);
                    for value in &mut result[p..p + 3] {
                        *value = divide(complex_real_product(*value, etf[ibnd] - etf[jbnd]), gap);
                    }
                }
            }
        }
    }
    Ok(dmef)
}

/// The optional long argument defaults to true in the source. Requesting
/// a polar or quadrupolar correction needs the unported rgd_blk_epw.
#[derive(Clone, Copy, Debug, Default)]
pub struct LongRange {
    pub long: Option<bool>,
    pub lpolar: bool,
    pub qrpl: bool,
}

impl LongRange {
    fn check(self) -> Result {
        if self.long.unwrap_or(true) && (self.lpolar || self.qrpl) {
            return Err(InterpolationError::LongRangeRequired);
        }
        Ok(())
    }
}

// Electron-phonon transforms multiply on the left first. For a batch,
// the odd one-based input slots are compacted into the first nkf slots.
fn rotate_eph(
    nbnd: usize,
    cufkk: &[Complex64],
    cufkq: &[Complex64],
    epmatf: &mut [Complex64],
    (input, output): (usize, usize),
    eptmp: &mut [Complex64],
) -> Result {
    let n = dimension(nbnd)?;
    let (one, zero) = (Complex64::from_real(1.), Complex64::default());
    ZGEMM(
        b'n',
        b'n',
        n,
        n,
        n,
        one,
        cufkq,
        n,
        &epmatf[input..],
        n,
        zero,
        eptmp,
        n,
    )?;
    ZGEMM(
        b'n',
        b'c',
        n,
        n,
        n,
        one,
        eptmp,
        n,
        cufkk,
        n,
        zero,
        &mut epmatf[output..],
        n,
    )?;
    Ok(())
}

fn interpolate<const D: usize>(
    epmatw: &Z<4>,
    cfac: &[Complex64],
    nk: usize,
    epmatf: &mut Z<D>,
    correction: LongRange,
) -> Result<usize> {
    correction.check()?;
    let [nbnd, n2, nrr, nmodes] = epmatw.shape();
    require(
        nbnd == n2 && nrr > 0 && nmodes > 0 && cfac.len() == nrr * nk,
        "epmatw",
    )?;
    let rows = packed_rows(nbnd, 1)?;
    let matrices = epmatw.as_defined_slice()?;
    let result = epmatf.defined_prefix_mut(epmatf.len())?;
    for imode in 0..nmodes {
        let a = &matrices[imode * rows * nrr..];
        for ik in 0..nk {
            let p = rows * (ik + nk * imode);
            fourier(
                rows,
                nrr,
                a,
                &cfac[ik * nrr..],
                1.,
                &mut result[p..p + rows],
            )?;
        }
    }
    Ok(rows)
}

pub fn ephwan2bloch(
    epmatw: &Z<4>,
    cufkk: &Z<2>,
    cufkq: &Z<2>,
    cfac: &Z<1>,
    correction: LongRange,
) -> Result<Z<3>> {
    let [nbnd, _, _, nmodes] = epmatw.shape();
    require(
        cufkk.shape() == [nbnd, nbnd] && cufkq.shape() == cufkk.shape(),
        "rotation matrices",
    )?;
    let mut epmatf = zeros([nbnd, nbnd, nmodes])?;
    let rows = interpolate(epmatw, cfac.as_defined_slice()?, 1, &mut epmatf, correction)?;
    let (uk, uq) = (cufkk.as_defined_slice()?, cufkq.as_defined_slice()?);
    let mut eptmp = workspace(rows, ArrayError::AllocationFailure)?;
    for block in epmatf
        .defined_prefix_mut(epmatf.len())?
        .chunks_exact_mut(rows)
    {
        rotate_eph(nbnd, uk, uq, block, (0, 0), &mut eptmp)?;
    }
    Ok(epmatf)
}

pub fn ephwan2bloch_batch(
    epmatw: &Z<4>,
    cuf: &Z<3>,
    cfac: &Z<2>,
    correction: LongRange,
) -> Result<Z<4>> {
    let [nbnd, _, nrr, nmodes] = epmatw.shape();
    let nk = pairs(cfac, nrr)?;
    require(cuf.shape() == [nbnd, nbnd, nk], "paired rotations")?;
    let mut epmatf = zeros([nbnd, nbnd, nk, nmodes])?;
    let rows = interpolate(
        epmatw,
        cfac.as_defined_slice()?,
        nk,
        &mut epmatf,
        correction,
    )?;
    let u = cuf.as_defined_slice()?;
    let mut epmatf_mode = workspace(rows, ArrayError::AllocationFailure)?;
    for block in epmatf
        .defined_prefix_mut(epmatf.len())?
        .chunks_exact_mut(rows * nk)
    {
        for ik in 0..nk / 2 {
            let ikk = 2 * ik;
            let ikq = ikk + 1;
            rotate_eph(
                nbnd,
                &u[rows * ikk..],
                &u[rows * ikq..],
                block,
                (rows * ikk, rows * ik),
                &mut epmatf_mode,
            )?;
        }
    }
    Ok(epmatf)
}

/// One phonon mode. The Wigner-Seitz branch has one phase vector per
/// Wannier pair, with each sum taken in increasing real-space index.
pub fn ephwan2bloch_mem(
    epmatw: &Z<3>,
    cufkk: &Z<2>,
    cufkq: &Z<2>,
    cfac: &Z<3>,
    use_ws: bool,
) -> Result<Z<2>> {
    let [nbnd, n2, nrr] = epmatw.shape();
    let [nr, dims, d2] = cfac.shape();
    require(
        nbnd == n2 && nr == nrr && nr > 0 && d2 == dims && dims > 0 && (!use_ws || dims <= nbnd),
        "phase dimensions",
    )?;
    require(
        cufkk.shape() == [nbnd, nbnd] && cufkq.shape() == cufkk.shape(),
        "rotation matrices",
    )?;
    let rows = packed_rows(nbnd, 1)?;
    let mut epmatf = zeros([nbnd, nbnd])?;
    let result = epmatf.defined_prefix_mut(rows)?;
    let a = epmatw.as_defined_slice()?;
    let phase = cfac.as_defined_slice()?;
    if use_ws {
        for iw2 in 0..dims {
            for iw in 0..dims {
                let p = iw + iw2 * nbnd;
                let base = nrr * (iw + iw2 * dims);
                for ir in 0..nrr {
                    result[p] = complex_sum(
                        result[p],
                        complex_product(a[p + rows * ir], phase[base + ir]),
                    );
                }
            }
        }
    } else {
        fourier(rows, nrr, a, phase, 1., result)?;
    }
    let mut eptmp = workspace(rows, ArrayError::AllocationFailure)?;
    rotate_eph(
        nbnd,
        cufkk.as_defined_slice()?,
        cufkq.as_defined_slice()?,
        result,
        (0, 0),
        &mut eptmp,
    )?;
    Ok(epmatf)
}

// Each tensor term is multiplied from left to right before accumulation.
// The site-diagonal and full tensors have different outer loop orders.
struct Projection<'a> {
    source: &'a [Complex64],
    cuf: &'a [Complex64],
    nmodes: usize,
    rows: usize,
    result: &'a mut [Complex64],
}

impl Projection<'_> {
    fn add(&mut self, output: usize, term: usize, left: Option<usize>, right: usize) {
        let column = output * self.nmodes;
        let conj = left.map(|index| self.cuf[column + index].conj());
        let factor = self.cuf[column + right];
        let values = &self.source[self.rows * term..][..self.rows];
        let target = &mut self.result[self.rows * output..][..self.rows];
        for (value, &entry) in target.iter_mut().zip(values) {
            let first = match conj {
                Some(u) => complex_product(entry, u),
                None => entry,
            };
            *value = complex_sum(*value, complex_product(first, factor));
        }
    }
}

fn project<const D: usize>(
    source: &Z<D>,
    cuf: &Z<2>,
    body: impl FnOnce(&mut Projection<'_>),
) -> Result<Z<3>> {
    let shape = source.shape();
    let nbnd = shape[0];
    let nmodes = shape[D - 1];
    require(
        shape[1] == nbnd && cuf.shape() == [nmodes, nmodes],
        "mode matrix",
    )?;
    let rows = packed_rows(nbnd, 1)?;
    let mut output = zeros([nbnd, nbnd, nmodes])?;
    body(&mut Projection {
        source: source.as_defined_slice()?,
        cuf: cuf.as_defined_slice()?,
        nmodes,
        rows,
        result: output.defined_prefix_mut(output.len())?,
    });
    Ok(output)
}

pub fn dwwan2blochp(dwmatef: &Z<4>, cuf: &Z<2>) -> Result<Z<3>> {
    let [_, _, ndir, nmodes] = dwmatef.shape();
    require(ndir == 3 && nmodes % 3 == 0, "Debye-Waller tensor")?;
    project(dwmatef, cuf, |p| {
        for imode in 0..nmodes {
            let iatm = imode / 3;
            for jdir in 0..3 {
                let jmode = 3 * iatm + jdir;
                for kmode in 0..nmodes {
                    p.add(kmode, jdir + 3 * imode, Some(imode), jmode);
                }
            }
        }
    })
}

pub fn sthwan2blochp(sthmatef: &Z<4>, cuf: &Z<2>) -> Result<Z<3>> {
    let [_, _, count, nmodes] = sthmatef.shape();
    require(count == nmodes, "second-order tensor")?;
    project(sthmatef, cuf, |p| {
        for imode in 0..nmodes {
            for jmode in 0..nmodes {
                for kmode in 0..nmodes {
                    p.add(imode, kmode + nmodes * jmode, Some(kmode), jmode);
                }
            }
        }
    })
}

pub fn dgwan2blochp(dgmatef: &Z<3>, cuf: &Z<2>) -> Result<Z<3>> {
    project(dgmatef, cuf, |p| {
        for imode in 0..p.nmodes {
            for jmode in 0..p.nmodes {
                p.add(imode, jmode, None, jmode);
            }
        }
    })
}
