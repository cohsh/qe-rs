//! QE 7.6 `EPW/src/wigner.f90`.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2010-2019 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! Copyright (C) 2007-2009 Jesse Noffsinger, Brad Malone, Feliciano Giustino
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

//! Wigner-Seitz multiplicities for column-major real-space matrix elements.

use super::interpolation::{Result, Z, require};
use crate::blas::rotations::divide;
use crate::fortran::{Complex64, FArray};

fn weighted(value: &mut Complex64, weight: i32, use_ws: bool) {
    *value = if use_ws && weight <= 0 {
        Complex64::default()
    } else {
        divide(*value, f64::from(weight))
    };
}

fn normalization<'a>(
    array: &'a mut Z<5>,
    ndegen: &'a FArray<i32, 3>,
) -> Result<(&'a mut [Complex64], &'a [i32])> {
    let weights = ndegen.as_defined_slice()?;
    Ok((array.defined_prefix_mut(array.len())?, weights))
}

/// Normalize a (npol,nbnd,nbnd,nrr,nmodes) array by the real-space multiplicity.
pub fn wigner_divide_ndegen(array: &mut Z<5>, ndegen: &FArray<i32, 3>, use_ws: bool) -> Result {
    let [npol, nbnd, n2, nrr, nmodes] = array.shape();
    let [nr, dims, d2] = ndegen.shape();
    require(
        n2 == nbnd && nr == nrr && dims == d2 && if use_ws { dims <= nbnd } else { dims > 0 },
        "ndegen",
    )?;
    if array.is_empty() {
        return Ok(());
    }
    let (data, weights) = normalization(array, ndegen)?;
    let plane = npol * nbnd * nbnd;
    for imode in 0..nmodes {
        let start = imode * nrr * plane;
        if use_ws {
            for iw2 in 0..dims {
                for iw in 0..dims {
                    for ir in 0..nrr {
                        let weight = weights[ir + nrr * (iw + iw2 * dims)];
                        let p = start + ir * plane + npol * (iw + iw2 * nbnd);
                        for value in &mut data[p..p + npol] {
                            weighted(value, weight, true);
                        }
                    }
                }
            }
        } else {
            for (ir, &weight) in weights[..nrr].iter().enumerate() {
                let p = start + ir * plane;
                for value in &mut data[p..p + plane] {
                    weighted(value, weight, false);
                }
            }
        }
    }
    Ok(())
}

/// Inclusive combined mode and lattice-vector interval from global_var.
#[derive(Clone, Copy, Debug)]
pub struct WignerRange {
    pub irg_start: i32,
    pub irn_start: i32,
    pub irn_stop: i32,
}

/// Normalize a local (nbnd,nbnd,nrr_k,nmodes,nrr_g) electron-phonon array.
pub fn wigner_divide_ndegen_epmat(
    array: &mut Z<5>,
    ndegen: &FArray<i32, 3>,
    use_ws: bool,
    range: WignerRange,
) -> Result {
    let [nbnd, n2, nrr_k, nmodes, nrr_g] = array.shape();
    let [dims, ng, dims2] = ndegen.shape();
    if range.irn_start > range.irn_stop {
        return Ok(());
    }
    require(
        nmodes > 0
            && nbnd == n2
            && ng == nrr_g
            && dims > 0
            && dims2 > 0
            && range.irg_start > 0
            && range.irn_start > 0
            && (!use_ws || (dims >= nbnd && dims2 >= nmodes.div_ceil(3))),
        "epmat dimensions",
    )?;
    let first = range.irg_start as usize - 1;
    let start = range.irn_start as usize - 1;
    let stop = range.irn_stop as usize;
    require(
        start / nmodes >= first && (stop - 1) / nmodes < nrr_g,
        "epmat interval",
    )?;
    if array.is_empty() {
        return Ok(());
    }
    let (data, weights) = normalization(array, ndegen)?;
    let plane = nbnd * nbnd * nrr_k;
    for irn in start..stop {
        let ir_g = irn / nmodes;
        let imode = irn % nmodes;
        let ir_g_loc = ir_g - first;
        let iatm = if use_ws { imode / 3 } else { 0 };
        let p = (ir_g_loc * nmodes + imode) * plane;
        let offset = dims * (ir_g + nrr_g * iatm);
        for column in data[p..p + plane].chunks_exact_mut(nbnd) {
            for (iw, value) in column.iter_mut().enumerate() {
                let weight = weights[offset + if use_ws { iw } else { 0 }];
                weighted(value, weight, use_ws);
            }
        }
    }
    Ok(())
}
