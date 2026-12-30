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

/// The populated prefix of one EPW real-space cell. The wrapper permutes
/// the electron-phonon weights into (Wannier index, R, atom) order.
pub struct CellPoints {
    pub irvec: Vec<[i32; 3]>,
    pub ndegen: FArray<i32, 3>,
    pub wslen: Vec<f64>,
}

pub struct Cells {
    pub k: CellPoints,
    pub q: CellPoints,
    pub g: CellPoints,
}

type Lattice = [[f64; 3]; 3];

fn transform(points: &mut FArray<f64, 2>, basis: &Lattice, flag: i32) -> Result<()> {
    let [rows, n] = points.shape();
    require(rows == 3 && n > 0, "Wigner-Seitz shifts")?;
    Ok(crate::pw::geometry::cryst_to_cart(
        crate::w90_matrix::dimension(n)?,
        points,
        basis,
        flag,
    )?)
}

fn sorted(points: &mut [([i32; 3], i32)]) -> Result<()> {
    let n = crate::w90_matrix::dimension(points.len())?;
    let mut keys: Vec<_> = points
        .iter()
        .map(|&([x, y, z], _)| f64::from(x) * 1.0e6 + f64::from(y) * 1.0e3 + f64::from(z))
        .collect();
    let mut indices: Vec<_> = (1..=n).collect();
    crate::sort::hpsort(n, &mut keys, &mut indices).expect("one key and one index per point");
    let original = points.to_vec();
    for (point, index) in points.iter_mut().zip(indices) {
        *point = original[index as usize - 1];
    }
    Ok(())
}

fn cell_search(
    grid: [i32; 3],
    at: &Lattice,
    centres: &FArray<f64, 2>,
    atoms: Option<&FArray<f64, 2>>,
    sort: bool,
) -> Result<CellPoints> {
    use super::kfold::grid_size;
    use crate::cell::{
        dot,
        ws::{length_squared, translations, triples},
    };
    use crate::constants::eps6;
    use crate::diagnostics::QeError;
    use crate::fortran::{ArrayError, workspace};
    use std::collections::HashMap;

    let mixed = atoms.is_some();
    let routine = if mixed {
        "wigner_seitzg"
    } else {
        "wigner_seitzkq"
    };
    let size = grid_size(grid)?;
    let capacity = size.checked_mul(20).ok_or(ArrayError::SizeOverflow)? as usize;
    let shifts = translations(grid, [3; 3])?;
    let adot = at.map(|a| at.map(|b| dot(a, b)));
    let mut dist = workspace(shifts.len(), ArrayError::AllocationFailure)?;
    let targets = atoms.unwrap_or(centres);
    let dims = centres.shape()[1];
    let dims2 = targets.shape()[1];
    let mut irvec = Vec::new();
    let mut lookup = HashMap::new();
    let mut lists = Vec::new();
    for (iw, center) in centres.as_defined_slice()?.chunks_exact(3).enumerate() {
        for (j, target) in targets.as_defined_slice()?.chunks_exact(3).enumerate() {
            let mut points = Vec::new();
            for base in triples([0; 3], grid.map(|n| n - 1)) {
                let mut mindist = f64::INFINITY;
                for (d, offset) in dist.iter_mut().zip(&shifts) {
                    let ndiff = std::array::from_fn(|i| {
                        f64::from(base[i] + offset[i]) + target[i] - center[i]
                    });
                    *d = length_squared(&adot, ndiff);
                    mindist = mindist.min(*d);
                }
                let cutoff = mindist + eps6;
                let cnt = dist.iter().filter(|&&d| d < cutoff).count() as i32;
                for (&d, offset) in dist.iter().zip(&shifts) {
                    if d < cutoff {
                        points.push((std::array::from_fn(|i| base[i] + offset[i]), cnt));
                    }
                }
            }
            if sort {
                sorted(&mut points)?;
            }
            // Preserve first occurrence and the original pair traversal order.
            for &(point, _) in &points {
                lookup.entry(point).or_insert_with(|| {
                    irvec.push(point);
                    irvec.len() - 1
                });
            }
            let pair = if mixed { j + dims2 * iw } else { iw + dims * j };
            lists.push((pair, points));
        }
    }
    let nrr = irvec.len();
    if nrr > capacity {
        return Err(QeError {
            routine,
            message: "too many WS points, try to increase the bound 20*nc1*nc2*nc3",
            code: 1,
        }
        .into());
    }
    let mut ndegen = FArray::uninitialized([nrr, dims2, dims], [1; 3])?;
    ndegen.fill(0);
    let all = ndegen.defined_prefix_mut(ndegen.len())?;
    for (pair, points) in lists {
        let weights = &mut all[pair * nrr..][..nrr];
        let mut tot = 0.;
        for (point, cnt) in points {
            weights[lookup[&point]] = cnt;
            tot += 1. / f64::from(cnt);
        }
        let tot2 = weights
            .iter()
            .filter(|&&n| n > 0)
            .fold(0., |acc, &n| acc + 1. / f64::from(n));
        if (tot - f64::from(size)).abs() > eps6 {
            let message = if mixed {
                " weights do not add up to nqc1*nqc2*nqc3"
            } else {
                " weights do not add up to nc1*nc2*nc3"
            };
            return Err(QeError {
                routine,
                message,
                code: 1,
            }
            .into());
        }
        if (tot - tot2).abs() > eps6 {
            return Err(QeError {
                routine,
                message: " weigths of pair of atoms is not equal to global weights",
                code: 1,
            }
            .into());
        }
    }
    let wslen = irvec
        .iter()
        .map(|point| length_squared(&adot, point.map(f64::from)).sqrt())
        .collect();
    Ok(CellPoints {
        irvec,
        ndegen,
        wslen,
    })
}

/// EPW converts the supplied positions to fractional coordinates in place
/// and transforms them back to Cartesian coordinates before returning.
pub fn wigner_seitzkq(
    grid: [i32; 3],
    at: &Lattice,
    bg: &Lattice,
    shift: &mut FArray<f64, 2>,
    sort: bool,
) -> Result<CellPoints> {
    transform(shift, bg, -1)?;
    let points = cell_search(grid, at, shift, None, sort)?;
    transform(shift, at, 1)?;
    Ok(points)
}

pub fn wigner_seitzg(
    grid: [i32; 3],
    at: &Lattice,
    bg: &Lattice,
    w_centers: &mut FArray<f64, 2>,
    tau: &mut FArray<f64, 2>,
    sort: bool,
) -> Result<CellPoints> {
    transform(tau, bg, -1)?;
    transform(w_centers, bg, -1)?;
    let points = cell_search(grid, at, w_centers, Some(tau), sort)?;
    transform(tau, at, 1)?;
    transform(w_centers, at, 1)?;
    Ok(points)
}

pub fn wigner_seitz_wrap(
    nkc: [i32; 3],
    nqc: [i32; 3],
    at: &Lattice,
    bg: &Lattice,
    w_centers: &mut FArray<f64, 2>,
    tau: &mut FArray<f64, 2>,
) -> Result<Cells> {
    if nqc.iter().zip(nkc).any(|(&q, k)| q > k) {
        return Err(crate::diagnostics::QeError {
            routine: "wigner_seitz_wrap",
            message: " the phonon grid should be smaller than electron grid",
            code: 1,
        }
        .into());
    }
    let k = wigner_seitzkq(nkc, at, bg, w_centers, true)?;
    let q = wigner_seitzkq(nqc, at, bg, tau, true)?;
    let mut g = wigner_seitzg(nqc, at, bg, w_centers, tau, true)?;
    let [nrr, dims2, dims] = g.ndegen.shape();
    let mut transposed = FArray::uninitialized([dims, nrr, dims2], [1; 3])?;
    for ir in 0..nrr {
        for na in 0..dims2 {
            for iw in 0..dims {
                let value = g.ndegen.data()[ir + nrr * (na + dims2 * iw)];
                transposed.set_linear(iw + dims * (ir + nrr * na), value)?;
            }
        }
    }
    g.ndegen = transposed;
    Ok(Cells { k, q, g })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_cell_uses_the_atom_as_the_last_weight_index() {
        let unit = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let mut centres = FArray::from_vec([3, 2], [1; 2], vec![0., 0., 0., 0.5, 0., 0.]).unwrap();
        let mut sites = FArray::from_vec([3, 1], [1; 2], vec![0., 0., 0.]).unwrap();
        let cells = wigner_seitz_wrap([2, 1, 1], [1, 1, 1], &unit, &unit, &mut centres, &mut sites)
            .unwrap();
        assert_eq!(cells.g.irvec, [[0, 0, 0], [1, 0, 0]]);
        assert_eq!(cells.g.ndegen.shape(), [2, 2, 1]);
        assert_eq!(cells.g.ndegen.data(), [1, 2, 0, 2]);
    }
}
