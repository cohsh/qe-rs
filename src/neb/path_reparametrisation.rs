//! QE 7.6 NEB/src/path_reparametrisation.f90. Copyright (C) 2003-2006
//! Quantum ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.
#![allow(non_snake_case, reason = "Match the rank-specific spline procedures")]

use super::{Path, separation};
use crate::basic_algebra_routines::Result;
use crate::upf::splinelib::{dosplineint_1D, dosplineint_2D};

fn interval(points: usize, ni: usize, nf: usize) -> Result<std::ops::Range<usize>> {
    if ni == 0 || ni >= nf || nf > points {
        return Err("invalid path interpolation interval".into());
    }
    Ok(ni - 1..nf)
}

fn mesh(
    vec: &[f64],
    dim: usize,
    scalar: bool,
    mut edge: impl FnMut(usize, f64) -> Result<()>,
) -> Result<Vec<f64>> {
    let mut old_mesh = vec![0.; vec.len() / dim];
    for i in 1..old_mesh.len() {
        let first = i * dim;
        let len = if scalar {
            (vec[first] - vec[first - 1]).abs()
        } else {
            separation(&vec[first..first + dim], &vec[first - dim..first])?
        };
        old_mesh[i] = old_mesh[i - 1] + len;
        edge(i - 1, len)?;
    }
    Ok(old_mesh)
}

fn interpolate(
    vec: &mut [f64],
    rank: Option<usize>,
    ni: usize,
    nf: usize,
    nim: Option<usize>,
) -> Result<()> {
    let dim1 = rank.unwrap_or(1);
    if dim1 == 0 || vec.len() % dim1 != 0 {
        return Err("invalid path rank".into());
    }
    let n = vec.len() / dim1;
    let dest = interval(n, ni, nf)?;
    let source = match nim {
        Some(end) => interval(n, 1, end)?,
        None => dest.clone(),
    };
    let old = &vec[dim1 * source.start..dim1 * source.end];
    let mut old_mesh = mesh(old, dim1, rank.is_none(), |_, _| Ok(()))?;
    let length = old_mesh[source.len() - 1];
    if length == 0. {
        return Err("zero length spline path".into());
    }
    let delta = length / (nf - ni) as f64;
    let new_mesh: Vec<_> = (0..dest.len()).map(|j| j as f64 * delta / length).collect();
    for x in &mut old_mesh {
        *x /= length;
    }
    let mut new_vec = vec![0.; dim1 * dest.len()];
    if rank.is_none() {
        dosplineint_1D(&old_mesh, old, &new_mesh, &mut new_vec)?;
    } else {
        dosplineint_2D(
            &old_mesh,
            old,
            [dim1, source.len()],
            &new_mesh,
            &mut new_vec,
            [dim1, dest.len()],
        )?;
    }
    vec[dest.start * dim1..dest.end * dim1].copy_from_slice(&new_vec);
    Ok(())
}

pub fn spline_interpolation_1D(
    vec: &mut [f64],
    ni: usize,
    nf: usize,
    nim: Option<usize>,
) -> Result<()> {
    interpolate(vec, None, ni, nf, nim)
}

pub fn spline_interpolation_2D(
    vec: &mut [f64],
    dim1: usize,
    ni: usize,
    nf: usize,
    nim: Option<usize>,
) -> Result<()> {
    interpolate(vec, Some(dim1), ni, nf, nim)
}

impl Path {
    /// Interpolate independently between climbing images.
    pub fn reparametrise(&mut self) -> Result<()> {
        self.check()?;
        let mut ni = 1;
        for nf in 2..=self.num_of_images {
            if self.climbing[nf - 1] {
                spline_interpolation_2D(&mut self.pos, self.dim1, ni, nf, None)?;
                ni = nf;
            }
        }
        spline_interpolation_2D(&mut self.pos, self.dim1, ni, self.num_of_images, None)
    }

    /// The pinned cubic procedure advances at most one interval per image.
    pub fn cubic_interpolation(&mut self, ni: usize, nf: usize) -> Result<()> {
        self.check()?;
        let range = interval(self.num_of_images, ni, nf)?;
        let dim = self.dim1;
        let n = range.len();
        let data = &mut self.pos[range.start * dim..range.end * dim];
        let mut t = vec![0.; dim * n];
        for i in 0..n {
            let left = i.saturating_sub(1);
            let right = (i + 1).min(n - 1);
            for j in 0..dim {
                t[i * dim + j] =
                    (data[right * dim + j] - data[left * dim + j]) / (right - left) as f64;
            }
        }
        let mut coefs = Vec::with_capacity(dim * (n - 1));
        let s = mesh(data, dim, false, |i, r| {
            if r == 0. {
                return Err("coincident cubic path images".into());
            }
            for k in i * dim..(i + 1) * dim {
                let a =
                    2. * (data[k] - data[k + dim]) / r.powi(3) + (t[k] + t[k + dim]) / r.powi(2);
                let b = 3. * (data[k + dim] - data[k]) / r.powi(2) - (2. * t[k] + t[k + dim]) / r;
                coefs.push([a, b, t[k], data[k]]);
            }
            Ok(())
        })?;
        let mut i = 0;
        let delta = s[n - 1] / (n - 1) as f64;
        for j in 0..n {
            let r = j as f64 * delta;
            if r >= s[i + 1] && i < n - 2 {
                i += 1;
            }
            let x = r - s[i];
            for k in 0..dim {
                let [a, b, c, d] = coefs[i * dim + k];
                data[j * dim + k] = a * x.powi(3) + b * x.powi(2) + c * x + d;
            }
        }
        Ok(())
    }
}
