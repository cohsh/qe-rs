//! EPW/src/transport_mag.f90 from QE 7.6.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Active k-point lists, transport fields and finite differences.
//! Index arrays retain one-based labels and zero for absent images.

use super::interpolation::{InterpolationError, Result, require};
use super::low_lvl::{Rotation, s_crystocart};
use super::utilities::{Lattice, Point};
use super::wannier2bloch::zeros;
use crate::basic_algebra_routines::matrix_times_vector;
use crate::constants::tpi;
use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, FArray, workspace};
use crate::ph::symmetry::cartesian;
use crate::w90_matrix::dimension;

type Indices<const D: usize> = FArray<i32, D>;
type Values<const D: usize> = FArray<f64, D>;

pub struct Selected {
    pub nkpt_ibztau: Vec<i32>,
    pub kpt_ibztau2ibz: Indices<2>,
}

fn padded_lists(rows: &[Vec<i32>]) -> Result<Indices<2>> {
    let n = rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut output = zeros([n, rows.len()])?;
    for (itemp, row) in rows.iter().enumerate() {
        for (j, &idx) in row.iter().enumerate() {
            output.set_linear(itemp * n + j, idx)?;
        }
    }
    Ok(output)
}

pub fn select_k(inv_tau: &Values<3>) -> Result<Selected> {
    let [n, nk, nt] = inv_tau.shape();
    require(n > 0 && nk > 0 && nt > 0, "inv_tau")?;
    let mut indexes = vec![Vec::new(); nt];
    for (list, temp) in indexes
        .iter_mut()
        .zip(inv_tau.as_defined_slice()?.chunks_exact(n * nk))
    {
        for (ik, column) in temp.chunks_exact(n).enumerate() {
            if column.iter().map(|x| x.abs()).sum::<f64>() > 1.0e-160 {
                list.push(dimension(ik + 1)?);
            }
        }
    }
    Ok(Selected {
        nkpt_ibztau: indexes
            .iter()
            .map(|row| dimension(row.len()))
            .collect::<std::result::Result<_, _>>()?,
        kpt_ibztau2ibz: padded_lists(&indexes)?,
    })
}

pub struct Unfolded {
    pub kpt_ibztau2bz: Indices<3>,
    pub kpt_bz2bztau: Indices<2>,
    pub kpt_bztau2bz: Indices<2>,
}

/// Supply nkpt_bzfst for a fast mesh or the product of the dense grid dimensions.
pub fn unfold_k(
    selection: &Selected,
    bztoibz_mat: &Indices<2>,
    nkpt_bz: usize,
) -> Result<Unfolded> {
    let [nsym, _] = bztoibz_mat.shape();
    let [nk, nt] = selection.kpt_ibztau2ibz.shape();
    let mut inverse = zeros([nkpt_bz, nt])?;
    let mut images = zeros([nsym, nk, nt])?;
    let mut rows = vec![Vec::new(); nt];
    for (itemp, row) in rows.iter_mut().enumerate() {
        let t = dimension(itemp + 1)?;
        for ik in 1..=selection.count(t)? {
            let ibz = *selection.kpt_ibztau2ibz.get([ik, t])?;
            for nb in 1..=dimension(nsym)? {
                let ikbz = *bztoibz_mat.get(bztoibz_mat.rebase([nb, ibz])?)?;
                if ikbz > 0 {
                    row.push(ikbz);
                    images.set([nb, ik, t], ikbz)?;
                    inverse.set([ikbz, t], dimension(row.len())?)?;
                }
            }
        }
    }
    Ok(Unfolded {
        kpt_ibztau2bz: images,
        kpt_bz2bztau: inverse,
        kpt_bztau2bz: padded_lists(&rows)?,
    })
}

impl Selected {
    fn count(&self, t: i32) -> Result<i32> {
        self.nkpt_ibztau
            .get(t as usize - 1)
            .copied()
            .ok_or(InterpolationError::Invalid("nkpt_ibztau"))
    }
}

pub struct Fields<'a> {
    pub etf_all: &'a Values<2>,
    pub vkk_all: &'a Values<3>,
    pub inv_tau: &'a Values<3>,
    pub f_serta: &'a Values<4>,
    pub spin_fac: f64,
    pub mesh: [i32; 3],
}

pub struct Symmetry<'a> {
    pub map: &'a Unfolded,
    pub s_bztoibz: &'a [i32],
    pub s: &'a [Rotation],
    pub at: &'a Lattice,
    pub bg: &'a Lattice,
}

pub struct Transport {
    pub etf_all_b: Values<3>,
    pub vkk_all_b: Values<4>,
    pub inv_tau_b: Values<3>,
    pub f_serta_b: Values<4>,
    pub wkf_all_b: Vec<f64>,
    pub f_in_b: Values<4>,
    pub f_out_b: Values<4>,
    pub df_in_b: Values<5>,
}

impl Symmetry<'_> {
    fn operator(&self, ikbz: i32) -> Result<Lattice> {
        let error = InterpolationError::Invalid("s_bztoibz");
        let index = *self.s_bztoibz.get(ikbz as usize - 1).ok_or(error.clone())?;
        require(index > 0, "symmetry index")?;
        let matrix = s_crystocart(
            self.s.get(index as usize - 1).ok_or(error)?,
            self.at,
            self.bg,
        );
        Ok(std::array::from_fn(|j| matrix.map(|c| c[j])))
    }
}

impl Fields<'_> {
    pub fn create_all(&self, selected: &Selected) -> Result<Transport> {
        self.populate(selected, None)
    }

    pub fn unfold_all(&self, selected: &Selected, symmetry: &Symmetry<'_>) -> Result<Transport> {
        self.populate(selected, Some(symmetry))
    }

    fn populate(&self, selected: &Selected, symmetry: Option<&Symmetry<'_>>) -> Result<Transport> {
        let [n, nk, nt] = self.inv_tau.shape();
        let [count, temperatures] = selected.kpt_ibztau2ibz.shape();
        require(
            temperatures == nt
                && self.etf_all.shape() == [n, nk]
                && self.vkk_all.shape() == [3, n, nk]
                && self.f_serta.shape() == [3, n, nk, nt],
            "transport fields",
        )?;
        let (nsym, max) = symmetry.map_or((1, count), |s| {
            (
                s.map.kpt_ibztau2bz.shape()[0],
                s.map.kpt_bztau2bz.shape()[0],
            )
        });
        let mut out = Transport {
            etf_all_b: zeros([n, max, nt])?,
            vkk_all_b: zeros([3, n, max, nt])?,
            inv_tau_b: zeros([n, max, nt])?,
            f_serta_b: zeros([3, n, max, nt])?,
            wkf_all_b: vec![self.spin_fac / f64::from(super::kfold::grid_size(self.mesh)?); max],
            f_in_b: zeros([3, n, max, nt])?,
            f_out_b: zeros([3, n, max, nt])?,
            df_in_b: zeros([3, 3, n, max, nt])?,
        };
        let energies = self.etf_all.as_defined_slice()?;
        let velocities = self.vkk_all.as_defined_slice()?;
        let rates = self.inv_tau.as_defined_slice()?;
        let serta = self.f_serta.as_defined_slice()?;
        let vkk_all_b = out.vkk_all_b.defined_prefix_mut(out.vkk_all_b.len())?;
        let f_serta_b = out.f_serta_b.defined_prefix_mut(out.f_serta_b.len())?;
        for itemp in 0..nt {
            let t = dimension(itemp + 1)?;
            let active = selected.count(t)?;
            if symmetry.is_none() {
                // In the direct path the original traverses MAXVAL for every
                // temperature. A padded zero would be an invalid k subscript.
                require(
                    active == dimension(count)?,
                    "unpopulated direct transport index",
                )?;
            }
            for ik in 1..=active {
                let source = *selected.kpt_ibztau2ibz.get([ik, t])?;
                require(source > 0 && source as usize <= nk, "selected k point")?;
                for nb in 1..=dimension(nsym)? {
                    let (dest, sr) = if let Some(sym) = symmetry {
                        let ikbz = *sym.map.kpt_ibztau2bz.get([nb, ik, t])?;
                        if ikbz <= 0 {
                            continue;
                        }
                        (
                            *sym.map.kpt_bz2bztau.get([ikbz, t])?,
                            Some(sym.operator(ikbz)?),
                        )
                    } else {
                        (ik, None)
                    };
                    require(dest > 0 && dest as usize <= max, "expanded k point")?;
                    for band in 0..n {
                        let input = band + n * (source as usize - 1);
                        let state = input + itemp * n * nk;
                        let dst = band + n * (dest as usize - 1 + itemp * max);
                        out.etf_all_b.set_linear(dst, energies[input])?;
                        out.inv_tau_b.set_linear(dst, rates[state])?;
                        for (data, index, output) in [
                            (velocities, input, &mut *vkk_all_b),
                            (serta, state, &mut *f_serta_b),
                        ] {
                            let vector = &data[3 * index..][..3];
                            let target = &mut output[3 * dst..][..3];
                            if let Some(op) = sr {
                                let rotated = matrix_times_vector(op.as_flattened(), vector)
                                    .map_err(|_| InterpolationError::Invalid("DGEMV"))?;
                                target.copy_from_slice(&rotated);
                            } else {
                                target.copy_from_slice(vector);
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

pub struct Neighbours<'a> {
    pub map_neigh: &'a Indices<3>,
    pub kpt_bz2bztau: Option<&'a Indices<2>>,
    pub lfast_kmesh: bool,
    pub alat: f64,
}

pub struct Derivative {
    pub df_in: Values<5>,
    pub sumrule: Lattice,
}

impl Neighbours<'_> {
    pub fn k_derivative_cart(&self, f_in: &Values<4>, vec_min: Point) -> Result<Derivative> {
        self.derivative(f_in, vec_min, None, "k_derivative_cart")
    }

    pub fn k_derivative_crys(
        &self,
        f_in: &Values<4>,
        mesh: [i32; 3],
        at: &Lattice,
    ) -> Result<Derivative> {
        // The literals in the three original spacings are default REAL.
        let step = mesh.map(|n| f64::from(1_f32 / n as f32));
        self.derivative(f_in, step, Some(at), "k_derivative_crys")
    }

    fn derivative(
        &self,
        f_in: &Values<4>,
        step: Point,
        at: Option<&Lattice>,
        routine: &'static str,
    ) -> Result<Derivative> {
        let [xyz, n, nk, nt] = f_in.shape();
        require(
            xyz == 3 && n > 0 && nk > 0 && nt > 0 && self.map_neigh.shape() == [6, nk, nt],
            "transport neighbours",
        )?;
        let data = f_in.as_defined_slice()?;
        let mut f: Vec<f64> = workspace(6 * 3 * n, ArrayError::AllocationFailure)?;
        let mut df_in = zeros([3, 3, n, nk, nt])?;
        let mut sumrule = [[0.; 3]; 3];
        let alat_inv = tpi / self.alat;
        for (ik, idex) in self
            .map_neigh
            .as_defined_slice()?
            .chunks_exact(6)
            .enumerate()
        {
            let itemp = ik / nk;
            for (i, &label) in idex.iter().enumerate() {
                let block = &mut f[i * 3 * n..][..3 * n];
                let index = if let Some(map) = self.kpt_bz2bztau {
                    if label == 0 {
                        if !self.lfast_kmesh {
                            return Err(QeError {
                                routine,
                                message: "The index cannot be 0 with lfast_kmesh == .FALSE.",
                                code: 1,
                            }
                            .into());
                        }
                        0
                    } else {
                        *map.get(map.rebase([label, dimension(itemp + 1)?])?)?
                    }
                } else {
                    label
                };
                if index > 0 {
                    require(index as usize <= nk, "transport neighbour index")?;
                    let start = 3 * n * (index as usize - 1 + itemp * nk);
                    block.copy_from_slice(&data[start..][..3 * n]);
                } else if self.kpt_bz2bztau.is_some() {
                    block.fill(0.);
                }
                // The direct path retains the previous block for an absent neighbour.
            }
            for band in 0..n {
                for (i, column) in sumrule.iter_mut().enumerate() {
                    let mut gradient = std::array::from_fn(|axis| {
                        let first = axis * 6 * n + band * 3 + i;
                        (f[first] - f[first + 3 * n]) / (2. * step[axis] * alat_inv)
                    });
                    if let Some(lattice) = at.filter(|_| self.kpt_bz2bztau.is_none()) {
                        gradient = cartesian(lattice, gradient);
                    }
                    for (axis, value) in gradient.into_iter().enumerate() {
                        df_in.set_linear(axis + 3 * (i + 3 * (band + n * ik)), value)?;
                        if itemp == 0 {
                            column[axis] += value;
                        }
                    }
                }
            }
        }
        Ok(Derivative {
            df_in,
            sumrule: sumrule.map(|col| col.map(|x| x / nk as f64)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_symmetry_images_require_fast_mesh() {
        let mut grid = Neighbours {
            map_neigh: &zeros([6, 1, 1]).unwrap(),
            kpt_bz2bztau: Some(&zeros([1, 1]).unwrap()),
            lfast_kmesh: false,
            alat: tpi,
        };
        let f = zeros([3, 1, 1, 1]).unwrap();
        assert!(matches!(
            grid.k_derivative_cart(&f, [1.; 3]),
            Err(InterpolationError::Diagnostic(QeError {
                routine: "k_derivative_cart",
                ..
            }))
        ));
        grid.lfast_kmesh = true;
        assert_eq!(
            grid.k_derivative_cart(&f, [1.; 3]).unwrap().sumrule,
            [[0.; 3]; 3]
        );
    }
}
