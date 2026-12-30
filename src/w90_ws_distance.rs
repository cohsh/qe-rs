//! Translations to the nearest supercell images for each pair of Wannier centres.
//! Wannier90 src/ws_distance.F90 at 1d6b187374a2d50b509e5e79e2cab01a79ff7ce1.
//! Copyright (c) 1996-2020 The Wannier90 Developer Group and individual
//! contributors. GPL-2.0-or-later. Rust translation, 2026-12-30.

#![allow(non_snake_case, reason = "Retain Wannier90's distances and shifts")]

use crate::cell::{dot, ws::translations};
use crate::fortran::ArrayError;
use crate::precision::square;
use crate::w90_postw90_common::{Result, check};
use crate::w90_utility::{Lattice, utility_cart_to_frac, utility_frac_to_cart};

const NDEGENX: usize = 8;
type Point = [f64; 3];
type Index = [i32; 3];

pub struct Cell {
    pub real_lattice: Lattice,
    pub recip_lattice: Lattice,
    pub mp_grid: Index,
    pub ws_search_size: Index,
    pub ws_distance_tol: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Nearest {
    pub ndeg: usize,
    pub shifts: [Index; NDEGENX],
    pub R_out: [Point; NDEGENX],
}

pub(crate) fn squared(v: Point, origin: Point) -> f64 {
    let r = std::array::from_fn(|i| v[i] - origin[i]);
    dot(r, r)
}

fn add_indices(a: Index, b: Index) -> Result<Index> {
    let mut out = [0; 3];
    for i in 0..3 {
        out[i] = a[i].checked_add(b[i]).ok_or(ArrayError::SizeOverflow)?;
    }
    Ok(out)
}

impl Cell {
    fn neighbours(&self) -> Result<Vec<Index>> {
        check(
            self.ws_search_size
                .iter()
                .all(|&s| (0..i32::MAX).contains(&s)),
            "invalid search size",
        )?;
        Ok(translations(
            self.mp_grid,
            self.ws_search_size.map(|n| n + 1),
        )?)
    }

    fn cartesian(&self, frac: Point) -> Point {
        let mut cart = [0.; 3];
        utility_frac_to_cart(&frac, &mut cart, &self.real_lattice);
        cart
    }

    fn images<'a>(
        &'a self,
        r: Point,
        offsets: &'a [Index],
    ) -> impl Iterator<Item = (Point, Index)> + 'a {
        let mut frac = [0.; 3];
        utility_cart_to_frac(&r, &mut frac, &self.recip_lattice);
        offsets.iter().map(move |&shift| {
            let v = std::array::from_fn(|i| frac[i] + f64::from(shift[i]));
            (self.cartesian(v), shift)
        })
    }

    pub fn R_wz_sc(&self, R_in: Point, R0: Point) -> Result<Nearest> {
        self.closest(R_in, R0, &self.neighbours()?)
    }

    fn closest(&self, R_in: Point, R0: Point, offsets: &[Index]) -> Result<Nearest> {
        let mut found = Nearest::default();
        let mut R_bz = R_in;
        let mut mod2_R_bz = squared(R_bz, R0);
        for (R, shift) in self.images(R_in, offsets) {
            let d = squared(R, R0);
            if d < mod2_R_bz {
                R_bz = R;
                mod2_R_bz = d;
                found.shifts.fill(shift);
            }
        }
        if mod2_R_bz < square(self.ws_distance_tol) {
            found.ndeg = 1;
            found.R_out[0] = R0;
            return Ok(found);
        }
        for (R, shift) in self.images(R_bz, offsets) {
            if (squared(R, R0).sqrt() - mod2_R_bz.sqrt()).abs() < self.ws_distance_tol {
                check(
                    found.ndeg < NDEGENX,
                    "surprising ndeg, I wouldn't expect a degeneracy larger than 8...",
                )?;
                found.R_out[found.ndeg] = R;
                found.shifts[found.ndeg] = add_indices(found.shifts[found.ndeg], shift)?;
                found.ndeg += 1;
            }
        }
        Ok(found)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Image {
    pub irdist_ws: Index,
    pub crdist_ws: Point,
}

/// One cache corresponds to a single Wannier90 run. As in the original,
/// a changed lattice or centre list requires force_recompute or a reset.
#[derive(Debug, Default)]
pub struct Distances {
    num_wann: usize,
    nrpts: usize,
    offsets: Vec<usize>,
    images: Vec<Image>,
}

impl Distances {
    pub(crate) fn shape(&self) -> (usize, usize) {
        (self.nrpts, self.num_wann)
    }
    pub fn clean_ws_translate(&mut self) {
        *self = Self::default();
    }

    pub fn ws_translate_dist(
        &mut self,
        cell: &Cell,
        irvec: &[Index],
        wannier_centres: &[Point],
        force_recompute: bool,
    ) -> Result<()> {
        if force_recompute {
            self.clean_ws_translate();
        }
        if !self.offsets.is_empty() {
            return Ok(());
        }
        let n = wannier_centres.len();
        let total = n
            .checked_mul(n)
            .and_then(|v| v.checked_mul(irvec.len()))
            .ok_or(ArrayError::SizeOverflow)?;
        check(total > 0, "unexpected dimensions in ws_translate_dist")?;
        let candidates = cell.neighbours()?;
        let mut offsets = Vec::new();
        offsets
            .try_reserve_exact(total.checked_add(1).ok_or(ArrayError::SizeOverflow)?)
            .map_err(|_| ArrayError::AllocationFailure)?;
        let mut images = Vec::new();
        images
            .try_reserve(total)
            .map_err(|_| ArrayError::AllocationFailure)?;
        offsets.push(0);
        for &r in irvec {
            let cart = cell.cartesian(r.map(f64::from));
            for b in wannier_centres {
                for a in wannier_centres {
                    let delta = std::array::from_fn(|i| -a[i] + (cart[i] + b[i]));
                    let nearest = cell.closest(delta, [0.; 3], &candidates)?;
                    for &shift in &nearest.shifts[..nearest.ndeg] {
                        let irdist_ws = add_indices(r, shift)?;
                        let crdist_ws = cell.cartesian(irdist_ws.map(f64::from));
                        images.push(Image {
                            irdist_ws,
                            crdist_ws,
                        });
                    }
                    offsets.push(images.len());
                }
            }
        }
        *self = Self {
            num_wann: n,
            nrpts: irvec.len(),
            offsets,
            images,
        };
        Ok(())
    }

    /// Zero-based indices into the packed image lists.
    pub fn pair(&self, ir: usize, iw: usize, jw: usize) -> Result<&[Image]> {
        let n = self.num_wann;
        check(ir < self.nrpts && iw < n && jw < n, "distance index")?;
        let i = iw + n * (jw + n * ir);
        Ok(&self.images[self.offsets[i]..self.offsets[i + 1]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::tpi;

    fn cubic_cell() -> Cell {
        let unit = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        Cell {
            real_lattice: unit,
            recip_lattice: unit.map(|r| r.map(|x| x * tpi)),
            mp_grid: [2, 2, 2],
            ws_search_size: [1; 3],
            ws_distance_tol: 1e-5,
        }
    }

    #[test]
    fn minimum_image_retains_both_representatives_on_a_face() {
        let result = cubic_cell().R_wz_sc([3., 0., 0.], [0.; 3]).unwrap();
        assert_eq!(result.ndeg, 2);
        assert_eq!(&result.shifts[..2], &[[-4, 0, 0], [-2, 0, 0]]);
    }

    #[test]
    fn opposite_images_cancel_the_gradient_and_preserve_curvature() {
        use crate::fortran::{Complex64 as Z, FArray};
        use crate::w90_postw90_common::{RealSpace, pw90common_fourier_R_to_k_new_second_d};

        let space = RealSpace {
            irvec: &[[1, 0, 0]],
            crvec: &[[1., 0., 0.]],
            ndegen: &[2],
        };
        let mut cache = Distances::default();
        cache
            .ws_translate_dist(&cubic_cell(), space.irvec, &[[0.; 3]], false)
            .unwrap();
        let input = FArray::from_vec([1; 2], [1; 2], vec![Z::from_real(2.)]).unwrap();
        let transform =
            pw90common_fourier_R_to_k_new_second_d(space.with_distances(&cache), [0.; 3], &[input])
                .unwrap();
        assert_eq!(transform.value.data(), [Z::from_real(1.)]);
        assert_eq!(transform.first[0].data(), [Z::default()]);
        assert_eq!(transform.second[0].data(), [Z::from_real(-1.)]);
        cache.clean_ws_translate();
        assert!(cache.pair(0, 0, 0).is_err());
    }
}
