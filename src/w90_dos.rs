//! Postw90 level spacing, adaptive broadening and spin-resolved density of states.
//! Wannier90 src/postw90/dos.F90 at 1d6b187374a2d50b509e5e79e2cab01a79ff7ce1.
//! Copyright (c) 1996-2020 The Wannier90 Developer Group and individual
//! contributors. GPL-2.0-or-later. Rust translation, 2026-12-30.

use crate::cell::dot;
use crate::fortran::{ArrayError, integer_conversion, workspace};
use crate::precision::square;
use crate::w90_matrix::{Matrix, dimension};
use crate::w90_operations::{OperationError, utility_w0gauss};
use crate::w90_postw90_common::{Result, check, kmesh_spacing_mesh};
use crate::w90_utility::Lattice;

pub fn dos_get_levelspacing(
    del_eig: &[[f64; 3]],
    kmesh: [i32; 3],
    recip_lattice: &Lattice,
) -> Vec<f64> {
    let delta_k = kmesh_spacing_mesh(recip_lattice, kmesh);
    del_eig
        .iter()
        .map(|&v| dot(v, v).sqrt() * delta_k)
        .collect()
}

#[derive(Clone, Copy)]
pub enum Smearing<'a> {
    Fixed(f64),
    Adaptive {
        levelspacing_k: &'a [f64],
        adpt_smr_fac: f64,
        adpt_smr_max: f64,
    },
}

/// Shared DOS and transport inputs at a single k point. A spin projection
/// selects the three-channel output (total, up and down).
pub struct EnergyGrid<'a> {
    pub energy_array: &'a [f64],
    pub eig_k: &'a [f64],
    pub smr_index: i32,
    pub num_elec_per_state: i32,
    pub spn_nk: Option<&'a [f64]>,
}

impl EnergyGrid<'_> {
    pub(crate) fn length(&self) -> Result<usize> {
        let channels = if self.spn_nk.is_some() { 3 } else { 1 };
        Ok(self
            .energy_array
            .len()
            .checked_mul(channels)
            .ok_or(ArrayError::SizeOverflow)?)
    }

    /// In both routines bin indices use NINT before the endpoints are clipped.
    pub(crate) fn weights(
        &self,
        width: Smearing<'_>,
        mut accumulate: impl FnMut(usize, usize, f64),
    ) -> Result<()> {
        let grid = self.energy_array;
        let n = dimension(grid.len())?;
        check(
            n >= 2 && grid[1] > grid[0] && grid[grid.len() - 1] > grid[0],
            "energy grid",
        )?;
        if let Some(spin) = self.spn_nk {
            check(spin.len() == self.eig_k.len(), "spin band count")?;
        }
        let binwidth = grid[1] - grid[0];
        let index = |energy: f64| {
            integer_conversion(
                (energy - grid[0]) / (grid[grid.len() - 1] - grid[0]) * f64::from(n - 1),
                true,
            )
            .ok_or(ArrayError::SizeOverflow)
        };
        for (band, &e) in self.eig_k.iter().enumerate() {
            let smear = match width {
                Smearing::Fixed(value) => value,
                Smearing::Adaptive {
                    levelspacing_k,
                    adpt_smr_fac,
                    adpt_smr_max,
                } => {
                    let spacing = levelspacing_k
                        .get(band)
                        .ok_or(OperationError::Io("missing level spacing"))?;
                    (spacing * adpt_smr_fac).min(adpt_smr_max)
                }
            };
            let do_smearing = smear / binwidth >= 2.;
            let (low, high) = if do_smearing {
                (e - 10. * smear, e + 10. * smear)
            } else {
                (e, e)
            };
            let min_f = index(low)?.max(0);
            let max_f = index(high)?.min(n - 1);
            let mut factors = [f64::from(self.num_elec_per_state), 0., 0.];
            let channels = if let Some(spin) = self.spn_nk {
                factors[1] = (1. + spin[band]) / 2.;
                factors[2] = 1. - factors[1];
                3
            } else {
                1
            };
            for j in min_f..=max_f {
                let rdum = if do_smearing {
                    utility_w0gauss((grid[j as usize] - e) / smear, self.smr_index)? / smear
                } else {
                    1. / binwidth
                };
                for (channel, &factor) in factors[..channels].iter().enumerate() {
                    accumulate(band, j as usize + grid.len() * channel, rdum * factor);
                }
            }
        }
        Ok(())
    }
}

/// The optional projector carries one-based Wannier indices and the rotation.
/// The output stores energy as the contiguous dimension.
pub fn dos_get_k(
    grid: &EnergyGrid<'_>,
    width: Smearing<'_>,
    project: Option<(&[usize], &Matrix)>,
) -> Result<Vec<f64>> {
    let n = grid.eig_k.len();
    let projection = if let Some((ids, u)) = project {
        check(
            !ids.is_empty()
                && ids.len() <= n
                && ids.iter().all(|&i| (1..=n).contains(&i))
                && u.shape() == [n; 2],
            "DOS projection",
        )?;
        if ids.len() == n {
            None
        } else {
            Some((ids, u.as_defined_slice()?))
        }
    } else {
        None
    };
    let mut dos_k = workspace(grid.length()?, ArrayError::AllocationFailure)?;
    grid.weights(width, |band, j, value| {
        if let Some((ids, u)) = projection {
            for &i in ids {
                let z = u[i - 1 + n * band];
                dos_k[j] += value * square(z.re.hypot(z.im));
            }
        } else {
            dos_k[j] += value;
        }
    })?;
    Ok(dos_k)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nearest_bin_respects_half_ties_and_rejects_outside_bands() {
        let grid = EnergyGrid {
            energy_array: &[0., 1., 2.],
            eig_k: &[-0.5, 0.5, 2.5],
            smr_index: 0,
            num_elec_per_state: 2,
            spn_nk: None,
        };
        assert_eq!(
            dos_get_k(&grid, Smearing::Fixed(0.), None).unwrap(),
            [0., 2., 0.]
        );
    }
}
