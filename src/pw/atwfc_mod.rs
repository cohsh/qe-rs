//! QE 7.6 upflib/atwfc_mod.f90. Copyright (C) 2024 Quantum ESPRESSO
//! Foundation. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Radial Fourier transforms of the atomic orbitals of one species on one
//! process. The table and its interpolation are shared with the beta
//! projectors. The MPI split of the q grid, the accelerator copies and the
//! unused allocate_tab_atwfc are not included.

use super::beta_mod::{RadialTable, tabulate_column};
use super::nonlocal::{ProjectorError, ProjectorSetupError, dimension};
use super::vloc_mod::radial_extent;
use crate::upf::pseudo_types::pseudo_upf;
use crate::upf::radial_grids::radial_grid_type;
use crate::upf::upf_to_internal::{array, need};

/// Columns tab_atwfc(q,nb) of the orbitals, stored as chi(r) = r R(r).
#[derive(Debug, Default)]
pub struct AtwfcTable(RadialTable);

impl AtwfcTable {
    /// Columns of orbitals with a negative occupation stay zero. The
    /// status has the same meaning as for the projector table.
    pub fn init_tab_atwfc(
        &mut self,
        qmax_: f64,
        omega: f64,
        upf: &pseudo_upf,
        rgrid: &radial_grid_type,
    ) -> Result<i32, ProjectorSetupError> {
        let nwfc = need(upf.nwfc, "nwfc")?;
        self.0.init_tab(qmax_, true, [nwfc, 1], |tab_atwfc| {
            let msh = dimension(radial_extent(rgrid.r.borrow()?.as_defined_slice()?)?)?;
            for nb in 1..=nwfc {
                if *array(&upf.oc, "oc")?.get([nb])? >= 0.0 {
                    let l = *array(&upf.lchi, "lchi")?.get([nb])?;
                    let chi = array(&upf.chi, "chi")?;
                    tabulate_column(tab_atwfc, nb, l, msh, omega, chi, rgrid)?;
                }
            }
            Ok(())
        })
    }

    /// Radial transforms chiq(npw,nwfc) at the moduli qg in 1/bohr. The
    /// original leaves the columns of orbitals with a negative occupation
    /// undefined, here they are zero, and reads outside its table beyond
    /// the largest tabulated modulus, which is an error here.
    pub fn interp_atwfc(&self, qg: &[f64]) -> Result<Vec<f64>, ProjectorError> {
        self.0.interpolate(1, qg, false, None)
    }

    /// Derivatives of the same columns with respect to the modulus.
    pub fn interp_atdwfc(&self, qg: &[f64]) -> Result<Vec<f64>, ProjectorError> {
        self.0.interpolate(1, qg, true, None)
    }

    pub fn deallocate_tab_atwfc(&mut self) {
        self.0.tab = None;
    }

    /// Unlike the projector table, a missing table is left alone.
    pub fn scale_tab_atwfc(&mut self, vol_ratio_m1: f64) -> Result<(), ProjectorError> {
        if self.0.tab.is_none() {
            return Ok(());
        }
        self.0.scale(vol_ratio_m1.sqrt())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::fortran::FArray;
    use crate::upf::upf_const::{fpi, pi};
    use crate::upf::upf_to_internal::add_upf_grid;

    /// Normalization of r^l exp(-a r^2/2).
    fn amplitude(a: f64, l: i32) -> f64 {
        let s = pi.sqrt() / (4.0 * a.powf(1.5));
        let square = (1..=l).fold(s, |x, j| x * f64::from(2 * j + 1) / (2.0 * a));
        1.0 / square.sqrt()
    }

    /// Species with normalized Gaussian orbitals chi(r) = r R(r) on a
    /// linear radial mesh.
    pub(crate) fn gaussian(a: f64, lchi: &[i32], oc: &[f64]) -> (pseudo_upf, radial_grid_type) {
        let step = 0.01;
        let r: Vec<f64> = (0..801).map(|i| f64::from(i) * step).collect();
        let mut chi = Vec::new();
        for &l in lchi {
            let norm = amplitude(a, l);
            chi.extend(
                r.iter()
                    .map(|x| norm * x.powi(l + 1) * (-0.5 * a * x * x).exp()),
            );
        }
        let (mesh, nwfc) = (r.len(), lchi.len());
        let upf = pseudo_upf {
            mesh: Some(mesh as i32),
            nwfc: Some(nwfc as i32),
            has_so: Some(false),
            lchi: Some(FArray::from_vec([nwfc], [1], lchi.to_vec()).unwrap()),
            oc: Some(FArray::from_vec([nwfc], [1], oc.to_vec()).unwrap()),
            chi: Some(FArray::from_vec([mesh, nwfc], [1, 1], chi).unwrap()),
            r: Some(FArray::from_vec([mesh], [1], r).unwrap()),
            rab: Some(FArray::from_vec([mesh], [1], vec![step; mesh]).unwrap()),
            ..Default::default()
        };
        let mut rgrid = radial_grid_type::default();
        add_upf_grid(&upf, &mut rgrid).unwrap();
        (upf, rgrid)
    }

    /// Analytic value of the table for one of these orbitals.
    pub(crate) fn transform(a: f64, l: i32, q: f64, omega: f64) -> f64 {
        let radial = (0.5 * pi).sqrt() * a.powf(-1.5 - f64::from(l)) * (-0.5 * q * q / a).exp();
        fpi / omega.sqrt() * amplitude(a, l) * q.powi(l) * radial
    }

    #[test]
    fn gaussian_orbitals_follow_their_analytic_transform_and_derivative() {
        let (a, omega) = (1.5, 512.0);
        let (upf, rgrid) = gaussian(a, &[0, 1, 1], &[2.0, 0.0, -1.0]);
        let mut table = AtwfcTable::default();
        let ierr = table.init_tab_atwfc(4.006, omega, &upf, &rgrid).unwrap();
        // The exact extent is 404.6.
        assert_eq!((ierr, table.0.nqx), (0, 405));
        let qg = [0.0, 0.013, 0.7512, 2.2249, 4.006];
        let chiq = table.interp_atwfc(&qg).unwrap();
        let dchiq = table.interp_atdwfc(&qg).unwrap();
        let h = 1.0e-4;
        for (i, (value, slope)) in chiq.iter().zip(&dchiq).enumerate() {
            let q = qg[i % qg.len()];
            let expected = |q| match i / qg.len() {
                0 => transform(a, 0, q, omega),
                1 => transform(a, 1, q, omega),
                _ => 0.0,
            };
            assert!((value - expected(q)).abs() < 1.0e-8, "{i}");
            let difference = (expected(q + h) - expected(q - h)) / (2.0 * h);
            assert!((slope - difference).abs() < 1.0e-6, "{i}");
        }
        assert!(table.interp_atwfc(&[4.1]).is_err());
    }

    #[test]
    fn a_larger_cutoff_replaces_the_table_and_a_volume_change_rescales_it() {
        let (upf, rgrid) = gaussian(1.5, &[0], &[1.0]);
        let mut table = AtwfcTable::default();
        table.scale_tab_atwfc(4.0).unwrap();
        assert!(table.interp_atwfc(&[0.3]).is_err());
        let init = |table: &mut AtwfcTable, qmax: f64, omega: f64| {
            let ierr = table.init_tab_atwfc(qmax, omega, &upf, &rgrid).unwrap();
            (ierr, table.0.nqx, table.interp_atwfc(&[0.3]).unwrap()[0])
        };
        let (ierr, nqx, value) = init(&mut table, 0.5, 512.0);
        assert_eq!((ierr, nqx), (0, 54));
        assert_eq!(init(&mut table, 0.4, 128.0), (-2, 54, value));
        table.scale_tab_atwfc(512.0 / 128.0).unwrap();
        assert_eq!(init(&mut table, 0.4, 128.0), (-2, 54, 2.0 * value));
        let (ierr, nqx, larger) = init(&mut table, 0.7, 128.0);
        assert_eq!((ierr, nqx), (-1, 174));
        assert!((larger - 2.0 * value).abs() < 1.0e-14);
    }

    #[test]
    fn a_species_without_orbitals_has_an_empty_table() {
        let (upf, rgrid) = gaussian(1.5, &[], &[]);
        let mut table = AtwfcTable::default();
        assert_eq!(table.init_tab_atwfc(1.0, 512.0, &upf, &rgrid).unwrap(), 0);
        assert!(table.interp_atwfc(&[0.5, 2.0]).unwrap().is_empty());
    }
}
