//! QE 7.6 EPW/src/bloch2wannier.f90.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2010-2016 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Serial rotations and Fourier sums. Return the operators rather than
//! writing the optional diagnostic decay listings.
use super::{
    io::Rotations,
    utilities::{Lattice, Point},
};
use crate::{
    basic_algebra_routines::Result,
    cell::dot,
    fortran::{Complex64 as Z, FArray},
    ph::symmetry::cartesian,
    precision::{complex_product, complex_sum, scale_parts},
    w90_get_oper::fourier_sum,
    w90_matrix::Matrix,
    w90_operations::utility_zgemmm,
    w90_postw90_common::zero_matrix,
};

/// Coarse Bloch mesh in units of 2 pi / alat. The original procedure
/// converts the points in place before and after its Fourier sums.
pub struct BlochMesh<'a> {
    pub xk: &'a mut [Point],
    pub at: &'a Lattice,
    pub bg: &'a Lattice,
    pub irvec: &'a [[i32; 3]],
}
impl BlochMesh<'_> {
    fn real_space<const N: usize>(
        &mut self,
        operators: [Vec<Matrix>; N],
    ) -> Result<[Vec<Matrix>; N]> {
        for k in &mut *self.xk {
            *k = self.at.map(|b| dot(b, *k));
        }
        let mut blocks: [Vec<Matrix>; N] = std::array::from_fn(|_| Vec::new());
        for (dest, source) in blocks.iter_mut().zip(operators) {
            *dest = fourier_sum(&source, self.xk, self.irvec, true)?;
        }
        for k in &mut *self.xk {
            *k = cartesian(self.bg, *k);
        }
        Ok(blocks)
    }
}

impl Rotations {
    fn check(&self, mesh: &BlochMesh<'_>) -> Result<(usize, usize, usize)> {
        let nks = self.cu.len();
        let [nbndep, nbndsub] = self.cu.first().ok_or("empty EPW band list")?.shape();
        let nband = self.exband.iter().filter(|&&excluded| !excluded).count();
        if nks != mesh.xk.len()
            || nks != self.lwin.len()
            || nband != nbndep
            || nbndsub == 0
            || mesh.irvec.is_empty()
            || self.cu.iter().any(|u| u.shape() != [nbndep, nbndsub])
            || self
                .lwin
                .iter()
                .any(|w| w.len() != nbndep || w.iter().filter(|&&b| b).count() < nbndsub)
        {
            return Err("inconsistent EPW band window".into());
        }
        Ok((nbndep, nbndsub, nks))
    }

    /// Diagonal Bloch energies in Ry with the original unfiltered band
    /// dimension. The lower triangle is filled by conjugation.
    pub fn hambloch2wan(
        &self,
        mesh: &mut BlochMesh<'_>,
        et: &FArray<f64, 2>,
    ) -> Result<Vec<Matrix>> {
        let (nbndep, nbndsub, nks) = self.check(mesh)?;
        let nbnd = self.exband.len();
        if et.shape() != [nbnd, nks] {
            return Err("inconsistent Bloch energy table".into());
        }
        let mut chs = Vec::new();
        for (ik, energies) in et.as_defined_slice()?.chunks_exact(nbnd).enumerate() {
            let mut et_opt = vec![0.; nbndep];
            let included = energies
                .iter()
                .zip(&self.exband)
                .filter_map(|(&e, &excluded)| (!excluded).then_some(e));
            let window = included
                .zip(&self.lwin[ik])
                .filter_map(|(e, &active)| active.then_some(e));
            for (value, e) in et_opt.iter_mut().zip(window) {
                *value = e;
            }
            let cu = self.cu[ik].as_defined_slice()?;
            let mut block = zero_matrix([nbndsub; 2])?;
            for jbnd in 0..nbndsub {
                for ibnd in 0..=jbnd {
                    let mut ctmp = Z::default();
                    for mbnd in 0..nbndep {
                        let weighted = scale_parts(cu[ibnd * nbndep + mbnd].conj(), et_opt[mbnd]);
                        ctmp =
                            complex_sum(ctmp, complex_product(weighted, cu[jbnd * nbndep + mbnd]));
                    }
                    block.set_linear(ibnd + nbndsub * jbnd, ctmp)?;
                    block.set_linear(jbnd + nbndsub * ibnd, ctmp.conj())?;
                }
            }
            chs.push(block);
        }
        let [chw] = mesh.real_space([chs])?;
        Ok(chw)
    }

    /// The input dipoles already omit excluded bands, but the window
    /// mask still refers to their uncompressed indices.
    pub fn dmebloch2wan(
        &self,
        mesh: &mut BlochMesh<'_>,
        dmec: &FArray<Z, 4>,
    ) -> Result<FArray<Z, 4>> {
        let (nbndep, nbndsub, nks) = self.check(mesh)?;
        if dmec.shape() != [3, nbndep, nbndep, nks] {
            return Err("inconsistent dipole matrix".into());
        }
        let storage = dmec.as_defined_slice()?;
        let mut cps: [Vec<Matrix>; 3] = std::array::from_fn(|_| Vec::new());
        for ik in 0..nks {
            let cu = &self.cu[ik];
            let window: Vec<_> = self.lwin[ik]
                .iter()
                .enumerate()
                .filter_map(|(j, &active)| active.then_some(j))
                .collect();
            for (ipol, blocks) in cps.iter_mut().enumerate() {
                let mut dmec_opt = zero_matrix([nbndep; 2])?;
                for (jbnd, &j) in window.iter().enumerate() {
                    for (ibnd, &i) in window.iter().enumerate() {
                        let source = ipol + 3 * (i + nbndep * (j + nbndep * ik));
                        dmec_opt.set_linear(ibnd + nbndep * jbnd, storage[source])?;
                    }
                }
                let mut block = zero_matrix([nbndsub; 2])?;
                utility_zgemmm(
                    cu,
                    b'C',
                    &dmec_opt,
                    b'N',
                    cu,
                    b'N',
                    Some(&mut block),
                    None,
                    None,
                )?;
                blocks.push(block);
            }
        }
        let fields = mesh.real_space(cps)?;
        let nr = mesh.irvec.len();
        let mut cdmew = FArray::uninitialized([3, nbndsub, nbndsub, nr], [1; 4])?;
        for (ipol, blocks) in fields.iter().enumerate() {
            for (k, &value) in blocks.iter().flat_map(|b| b.data()).enumerate() {
                cdmew.set_linear(ipol + 3 * k, value)?;
            }
        }
        Ok(cdmew)
    }
}
