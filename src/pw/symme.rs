//! Serial scalar-density and vector symmetrization from PW/src/symme.f90.
//! Copyright (C) 2008-2025 Quantum ESPRESSO Foundation. GPL-2.0-or-later.
//! Rust translation, 2026-12-30. Full complex G list, one spin channel,
//! no fractional translations or magnetic operations.

use super::electrons::Result;
use super::fft_scalar_FFTW::storage;
use super::hamiltonian::PlaneWaveBasis;
use super::symm_base::{Symmetry, rotate_index};
use crate::fortran::Complex64;
use crate::ph::symmetry::rotate;
use crate::precision::complex_sum;
use std::collections::BTreeMap;

#[derive(Debug)]
#[allow(non_camel_case_types, reason = "Keep the upstream type name")]
struct shell_type {
    /// Distinct reciprocal vectors, in order of first operation encounter.
    vect: Vec<usize>,
    /// Global indices of the inverse-rotated image of the first vector.
    /// Keep multiplicity for operations in the little group.
    irot: Vec<usize>,
}

#[derive(Debug)]
pub(super) struct Shells {
    ngm: usize,
    shell: Vec<shell_type>,
}

impl Symmetry {
    /// Set up the serial density reduction once, after reciprocal-vector
    /// generation. The supplied Miller columns are exactly nint(at^T G)
    /// for the simple-cubic cell and the full complex representation.
    pub fn sym_rho_init(&mut self, basis: &PlaneWaveBasis) -> Result<()> {
        let nr = basis.dimensions();
        if !self.check_grid_sym([nr.nr1, nr.nr2, nr.nr3]) {
            return Err("cubic rotations are incompatible with the FFT grid".into());
        }
        let mill = basis.mill().as_defined_slice()?;
        let n: Vec<[i32; 3]> = mill.chunks_exact(3).map(|m| [m[0], m[1], m[2]]).collect();
        storage(n.len(), basis.gg().len())?;
        self.shells = Some(self.sym_rho_init_shells(&n)?);
        Ok(())
    }

    fn sym_rho_init_shells(&self, n: &[[i32; 3]]) -> Result<Shells> {
        let ngm = n.len();
        let mut index = BTreeMap::new();
        for (ig, &g) in n.iter().enumerate() {
            if index.insert(g, ig).is_some() {
                return Err("duplicate G vector".into());
            }
        }
        let mut done = vec![false; ngm];
        let mut shell = Vec::new();
        for (ig, &g) in n.iter().enumerate() {
            if done[ig] {
                continue;
            }
            let mut vect = Vec::new();
            let mut rotated = Vec::with_capacity(self.s.len());
            for s in &self.s {
                let sn = rotate_index(s, g);
                let &j = index.get(&sn).ok_or("sym_rho_init_shell: lone vector")?;
                if !done[j] {
                    vect.push(j);
                    done[j] = true;
                } else if !vect.contains(&j) {
                    return Err("overlapping G shells".into());
                }
                rotated.push(j);
            }
            let irot = self
                .invs
                .iter()
                .map(|&is| rotated[is as usize - 1])
                .collect();
            shell.push(shell_type { vect, irot });
        }
        Ok(Shells { ngm, shell })
    }

    /// Average all symmetry images in source order. Identical values on
    /// one orbit do not justify dropping duplicate operations from the sum.
    pub fn sym_rho(&self, rhog: &mut [Complex64]) -> Result<()> {
        let shells = self
            .shells
            .as_ref()
            .ok_or("density shells have not been initialized")?;
        storage(rhog.len(), shells.ngm)?;
        sym_rho_serial(shells, rhog);
        Ok(())
    }

    /// On simple-cubic axes the Cartesian-to-crystal transformations are
    /// identity operations. irt maps each atom before vector rotation.
    pub fn symvector(&self, vect: &mut [[f64; 3]]) -> Result<()> {
        storage(vect.len(), self.irt.len())?;
        let work = vect.to_vec();
        for (out, images) in vect.iter_mut().zip(&self.irt) {
            *out = [0.; 3];
            for (s, &nar) in self.s.iter().zip(images) {
                let v = rotate(s, work[nar as usize - 1], false, false);
                for (component, value) in out.iter_mut().zip(v) {
                    *component += value;
                }
            }
            for value in out.iter_mut() {
                *value /= self.s.len() as f64;
            }
        }
        Ok(())
    }
}

fn sym_rho_serial(shells: &Shells, rhog: &mut [Complex64]) {
    for orbit in &shells.shell {
        let mut rhosum = Complex64::default();
        for &isg in &orbit.irot {
            rhosum = complex_sum(rhosum, rhog[isg]);
        }
        rhosum.re /= orbit.irot.len() as f64;
        rhosum.im /= orbit.irot.len() as f64;
        for &j in &orbit.vect {
            rhog[j] = rhosum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_projection_includes_every_operation_in_the_little_group() {
        let sym = Symmetry::cubic(&[[0.; 3]]).unwrap();
        let n = [
            [0; 3],
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ];
        assert!(sym.sym_rho_init_shells(&n[..6]).is_err());
        let shells = sym.sym_rho_init_shells(&n).unwrap();
        assert_eq!(shells.shell.len(), 2);
        assert_eq!(shells.shell[1].irot.len(), 48);
        let mut rho = [Complex64::from_real(2.); 7];
        rho[1] = Complex64 { re: 8., im: 3. };
        rho[2] = Complex64 { re: 8., im: -3. };
        sym_rho_serial(&shells, &mut rho);
        assert_eq!(rho[0], Complex64::from_real(2.));
        assert_eq!(rho[1..], [Complex64::from_real(4.); 6]);
    }
}
