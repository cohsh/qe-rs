//! Serial density, vector and tensor symmetrization from PW/src/symme.f90.
//! Copyright (C) 2008-2025 Quantum ESPRESSO Foundation. GPL-2.0-or-later.
//! Rust translation, 2026-12-30. Full complex G list, one spin channel,
//! including fractional translations, without magnetic operations.

use super::electrons::Result;
use super::fft_scalar_FFTW::storage;
use super::hamiltonian::PlaneWaveBasis;
use super::symm_base::{Symmetry, rotate_index};
use crate::cell::dot;
use crate::constants::tpi;
use crate::fortran::Complex64;
use crate::ph::symmetry::cartesian;
use crate::precision::{complex_product, complex_sum};
use std::collections::BTreeMap;

#[derive(Debug)]
#[allow(non_camel_case_types, reason = "Keep the upstream type name")]
struct shell_type {
    /// Distinct reciprocal vectors, in order of first operation encounter.
    vect: Vec<usize>,
    /// Global indices of the inverse-rotated image of the first vector.
    /// Keep multiplicity for operations in the little group.
    irot: Vec<usize>,
    /// Reciprocal phases in symmetry order only for nonsymmorphic groups.
    phases: Vec<Option<Complex64>>,
}

#[derive(Debug)]
pub(super) struct Shells {
    ngm: usize,
    shell: Vec<shell_type>,
}

impl Symmetry {
    /// Set up the serial density reduction once, after reciprocal-vector
    /// generation. The supplied Miller columns are exactly nint(at^T G)
    /// for the full complex representation.
    pub fn sym_rho_init(&mut self, basis: &PlaneWaveBasis) -> Result<()> {
        let nr = basis.dimensions();
        if !self.check_grid_sym([nr.nr1, nr.nr2, nr.nr3]) {
            return Err("crystal rotations are incompatible with the FFT grid".into());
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
            let mut rotated = Vec::with_capacity(self.nsym);
            for s in self.rotations() {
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
            let irot: Vec<_> = self
                .inverses()
                .iter()
                .map(|&is| rotated[is as usize - 1])
                .collect();
            let mut phases = Vec::new();
            if self.ft[..self.nsym].iter().any(|&ft| ft != [0.; 3]) {
                for (&isg, &ft) in irot.iter().zip(&self.ft) {
                    let factor = if ft == [0.; 3] {
                        None
                    } else {
                        let g = cartesian(&self.bg, n[isg].map(f64::from));
                        let arg = tpi * dot(g, cartesian(&self.at, ft));
                        Some(super::nonlocal::phase(arg))
                    };
                    phases.push(factor);
                }
            }
            shell.push(shell_type { vect, irot, phases });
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

    /// Project a real Cartesian tensor onto the point group. PHonon
    /// uses the same basis transformation for complex 3-by-3 tensors.
    pub(super) fn symmatrix(
        &self,
        matr: &mut [[f64; 3]; 3],
        at: &[[f64; 3]; 3],
        bg: &[[f64; 3]; 3],
    ) -> Result<()> {
        if self.nsym == 1 {
            return Ok(());
        }
        let mut tensor = std::array::from_fn(|i| Complex64::from_real(matr[i % 3][i / 3]));
        crate::ph::geometry::trntnsc(&mut tensor, at, bg, -1)?;
        let mut work = [Complex64::default(); 9];
        for s in self.rotations() {
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        for l in 0..3 {
                            work[i + 3 * j].re +=
                                f64::from(s[k][i] * s[l][j]) * tensor[k + 3 * l].re;
                        }
                    }
                }
            }
        }
        for z in &mut work {
            z.re /= self.nsym as f64;
        }
        crate::ph::geometry::trntnsc(&mut work, at, bg, 1)?;
        *matr = std::array::from_fn(|i| std::array::from_fn(|j| work[i + 3 * j].re));
        Ok(())
    }

    /// Transform forces to crystal coordinates before the site permutation.
    pub fn symvector(&self, vect: &mut [[f64; 3]]) -> Result<()> {
        storage(vect.len(), self.irt.len())?;
        if self.nsym == 1 {
            return Ok(());
        }
        let work: Vec<_> = vect
            .iter()
            .map(|&v| self.at.map(|axis| dot(axis, v)))
            .collect();
        for (out, images) in vect.iter_mut().zip(&self.irt) {
            let mut sum = [0.; 3];
            for (s, &nar) in self.rotations().iter().zip(images) {
                let image = work[nar as usize - 1];
                for (j, axis) in s.iter().enumerate() {
                    for (component, &coefficient) in sum.iter_mut().zip(axis) {
                        *component += f64::from(coefficient) * image[j];
                    }
                }
            }
            *out = cartesian(&self.bg, sum.map(|x| x / self.nsym as f64));
        }
        Ok(())
    }
}

fn sym_rho_serial(shells: &Shells, rhog: &mut [Complex64]) {
    for orbit in &shells.shell {
        let mut rhosum = Complex64::default();
        for (ns, &isg) in orbit.irot.iter().enumerate() {
            let value = match orbit.phases.get(ns) {
                Some(Some(fact)) => complex_product(rhog[isg], *fact),
                _ => rhog[isg],
            };
            rhosum = complex_sum(rhosum, value);
        }
        rhosum.re /= orbit.irot.len() as f64;
        rhosum.im /= orbit.irot.len() as f64;
        if orbit.phases.is_empty() {
            for &j in &orbit.vect {
                rhog[j] = rhosum;
            }
        } else {
            for (&isg, &phase) in orbit.irot.iter().zip(&orbit.phases) {
                rhog[isg] = phase.map_or(rhosum, |fact| complex_product(rhosum, fact.conj()));
            }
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
