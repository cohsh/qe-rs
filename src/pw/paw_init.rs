//! QE 7.6 PW/src/paw_init.f90, Copyright (C) 2007 Quantum ESPRESSO group.
//! gauss_weights follows Numerical Recipes, as the original states.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Setup of the one-center part of the PAW method: the directions of the
//! angular integration, the core energy and the atomic occupations. One
//! process treats all atoms. The noise of PAW_atomic_becsum belongs to each
//! call, while the original keeps the value of an earlier call.

#![allow(non_snake_case, reason = "Keep the original names")]

use super::addusdens::pairs;
use super::compute_becsum::Becsum;
use super::electrons::Result;
use super::fft_scalar_FFTW::storage;
use super::nonlocal::dylmr2;
use super::paw_symmetry::{PAW_symmetrize, PawSymmetry};
use super::paw_variables::{Paw, PawAtoms, lm_fact, lm_fact_x, paw_radial_integrator, xlm};
use super::random_numbers::RandomNumbers;
use super::read_namelists_module::StartingWfc;
use crate::cell::{cross_row, dot, write_info};
use crate::constants::{eps12, pi};
use crate::diagnostics::{InfoMessage, QeError};
use crate::fortran::extent;
use crate::upf::pseudo_types::pseudo_upf;
use crate::upf::spherical::ylmr2;
use crate::upf::upf_to_internal::{array, need};
use crate::xc::dft_setting_params::DftSettingParams;
use std::io::Write;

impl Paw {
    /// The coefficients that the self-consistency needs.
    pub fn allocate_paw_internals(&mut self, atoms: PawAtoms<'_>) {
        self.ddd_paw = Becsum::new(atoms.nhm(), atoms.ityp.len(), atoms.nspin);
    }

    /// Release everything that depends on the atoms. The core energy and
    /// only_paw keep their values, as in the original.
    pub fn deallocate_paw_internals(&mut self) {
        self.ddd_paw = Becsum::default();
        self.rad = Vec::new();
        self.paw_is_init = false;
    }

    /// Prepare the angular integration of the species that have atoms, sum
    /// the core energies and see whether all atoms are PAW.
    pub fn PAW_init_onecenter(
        &mut self,
        atoms: PawAtoms<'_>,
        dft: &DftSettingParams,
    ) -> Result<()> {
        if self.paw_is_init {
            return Err(QeError {
                routine: "PAW_init_onecenter",
                message: "Already initialized!",
                code: 1,
            }
            .into());
        }
        atoms.check(dft)?;
        self.total_core_energy = 0.0;
        self.only_paw = true;
        for &nt in atoms.ityp {
            let tpawp = atoms.tpawp(nt)?;
            self.only_paw = self.only_paw && tpawp;
            if tpawp {
                self.total_core_energy +=
                    need(atoms.species[nt].upf.paw.core_energy, "core_energy")?;
            }
        }
        self.rad = Vec::with_capacity(atoms.species.len());
        for nt in 0..atoms.species.len() {
            let rad = if atoms.tpawp(nt)? && atoms.ityp.contains(&nt) {
                let lmax_rho = need(atoms.species[nt].upf.lmax_rho, "lmax_rho")?;
                let (lmax_safe, lmax_add) = if lmax_rho == 0 {
                    // One direction is enough for a spherical density.
                    (0, 0)
                } else if dft.isgradient {
                    (lm_fact_x * lmax_rho, xlm)
                } else {
                    (lm_fact * lmax_rho, 0)
                };
                Some(PAW_rad_init(lmax_safe, lmax_add, dft.isgradient)?)
            } else {
                None
            };
            self.rad.push(rad);
        }
        self.paw_is_init = true;
        Ok(())
    }

    /// Increase the largest angular momentum of the integration by incr.
    /// The original never compiles this routine, whose call of PAW_rad_init
    /// lacks an argument. Here the additional momenta ladd are kept, and
    /// species without an integration are not listed.
    pub fn PAW_increase_lm(
        &mut self,
        atoms: PawAtoms<'_>,
        incr: i32,
        dft: &DftSettingParams,
        stdout: &mut impl Write,
    ) -> Result<()> {
        if !self.paw_is_init {
            let message = InfoMessage {
                routine: "PAW_increase_lm",
                message: "WARNING: trying to increase max paw angular momentum, but it is not set!",
            };
            write_info(stdout, message)?;
            return Ok(());
        }
        writeln!(
            stdout,
            "     WARNING: increasing angular resolution of radial grid for PAW."
        )?;
        for (nt, slot) in self.rad.iter_mut().enumerate() {
            let Some(rad) = slot else {
                continue;
            };
            let (lmax, ladd) = (rad.lmax, rad.ladd);
            writeln!(
                stdout,
                "       type: {:3}, prev. max{{l}}:{lmax:3}, cur. max{{l}}:{:3}, directions:{:3}",
                nt + 1,
                lmax + incr,
                ((lmax + 1 + incr) * (lmax + 2 + incr)) / 2
            )?;
            if atoms.ityp.contains(&nt) {
                *rad = PAW_rad_init(lmax - ladd + incr, ladd, dft.isgradient)?;
            }
        }
        Ok(())
    }
}

/// Drop the PAW data of species without atoms on this process. The original
/// contains the routine in parallel builds only.
pub fn PAW_post_init(
    upf: &mut [&mut pseudo_upf],
    ityp: &[usize],
    dft: &DftSettingParams,
    iverbosity: i32,
    stdout: &mut impl Write,
) -> Result<()> {
    if dft.ishybrid {
        return Ok(());
    }
    writeln!(
        stdout,
        "     Checking if some PAW data can be deallocated... "
    )?;
    let mut info = vec![0; upf.len()];
    for (nt, (upf, info)) in upf.iter_mut().zip(&mut info).enumerate() {
        if ityp.contains(&nt) || !need(upf.tpawp, "tpawp")? {
            continue;
        }
        upf.paw.ae_rho_atc = None;
        upf.paw.pfunc = None;
        upf.paw.ptfunc = None;
        upf.paw.pfunc_rel = None;
        upf.paw.ae_vloc = None;
        *info = 1;
    }
    if iverbosity > 0 {
        for (nt, nnodes) in info.into_iter().enumerate() {
            if nnodes > 0 {
                writeln!(
                    stdout,
                    "       PAW data deallocated on {nnodes:4} nodes for type:{:3}",
                    nt + 1
                )?;
            }
        }
    }
    Ok(())
}

/// Occupations of the free atoms, symmetrized, for PAW atoms only. The
/// orbitals chi of the atom correspond exactly to the projectors. The
/// original also keeps the occupations before the symmetrization.
pub fn PAW_atomic_becsum(
    atoms: PawAtoms<'_>,
    symmetry: PawSymmetry<'_>,
    starting_wfc: StartingWfc,
    starting_magnetization: &[f64],
    random: &mut RandomNumbers,
    rho_bec: &mut Becsum,
) -> Result<()> {
    if !atoms.okpaw()? {
        return Ok(());
    }
    atoms.check_spin()?;
    // A bit of noise unless the orbitals start from the atomic ones.
    let noise = match starting_wfc {
        StartingWfc::Atomic => 0.0,
        StartingWfc::AtomicRandom => 0.05,
        StartingWfc::Random => 0.10,
    };
    if atoms.nspin == 2 {
        storage(starting_magnetization.len(), atoms.species.len())?;
    }
    let mut becsum = Becsum::new(atoms.nhm(), atoms.ityp.len(), atoms.nspin);
    for (na, &nt) in atoms.ityp.iter().enumerate() {
        if !atoms.tpawp(nt)? {
            continue;
        }
        let atom = atoms.species[nt];
        let oc = array(&atom.upf.paw.oc, "oc")?;
        for (ijh, (ih, jh)) in pairs(atom.indv.len()).enumerate() {
            let mut add = |ispin: usize, value: f64| {
                becsum.values[atoms.start(na, ispin) + ijh] += value;
            };
            if ih == jh {
                let oc = *oc.get([atom.indv[ih]])?;
                let states = f64::from(2 * atom.nhtol[ih] + 1);
                if atoms.nspin == 1 {
                    add(0, oc / states);
                } else {
                    let magnetization = starting_magnetization[nt];
                    add(0, 0.5 * (1.0 + magnetization) * oc / states);
                    add(1, 0.5 * (1.0 - magnetization) * oc / states);
                }
            } else if noise > 0.0 {
                for ispin in 0..atoms.nspin {
                    add(ispin, noise * 2.0 * (0.5 - random.randy(None)));
                }
            }
        }
    }
    *rho_bec = becsum;
    PAW_symmetrize(atoms, symmetry, rho_bec)
}

/// Directions, weights and harmonics that integrate a function of angular
/// momentum l exactly, with ls momenta more for gradients and divergences.
/// PW/src/summary.f90 repeats the resulting number of directions.
pub fn PAW_rad_init(l: i32, ls: i32, gradient: bool) -> Result<paw_radial_integrator> {
    let lmax = l + ls;
    // The number of angles phi is odd.
    let nphi = lmax + 1 + lmax % 2;
    let dphi = 2.0 * pi / f64::from(nphi);
    let n = (lmax + 2) / 2;
    let (x, w) = gauss_weights(n);
    let nx = extent(n * nphi);
    let mut ww = Vec::with_capacity(nx);
    let mut r = Vec::with_capacity(nx);
    let mut r2 = Vec::with_capacity(nx);
    let mut ath: Vec<f64> = Vec::with_capacity(nx);
    let mut aph: Vec<f64> = Vec::with_capacity(nx);
    for (&z, &w) in x.iter().zip(&w) {
        let rho = (1.0 - z * z).sqrt();
        for m in 0..nphi {
            let phi = dphi * f64::from(m);
            let direction = [rho * phi.cos(), rho * phi.sin(), z];
            let square = dot(direction, direction);
            ww.push(w * 2.0 * pi / f64::from(nphi));
            r.push(direction);
            r2.push(square);
            ath.push((z / square.sqrt()).acos());
            aph.push(phi);
        }
    }
    let lm_max = (lmax + 1) * (lmax + 1);
    let mut ylm = vec![0.0; nx * extent(lm_max)];
    ylmr2(lm_max, n * nphi, &r, &r2, &mut ylm)?;
    let wwylm = ylm.iter().zip(ww.iter().cycle()).map(|(ylm, ww)| ww * ylm);
    let [cos_phi, cos_th] = [&aph, &ath].map(|angles| angles.iter().map(|x| x.cos()).collect());
    let [sin_phi, sin_th] = [&aph, &ath].map(|angles| angles.iter().map(|x| x.sin()).collect());
    let mut rad = paw_radial_integrator {
        nx,
        cos_phi,
        sin_phi,
        cos_th,
        sin_th,
        lmax,
        ladd: ls,
        lm_max,
        wwylm: wwylm.collect(),
        ..Default::default()
    };
    if gradient {
        // The unit vectors along theta and phi. The first one is the cross
        // product of the second one and the direction.
        let versors: Vec<([f64; 3], [f64; 3])> = aph
            .iter()
            .zip(&r)
            .map(|(aph, &r)| {
                let vph = [-aph.sin(), aph.cos(), 0.0];
                (cross_row(vph, r, false), vph)
            })
            .collect();
        let mut aux = vec![0.0; ylm.len()];
        rad.dylmt = vec![0.0; ylm.len()];
        rad.dylmp = vec![0.0; ylm.len()];
        for ipol in 0..3 {
            dylmr2(lm_max, &r, &r2, &mut aux, ipol)?;
            let versors = versors.iter().cycle();
            let sums = rad.dylmt.iter_mut().zip(&mut rad.dylmp);
            for ((dylmt, dylmp), (aux, (vth, vph))) in sums.zip(aux.iter().zip(versors)) {
                *dylmt += aux * vth[ipol];
                *dylmp += aux * vph[ipol];
            }
        }
        rad.cotg_th = ath.iter().map(|ath| ath.cos() / ath.sin()).collect();
    }
    rad.ww = ww;
    rad.ylm = ylm;
    Ok(rad)
}

/// Abscissas and weights of the Gauss-Legendre integration with n points.
fn gauss_weights(n: i32) -> (Vec<f64>, Vec<f64>) {
    let size = extent(n);
    let (mut x, mut w) = (vec![0.0; size], vec![0.0; size]);
    let order = f64::from(n);
    for i in 1..=(n + 1) / 2 {
        let mut z1 = 2.0_f64;
        let mut z = (pi * (f64::from(i) - 0.25) / (order + 0.5)).cos();
        let mut pp = 0.0;
        while (z - z1).abs() > eps12 {
            let (mut p1, mut p2) = (1.0, 0.0);
            for j in 1..=n {
                let j = f64::from(j);
                let p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = order * (z * p1 - p2) / (z * z - 1.0);
            z1 = z;
            z = z1 - p1 / pp;
        }
        let (first, last) = (extent(i) - 1, extent(n - i));
        x[first] = -z;
        x[last] = z;
        w[first] = 2.0 / ((1.0 - z * z) * pp * pp);
        w[last] = w[first];
    }
    (x, w)
}

#[cfg(test)]
mod tests {
    use super::super::d_matrix::d_matrix;
    use super::super::paw_variables::example;
    use super::super::symm_base::Symmetry;
    use super::*;

    #[test]
    fn gauss_weights_integrate_polynomials() {
        for n in 1..=6 {
            let (x, w) = gauss_weights(n);
            for k in 0..2 * n {
                let sum: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(k)).sum();
                let exact = if k % 2 == 0 {
                    2.0 / f64::from(k + 1)
                } else {
                    0.0
                };
                assert!((sum - exact).abs() < 1.0e-10, "{n} {k}: {sum} {exact}");
            }
        }
    }

    #[test]
    fn directions_integrate_products_of_harmonics() {
        // The angular momentum of a harmonic counted from zero.
        let momentum = |lm: usize| (lm as f64).sqrt() as i32;
        for (l, ls) in [(0, 0), (3, 0), (4, 2)] {
            let rad = PAW_rad_init(l, ls, true).unwrap();
            assert_eq!((rad.lmax, rad.ladd), (l + ls, ls));
            assert_eq!(rad.ww.len(), rad.nx);
            let count = extent(rad.lm_max);
            assert_eq!(count, extent(rad.lmax + 1).pow(2));
            for a in 0..count {
                for b in 0..count {
                    if momentum(a) + momentum(b) > rad.lmax {
                        continue;
                    }
                    let values = rad.harmonic(&rad.wwylm, a).iter();
                    let sum: f64 = values
                        .zip(rad.harmonic(&rad.ylm, b))
                        .map(|(x, y)| x * y)
                        .sum();
                    let exact = if a == b { 1.0 } else { 0.0 };
                    assert!((sum - exact).abs() < 1.0e-10, "{a} {b}: {sum}");
                }
                // The squared gradient on the unit sphere gives l(l+1).
                if 2 * momentum(a) <= rad.lmax {
                    let theta = rad.harmonic(&rad.dylmt, a);
                    let sum: f64 = rad
                        .harmonic(&rad.dylmp, a)
                        .iter()
                        .zip(theta)
                        .zip(&rad.ww)
                        .map(|((p, t), w)| w * (p * p + t * t))
                        .sum();
                    let exact = f64::from(momentum(a) * (momentum(a) + 1));
                    assert!((sum - exact).abs() < 1.0e-7, "{a}: {sum} {exact}");
                }
            }
        }
    }

    #[test]
    fn only_paw_species_with_atoms_have_directions() {
        let (pbe, lda) = (example::pbe(), example::lda());
        example::with_atoms(&[0, 1], &[0, 2, 0], 1, |atoms| {
            let mut state = Paw::default();
            state.PAW_init_onecenter(atoms, &pbe).unwrap();
            assert!(state.paw_is_init && !state.only_paw);
            assert_eq!(state.total_core_energy, -20.0);
            // Three times lmax_rho=2, and two more for the gradient.
            let rad = state.rad[0].as_ref().unwrap();
            assert_eq!((rad.lmax, rad.ladd, rad.nx), (8, 2, 5 * 9));
            assert_eq!(rad.cotg_th.len(), rad.nx);
            assert!(state.rad[1].is_none() && state.rad[2].is_none());
            let error = state.PAW_init_onecenter(atoms, &pbe).unwrap_err();
            assert!(error.to_string().contains("Already initialized!"));

            state.deallocate_paw_internals();
            let ityp = &[0];
            let atoms = PawAtoms { ityp, ..atoms };
            state.PAW_init_onecenter(atoms, &lda).unwrap();
            assert!(state.only_paw);
            let rad = state.rad[0].as_ref().unwrap();
            assert_eq!((rad.lmax, rad.ladd, rad.nx), (6, 0, 4 * 7));
            assert!(rad.dylmt.is_empty() && rad.cotg_th.is_empty());
        });
    }

    #[test]
    fn the_angular_resolution_can_be_increased() {
        let dft = example::lda();
        example::with_atoms(&[0, 1], &[0], 1, |atoms| {
            let mut state = Paw::default();
            let increase = |state: &mut Paw| {
                let mut output = Vec::new();
                state.PAW_increase_lm(atoms, 2, &dft, &mut output).unwrap();
                String::from_utf8(output).unwrap()
            };
            assert!(increase(&mut state).contains("not set!"));
            assert!(state.rad.is_empty());
            state.PAW_init_onecenter(atoms, &dft).unwrap();
            let expected = "     WARNING: increasing angular resolution of radial grid for PAW.\n       \
                            type:   1, prev. max{l}:  6, cur. max{l}:  8, directions: 45\n";
            assert_eq!(increase(&mut state), expected);
            assert_eq!(state.rad[0], Some(PAW_rad_init(8, 0, false).unwrap()));
        });
    }

    #[test]
    fn data_of_species_without_atoms_can_be_dropped() {
        let mut present = example::species(&[0]).upf;
        let mut absent = example::species(&[0]).upf;
        let mut output = Vec::new();
        let upf = &mut [&mut present, &mut absent];
        PAW_post_init(upf, &[0, 0], &example::pbe(), 1, &mut output).unwrap();
        assert!(present.paw.pfunc.is_some() && absent.paw.pfunc.is_none());
        let expected = "     Checking if some PAW data can be deallocated... \n       \
                        PAW data deallocated on    1 nodes for type:  2\n";
        assert_eq!(String::from_utf8(output).unwrap(), expected);
    }

    #[test]
    fn free_atoms_have_their_occupations_on_the_diagonal() {
        let mut symm = Symmetry::cubic(&[[0.0; 3], [0.5; 3]]).unwrap();
        symm.nsym = 1;
        let run = |starting_wfc| {
            let mut bec = Becsum::default();
            example::with_atoms(&[0, 1], &[0, 0], 2, |atoms| {
                let symmetry = PawSymmetry {
                    symm: &symm,
                    d: &d_matrix(&symm, &mut RandomNumbers::default()).unwrap(),
                    colin_mag: 0,
                };
                let random = &mut RandomNumbers::default();
                let magnetization = [0.5, 0.0, 0.0];
                PAW_atomic_becsum(
                    atoms,
                    symmetry,
                    starting_wfc,
                    &magnetization,
                    random,
                    &mut bec,
                )
                .unwrap();
            });
            bec
        };
        // One s and three p projectors with the occupations 2 and 1.
        let bec = run(StartingWfc::Atomic);
        for na in 0..2 {
            let (s, p, z) = (1.5, 0.75 / 3.0, 0.0);
            assert_eq!(bec.atom(na, 0), &[s, z, z, z, p, z, z, p, z, p]);
            let (s, p) = (0.5, 0.25 / 3.0);
            assert_eq!(bec.atom(na, 1), &[s, z, z, z, p, z, z, p, z, p]);
        }
        let noisy = run(StartingWfc::AtomicRandom);
        assert_eq!(noisy.atom(1, 0)[0], bec.atom(1, 0)[0]);
        let mut random = RandomNumbers::default();
        for (ijh, is) in [(1, 0), (1, 1), (2, 0)] {
            let noise = 0.05 * 2.0 * (0.5 - random.randy(None));
            assert_eq!(noisy.atom(0, is)[ijh], noise);
        }
    }
}
