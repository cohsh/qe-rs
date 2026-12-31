//! Final dynamical matrix of one q point and its diagonalization, QE 7.6
//! PHonon/PH. dynmatrix.f90, Copyright (C) 2001-2008 Quantum ESPRESSO group.
//! {q2qstar_ph,dyndia}.f90, Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Every irreducible representation has been computed when dynmatrix_new
//! runs, so no block of the matrix is reset. The matrices of the star of q
//! and the frequencies are returned to the caller, which takes the place
//! of the dynamical-matrix file. The algorithm of a single k point at the
//! zone center, the single-mode branch, the dielectric and Raman tensors
//! and the effective charges are not included.

#![allow(
    clippy::needless_range_loop,
    reason = "Keep the original names and indices"
)]

use super::dynamics::transform_blocks;
use super::find_mode_sym::{ModeLabels, find_mode_sym_new, print_mode_sym};
use super::geometry::{
    Cartesian, Image, Translations, compact_dyn, hermitian_average, rotate_and_add_dyn,
    scompact_dyn,
};
use super::phonon::Phonon;
use super::symmetry::{ModeSymmetry, Star, Symmetry, star_q1, symdyn_munu_new};
use crate::constants::{AMU_RY, RY_TO_CMM1, RY_TO_THZ};
use crate::fortran::Complex64 as Z;
use crate::precision::{complex_product, complex_quotient};
use crate::pw::cartesian_column;
use crate::pw::cdiagh;
use crate::pw::electrons::Result;
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::nonlocal::{dimension, product};

const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// A wave vector of the star of q in units of 2 pi / alat with its
/// Cartesian dynamical matrix phi(3,3,nat,nat).
pub type StarMatrix = (Cartesian, Vec<Z>);

/// Squared frequencies in Ry^2, frequencies in THz and cm^-1, and the
/// normalized displacements z(3*nat,nmodes).
pub type Modes = (Vec<f64>, Vec<[f64; 2]>, Vec<Z>);

impl Phonon<'_> {
    /// Symmetrize the dynamical matrix, generate the matrices of the star
    /// of q and diagonalize the matrix at q. With search_sym also find the
    /// representations of the normal modes.
    pub fn dynmatrix_new(&mut self) -> Result<(Vec<StarMatrix>, Vec<f64>, Vec<[f64; 2]>, Vec<Z>)> {
        let ions = self.ground.ions;
        let nat = dimension(self.nat)?;
        let group = self.group.view(&ions.cell.at, &ions.bg);
        let context = ModeSymmetry {
            group: &group,
            xq: self.control.xq,
            rtau: &self.group.rtau,
            irt: &self.group.irt,
            nat,
            nsymq: dimension(self.control.nsymq)?,
            irotmq: self.group.irotmq,
            minus_q: self.control.minus_q,
        };
        // From here on dyn is in the Cartesian basis.
        symdyn_munu_new(&mut self.r#dyn, &self.u, &context)?;
        let star = star_q1(self.control.xq, &group)?;
        let matrices = q2qstar_ph(
            &mut self.r#dyn,
            &group,
            nat,
            &self.group.irt,
            &self.group.rtau,
            &star,
        )?;
        let (w2, freq, z) = dyndia(
            3 * self.nat,
            self.nat,
            &ions.cell.ityp,
            &self.amass,
            &mut self.r#dyn,
        )?;
        if let Some(found) = &mut self.representations {
            let labels = ModeLabels {
                rap: &found.rap,
                sr: &found.sr,
                tau: &ions.cell.tau,
                amass: &self.amass,
                ityp: &ions.cell.ityp,
            };
            find_mode_sym_new(
                &self.r#dyn,
                &w2,
                &context,
                &labels,
                1,
                self.control.lgamma_gamma,
                false,
                &mut found.num_rap_mode,
            )?;
            found.mode_symmetry.clear();
            print_mode_sym(
                &w2,
                &found.num_rap_mode,
                self.control.lgamma,
                1,
                &found.rap,
                &mut found.mode_symmetry,
            )?;
        }
        Ok((matrices, w2, freq, z))
    }
}

/// Generate the dynamical matrices of the star of q from the Cartesian
/// matrix at q. With -q in the star the matrix at q is first made
/// consistent with it and written back to dyn. Without it the matrices at
/// -q follow each member of the star as complex conjugates.
pub fn q2qstar_ph(
    r#dyn: &mut [Z],
    group: &Symmetry<'_>,
    nat: i32,
    irt: &[Image],
    rtau: &[Translations],
    star: &Star,
) -> Result<Vec<StarMatrix>> {
    let n = usize::try_from(nat)?;
    let size = product(9, product(n, n)?)?;
    let nsym = group.nsym;
    let (nq, imq) = (star.nq, star.imq);
    if nq < 1 {
        return Err("q2star_ph: empty star".into());
    }
    let nsq = nsym / nq;
    if nsq * nq != nsym {
        return Err("q2star_ph: wrong degeneracy".into());
    }
    let mut phi = vec![ZERO; size];
    let mut phi2 = vec![ZERO; size];
    // Go to the crystal basis.
    scompact_dyn(nat, r#dyn, &mut phi)?;
    transform_blocks(n, &mut phi, group.at, group.bg, -1, None)?;
    if imq != 0 {
        // Symmetrize with respect to the operation that sends q to -q.
        phi2.fill(ZERO);
        let isym = star
            .isq
            .iter()
            .position(|&iq| iq == imq)
            .ok_or("q2star_ph: no operation sends q to -q")?;
        let sxq = cartesian_column(&star.sxq, imq)?;
        rotate_and_add_dyn(
            &phi,
            &mut phi2,
            nat,
            dimension(isym + 1)?,
            group.s,
            group.invs,
            irt,
            rtau,
            &sxq,
        )?;
        for j in 0..size {
            phi[j] = hermitian_average(phi[j], phi2[j]);
        }
        phi2.copy_from_slice(&phi);
        transform_blocks(n, &mut phi2, group.at, group.bg, 1, None)?;
        compact_dyn(nat, r#dyn, &phi2)?;
    }
    let mut matrices = Vec::new();
    for iq in 1..=nq {
        phi2.fill(ZERO);
        let sxq = cartesian_column(&star.sxq, iq)?;
        for isym in 1..=nsym {
            if star.isq[usize::try_from(isym - 1)?] == iq {
                rotate_and_add_dyn(
                    &phi, &mut phi2, nat, isym, group.s, group.invs, irt, rtau, &sxq,
                )?;
            }
        }
        for value in &mut phi2 {
            *value = complex_quotient(*value, Z::from_real(f64::from(nsq)));
        }
        // Back to the Cartesian basis.
        transform_blocks(n, &mut phi2, group.at, group.bg, 1, None)?;
        matrices.push((sxq, phi2.clone()));
        if imq == 0 {
            let conjugate = phi2.iter().map(|value| value.conj()).collect();
            matrices.push((sxq.map(|x| -x), conjugate));
        }
    }
    Ok(matrices)
}

/// Diagonalize the Cartesian dynamical matrix dyn(3*nat,nmodes) with the
/// masses amass of the species in amu. On exit dyn holds the displacements
/// before normalization.
pub fn dyndia(
    nmodes: usize,
    nat: usize,
    ityp: &[usize],
    amass: &[f64],
    r#dyn: &mut [Z],
) -> Result<Modes> {
    let ldh = 3 * nat;
    storage(r#dyn.len(), product(ldh, nmodes)?)?;
    storage(ityp.len(), nat)?;
    if nmodes != ldh {
        return Err("dyndia: expected one mode per Cartesian displacement".into());
    }
    if ityp.iter().any(|&nt| nt >= amass.len()) {
        return Err("dyndia: species without a mass".into());
    }
    // Impose hermiticity.
    for nu_i in 0..nmodes {
        for nu_j in 0..=nu_i {
            r#dyn[nu_i + ldh * nu_j] =
                hermitian_average(r#dyn[nu_i + ldh * nu_j], r#dyn[nu_j + ldh * nu_i]);
            r#dyn[nu_j + ldh * nu_i] = r#dyn[nu_i + ldh * nu_j].conj();
        }
    }
    // Divide by the square root of the masses.
    for nu_i in 0..nmodes {
        let na = nu_i / 3;
        let nta = ityp[na];
        for nu_j in 0..nmodes {
            let nb = nu_j / 3;
            let ntb = ityp[nb];
            let entry = &mut r#dyn[nu_i + ldh * nu_j];
            *entry = complex_quotient(
                complex_quotient(*entry, Z::from_real((amass[nta] * amass[ntb]).sqrt())),
                Z::from_real(AMU_RY),
            );
        }
    }
    let mut w2 = vec![0.0; nmodes];
    let mut z = vec![ZERO; ldh * nmodes];
    cdiagh(nmodes, r#dyn, ldh, &mut w2, &mut z)?;
    r#dyn.fill(ZERO);
    let mut freq = Vec::with_capacity(nmodes);
    for nu_i in 0..nmodes {
        let mut w1 = w2[nu_i].abs().sqrt();
        if w2[nu_i] < 0.0 {
            w1 = -w1;
        }
        freq.push([w1 * RY_TO_THZ, w1 * RY_TO_CMM1]);
        // The eigenvectors become displacements after dividing by the
        // square root of the masses.
        let mut unorm = 0.0;
        for mu in 0..ldh {
            let na = mu / 3;
            let entry = complex_quotient(
                z[mu + ldh * nu_i],
                Z::from_real((AMU_RY * amass[ityp[na]]).sqrt()),
            );
            r#dyn[mu + ldh * nu_i] = entry;
            unorm += complex_product(entry, entry.conj()).re;
        }
        for mu in 0..ldh {
            z[mu + ldh * nu_i] =
                complex_quotient(r#dyn[mu + ldh * nu_i], Z::from_real(unorm.sqrt()));
        }
    }
    Ok((w2, freq, z))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_equal_masses_on_a_spring_give_the_acoustic_and_the_optical_mode() {
        // One atom pair coupled along x by the force constant k, in the
        // (3 nat, 3 nat) layout. The other directions are free.
        let k = 0.25;
        let mass = 4.0;
        let mut dynmat = vec![ZERO; 36];
        for (i, j, value) in [(0, 0, k), (3, 3, k), (0, 3, -k), (3, 0, -k)] {
            dynmat[i + 6 * j] = Z::from_real(value);
        }
        // An anti-Hermitian error is removed by the first loop.
        dynmat[6] = Z { re: 0.0, im: 0.5 };
        dynmat[1] = Z { re: 0.0, im: 0.5 };
        let (w2, freq, z) = dyndia(6, 2, &[0, 0], &[mass], &mut dynmat).unwrap();
        let optical = 2.0 * k / (mass * AMU_RY);
        for value in &w2[..5] {
            assert!(value.abs() < 1.0e-18);
        }
        assert!((w2[5] - optical).abs() < 1.0e-12 * optical);
        assert!((freq[5][0] - optical.sqrt() * RY_TO_THZ).abs() < 1.0e-9);
        assert!((freq[5][1] - optical.sqrt() * RY_TO_CMM1).abs() < 1.0e-7);
        // The optical displacement is (1,-1)/sqrt(2) along x.
        let top = &z[30..36];
        let norm: f64 = top.iter().map(|v| v.re * v.re + v.im * v.im).sum();
        assert!((norm - 1.0).abs() < 1.0e-12);
        assert!((top[0].re + top[3].re).abs() < 1.0e-12);
        assert!((top[0].re.abs() - 0.5_f64.sqrt()).abs() < 1.0e-12);
    }

    #[test]
    fn a_negative_eigenvalue_is_reported_as_a_negative_frequency() {
        let mut dynmat = vec![ZERO; 9];
        dynmat[0] = Z::from_real(-1.0e-3);
        let (w2, freq, _) = dyndia(3, 1, &[0], &[1.0], &mut dynmat).unwrap();
        let expected = -(1.0e-3 / AMU_RY).sqrt();
        assert!(w2[0] < 0.0);
        assert!((freq[0][0] - expected * RY_TO_THZ).abs() < 1.0e-9 * expected.abs() * RY_TO_THZ);
        assert!(dyndia(3, 1, &[1], &[1.0], &mut dynmat).is_err());
        assert!(dyndia(2, 1, &[0], &[1.0], &mut dynmat[..6]).is_err());
    }
}
