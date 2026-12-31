//! Final dynamical matrix of one q point and its diagonalization, QE 7.6
//! PHonon/PH. dynmatrix.f90, Copyright (C) 2001-2008 Quantum ESPRESSO group.
//! {q2qstar_ph,dyndia}.f90, Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Every irreducible representation has been computed when dynmatrix_new
//! runs, so no block of the matrix is reset. The matrices of the star of q
//! and the frequencies are returned to the caller, and write_dynmat writes
//! the file that the original fills while it computes them. The algorithm
//! of a single k point at the zone center, the single-mode branch and the
//! Raman tensors are not included.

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
use super::io_dyn_mat::{DynMatHeader, DynMatWriter};
use super::io_dyn_mat_old::{write_dyn_on_file, write_old_dyn_mat_head};
use super::phonon::{Phonon, PhononOutput};
use super::phq_readin::PhononInput;
use super::symmetry::{Star, Symmetry, star_q1, symdyn_munu_new};
use super::write_epsilon_and_zeu::{write_epsilon_and_zeu, write_zue};
use crate::cell::at2celldm;
use crate::constants::{AMU_RY, RY_TO_CMM1, RY_TO_THZ};
use crate::fortran::Complex64 as Z;
use crate::fortran::formatted_write::formatted;
use crate::precision::{complex_product, complex_quotient};
use crate::pw::cartesian_column;
use crate::pw::cdiagh;
use crate::pw::electrons::{Result, StationaryIons};
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::nonlocal::{dimension, product};
use std::path::Path;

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
        let (group, irt) = (ions.symmetry.view(), ions.symmetry.atom_images());
        let context = self.group.context(&group, irt, self.control.xq)?;
        // From here on dyn is in the Cartesian basis.
        symdyn_munu_new(&mut self.r#dyn, &self.u, &context)?;
        let star = star_q1(self.control.xq, &group)?;
        let matrices = q2qstar_ph(
            &mut self.r#dyn,
            &group,
            context.nat,
            irt,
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

/// Write the crystal, the matrices of the star of q, the quantities
/// involving the electric field and the normal modes of one q point to its
/// XML or text file. Without zeu the effective charges in the text are
/// zero, where the original writes an undefined array.
pub fn write_dynmat(
    ions: &StationaryIons,
    input: &PhononInput,
    output: &PhononOutput,
) -> Result<()> {
    let cell = &ions.cell;
    let nat = cell.tau.len();
    // read_file recalculates celldm from the vectors of the save directory.
    let (celldm, _) = at2celldm(cell.ibrav, cell.alat, cell.at);
    let mut header = DynMatHeader {
        ntyp: cell.atm.len(),
        nat,
        ibrav: cell.ibrav,
        nspin_mag: 1,
        celldm,
        at: cell.at,
        bg: ions.bg,
        omega: ions.omega,
        atm: cell.atm.clone(),
        amass: input.amass.clone(),
        tau: cell.tau.clone(),
        ityp: cell.ityp.clone(),
        nqs: output.star.len(),
        ..DynMatHeader::default()
    };
    if input.xmldyn {
        if let Some(electric) = &output.electric {
            if let Some(zstareu) = &electric.zstareu {
                header.lrigid = true;
                header.epsil = electric.epsilon;
                header.zstareu.clone_from(zstareu);
            }
        }
        let mut file = DynMatWriter::write_dyn_mat_header(Path::new(&input.fildyn), &header)?;
        for (counter, (sxq, phi)) in (1..).zip(&output.star) {
            file.write_dyn_mat(nat, counter, sxq, phi)?;
        }
        return file.write_dyn_mat_tail(nat, &output.w2, &output.z);
    }
    let mut iudyn = String::new();
    write_old_dyn_mat_head(&mut iudyn, &input.title, &header);
    for (sxq, phi) in &output.star {
        write_dyn_on_file(*sxq, phi, nat, &mut iudyn);
    }
    if let Some(electric) = &output.electric {
        let undefined = vec![[[0.0; 3]; 3]; nat];
        let zstareu = electric.zstareu.as_ref().unwrap_or(&undefined);
        write_epsilon_and_zeu(zstareu, &electric.epsilon, &mut iudyn);
    }
    if let Some(zstarue) = &output.zstarue {
        write_zue(zstarue, &mut iudyn);
    }
    write_modes(&output.xq, &output.freq, &output.z, &mut iudyn);
    Ok(std::fs::write(input.fildyn.trim_end(), iudyn)?)
}

/// The text that dyndia adds to the file of the dynamical matrices.
fn write_modes(xq: &Cartesian, freq: &[[f64; 2]], z: &[Z], iudyn: &mut String) {
    let title =
        "(/,5x,'Diagonalizing the dynamical matrix',//,5x,'q = ( ',3f14.9,' ) ',//,1x,74('*'))";
    iudyn.push_str(&formatted(title, &[], xq));
    for (nu_i, (freq, z)) in (1..).zip(freq.iter().zip(z.chunks_exact(freq.len()))) {
        let frequency = "(5x,'freq (',i5,') =',f15.6,' [THz] =',f15.6,' [cm-1]')";
        iudyn.push_str(&formatted(frequency, &[nu_i], freq));
        let displacements: Vec<_> = z.iter().flat_map(|z| [z.re, z.im]).collect();
        iudyn.push_str(&formatted("(' (',6f10.6,' ) ')", &[], &displacements));
    }
    iudyn.push_str(&formatted("(1x,74('*'))", &[], &[]));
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
    fn the_modes_follow_the_wave_vector_in_the_text_file() {
        let half = Z { re: 0.5, im: -0.25 };
        let z = [vec![half; 6], vec![ZERO; 30]].concat();
        let mut freq = vec![[0.0; 2]; 6];
        freq[0] = [-1.5, -50.034614];
        let mut iudyn = String::new();
        write_modes(&[0.0, 0.5, -1.0], &freq, &z, &mut iudyn);
        let lines: Vec<_> = iudyn.lines().collect();
        let rule = format!(" {}", "*".repeat(74));
        assert_eq!(
            lines[..6],
            [
                "",
                "     Diagonalizing the dynamical matrix",
                "",
                "     q = (    0.000000000   0.500000000  -1.000000000 ) ",
                "",
                &rule,
            ]
        );
        assert_eq!(
            lines[6],
            "     freq (    1) =      -1.500000 [THz] =     -50.034614 [cm-1]"
        );
        let atom = " (  0.500000 -0.250000  0.500000 -0.250000  0.500000 -0.250000 ) ";
        assert_eq!(lines[7..9], [atom; 2]);
        // One line for each mode and each of its atoms.
        assert_eq!((lines.len(), lines[24]), (25, rule.as_str()));
        assert!(iudyn.ends_with("*\n"));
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
