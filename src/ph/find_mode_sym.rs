//! Irreducible representations of the phonon modes, QE 7.6.
//! PHonon/PH/find_mode_sym.f90, Copyright (C) 2006-2011 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! rotate_mod and is_linear of the same source are in geometry.rs. Flat
//! slices follow Fortran storage order, with one column per mode. The
//! classification does not work at the zone border of a nonsymmorphic
//! space group.

#![allow(
    non_upper_case_globals,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    reason = "Keep the original names, indices and argument lists"
)]

use super::displacement::modulus;
use super::geometry::{Cartesian, Tensor, is_linear, rotate_mod, subscript};
use super::symmetry::ModeSymmetry;
use crate::blas::ZDOTC;
use crate::constants::{AMU_RY, RY_TO_CMM1};
use crate::diagnostics::QeError;
use crate::fortran::format::Format;
use crate::fortran::formatted_write::write_formatted;
use crate::fortran::list_read::ListValue;
use crate::fortran::{Complex64 as Z, FChar, extent};
use crate::precision::{complex_product, complex_quotient, complex_real_product, complex_sum};
use crate::pw::divide_class::RapPointGroup;
use crate::pw::electrons::Result;
use crate::pw::fft_scalar_FFTW::storage;
use std::io::Write;

const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// What the classification of the modes reads besides the operations of the
/// small group of q: the character table, the rotations and the atoms.
#[derive(Clone, Copy)]
pub struct ModeLabels<'a> {
    pub rap: &'a RapPointGroup,
    /// Rotation matrices in Cartesian coordinates.
    pub sr: &'a [Tensor],
    pub tau: &'a [Cartesian],
    /// Atomic masses in amu, one per species.
    pub amass: &'a [f64],
    /// The zero-based species of each atom.
    pub ityp: &'a [usize],
}

/// Frequencies in cm-1 from their squares, negative when imaginary.
fn wavenumbers(w2: &[f64]) -> Vec<f64> {
    w2.iter()
        .map(|&w2| (w2.abs().sqrt() * RY_TO_CMM1).copysign(w2))
        .collect()
}

/// Find the irreducible representation num_rap_mode of each mode, 0 where
/// it could not be determined. u(3*nat,3*nat) holds displacements if flag=1
/// and eigenvectors of the dynamical matrix otherwise, with the eigenvalues
/// w2. lmolecule skips the first six modes, or five for a linear molecule.
/// lstop makes an unknown symmetry an error. Returns ierr, which is 0 if
/// the symmetry of every mode was understood.
pub fn find_mode_sym_new(
    u: &[Z],
    w2: &[f64],
    context: &ModeSymmetry<'_>,
    labels: &ModeLabels<'_>,
    flag: i32,
    lmolecule: bool,
    lstop: bool,
    num_rap_mode: &mut [i32],
) -> Result<i32> {
    const eps: f64 = 1.0e-5;
    let nat = extent(context.nat);
    let nmodes = 3 * nat;
    storage(u.len(), nmodes * nmodes)?;
    storage(w2.len(), nmodes)?;
    storage(num_rap_mode.len(), nmodes)?;
    storage(labels.ityp.len(), nat)?;
    let rap = labels.rap;
    let nclass = extent(rap.nclass);
    let mut ierr = 0;
    num_rap_mode.fill(0);
    let mut z = u.to_vec();
    if flag == 1 {
        // The displacements times the square root of the masses are the
        // eigenvectors. amass is in amu, amu_ry converts it to Ry units.
        for mu in 0..nmodes {
            let amass = labels.amass.get(labels.ityp[mu / 3]);
            let amass = amass.ok_or("find_mode_sym: species without a mass")?;
            for nu_i in 0..nmodes {
                let value = &mut z[mu + nmodes * nu_i];
                *value = complex_real_product(*value, (AMU_RY * amass).sqrt());
            }
        }
    }
    // Two modes are degenerate if their frequencies differ by less than
    // 0.05 cm-1.
    let w1 = wavenumbers(w2);
    let start = if !lmolecule {
        0
    } else if is_linear(context.nat, labels.tau)? {
        5
    } else {
        6
    };
    if start >= nmodes {
        return Ok(ierr);
    }
    let mut istart = vec![start];
    for imode in start + 1..nmodes {
        if (w1[imode] - w1[imode - 1]).abs() > 5.0e-2 {
            istart.push(imode);
        }
    }
    let ngroup = istart.len();
    istart.push(nmodes);
    // The character of one operation per class. The original rotates all
    // modes again for every group of modes, with the same result.
    let mut trace = vec![[ZERO; 12]; ngroup];
    let mut rmode = vec![ZERO; nmodes * nmodes];
    for iclass in 0..nclass {
        let irot = subscript(rap.elem[iclass][0], labels.sr.len().min(48))?;
        // The group already holds the inverses that the original searches.
        rotate_mod(
            &z,
            &mut rmode,
            &labels.sr[irot],
            context.irt,
            context.rtau,
            &context.xq,
            context.nat,
            context.group.invs[irot],
        )?;
        for igroup in 0..ngroup {
            for nu_i in istart[igroup]..istart[igroup + 1] {
                let column = nu_i * nmodes..(nu_i + 1) * nmodes;
                let product = ZDOTC(3 * context.nat, &z[column.clone()], 1, &rmode[column], 1)?;
                trace[igroup][iclass] = complex_sum(trace[igroup][iclass], product);
            }
        }
    }
    // Use the character table to identify the representation of each group.
    for igroup in 0..ngroup {
        let mut counter = istart[igroup];
        let dim_rap = istart[igroup + 1] - istart[igroup];
        // A frequency this small has probably not been calculated.
        if w1[counter].abs() < 1.0e-3 {
            continue;
        }
        for irap in 0..nclass {
            let mut times = ZERO;
            for iclass in 0..nclass {
                let column = subscript(rap.which_irr[iclass], 12)?;
                let term =
                    complex_product(trace[igroup][iclass], rap.char_mat[column][irap].conj());
                let nelem = f64::from(rap.nelem[iclass]);
                times = complex_sum(times, complex_real_product(term, nelem));
            }
            times = complex_quotient(times, Z::from_real(f64::from(context.nsymq)));
            // times must be a positive integer or zero, otherwise some error
            // occurred somewhere.
            let nint = times.re.round();
            if (times.re.abs().round() - times.re).abs() > 1.0e-4 || times.im.abs() > eps {
                if lstop {
                    return Err(QeError {
                        routine: "find_mode_sym",
                        message: "unknown mode symmetry",
                        code: 1,
                    }
                    .into());
                }
                counter += dim_rap - 1;
                ierr = 1;
            } else if modulus(times) > eps && (nint - times.re).abs() < 1.0e-4 {
                for _ in 0..(nint * rap.char_mat[0][irap].re.round()) as usize {
                    // After an unknown symmetry the counter can leave the
                    // list of the modes.
                    if let Some(num_rap) = num_rap_mode.get_mut(counter) {
                        *num_rap = irap as i32 + 1;
                    }
                    counter += 1;
                }
            }
        }
    }
    Ok(ierr)
}

/// Write the frequencies of the modes with their symmetry. lir also writes
/// which modes are infrared and Raman active.
pub fn print_mode_sym(
    w2: &[f64],
    num_rap_mode: &[i32],
    lir: bool,
    nspin_mag: i32,
    rap: &RapPointGroup,
    stdout: &mut impl Write,
) -> Result<()> {
    let character = |text: &[u8]| ListValue::Character {
        width: text.len(),
        value: Some(text.to_vec()),
    };
    let mut write = |format: &[u8], values: &[ListValue]| -> Result<()> {
        Ok(stdout.write_all(&write_formatted(&Format::parse(format)?, values)?)?)
    };
    storage(num_rap_mode.len(), w2.len())?;
    let w1 = wavenumbers(w2);
    let gname = character(rap.gname.as_bytes());
    if nspin_mag == 4 {
        write(
            br#"(/,5x,"Mode symmetry, ",a11," [",a11,"] magnetic point group:",/)"#,
            &[gname, character(rap.gname_is.as_bytes())],
        )?;
    } else {
        write(
            br#"(/,5x,"Mode symmetry, ",a11," point group:",/)"#,
            &[gname],
        )?;
    }
    let mut next = 0;
    for (imode, (&w1, &num_rap)) in (1..).zip(w1.iter().zip(num_rap_mode)) {
        if imode < next || w1.abs() < 1.0e-3 {
            continue;
        }
        let first = ListValue::Integer(Some(imode));
        let frequency = ListValue::Real(Some(w1));
        if num_rap == 0 {
            write(
                br#"(5x,"freq (",i4,"-",i4,") = ",f12.1,2x,"[cm-1]",3x, "-->   ?")"#,
                &[first.clone(), first, frequency],
            )?;
        } else {
            let irap = subscript(num_rap, 12)?;
            next = imode + rap.char_mat[0][irap].re.round() as i32;
            let cdum = if lir {
                rap.ir_ram[irap]
            } else {
                FChar::blank()
            };
            let name = [&rap.name_rap[irap].as_bytes()[..], b" ", cdum.as_bytes()].concat();
            write(
                br#"(5x,"freq (",i4,"-",i4,") = ",f12.1,2x,"[cm-1]",3x,"--> ",a19)"#,
                &[
                    first,
                    ListValue::Integer(Some(next - 1)),
                    frequency,
                    character(&name),
                ],
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::geometry::{Image, Translations};
    use super::super::prepare_sym_analysis::prepare_sym_analysis;
    use super::super::symmetry::Symmetry;
    use super::*;
    use crate::cell::matmul;
    use crate::pw::divide_class::compare_mat;
    use crate::pw::find_group::tests::point_group;

    const CUBE: Tensor = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    /// Two atoms at the zone center under a point group.
    struct Pair {
        rap: RapPointGroup,
        sr: Vec<Tensor>,
        invs: Image,
        irt: Vec<Image>,
    }

    impl Pair {
        /// exchange tells which operations map one atom on the other.
        fn new(code_group: i32, exchange: impl Fn(&Tensor) -> bool) -> Self {
            let sr = point_group(code_group);
            let nsym = i32::try_from(sr.len()).unwrap();
            let rap = prepare_sym_analysis(nsym, &sr, &[0; 48], false).unwrap();
            assert_eq!(rap.code_group, code_group);
            let mut invs = [0; 48];
            let mut irt = vec![[0; 48]; 2];
            for (isym, s) in sr.iter().enumerate() {
                let inverse = |r: &Tensor| compare_mat(&matmul(*r, *s), &CUBE);
                invs[isym] = i32::try_from(sr.iter().position(inverse).unwrap()).unwrap() + 1;
                let images = if exchange(s) { [2, 1] } else { [1, 2] };
                (irt[0][isym], irt[1][isym]) = (images[0], images[1]);
            }
            Self { rap, sr, invs, irt }
        }

        /// num_rap_mode and ierr of the modes u.
        fn classify(
            &self,
            u: &[Z],
            w2: &[f64; 6],
            (flag, amass): (i32, [f64; 2]),
            lmolecule: bool,
            lstop: bool,
        ) -> Result<(Vec<i32>, i32)> {
            let nsym = i32::try_from(self.sr.len())?;
            let rtau: Vec<Translations> = vec![[[0.0; 3]; 48]; 2];
            let group = Symmetry {
                at: &CUBE,
                bg: &CUBE,
                nsym,
                s: &[[[0; 3]; 3]; 48],
                invs: &self.invs,
                t_rev: &[0; 48],
            };
            let context = ModeSymmetry {
                group: &group,
                xq: [0.0; 3],
                rtau: &rtau,
                irt: &self.irt,
                nat: 2,
                nsymq: nsym,
                irotmq: 1,
                minus_q: true,
            };
            let labels = ModeLabels {
                rap: &self.rap,
                sr: &self.sr,
                tau: &[[0.0; 3], [0.25; 3]],
                amass: &amass,
                ityp: &[0, 1],
            };
            let mut num_rap_mode = vec![-1; 6];
            let modes = &mut num_rap_mode;
            let ierr = find_mode_sym_new(u, w2, &context, &labels, flag, lmolecule, lstop, modes)?;
            Ok((num_rap_mode, ierr))
        }
    }

    /// Orthonormal modes along x, y and z: both atoms move together in the
    /// first three and against each other in the last three. The components
    /// are divided by the square root of the mass factors.
    fn modes(amass: [f64; 2], factor: [f64; 2]) -> Vec<Z> {
        let total = amass[0] + amass[1];
        let [a, b] = amass.map(|mass| (mass / total).sqrt());
        let mut u = vec![ZERO; 36];
        for ipol in 0..3 {
            for (mode, pair) in [(ipol, [a, b]), (ipol + 3, [b, -a])] {
                for na in 0..2 {
                    let value = pair[na] / factor[na].sqrt();
                    u[3 * na + ipol + 6 * mode] = Z::from_real(value);
                }
            }
        }
        u
    }

    /// Two triply degenerate frequencies near 110 and 219 cm-1.
    const W2: [f64; 6] = [1.0e-6, 1.0e-6, 1.0e-6, 4.0e-6, 4.0e-6, 4.0e-6];

    /// The operations of O_h outside T_d exchange the diamond sublattices.
    fn diamond() -> Pair {
        Pair::new(32, |s| {
            let corner: Vec<f64> = (0..3).map(|i| s[0][i] + s[1][i] + s[2][i]).collect();
            corner[0] * corner[1] * corner[2] < 0.0
        })
    }

    #[test]
    fn cubic_crystals_have_the_known_zone_center_modes() {
        let equal = [28.0; 2];
        let u = modes(equal, [1.0; 2]);
        let diamond = diamond();
        // T_1u for the acoustic and T_2g for the optical modes of diamond.
        let expected = (vec![9, 9, 9, 5, 5, 5], 0);
        let found = diamond.classify(&u, &W2, (0, equal), false, true);
        assert_eq!(found.unwrap(), expected);
        // Both are T_1u in rock salt, and T_2 in zincblende, whatever the
        // masses. The displacements give the same answer.
        let amass = [23.0, 35.0];
        for (code_group, irap) in [(32, 9), (30, 5)] {
            let crystal = Pair::new(code_group, |_| false);
            let u = modes(amass, [1.0; 2]);
            let found = crystal.classify(&u, &W2, (0, amass), false, true);
            assert_eq!(found.unwrap(), (vec![irap; 6], 0));
            let u = modes(amass, amass.map(|mass| AMU_RY * mass));
            let found = crystal.classify(&u, &W2, (1, amass), false, true);
            assert_eq!(found.unwrap(), (vec![irap; 6], 0));
        }
        assert!(
            diamond
                .classify(&u[..35], &W2, (0, equal), false, true)
                .is_err()
        );
    }

    #[test]
    fn degenerate_and_skipped_modes_follow_the_original_order() {
        // The inversion exchanges two equal atoms: moving together is odd.
        let pair = Pair::new(2, |s| s[0][0] < 0.0);
        let equal = [12.0; 2];
        let u = modes(equal, [1.0; 2]);
        let found = pair.classify(&u, &W2, (0, equal), false, true).unwrap();
        assert_eq!(found, (vec![2, 2, 2, 1, 1, 1], 0));
        // An accidental degeneracy lists the representations in turn.
        let found = pair.classify(&u, &[1.0e-6; 6], (0, equal), false, true);
        assert_eq!(found.unwrap(), (vec![1, 1, 1, 2, 2, 2], 0));
        // Five modes of a linear molecule have no symmetry.
        let found = pair.classify(&u, &W2, (0, equal), true, true).unwrap();
        assert_eq!(found, (vec![0, 0, 0, 0, 0, 1], 0));
        // Neither do modes with a vanishing frequency.
        let mut w2 = W2;
        w2[..3].fill(0.0);
        let found = pair.classify(&u, &w2, (0, equal), false, true).unwrap();
        assert_eq!(found, (vec![0, 0, 0, 1, 1, 1], 0));
    }

    #[test]
    fn a_split_representation_is_reported() {
        let equal = [28.0; 2];
        let u = modes(equal, [1.0; 2]);
        let mut w2 = W2;
        w2[2] = 2.0e-6;
        let diamond = diamond();
        let (num_rap_mode, ierr) = diamond.classify(&u, &w2, (0, equal), false, false).unwrap();
        assert_eq!(ierr, 1);
        assert_eq!(num_rap_mode[3..], [5; 3]);
        let error = diamond
            .classify(&u, &w2, (0, equal), false, true)
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "find_mode_sym: unknown mode symmetry (1)"
        );
    }

    #[test]
    fn the_listing_has_the_original_format() {
        let diamond = diamond();
        let num_rap_mode = [9, 9, 9, 0, 5, 5];
        let print = |lir, nspin_mag| {
            let mut out = Vec::new();
            print_mode_sym(&W2, &num_rap_mode, lir, nspin_mag, &diamond.rap, &mut out).unwrap();
            String::from_utf8(out).unwrap()
        };
        let expected = [
            "",
            "     Mode symmetry, O_h (m-3m)  point group:",
            "",
            "     freq (   1-   3) =        109.7  [cm-1]   --> T_1u G_15  G_4- I  ",
            "     freq (   4-   4) =        219.5  [cm-1]   -->   ?",
            "     freq (   5-   7) =        219.5  [cm-1]   --> T_2g G_25' G_5+ R  ",
            "",
        ];
        assert_eq!(print(true, 1), expected.join("\n"));
        // Without lir the activity is blank.
        assert!(print(false, 1).contains("--> T_1u G_15  G_4-    \n"));
        assert!(print(true, 4).contains("O_h (m-3m)  [           ] magnetic point group:\n\n"));
    }
}
