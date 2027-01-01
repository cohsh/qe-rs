//! QE 7.6 PW/src/paw_symmetry.f90, Copyright (C) 2001-2022 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Symmetrization of the occupations and coefficients of the PAW method and
//! of their changes in the linear response, for collinear spin. The five
//! routines share the loop over pairs of projectors, operations and
//! components of the harmonics. The columns of atoms that are not PAW
//! become zero, as in the original.
//!
//! Changes are complex arrays (nhm*(nhm+1)/2,nat,nspin,npe). Known the
//! projector ih with the component m_i of its momentum, the projector with
//! the component m_o of the same shell is oh = ih-m_i+m_o.

#![allow(
    non_snake_case,
    non_camel_case_types,
    reason = "Keep the original names"
)]

use super::addusdens::pairs;
use super::compute_becsum::Becsum;
use super::d_matrix::DMatrices;
use super::electrons::Result;
use super::fft_scalar_FFTW::storage;
use super::nonlocal::AtomicProjectors;
use super::paw_variables::PawAtoms;
use super::symm_base::Symmetry;
use crate::diagnostics::QeError;
use crate::fortran::Complex64;
use crate::ph::geometry::translation_phase;
use crate::ph::irreps::PatternSymmetry;
use crate::ph::symmetry::ModeSymmetry;
use crate::precision::{complex_product, complex_real_product, complex_sum, real_complex_product};
use std::ops::Range;

/// The matrices d(m,n,isym) of one angular momentum for all operations.
/// Each of the five routines of the original declares this type and points
/// its array D(0:3) to the matrices of the momenta 0 to 3.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct symmetrization_tensor {
    pub(super) d: Vec<f64>,
}

/// The operations of the crystal, of which the first ones form the small
/// group of q in the linear response, with their D matrices.
#[derive(Clone, Copy)]
pub struct PawSymmetry<'a> {
    pub symm: &'a Symmetry,
    pub d: &'a DMatrices,
    /// 2 if operations with time reversal exchange the two spin channels.
    pub colin_mag: i32,
}

/// What a pair (oh,uh) of projectors of the atom ma contributes to a pair
/// (ih,jh) of the atom ia under one operation. All indices count from zero.
struct Contribution {
    ia: usize,
    isym: usize,
    /// Offset of (ouh,ma,is) in an array like becsum.
    from: usize,
    /// Product of the elements of the D matrices.
    d: f64,
    /// Inverse of the number of operations.
    usym: f64,
    /// oh=uh
    same: bool,
}

impl Contribution {
    /// The factor for occupations. Those of two different projectors contain
    /// both orders. The factor 2 is neutralized here and comes back when the
    /// sum is complete.
    fn weight(&self) -> f64 {
        let pref = if self.same {
            2.0 * self.usym
        } else {
            self.usym
        };
        self.d * pref
    }
}

impl PawSymmetry<'_> {
    /// The first projector of the shell of the projector ih, and the
    /// elements D(:,m_i,isym) for its momentum.
    fn shell(&self, atom: &AtomicProjectors, ih: usize, isym: usize) -> Result<(usize, &[f64])> {
        let l_i = atom.nhtol[ih];
        let m_i = usize::try_from(atom.nhtolm[ih] - l_i * l_i - 1)?;
        Ok((ih - m_i, self.d.column(l_i, m_i, isym)?))
    }

    /// Sums over the given operations for every pair of projectors, spin and
    /// perturbation. The first closure adds a contribution to the sum of one
    /// perturbation. The second one completes a sum, given its offset in the
    /// array and whether both projectors are the same.
    fn rotate<V: Copy + Default>(
        &self,
        atoms: PawAtoms<'_>,
        operations: Range<usize>,
        flip: bool,
        npe: usize,
        add: impl Fn(&mut V, usize, &Contribution),
        complete: impl Fn(V, usize, bool) -> V,
    ) -> Result<Vec<V>> {
        storage(self.symm.irt.len(), atoms.ityp.len())?;
        let columns = atoms.start(0, atoms.nspin);
        let usym = 1.0 / operations.len() as f64;
        let mut becsym = vec![V::default(); columns * npe];
        for is in 0..atoms.nspin {
            for (ia, &nt) in atoms.ityp.iter().enumerate() {
                // No need to symmetrize non-PAW atoms.
                if !atoms.tpawp(nt)? {
                    continue;
                }
                let atom = atoms.species[nt];
                let nh = atom.indv.len();
                for (ijh, (ih, jh)) in pairs(nh).enumerate() {
                    let mut sums = vec![V::default(); npe];
                    for isym in operations.clone() {
                        // Spin flip in the collinear case.
                        let exchange = flip && self.colin_mag == 2 && self.symm.t_rev[isym] == 1;
                        let is2 = if exchange { 1 - is } else { is };
                        let ma = usize::try_from(self.symm.irt[ia][isym] - 1)?;
                        let (o, d_i) = self.shell(atom, ih, isym)?;
                        let (u, d_j) = self.shell(atom, jh, isym)?;
                        for (oh, d_i) in (o..).zip(d_i) {
                            for (uh, d_j) in (u..).zip(d_j) {
                                let ouh = usize::try_from(atom.ijtoh[oh + nh * uh] - 1)?;
                                let contribution = Contribution {
                                    ia,
                                    isym,
                                    from: atoms.start(ma, is2) + ouh,
                                    d: d_i * d_j,
                                    usym,
                                    same: oh == uh,
                                };
                                for (ipol, sum) in sums.iter_mut().enumerate() {
                                    add(sum, ipol, &contribution);
                                }
                            }
                        }
                    }
                    for (ipol, sum) in sums.into_iter().enumerate() {
                        let offset = atoms.start(ia, is) + ijh + columns * ipol;
                        becsym[offset] = complete(sum, offset, ih == jh);
                    }
                }
            }
        }
        Ok(becsym)
    }

    /// Symmetrize an array like becsum with all operations of the crystal.
    /// The closures give the factor of a contribution and complete a sum.
    fn average(
        &self,
        atoms: PawAtoms<'_>,
        becsum: &mut Becsum,
        weight: impl Fn(&Contribution) -> f64,
        complete: impl Fn(f64, bool) -> f64,
    ) -> Result<()> {
        atoms.check_spin()?;
        if self.symm.nsym == 1 {
            return Ok(());
        }
        let values = &becsum.values;
        storage(values.len(), atoms.start(0, atoms.nspin))?;
        becsum.values = self.rotate::<f64>(
            atoms,
            0..self.symm.nsym,
            true,
            1,
            |sum, _, term| *sum += weight(term) * values[term.from],
            |sum, _, same| complete(sum, same),
        )?;
        Ok(())
    }

    /// Symmetrize the changes dbecsum due to npe perturbations with some of
    /// the operations. The closure multiplies a value by the element
    /// (jpol,ipol) of the matrix that transforms the perturbations. With time
    /// reversal the result is the average of the changes and of the complex
    /// conjugates of their images.
    fn average_changes(
        &self,
        atoms: PawAtoms<'_>,
        operations: Range<usize>,
        time_reversal: bool,
        npe: usize,
        dbecsum: &mut [Complex64],
        transform: impl Fn(Complex64, usize, usize, &Contribution) -> Complex64,
    ) -> Result<()> {
        let columns = atoms.start(0, atoms.nspin);
        storage(dbecsum.len(), columns * npe)?;
        let changes = &*dbecsum;
        let becsym = self.rotate::<Complex64>(
            atoms,
            operations,
            false,
            npe,
            |sum, ipol, term| {
                let perturbations = changes[term.from..].iter().step_by(columns);
                for (jpol, &change) in perturbations.enumerate() {
                    let value = real_complex_product(term.weight(), change);
                    *sum = complex_sum(*sum, transform(value, jpol, ipol, term));
                }
            },
            |sum, offset, same| {
                // Put the prefactor back in.
                let sum = if same {
                    real_complex_product(0.5, sum)
                } else {
                    sum
                };
                if time_reversal {
                    complex_real_product(complex_sum(sum.conj(), changes[offset]), 0.5)
                } else {
                    sum
                }
            },
        )?;
        dbecsum.copy_from_slice(&becsym);
        Ok(())
    }
}

/// Symmetrize the occupations becsum.
pub fn PAW_symmetrize(
    atoms: PawAtoms<'_>,
    symmetry: PawSymmetry<'_>,
    becsum: &mut Becsum,
) -> Result<()> {
    let complete = |sum: f64, same: bool| if same { 0.5 * sum } else { sum };
    symmetry.average(atoms, becsum, Contribution::weight, complete)
}

/// Symmetrize the coefficients D, which contain no factor for the order of
/// two projectors.
pub fn PAW_symmetrize_ddd(
    atoms: PawAtoms<'_>,
    symmetry: PawSymmetry<'_>,
    ddd: &mut Becsum,
) -> Result<()> {
    symmetry.average(atoms, ddd, |term| term.d * term.usym, |sum, _| sum)
}

/// Symmetrize the changes dbecsum due to an electric field along the three
/// crystal axes.
pub fn PAW_desymmetrize(
    atoms: PawAtoms<'_>,
    symmetry: PawSymmetry<'_>,
    dbecsum: &mut [Complex64],
) -> Result<()> {
    atoms.check_spin()?;
    let symm = symmetry.symm;
    if symm.nsym == 1 {
        return Ok(());
    }
    let transform = |value: Complex64, jpol: usize, ipol: usize, term: &Contribution| {
        complex_real_product(value, f64::from(symm.s[term.isym][jpol][ipol]))
    };
    symmetry.average_changes(atoms, 0..symm.nsym, false, 3, dbecsum, transform)
}

/// The phases of the translations rtau for all operations and atoms.
fn phases(
    atoms: PawAtoms<'_>,
    context: &ModeSymmetry<'_>,
    patterns: &PatternSymmetry,
    npe: usize,
) -> Result<Vec<[Complex64; 48]>> {
    storage(context.rtau.len(), atoms.ityp.len())?;
    if npe > patterns.npertx {
        return Err("PAW: the representation has too many perturbations".into());
    }
    let phase = |rtau| translation_phase(context.xq, rtau, false);
    Ok(context.rtau.iter().map(|rtau| rtau.map(phase)).collect())
}

/// Symmetrize the changes dbecsum due to the npe displacement patterns of
/// the representation irr, counted from zero, with the small group of q.
pub fn PAW_dusymmetrize(
    atoms: PawAtoms<'_>,
    symmetry: PawSymmetry<'_>,
    context: &ModeSymmetry<'_>,
    patterns: &PatternSymmetry,
    irr: usize,
    npe: usize,
    dbecsum: &mut [Complex64],
) -> Result<()> {
    atoms.check_spin()?;
    let nsymq = usize::try_from(context.nsymq)?;
    if nsymq == 1 {
        return Ok(());
    }
    let fase = phases(atoms, context, patterns, npe)?;
    symmetry.average_changes(
        atoms,
        0..nsymq,
        false,
        npe,
        dbecsum,
        |value, jpol, ipol, term| {
            let t = patterns.t[patterns.t_index(jpol, ipol, term.isym, irr)];
            complex_product(complex_product(value, t), fase[term.ia][term.isym])
        },
    )
}

/// Symmetrize the changes dbecsum due to displacement patterns with respect
/// to the operation irotmq, which joined with time reversal sends q to -q+G.
pub fn PAW_dumqsymmetrize(
    atoms: PawAtoms<'_>,
    symmetry: PawSymmetry<'_>,
    context: &ModeSymmetry<'_>,
    patterns: &PatternSymmetry,
    irr: usize,
    npe: usize,
    dbecsum: &mut [Complex64],
) -> Result<()> {
    if atoms.nspin == 4 {
        return Err(QeError {
            routine: "PAW_dumqsymmetrize",
            message: "This should not happen",
            code: 1,
        }
        .into());
    }
    atoms.check_spin()?;
    let fase = phases(atoms, context, patterns, npe)?;
    let isymq = usize::try_from(context.irotmq - 1)?;
    symmetry.average_changes(
        atoms,
        isymq..isymq + 1,
        true,
        npe,
        dbecsum,
        |value, jpol, ipol, term| {
            let tmq = patterns.tmq[patterns.tmq_index(jpol, ipol, irr)];
            complex_product(complex_product(value, tmq), fase[term.ia][term.isym])
        },
    )
}

#[cfg(test)]
mod tests {
    use super::super::compute_becsum::real_parts;
    use super::super::d_matrix::d_matrix;
    use super::super::paw_variables::example;
    use super::super::random_numbers::RandomNumbers;
    use super::super::symm_base::s_axis_to_cart;
    use super::*;
    use crate::cell::{cartesian_component, dot};
    use crate::ph::irreps::ph_set_upert_e;
    use crate::upf::spherical::ylmr2;

    /// Run a test with six atoms on the axes of a cube, whose operations
    /// exchange them.
    fn octahedron(lll: &[i32], nspin: usize, run: impl FnOnce(PawAtoms<'_>, PawSymmetry<'_>)) {
        let mut tau = [[0.0; 3]; 6];
        for (na, tau) in tau.iter_mut().enumerate() {
            tau[na / 2] = if na % 2 == 0 { 0.2 } else { -0.2 };
        }
        let symm = &Symmetry::cubic(&tau).unwrap();
        let d = &d_matrix(symm, &mut RandomNumbers::default()).unwrap();
        let colin_mag = 0;
        let symmetry = PawSymmetry { symm, d, colin_mag };
        example::with_atoms(lll, &[0; 6], nspin, |atoms| run(atoms, symmetry));
    }

    fn close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert!((a - b).abs() < 1.0e-9, "{i}: {a} {b}");
        }
    }

    /// The density of one atom at r. The square of r raised to the index of
    /// the beta function stands for its radial part.
    fn density(atom: &AtomicProjectors, becsum: &[f64], r: [f64; 3]) -> f64 {
        let square = dot(r, r);
        let mut ylm = [0.0; 9];
        ylmr2(9, 1, &[r], &[square], &mut ylm).unwrap();
        let waves: Vec<f64> = atom
            .nhtolm
            .iter()
            .zip(&atom.indv)
            .map(|(&lm, &nb)| ylm[lm as usize - 1] * square.powi(nb))
            .collect();
        pairs(waves.len())
            .zip(becsum)
            .map(|((ih, jh), becsum)| becsum * waves[ih] * waves[jh])
            .sum()
    }

    #[test]
    fn symmetrized_density_is_the_average_over_the_operations() {
        octahedron(&[0, 1, 2], 1, |atoms, symmetry| {
            let (atom, symm) = (atoms.species[0], symmetry.symm);
            let becsum = example::becsum(atoms);
            let mut becsym = becsum.clone();
            PAW_symmetrize(atoms, symmetry, &mut becsym).unwrap();
            let sr = s_axis_to_cart(&symm.s, &symm.at, &symm.bg);
            for r in [[0.3, -0.7, 0.4], [1.1, 0.2, -0.5], [-0.6, 0.9, 0.8]] {
                for ia in 0..6 {
                    let images = sr.iter().zip(&symm.irt[ia]).map(|(sr, &ma)| {
                        let r = std::array::from_fn(|i| cartesian_component(sr, &r, i));
                        density(atom, becsum.atom(ma as usize - 1, 0), r)
                    });
                    let average = images.sum::<f64>() / 48.0;
                    close(&[density(atom, becsym.atom(ia, 0), r)], &[average]);
                }
            }
        });
    }

    #[test]
    fn symmetrizations_are_projections() {
        octahedron(&[0, 1], 2, |atoms, symmetry| {
            let becsum = example::becsum(atoms);
            let mut becsym = becsum.clone();
            PAW_symmetrize(atoms, symmetry, &mut becsym).unwrap();
            let mut twice = becsym.clone();
            PAW_symmetrize(atoms, symmetry, &mut twice).unwrap();
            close(&twice.values, &becsym.values);

            let mut ddd = becsum.clone();
            ddd.values.reverse();
            let mut dddsym = ddd.clone();
            PAW_symmetrize_ddd(atoms, symmetry, &mut dddsym).unwrap();
            // It does not matter which factor of the energy is symmetrized.
            let energy = |ddd: &Becsum, becsum: &Becsum| -> f64 {
                let terms = ddd.values.iter().zip(&becsum.values);
                terms.map(|(ddd, becsum)| ddd * becsum).sum()
            };
            let expected = energy(&dddsym, &becsym);
            assert!(expected.abs() > 0.1);
            close(
                &[energy(&ddd, &becsym), energy(&dddsym, &becsum)],
                &[expected; 2],
            );
        });
    }

    #[test]
    fn time_reversal_exchanges_the_channels() {
        const INVERSION: [[i32; 3]; 3] = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]];
        // The identity, and the inversion joined with time reversal.
        let mut symm = Symmetry::cubic(&[[0.0; 3]]).unwrap();
        symm.s[1] = INVERSION;
        symm.t_rev[1] = 1;
        symm.nsym = 2;
        let symm = &symm;
        let d = &d_matrix(symm, &mut RandomNumbers::default()).unwrap();
        example::with_atoms(&[0, 1], &[0], 2, |atoms| {
            let becsum = example::becsum(atoms);
            let nhtol = &atoms.species[0].nhtol;
            for colin_mag in [1, 2] {
                let symmetry = PawSymmetry { symm, d, colin_mag };
                let mut becsym = becsum.clone();
                PAW_symmetrize(atoms, symmetry, &mut becsym).unwrap();
                for is in 0..2 {
                    let is2 = if colin_mag == 2 { 1 - is } else { is };
                    let expected: Vec<f64> = pairs(4)
                        .zip(becsum.atom(0, is).iter().zip(becsum.atom(0, is2)))
                        .map(|((ih, jh), (one, other))| {
                            // Products of an s and a p function are odd.
                            let odd = (nhtol[ih] + nhtol[jh]) % 2 == 1;
                            0.5 * (one + if odd { -other } else { *other })
                        })
                        .collect();
                    close(becsym.atom(0, is), &expected);
                }
            }
        });
    }

    #[test]
    fn changes_follow_their_perturbations() {
        octahedron(&[0, 1], 1, |atoms, symmetry| {
            let symm = symmetry.symm;
            let dbecsum: Vec<Complex64> = (0..3 * atoms.start(0, 1))
                .map(|i| Complex64 {
                    re: (0.3 * i as f64).sin(),
                    im: (0.7 * i as f64).cos(),
                })
                .collect();
            let mut field = dbecsum.clone();
            PAW_desymmetrize(atoms, symmetry, &mut field).unwrap();
            let mut twice = field.clone();
            PAW_desymmetrize(atoms, symmetry, &mut twice).unwrap();
            let field = real_parts(field);
            assert!(field.iter().any(|x| x.abs() > 0.01));
            close(&real_parts(twice), &field);

            // Three patterns that transform like the field without phases.
            let (t, tmq) = ph_set_upert_e(&symm.s, true);
            let patterns = PatternSymmetry {
                npertx: 3,
                t,
                tmq: tmq.unwrap(),
            };
            let group = symm.view();
            let rtau = vec![[[0.0; 3]; 48]; 6];
            let context = ModeSymmetry {
                group: &group,
                xq: [0.1, 0.2, 0.3],
                rtau: &rtau,
                irt: &symm.irt,
                nat: 6,
                nsymq: 48,
                irotmq: 1,
                minus_q: true,
            };
            let mut displaced = dbecsum.clone();
            PAW_dusymmetrize(atoms, symmetry, &context, &patterns, 0, 3, &mut displaced).unwrap();
            close(&real_parts(displaced), &field);

            // Time reversal with the identity keeps the real parts only.
            let mut real = dbecsum.clone();
            PAW_dumqsymmetrize(atoms, symmetry, &context, &patterns, 0, 3, &mut real).unwrap();
            let expected = dbecsum.iter().map(|z| Complex64 { re: z.re, im: 0.0 });
            close(&real_parts(real), &real_parts(expected));
        });
    }

    #[test]
    fn one_operation_changes_nothing() {
        let mut symm = Symmetry::cubic(&[[0.0; 3]]).unwrap();
        symm.nsym = 1;
        octahedron(&[0], 2, |atoms, symmetry| {
            let symm = &symm;
            let symmetry = PawSymmetry { symm, ..symmetry };
            let becsum = example::becsum(atoms);
            let mut becsym = becsum.clone();
            PAW_symmetrize(atoms, symmetry, &mut becsym).unwrap();
            PAW_symmetrize_ddd(atoms, symmetry, &mut becsym).unwrap();
            assert_eq!(becsym, becsum);
            let atoms = PawAtoms { nspin: 4, ..atoms };
            let error = PAW_symmetrize(atoms, symmetry, &mut becsym).unwrap_err();
            assert!(error.to_string().contains("noncollinear"));
        });
    }
}
