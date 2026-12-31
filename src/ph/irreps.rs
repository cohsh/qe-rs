//! Displacement patterns adapted to the small group of q, QE 7.6 PHonon/PH.
//! random_matrix.f90, Copyright (C) 2001 PWSCF group. set_irr.f90,
//! Copyright (C) 2001-2003 PWSCF group. set_irr_sym.f90, Copyright (C)
//! 2001-2009 Quantum ESPRESSO group. find_irrep.f90, Copyright (C)
//! 2008-2012 Quantum ESPRESSO group. ph_set_upert.f90, Copyright (C)
//! 2001-2018 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! set_irr.f90 credits the original routine to C. Bungaro and its revision
//! to Andrea Dal Corso. The random matrix uses the Gaussian deviates of the
//! default build. The single-mode branch and the algorithm of a single k
//! point at the zone center are not included.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "Keep the original argument lists, indices and loop order"
)]

use super::displacement::modulus;
use super::dynamics::transform_blocks;
use super::find_mode_sym::{ModeLabels, find_mode_sym_new};
use super::geometry::{Image, block, compact_dyn, subscript};
use super::symmetry::{ModeSymmetry, set_irr_nosym_new, symdynph_gq_new};
use crate::constants::tpi;
use crate::fortran::{Complex64 as Z, FChar};
use crate::precision::{complex_product, complex_quotient, complex_sum, real_complex_product};
use crate::pw::cdiagh;
use crate::pw::electrons::Result;
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::geometry::trnvecc;
use crate::pw::random_numbers::RandomNumbers;

const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// A random Hermitian matrix wdyn(3,3,nat,nat) that couples every atom
/// with itself and with its images under the small group of q.
pub fn random_matrix_new(
    irt: &[Image],
    nsymq: i32,
    minus_q: bool,
    irotmq: i32,
    nat: i32,
    wdyn: &mut [Z],
    lgamma: bool,
    random: &mut RandomNumbers,
) -> Result<()> {
    let n = usize::try_from(nat)?;
    let count = usize::try_from(nsymq)?;
    storage(wdyn.len(), 9 * n * n)?;
    storage(irt.len(), n)?;
    if count > 48 {
        return Err("random_matrix_new: too many operations".into());
    }
    let mq = if minus_q {
        Some(subscript(irotmq, 48)?)
    } else {
        None
    };
    let sqrt2 = 2.0_f64.sqrt();
    // __RANDOM_DBLE / SQRT(2) at the zone center, else __RANDOM_CMPLX / SQRT(2).
    let entry = |random: &mut RandomNumbers| {
        if lgamma {
            Z::from_real(random.gauss_dist_scal(0.0, 1.0) / sqrt2)
        } else {
            complex_quotient(random.gauss_dist_cmplx(0.0, 1.0), Z::from_real(sqrt2))
        }
    };
    wdyn.fill(ZERO);
    for na in 0..n {
        for ipol in 0..3 {
            let diagonal = block(n, na, na);
            wdyn[diagonal + ipol + 3 * ipol] = Z::from_real(random.gauss_dist_scal(0.0, 1.0));
            for jpol in ipol + 1..3 {
                let value = entry(random);
                wdyn[diagonal + ipol + 3 * jpol] = value;
                wdyn[diagonal + jpol + 3 * ipol] = value.conj();
            }
            for nb in na + 1..n {
                let number = i32::try_from(nb + 1)?;
                for irot in 0..count {
                    let ira = irt[na][irot];
                    let iramq = mq.map_or(0, |irot| irt[na][irot]);
                    if number == ira || number == iramq {
                        for jpol in 0..3 {
                            let value = entry(random);
                            wdyn[block(n, na, nb) + ipol + 3 * jpol] = value;
                            wdyn[block(n, nb, na) + jpol + 3 * ipol] = value.conj();
                        }
                        break;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Whether two eigenvalues of the random matrix belong to one
/// representation.
fn degenerate(a: f64, b: f64) -> bool {
    (a - b).abs() / (a.abs() + b.abs()) < 1.0e-4
}

/// A basis of the irreducible representations of the small group of q
/// contained in the displacements: the eigenvectors u(3*nat,3*nat) of a
/// random Hermitian matrix symmetrized with that group. Modes with equal
/// eigenvalues eigen form one representation. With search_sym the modes
/// are classified and ordered by the number num_rap_mode of their
/// representation, which has the name name_rap_mode. The random sequence
/// starts again. Returns nirr.
pub fn set_irr_new(
    context: &ModeSymmetry<'_>,
    lgamma: bool,
    search_sym: Option<&ModeLabels<'_>>,
    random: &mut RandomNumbers,
    u: &mut [Z],
    npert: &mut [i32],
    eigen: &mut [f64],
    num_rap_mode: &mut [i32],
    name_rap_mode: &mut [FChar<15>],
) -> Result<i32> {
    let nat = context.nat;
    let n = usize::try_from(nat)?;
    let nmodes = 3 * n;
    storage(u.len(), nmodes * nmodes)?;
    for length in [
        npert.len(),
        eigen.len(),
        num_rap_mode.len(),
        name_rap_mode.len(),
    ] {
        storage(length, nmodes)?;
    }
    // arg = randy(0) restarts the sequence and discards its first number.
    random.randy(Some(0));
    let mut wdyn = vec![ZERO; 9 * n * n];
    random_matrix_new(
        context.irt,
        context.nsymq,
        context.minus_q,
        context.irotmq,
        nat,
        &mut wdyn,
        lgamma,
        random,
    )?;
    symdynph_gq_new(&mut wdyn, context)?;
    transform_blocks(n, &mut wdyn, context.group.at, context.group.bg, 1, None)?;
    let mut phi = vec![ZERO; nmodes * nmodes];
    compact_dyn(nat, &mut phi, &wdyn)?;
    cdiagh(nmodes, &phi, nmodes, eigen, u)?;
    // Fix the phase of every mode with its first nonzero component.
    for imode in 0..nmodes {
        let column = &mut u[imode * nmodes..(imode + 1) * nmodes];
        let Some(&first) = column.iter().find(|value| modulus(**value) > 1.0e-9) else {
            return Err(format!("set_irr: one mode is zero ({})", imode + 1).into());
        };
        let fase = complex_quotient(first, Z::from_real(modulus(first)));
        for value in column.iter_mut() {
            let rotated = complex_product(*value, fase.conj());
            *value = Z {
                re: -rotated.re,
                im: -rotated.im,
            };
        }
    }
    if let Some(labels) = search_sym {
        find_mode_sym_new(u, eigen, context, labels, 0, false, false, num_rap_mode)?;
        // Order the modes by representation. Modes that could not be
        // classified have num_rap_mode 0 and come first.
        let mut order: Vec<usize> = (0..nmodes).collect();
        order.sort_by_key(|&imode| num_rap_mode[imode]);
        let eig: Vec<f64> = order.iter().map(|&imode| eigen[imode]).collect();
        let num_rap_aux: Vec<i32> = order.iter().map(|&imode| num_rap_mode[imode]).collect();
        for (column, &imode) in phi.chunks_exact_mut(nmodes).zip(&order) {
            column.copy_from_slice(&u[imode * nmodes..(imode + 1) * nmodes]);
        }
        eigen.copy_from_slice(&eig);
        u.copy_from_slice(&phi);
        num_rap_mode.copy_from_slice(&num_rap_aux);
        // Two almost degenerate modes of different representations stay
        // next to each other, which should not be needed.
        for next in 1..nmodes {
            for jmode in next..nmodes {
                if num_rap_mode[next - 1] != num_rap_mode[jmode]
                    && degenerate(eigen[next - 1], eigen[jmode])
                {
                    eigen.swap(jmode, next);
                    num_rap_mode.swap(jmode, next);
                    for mu in 0..nmodes {
                        u.swap(mu + nmodes * jmode, mu + nmodes * next);
                    }
                }
            }
        }
    }
    npert.fill(0);
    let mut nirr = 1;
    npert[0] = 1;
    for imode in 1..nmodes {
        if degenerate(eigen[imode], eigen[imode - 1]) {
            npert[nirr - 1] += 1;
        } else {
            nirr += 1;
            npert[nirr - 1] = 1;
        }
    }
    if let Some(labels) = search_sym {
        for (name, &num_rap) in name_rap_mode.iter_mut().zip(num_rap_mode.iter()) {
            *name = if num_rap > 0 {
                labels.rap.name_rap[subscript(num_rap, 12)?]
            } else {
                FChar::blank()
            };
        }
    }
    Ok(i32::try_from(nirr)?)
}

/// How the patterns of every representation transform under the small
/// group of q: t(npertx,npertx,48,3*nat) and, for the operation that sends
/// q to -q, tmq(npertx,npertx,3*nat).
pub struct PatternSymmetry {
    pub npertx: usize,
    pub t: Vec<Z>,
    pub tmq: Vec<Z>,
}

impl PatternSymmetry {
    /// Offset of t(jpert,ipert,irot,irr) for zero-based indices.
    pub fn t_index(&self, jpert: usize, ipert: usize, irot: usize, irr: usize) -> usize {
        jpert + self.npertx * (ipert + self.npertx * (irot + 48 * irr))
    }

    /// Offset of tmq(jpert,ipert,irr) for zero-based indices.
    pub fn tmq_index(&self, jpert: usize, ipert: usize, irr: usize) -> usize {
        jpert + self.npertx * (ipert + self.npertx * irr)
    }

    /// upert(lr_npert,lr_npert,nsymq) and, with minus_q,
    /// upert_mq(lr_npert,lr_npert) of the zero-based representation irr.
    pub fn ph_set_upert_phonon(
        &self,
        irr: usize,
        lr_npert: usize,
        nsymq: usize,
        minus_q: bool,
    ) -> Result<(Vec<Z>, Option<Vec<Z>>)> {
        if lr_npert > self.npertx || nsymq > 48 {
            return Err("ph_set_upert_phonon: inconsistent dimensions".into());
        }
        let mut upert = vec![ZERO; lr_npert * lr_npert * nsymq];
        for isym in 0..nsymq {
            for ipert in 0..lr_npert {
                for jpert in 0..lr_npert {
                    upert[jpert + lr_npert * (ipert + lr_npert * isym)] =
                        self.t[self.t_index(jpert, ipert, isym, irr)];
                }
            }
        }
        let upert_mq = minus_q.then(|| {
            let mut upert_mq = vec![ZERO; lr_npert * lr_npert];
            for ipert in 0..lr_npert {
                for jpert in 0..lr_npert {
                    upert_mq[jpert + lr_npert * ipert] =
                        self.tmq[self.tmq_index(jpert, ipert, irr)];
                }
            }
            upert_mq
        });
        Ok((upert, upert_mq))
    }
}

/// upert(3,3,nsymq) and, with minus_q, upert_mq(3,3) of an electric field
/// along the three crystal axes. The field has q=0, where the operation
/// that joins time reversal is the identity.
pub fn ph_set_upert_e(s: &[[[i32; 3]; 3]], minus_q: bool) -> (Vec<Z>, Option<Vec<Z>>) {
    let lr_npert = 3;
    let mut upert = vec![ZERO; lr_npert * lr_npert * s.len()];
    for (isym, s) in s.iter().enumerate() {
        for ipol in 0..3 {
            for jpol in 0..3 {
                upert[jpol + lr_npert * (ipol + lr_npert * isym)] =
                    Z::from_real(f64::from(s[jpol][ipol]));
            }
        }
    }
    let upert_mq = minus_q.then(|| {
        let mut upert_mq = vec![ZERO; lr_npert * lr_npert];
        for ipol in 0..lr_npert {
            upert_mq[ipol + lr_npert * ipol] = Z::from_real(1.0);
        }
        upert_mq
    });
    (upert, upert_mq)
}

/// Rotate the patterns of every representation with each operation of the
/// small group of q and project the result on the patterns.
pub fn set_irr_sym_new(
    context: &ModeSymmetry<'_>,
    u: &[Z],
    npert: &[i32],
    nirr: usize,
    npertx: usize,
) -> Result<PatternSymmetry> {
    let n = usize::try_from(context.nat)?;
    let nmodes = 3 * n;
    let nsymq = usize::try_from(context.nsymq)?;
    storage(u.len(), nmodes * nmodes)?;
    storage(context.irt.len(), n)?;
    storage(context.rtau.len(), n)?;
    if nirr > nmodes || npert.len() < nirr || nsymq > 48 {
        return Err("set_irr_sym_new: inconsistent dimensions".into());
    }
    let (at, bg) = (context.group.at, context.group.bg);
    let mut out = PatternSymmetry {
        npertx,
        t: vec![ZERO; npertx * npertx * 48 * nmodes],
        tmq: vec![ZERO; npertx * npertx * nmodes],
    };
    let nsymtot = if context.minus_q { nsymq + 1 } else { nsymq };
    for isymq in 0..nsymtot {
        let irot = if isymq < nsymq {
            isymq
        } else {
            subscript(context.irotmq, 48)?
        };
        // The last operation is the one that sends q to -q.
        let minus = context.minus_q && isymq == nsymq;
        let time_reversed = context.group.t_rev[irot] == 1;
        let s = &context.group.s[irot];
        let mut imode0 = 0;
        for irr in 0..nirr {
            let np = usize::try_from(npert[irr])?;
            if np > npertx || imode0 + np > nmodes {
                return Err("set_irr_sym_new: inconsistent representations".into());
            }
            for ipert in 0..np {
                let imode = imode0 + ipert;
                let mut wrk_u: Vec<[Z; 3]> = (0..n)
                    .map(|na| std::array::from_fn(|ipol| u[3 * na + ipol + nmodes * imode]))
                    .collect();
                // Transform this pattern to the crystal basis.
                for vector in &mut wrk_u {
                    trnvecc(vector, at, bg, -1);
                }
                // Rotate the pattern with this operation.
                let mut wrk_ru = vec![[ZERO; 3]; n];
                for na in 0..n {
                    let sna = subscript(context.irt[na][irot], n)?;
                    let mut arg = 0.0;
                    for ipol in 0..3 {
                        arg += context.xq[ipol] * context.rtau[na][irot][ipol];
                    }
                    arg *= tpi;
                    let fase = if minus || time_reversed {
                        Z {
                            re: arg.cos(),
                            im: arg.sin(),
                        }
                    } else {
                        Z {
                            re: arg.cos(),
                            im: -arg.sin(),
                        }
                    };
                    for ipol in 0..3 {
                        for jpol in 0..3 {
                            // s(jpol,ipol,irot) * wrk_u(jpol,na) * fase
                            let term = complex_product(
                                real_complex_product(f64::from(s[ipol][jpol]), wrk_u[na][jpol]),
                                fase,
                            );
                            wrk_ru[sna][ipol] = complex_sum(wrk_ru[sna][ipol], term);
                        }
                    }
                }
                // Transform the rotated pattern back.
                for vector in &mut wrk_ru {
                    trnvecc(vector, at, bg, 1);
                }
                // The matrices of the operation on the basis of the patterns.
                for jpert in 0..np {
                    let imode = imode0 + jpert;
                    for na in 0..n {
                        for ipol in 0..3 {
                            let pattern = u[ipol + 3 * na + nmodes * imode];
                            let rotated = wrk_ru[na][ipol];
                            if minus {
                                let k = out.tmq_index(jpert, ipert, irr);
                                out.tmq[k] = complex_sum(
                                    out.tmq[k],
                                    complex_product(pattern, rotated).conj(),
                                );
                            } else {
                                let k = out.t_index(jpert, ipert, irot, irr);
                                let term = if time_reversed {
                                    complex_product(pattern, rotated).conj()
                                } else {
                                    complex_product(pattern.conj(), rotated)
                                };
                                out.t[k] = complex_sum(out.t[k], term);
                            }
                        }
                    }
                }
            }
            imode0 += np;
            if isymq < nsymq {
                // Every operation must act as a unitary matrix.
                for ipert in 0..np {
                    for jpert in 0..np {
                        let mut wrk = ZERO;
                        for kpert in 0..np {
                            wrk = complex_sum(
                                wrk,
                                complex_product(
                                    out.t[out.t_index(ipert, kpert, irot, irr)],
                                    out.t[out.t_index(jpert, kpert, irot, irr)].conj(),
                                ),
                            );
                        }
                        let expected = if jpert == ipert { 1.0 } else { 0.0 };
                        let residual = modulus(Z {
                            re: wrk.re - expected,
                            im: wrk.im,
                        });
                        if residual > 1.0e-6 {
                            return Err(format!(
                                "set_irr_sym_new: wrong representation ({})",
                                100 * (irr + 1) + 10 * (jpert + 1) + ipert + 1
                            )
                            .into());
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The displacement patterns and their grouping into irreducible
/// representations: adapted to the crystal group when it has more than
/// the identity, Cartesian otherwise. search_sym holds what the
/// classification of the modes needs. Returns nirr.
pub fn find_irrep(
    context: &ModeSymmetry<'_>,
    nsym: i32,
    lgamma: bool,
    lgamma_gamma: bool,
    search_sym: Option<&ModeLabels<'_>>,
    random: &mut RandomNumbers,
    u: &mut [Z],
    npert: &mut [i32],
    num_rap_mode: &mut [i32],
    name_rap_mode: &mut [FChar<15>],
) -> Result<i32> {
    if nsym > 1 && !lgamma_gamma {
        let mut w2 = vec![0.0; npert.len()];
        set_irr_new(
            context,
            lgamma,
            search_sym,
            random,
            u,
            npert,
            &mut w2,
            num_rap_mode,
            name_rap_mode,
        )
    } else {
        let mut nirr = 0;
        set_irr_nosym_new(
            u,
            npert,
            &mut nirr,
            context.nat,
            search_sym.is_some(),
            num_rap_mode,
            name_rap_mode,
        )?;
        Ok(nirr)
    }
}

/// The matrices of the small group of q on the patterns of find_irrep.
pub fn find_irrep_sym(
    context: &ModeSymmetry<'_>,
    u: &[Z],
    npert: &[i32],
    nirr: usize,
) -> Result<PatternSymmetry> {
    if npert.len() < nirr {
        return Err("find_irrep_sym: inconsistent representations".into());
    }
    let mut npertx = 0;
    for irr in 0..nirr {
        npertx = npertx.max(usize::try_from(npert[irr])?);
    }
    set_irr_sym_new(context, u, npert, nirr, npertx)
}

#[cfg(test)]
mod tests {
    use super::super::geometry::{Tensor, Translations};
    use super::super::prepare_sym_analysis::prepare_sym_analysis;
    use super::super::symmetry::Symmetry;
    use super::*;
    use crate::blas::ZDOTC;

    const IDENTITY: [[i32; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const INVERSION: [[i32; 3]; 3] = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]];
    const CUBE: Tensor = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    /// Two equal atoms exchanged by the inversion of a simple cubic cell.
    struct Pair {
        s: [[[i32; 3]; 3]; 48],
        invs: Image,
        t_rev: Image,
        irt: Vec<Image>,
        rtau: Vec<Translations>,
    }

    impl Pair {
        fn new() -> Self {
            let mut s = [[[0; 3]; 3]; 48];
            s[0] = IDENTITY;
            s[1] = INVERSION;
            let mut invs = [0; 48];
            invs[..2].copy_from_slice(&[1, 2]);
            let mut irt = vec![[0; 48]; 2];
            irt[0][..2].copy_from_slice(&[1, 2]);
            irt[1][..2].copy_from_slice(&[2, 1]);
            Self {
                s,
                invs,
                t_rev: [0; 48],
                irt,
                rtau: vec![[[0.0; 3]; 48]; 2],
            }
        }
    }

    fn context<'a>(pair: &'a Pair, group: &'a Symmetry<'a>) -> ModeSymmetry<'a> {
        ModeSymmetry {
            group,
            xq: [0.0; 3],
            rtau: &pair.rtau,
            irt: &pair.irt,
            nat: 2,
            nsymq: 2,
            irotmq: 1,
            minus_q: true,
        }
    }

    #[test]
    fn random_matrix_is_hermitian_and_real_at_the_zone_center() {
        let pair = Pair::new();
        let mut random = RandomNumbers::default();
        random.randy(Some(0));
        let mut wdyn = vec![ZERO; 36];
        random_matrix_new(&pair.irt, 2, true, 1, 2, &mut wdyn, true, &mut random).unwrap();
        for na in 0..2 {
            for nb in 0..2 {
                for i in 0..3 {
                    for j in 0..3 {
                        let a = wdyn[block(2, na, nb) + i + 3 * j];
                        let b = wdyn[block(2, nb, na) + j + 3 * i];
                        assert_eq!((a.re, a.im.abs()), (b.re, 0.0));
                    }
                }
            }
        }
        // The inversion maps the first atom to the second one, so the
        // off-diagonal blocks are filled.
        assert!(
            wdyn[block(2, 0, 1)..block(2, 0, 1) + 9]
                .iter()
                .all(|z| z.re != 0.0)
        );
        // Away from the zone center the off-diagonal entries are complex.
        let mut complex = vec![ZERO; 36];
        random_matrix_new(&pair.irt, 2, false, 0, 2, &mut complex, false, &mut random).unwrap();
        assert!(complex[block(2, 0, 1)].im != 0.0);
        assert_eq!(complex[block(2, 0, 0)].im, 0.0);
        assert!(
            random_matrix_new(&pair.irt, 2, true, 0, 2, &mut complex, false, &mut random).is_err()
        );
        assert!(
            random_matrix_new(
                &pair.irt,
                2,
                false,
                0,
                2,
                &mut complex[..35],
                false,
                &mut random
            )
            .is_err()
        );
    }

    /// Positive when the two atoms move together in a mode.
    fn parity(u: &[Z], imode: usize) -> f64 {
        let column = &u[6 * imode..6 * imode + 6];
        (0..3).map(|i| column[i].re * column[3 + i].re).sum()
    }

    #[test]
    fn inversion_splits_two_atoms_into_even_and_odd_patterns() {
        let pair = Pair::new();
        let group = Symmetry {
            at: &CUBE,
            bg: &CUBE,
            nsym: 2,
            s: &pair.s,
            invs: &pair.invs,
            t_rev: &pair.t_rev,
        };
        let context = context(&pair, &group);
        let mut u = vec![ZERO; 36];
        let mut npert = vec![0; 6];
        let mut num = vec![0; 6];
        let mut name = vec![FChar::<15>::default(); 6];
        let mut random = RandomNumbers::default();
        let mut find = |nsym, search_sym: Option<&ModeLabels<'_>>, u: &mut [Z], num: &mut [i32]| {
            find_irrep(
                &context,
                nsym,
                true,
                false,
                search_sym,
                &mut random,
                u,
                &mut npert,
                num,
                &mut name,
            )
            .map(|nirr| (nirr, npert.clone(), name.clone()))
        };
        let (nirr, npert, _) = find(2, None, &mut u, &mut num).unwrap();
        // The group has one-dimensional representations only.
        assert_eq!(nirr, 6);
        assert_eq!(npert, [1; 6]);
        let mut even = 0;
        for imode in 0..6 {
            let column = &u[6 * imode..6 * imode + 6];
            let norm = ZDOTC(6, column, 1, column, 1).unwrap();
            assert!((norm.re - 1.0).abs() < 1.0e-12 && norm.im == 0.0);
            // Inversion sends the displacement d of one atom to -d on the
            // other, so every pattern is odd or even under the exchange.
            let parity = parity(&u, imode);
            assert!((parity.abs() - 0.5).abs() < 1.0e-9, "{parity}");
            even += usize::from(parity > 0.0);
        }
        assert_eq!(even, 3);
        let sym = find_irrep_sym(&context, &u, &npert, 6).unwrap();
        assert_eq!(sym.npertx, 1);
        for irr in 0..6 {
            // Equal displacements change sign under inversion.
            let character = if parity(&u, irr) > 0.0 { -1.0 } else { 1.0 };
            let identity = sym.t[sym.t_index(0, 0, 0, irr)];
            let inversion = sym.t[sym.t_index(0, 0, 1, irr)];
            assert!((identity.re - 1.0).abs() < 1.0e-12 && identity.im.abs() < 1.0e-12);
            assert!((inversion.re - character).abs() < 1.0e-9 && inversion.im.abs() < 1.0e-9);
            let conjugation = sym.tmq[sym.tmq_index(0, 0, irr)];
            assert!((conjugation.re - 1.0).abs() < 1.0e-9 && conjugation.im.abs() < 1.0e-9);
            let (upert, upert_mq) = sym.ph_set_upert_phonon(irr, 1, 2, true).unwrap();
            assert_eq!(upert, [identity, inversion]);
            assert_eq!(upert_mq.unwrap(), [conjugation]);
        }
        assert!(sym.ph_set_upert_phonon(0, 2, 2, false).is_err());
        // The classification puts the three even patterns first.
        let sr = [CUBE, CUBE.map(|column| column.map(|x| -x))];
        let rap = prepare_sym_analysis(2, &sr, &[0; 48], false).unwrap();
        let labels = ModeLabels {
            rap: &rap,
            sr: &sr,
            tau: &[[0.0; 3], [0.5; 3]],
            amass: &[1.0],
            ityp: &[0, 0],
        };
        // The sequence of the first call starts again.
        let before = u.clone();
        let (nirr, _, name) = find(2, Some(&labels), &mut u, &mut num).unwrap();
        for column in u.chunks_exact(6) {
            assert!(before.chunks_exact(6).any(|old| old == column));
        }
        assert_eq!((nirr, &num[..]), (6, &[1, 1, 1, 2, 2, 2][..]));
        for (imode, name) in name.iter().enumerate() {
            let expected = if parity(&u, imode) < 0.0 {
                "A_g"
            } else {
                "A_u"
            };
            assert_eq!(name.to_string(), expected);
        }
        // Without symmetry every Cartesian displacement is its own pattern.
        let (nirr, _, name) = find(1, Some(&labels), &mut u, &mut num).unwrap();
        assert_eq!(nirr, 6);
        assert_eq!((u[0].re, u[7].re, u[1].re), (1.0, 1.0, 0.0));
        assert_eq!((num, name[5].to_string()), (vec![1; 6], "A".to_owned()));
    }

    #[test]
    fn the_field_takes_the_transposed_rotations_of_the_crystal_axes() {
        // s(1,2) = 2 and s(2,3) = 3 of the second operation.
        let mut s = [[[0; 3]; 3]; 2];
        s[1][1][0] = 2;
        s[1][2][1] = 3;
        let (upert, upert_mq) = ph_set_upert_e(&s, true);
        // upert(2,1,2) and upert(3,2,2) are the only elements.
        for (index, value) in upert.iter().enumerate() {
            let expected = match index {
                10 => 2.0,
                14 => 3.0,
                _ => 0.0,
            };
            assert_eq!(*value, Z::from_real(expected), "{index}");
        }
        let identity: Vec<Z> = (0..9)
            .map(|index| Z::from_real(f64::from(u8::from(index % 4 == 0))))
            .collect();
        assert_eq!(upert_mq, Some(identity));
        assert_eq!(ph_set_upert_e(&[], false), (Vec::new(), None));
    }
}
