//! Nonmagnetic, symmorphic simple-cubic branch of PW/src/symm_base.f90.
//! Copyright (C) 2010-2017 Quantum ESPRESSO group. PW/src/multable.f90,
//! Copyright (C) 2001-2010 Quantum ESPRESSO group. PW/src/irreducible_BZ.f90,
//! Copyright (C) 2001-2011 Quantum ESPRESSO group. GPL-2.0-or-later.
//! Rust translation, 2026-12-30.
//!
//! The simple-cubic primitive axes are the Cartesian identity. This
//! branch accepts the complete cubic group on the supplied basis and
//! does not approximate the symmetry of a lower-symmetry structure.

use super::electrons::{CUBIC, Result};
use super::geometry::{cryst_to_cart, eqvect, kpoint_grid};
use super::gk_sort::cartesian_column;
use super::klist::KlistState;
use super::nonlocal::dimension;
use super::symme::Shells;
use crate::cell::dot;
use crate::diagnostics::QeError;
use crate::ph::symmetry::rotate;

pub(super) type Rotation = [[i32; 3]; 3];
type Lattice = [[f64; 3]; 3];
const NROT: usize = 48;

/// The first nsym entries use QE order. Inverse and atom labels are
/// one-based, compatible with the existing phonon symmetry operations.
#[derive(Debug)]
pub struct Symmetry {
    pub nsym: usize,
    pub(super) s: [Rotation; NROT],
    pub(super) irt: Vec<[i32; NROT]>,
    pub(super) invs: [i32; NROT],
    pub(super) shells: Option<Shells>,
}

impl Symmetry {
    /// The fractional translation is zero for all retained operations.
    pub fn cubic(tau: &[[f64; 3]]) -> Result<Self> {
        if tau.is_empty() || tau.iter().flatten().any(|x| !x.is_finite()) {
            return Err("expected finite atomic positions".into());
        }
        let s = set_sym_bl();
        let table = multable(&s)?;
        let invs = inverse_s(&table)?;
        let irt = find_sym(&s, tau)?;
        Ok(Self {
            nsym: s.len(),
            s,
            irt,
            invs,
            shells: None,
        })
    }

    /// Share the integer operation table and site mapping with consumers.
    pub fn rotations(&self) -> &[Rotation] {
        &self.s
    }
    pub fn atom_images(&self) -> &[[i32; 48]] {
        &self.irt
    }
    pub fn inverses(&self) -> &[i32] {
        &self.invs
    }

    /// setup reduces the Bravais grid before irreducible_BZ checks the
    /// crystal equivalents and renormalizes their weights.
    pub fn grid(
        &self,
        mesh: [i32; 3],
        shift: [i32; 3],
        noinv: bool,
        bg: &Lattice,
    ) -> Result<KlistState> {
        Self::automatic(Some(self), mesh, shift, noinv, bg)
    }

    /// With nosym the Bravais orbit contains only the identity, and the
    /// original time-reversal switch remains independently selectable.
    pub(super) fn automatic(
        symmetry: Option<&Self>,
        mesh: [i32; 3],
        shift: [i32; 3],
        noinv: bool,
        bg: &Lattice,
    ) -> Result<KlistState> {
        if mesh.iter().any(|&n| n <= 0) || shift.iter().any(|i| !(0..=1).contains(i)) {
            return Err("invalid automatic mesh".into());
        }
        let [a, b, c] = mesh;
        let [i, j, k] = shift;
        if symmetry.is_some() && (*bg != CUBIC || a != b || a != c || i != j || i != k) {
            return Err(
                "full cubic symmetry needs cubic axes and an invariant mesh and shift".into(),
            );
        }
        let npk = a
            .checked_mul(b)
            .and_then(|n| n.checked_mul(c))
            .ok_or("mesh overflow")?;
        let identity = CUBIC.map(|v| v.map(|x| x as i32));
        let rotations = symmetry.map_or(std::slice::from_ref(&identity), Self::rotations);
        let mut list = kpoint_grid(
            dimension(rotations.len())?,
            !noinv,
            false,
            rotations,
            &[0; NROT],
            bg,
            npk,
            i,
            j,
            k,
            a,
            b,
            c,
            0,
        )?;
        if let Some(sym) = symmetry {
            sym.irreducible_BZ(!noinv, &mut list)?;
        }
        Ok(list)
    }

    pub(super) fn check_grid_sym(&self, nr: [i32; 3]) -> bool {
        nr.iter().all(|&n| n > 0)
            && self
                .s
                .iter()
                .all(|s| (0..3).all(|j| (0..3).all(|i| i == j || (s[j][i] * nr[j]) % nr[i] == 0)))
    }

    #[allow(non_snake_case)]
    fn irreducible_BZ(&self, minus_q: bool, list: &mut KlistState) -> Result<()> {
        let nks = list.nks as usize;
        let wk = list.wk.as_mut().ok_or("missing cubic weights")?;
        let original = wk.defined_prefix_mut(nks)?;
        let wk_sum = original.iter().sum::<f64>();
        let mut wk_new = original.to_vec();
        // On cubic axes the crystal and Cartesian k components agree.
        let mut xk_new = list.xk.clone();
        cryst_to_cart(list.nks, &mut xk_new, &CUBIC, -1)?;
        let points = (1..=list.nks)
            .map(|ik| cartesian_column(&xk_new, ik))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let inverse =
            |ns: usize, x: [f64; 3]| rotate(&self.s[self.invs[ns] as usize - 1], x, false, false);
        let equivalent = |x, y: [f64; 3]| -> Result<bool> {
            Ok(are_k_equivalent(x, y)? || minus_q && are_k_equivalent(x, y.map(|a| -a))?)
        };
        // For this full group every rotated image maps back to an
        // existing representative. Keep all weight additions, even when
        // many operations map a special point to the same image.
        for (jk, &xkg) in points.iter().enumerate() {
            'rotation: for irot in 1..NROT {
                let xks = inverse(irot, xkg);
                for jrot in 0..self.nsym {
                    let xkn = inverse(jrot, xks);
                    for (ik, &point) in points.iter().enumerate() {
                        if equivalent(point, xkn)? {
                            wk_new[ik] += original[jk];
                            continue 'rotation;
                        }
                    }
                }
                return Err("incomplete cubic orbit in irreducible_BZ".into());
            }
        }
        let mut done = vec![false; nks];
        for ik in 0..nks {
            if done[ik] {
                continue;
            }
            done[ik] = true;
            let mut equivalent_with_ik = vec![ik];
            let mut wk_for_ik = wk_new[ik];
            for isym in 0..self.nsym {
                let xkn = inverse(isym, points[ik]);
                for jk in ik + 1..nks {
                    if !done[jk] && equivalent(points[jk], xkn)? {
                        done[jk] = true;
                        if wk_new[jk].abs() >= 2.0e-8 {
                            equivalent_with_ik.push(jk);
                            wk_for_ik += wk_new[jk];
                        }
                    }
                }
            }
            let count = equivalent_with_ik.len();
            if count > 1 {
                for jk in equivalent_with_ik {
                    wk_new[jk] = wk_for_ik / count as f64;
                }
            }
        }
        for w in &mut wk_new {
            *w /= NROT as f64;
        }
        let one = wk_new.iter().sum::<f64>();
        if (one - wk_sum).abs() > 1.0e-10 {
            return Err(QeError {
                routine: "irreducible_BZ",
                message: "weights changed",
                code: 1,
            }
            .into());
        }
        wk.fill(0.);
        for (ik, w) in wk_new.into_iter().enumerate() {
            wk.set_linear(ik, if one > 0. { w / one } else { w })?;
        }
        cryst_to_cart(list.nks, &mut xk_new, &CUBIC, 1)?;
        list.xk = xk_new;
        Ok(())
    }
}

fn are_k_equivalent(k1: [f64; 3], k2: [f64; 3]) -> Result<bool> {
    Ok(eqvect(&k1, &k2, &[0.; 3], 1.0e-5)?)
}

/// Each signed axis encodes one column of the source's DATA s0 table.
/// For at=I the first 24 candidates are integral and the eight hexagonal
/// rotations fail the lattice test. QE stores their transpose as s.
fn set_sym_bl() -> [Rotation; NROT] {
    const S0: [[i32; 3]; 24] = [
        [1, 2, 3],
        [-1, -2, 3],
        [-1, 2, -3],
        [1, -2, -3],
        [2, 1, -3],
        [-2, -1, -3],
        [-2, 1, 3],
        [2, -1, 3],
        [3, -2, 1],
        [-3, -2, -1],
        [-3, 2, 1],
        [3, 2, -1],
        [-1, 3, 2],
        [-1, -3, -2],
        [1, -3, 2],
        [1, 3, -2],
        [3, 1, 2],
        [-3, -1, 2],
        [-3, 1, -2],
        [3, -1, -2],
        [2, 3, 1],
        [-2, -3, 1],
        [-2, 3, -1],
        [2, -3, -1],
    ];
    std::array::from_fn(|irot| {
        let mut s = [[0; 3]; 3];
        let sign = if irot < S0.len() { 1 } else { -1 };
        for (j, axis) in S0[irot % S0.len()].into_iter().enumerate() {
            s[axis.unsigned_abs() as usize - 1][j] = sign * axis.signum();
        }
        s
    })
}

pub(super) fn rotate_index(s: &Rotation, n: [i32; 3]) -> [i32; 3] {
    std::array::from_fn(|i| s[0][i] * n[0] + s[1][i] * n[1] + s[2][i] * n[2])
}

/// table[isym][jsym] is the one-based index of s(jsym) * s(isym).
fn multable(s: &[Rotation; NROT]) -> Result<[[i32; NROT]; NROT]> {
    let mut table = [[0; NROT]; NROT];
    for (isym, a) in s.iter().enumerate() {
        for (jsym, b) in s.iter().enumerate() {
            let ss = a.map(|col| rotate_index(b, col));
            let mut matches = s.iter().enumerate().filter(|(_, op)| **op == ss);
            let (index, _) = matches.next().ok_or(QeError {
                routine: "multable",
                message: " Not a group",
                code: 2,
            })?;
            if matches.next().is_some() {
                return Err(QeError {
                    routine: "multable",
                    message: "Not a group",
                    code: 1,
                }
                .into());
            }
            table[isym][jsym] = dimension(index + 1)?;
        }
    }
    Ok(table)
}

fn inverse_s(table: &[[i32; NROT]; NROT]) -> Result<[i32; NROT]> {
    let mut invs = [0; NROT];
    for (isym, row) in table.iter().enumerate() {
        let j = row.iter().position(|&entry| entry == 1).ok_or(QeError {
            routine: "inverse_s",
            message: " Not a group",
            code: 1,
        })?;
        invs[isym] = dimension(j + 1)?;
    }
    Ok(invs)
}

fn checksym(rau: [f64; 3], xau: &[[f64; 3]], accep: f64) -> Result<i32> {
    for (nb, x) in xau.iter().enumerate() {
        if eqvect(&rau, x, &[0.; 3], accep)? {
            return Ok(dimension(nb + 1)?);
        }
    }
    Err("fractional translations or a lower point group are required".into())
}

fn sgam_at(s: &[Rotation; NROT], tau: &[[f64; 3]], accep: f64) -> Result<Vec<[i32; NROT]>> {
    let mut irt = vec![[0; NROT]; tau.len()];
    for (irot, rotation) in s.iter().enumerate() {
        for (na, &xau) in tau.iter().enumerate() {
            let rau = rotation.map(|column| dot(column.map(f64::from), xau));
            irt[na][irot] = checksym(rau, tau, accep)?;
        }
    }
    Ok(irt)
}

fn find_sym(s: &[Rotation; NROT], tau: &[[f64; 3]]) -> Result<Vec<[i32; NROT]>> {
    let irt = sgam_at(s, tau, 1.0e-5)?;
    for isym in 0..s.len() {
        let mut seen = vec![false; tau.len()];
        for image in &irt {
            let site = image[isym] as usize - 1;
            if seen[site] {
                return Err("ambiguous cubic atom mapping".into());
            }
            seen[site] = true;
        }
    }
    Ok(irt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_centered_basis_preserves_all_cubic_rotations_and_reduces_k_points() {
        let group = Symmetry::cubic(&[[0.; 3], [0.5; 3]]).unwrap();
        assert_eq!(group.nsym, 48);
        for i in 0..48 {
            assert_eq!(group.irt[1][i], 2);
            assert_eq!(group.invs[group.invs[i] as usize - 1], (i + 1) as i32);
        }
        let mut vectors = [[1., 2., 3.], [-3., 4., 3.]];
        group.symvector(&mut vectors).unwrap();
        assert_eq!(vectors, [[0.; 3]; 2]);
        let list = group.grid([4; 3], [1; 3], false, &CUBIC).unwrap();
        assert_eq!(list.nks, 4);
        assert_eq!(&list.wk.unwrap().data()[..4], &[0.125, 0.375, 0.375, 0.125]);
    }

    #[test]
    fn rotated_atoms_and_incompatible_grids_are_distinguished() {
        let group =
            Symmetry::cubic(&[[0.; 3], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]]).unwrap();
        assert_eq!(group.irt[1][4], 3);
        assert!(group.grid([4, 6, 4], [1; 3], false, &CUBIC).is_err());
        assert!(group.grid([4; 3], [0, 1, 1], false, &CUBIC).is_err());
        assert!(!group.check_grid_sym([8, 8, 16]));
        assert!(Symmetry::cubic(&[[0.; 3], [0.25; 3]]).is_err());
    }
}
