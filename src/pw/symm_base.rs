//! Nonmagnetic crystal symmetry branch of PW/src/symm_base.f90.
//! Copyright (C) 2010-2017 Quantum ESPRESSO group. PW/src/multable.f90,
//! Copyright (C) 2001-2010 Quantum ESPRESSO group. PW/src/irreducible_BZ.f90,
//! Copyright (C) 2001-2011 Quantum ESPRESSO group. GPL-2.0-or-later.
//! Rust translation, 2026-12-30.
//!
//! Symmetry and lattice matrices store Fortran columns in the outer index.
//! Includes scalar site matching, fractional translations and reduction
//! of the Bravais mesh under the subgroup preserving the atomic basis.

use super::electrons::{CUBIC, Result};
use super::geometry::{cryst_to_cart, eqvect, kpoint_grid};
use super::gk_sort::cartesian_column;
use super::klist::KlistState;
use super::nonlocal::dimension;
use super::symme::Shells;
use crate::cell::{dot, matmul, transpose};
use crate::diagnostics::QeError;
use crate::fortran::FArray;
use crate::ph::symmetry::rotate;

pub(super) type Rotation = [[i32; 3]; 3];
type Lattice = [[f64; 3]; 3];
const NROT: usize = 48;
const EPS2: f64 = 1.0e-5;

/// The first nsym entries use QE order. Inverse and atom labels are
/// one-based, compatible with the existing phonon symmetry operations.
#[derive(Debug)]
pub struct Symmetry {
    pub nsym: usize,
    pub(super) at: Lattice,
    pub(super) bg: Lattice,
    bravais: Vec<Rotation>,
    pub(super) ft: [[f64; 3]; NROT],
    pub(super) fft_fact: [i32; 3],
    pub(super) s: [Rotation; NROT],
    pub(super) irt: Vec<[i32; NROT]>,
    pub(super) invs: [i32; NROT],
    pub(super) shells: Option<Shells>,
}

impl Symmetry {
    /// The original diagnostic requests all 48 symmorphic operations.
    pub fn cubic(tau: &[[f64; 3]]) -> Result<Self> {
        let group = Self::crystal(CUBIC, CUBIC, tau, &vec![0; tau.len()], true)?;
        if group.nsym != NROT {
            return Err("expected full cubic symmetry".into());
        }
        Ok(group)
    }

    pub fn crystal(
        at: Lattice,
        bg: Lattice,
        tau: &[[f64; 3]],
        ityp: &[usize],
        nofrac: bool,
    ) -> Result<Self> {
        if tau.len() != ityp.len()
            || tau.is_empty()
            || tau.iter().flatten().any(|x| !x.is_finite())
            || at.iter().chain(&bg).flatten().any(|x| !x.is_finite())
        {
            return Err("invalid symmetry input".into());
        }
        let bravais = set_sym_bl(&at)?;
        let mut s = [[[0; 3]; 3]; NROT];
        s[..bravais.len()].copy_from_slice(&bravais);
        let mut group = Self {
            at,
            bg,
            nsym: 0,
            s,
            bravais,
            ft: [[0.; 3]; NROT],
            irt: vec![[0; NROT]; tau.len()],
            invs: [0; NROT],
            shells: None,
            fft_fact: [1; 3],
        };
        group.find_sym(tau, ityp, nofrac)?;
        Ok(group)
    }

    /// Share the integer operation table and site mapping with consumers.
    pub fn rotations(&self) -> &[Rotation] {
        &self.s[..self.nsym]
    }
    pub fn atom_images(&self) -> &[[i32; 48]] {
        &self.irt
    }
    pub fn inverses(&self) -> &[i32] {
        &self.invs[..self.nsym]
    }
    /// Fractional translations of the retained operations in crystal axes.
    pub fn translations(&self) -> &[[f64; 3]] {
        &self.ft[..self.nsym]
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
        if symmetry.is_some_and(|sym| sym.bg != *bg) {
            return Err("inconsistent reciprocal lattice".into());
        }
        if symmetry.is_some_and(|sym| sym.nsym == NROT && sym.at == CUBIC)
            && (a != b || a != c || i != j || i != k)
        {
            return Err(
                "full cubic symmetry needs cubic axes and an invariant mesh and shift".into(),
            );
        }
        let nkr = a
            .checked_mul(b)
            .and_then(|n| n.checked_mul(c))
            .ok_or("mesh overflow")?;
        let identity = CUBIC.map(|v| v.map(|x| x as i32));
        let rotations = symmetry.map_or(std::slice::from_ref(&identity), |sym| {
            sym.bravais.as_slice()
        });
        // A large full mesh is allowed if the reduced list fits in npk.
        // Reject impossible grids before allocating the unreduced arrays.
        let nrot = dimension(rotations.len())?;
        let npk = super::parameters::npk;
        if nkr > npk * nrot * if noinv { 1 } else { 2 } {
            return Err("too many k points".into());
        }
        let mut list = kpoint_grid(
            nrot,
            !noinv,
            false,
            rotations,
            &[0; NROT],
            bg,
            npk.min(nkr),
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

    pub(crate) fn check_grid_sym(&self, nr: [i32; 3]) -> bool {
        nr.iter().all(|&n| n > 0)
            && self
                .rotations()
                .iter()
                .all(|s| (0..3).all(|j| (0..3).all(|i| i == j || (s[j][i] * nr[j]) % nr[i] == 0)))
    }

    #[allow(non_snake_case)]
    fn irreducible_BZ(&self, minus_q: bool, list: &mut KlistState) -> Result<()> {
        let nks0 = list.nks as usize;
        let nrot = self.bravais.len();
        let wk = list.wk.as_mut().ok_or("missing k weights")?;
        let original = wk.defined_prefix_mut(nks0)?;
        let wk_sum = original.iter().sum::<f64>();
        let mut wk_new = original.to_vec();
        let mut xk_new = list.xk.clone();
        cryst_to_cart(list.nks, &mut xk_new, &self.at, -1)?;
        let mut points = (1..=list.nks)
            .map(|ik| cartesian_column(&xk_new, ik))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let inverse =
            |ns: usize, x: [f64; 3]| rotate(&self.s[self.invs[ns] as usize - 1], x, false, false);
        let equivalent = |x, y: [f64; 3]| -> Result<bool> {
            Ok(are_k_equivalent(x, y)? || minus_q && are_k_equivalent(x, y.map(|a| -a))?)
        };
        // Only the initial representatives generate images. A Bravais
        // rotation may leave the crystal subgroup and require a new point.
        for jk in 0..nks0 {
            let xkg = points[jk];
            'rotation: for irot in 1..nrot {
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
                if points.len() >= super::parameters::npk as usize {
                    return Err("irreducible_BZ: too many k points (step 2)".into());
                }
                points.push(xks);
                wk_new.push(original[jk]);
            }
        }
        let nks = points.len();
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
            *w /= nrot as f64;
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
        if one > 0. {
            for w in &mut wk_new {
                *w /= one;
            }
        }
        list.nks = dimension(nks)?;
        list.nkstot = Some(list.nks);
        *wk = FArray::from_vec([nks], [1], wk_new)?;
        let mut xk = FArray::from_vec([3, nks], [1, 1], points.concat())?;
        cryst_to_cart(list.nks, &mut xk, &self.bg, 1)?;
        list.xk = xk;
        Ok(())
    }
}

fn are_k_equivalent(k1: [f64; 3], k2: [f64; 3]) -> Result<bool> {
    Ok(eqvect(&k1, &k2, &[0.; 3], 1.0e-5)?)
}

/// Each signed axis encodes one column of the source's DATA s0 table.
/// Test the first 24 Cartesian rotations and eight hexagonal rotations.
/// The no-determinant real inverse uses the same DGETRF and DGETRI
/// sequence as the existing upflib invmat implementation.
#[allow(clippy::excessive_precision, reason = "Retain the QE sin3 constant")]
fn set_sym_bl(at: &Lattice) -> Result<Vec<Rotation>> {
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
    let at_t = transpose(*at);
    let rot = matmul(at_t, *at);
    let overlap = super::geometry::inverse3(rot)?;
    let mut s0 = [[[0.; 3]; 3]; 32];
    for (columns, code) in s0.iter_mut().zip(S0) {
        for (column, axis) in columns.iter_mut().zip(code) {
            column[axis.unsigned_abs() as usize - 1] = f64::from(axis.signum());
        }
    }
    let sin3 = 0.866025403784438597;
    for (i, columns) in s0[24..].iter_mut().enumerate() {
        let cosine = if i & 2 == 0 { 0.5 } else { -0.5 };
        let z = if i < 4 { 1. } else { -1. };
        let sine = if i % 2 == 0 { sin3 * z } else { -sin3 * z };
        *columns = [[cosine, sine, 0.], [-sine * z, cosine * z, 0.], [0., 0., z]];
    }
    let mut rotations = Vec::new();
    'rotation: for op in &s0 {
        let rot = matmul(at_t, matmul(*op, *at));
        let mut s = [[0; 3]; 3];
        for jpol in 0..3 {
            for kpol in 0..3 {
                let value = dot(overlap.map(|col| col[jpol]), rot[kpol]);
                let v = super::nint(value)?;
                if (f64::from(v) - value).abs() > 1.0e-6 {
                    continue 'rotation;
                }
                if v.unsigned_abs() > 1 << 14 {
                    return Err("invalid lattice rotation".into());
                }
                s[jpol][kpol] = v;
            }
        }
        rotations.push(s);
    }
    if !matches!(rotations.len(), 1 | 2 | 4 | 6 | 8 | 12 | 24) {
        return Err("inconsistent Bravais symmetry order".into());
    }
    for irot in 0..rotations.len() {
        let op = rotations[irot];
        rotations.push(op.map(|r| r.map(|x| -x)));
    }
    multable(&rotations)?;
    Ok(rotations)
}

pub(super) fn rotate_index(s: &Rotation, n: [i32; 3]) -> [i32; 3] {
    std::array::from_fn(|i| s[0][i] * n[0] + s[1][i] * n[1] + s[2][i] * n[2])
}

/// The rotations s in crystal axes as rotations sr in Cartesian axes.
pub(crate) fn s_axis_to_cart(s: &[Rotation], at: &Lattice, bg: &Lattice) -> Vec<Lattice> {
    s.iter()
        .map(|s| {
            let sb = matmul(*bg, s.map(|col| col.map(f64::from)));
            matmul(*at, transpose(sb))
        })
        .collect()
}

/// table[isym][jsym] is the one-based index of s(jsym) * s(isym).
fn multable(s: &[Rotation]) -> Result<[[i32; NROT]; NROT]> {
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

fn inverse_s(table: &[[i32; NROT]; NROT], nrot: usize) -> Result<[i32; NROT]> {
    let mut invs = [0; NROT];
    for (isym, row) in table[..nrot].iter().enumerate() {
        let j = row.iter().position(|&entry| entry == 1).ok_or(QeError {
            routine: "inverse_s",
            message: " Not a group",
            code: 1,
        })?;
        invs[isym] = dimension(j + 1)?;
    }
    Ok(invs)
}

fn mcm(i: i32, j: i32) -> i32 {
    if i < 0 || j < 0 {
        return -1;
    }
    let n1 = i.min(j);
    let n2 = i.max(j);
    for k in 1..=n1 {
        let value = k * n2;
        if value % n1 == 0 {
            return value;
        }
    }
    n2
}

/// Return one-based atom images. A failed candidate does not change irt.
fn checksym(
    ityp: &[usize],
    xau: &[[f64; 3]],
    rau: &[[f64; 3]],
    ft_: &[f64; 3],
    accep: f64,
) -> Result<Option<Vec<i32>>> {
    let mut images = Vec::with_capacity(xau.len());
    let mut seen = vec![false; xau.len()];
    for (na, r) in rau.iter().enumerate() {
        let mut image = None;
        for (nb, x) in xau.iter().enumerate() {
            if ityp[na] == ityp[nb] && eqvect(r, x, ft_, accep)? {
                if seen[nb] {
                    return Ok(None);
                }
                seen[nb] = true;
                image = Some(dimension(nb + 1)?);
                break;
            }
        }
        let Some(nb) = image else {
            return Ok(None);
        };
        images.push(nb);
    }
    Ok(Some(images))
}

fn translation(a: [f64; 3], b: [f64; 3]) -> Result<[f64; 3]> {
    let mut ft = [0.; 3];
    for i in 0..3 {
        ft[i] = super::geometry::residual(a[i] - b[i])?;
    }
    Ok(ft)
}

fn denominators(ft: &[f64; 3]) -> Option<[i32; 3]> {
    let mut nfrac = [0; 3];
    for (i, &x) in ft.iter().enumerate() {
        if x.abs() > EPS2 {
            let inverse = 1. / x;
            nfrac[i] = (1. / x.abs()).round() as i32;
            if (inverse - inverse.round()).abs() > EPS2 || !matches!(nfrac[i], 2 | 3 | 4 | 6) {
                return None;
            }
        }
    }
    Some(nfrac)
}

impl Symmetry {
    fn crystal_positions(&self, tau: &[[f64; 3]]) -> Vec<[f64; 3]> {
        tau.iter()
            .map(|&x| self.bg.map(|axis| dot(axis, x)))
            .collect()
    }

    fn rotate_sites(rotation: &Rotation, xau: &[[f64; 3]]) -> Vec<[f64; 3]> {
        xau.iter()
            .map(|&x| rotation.map(|col| dot(col.map(f64::from), x)))
            .collect()
    }

    /// Keep the original crystal group during fixed-cell ionic motion.
    pub(super) fn checkallsym(&self, tau: &[[f64; 3]], ityp: &[usize]) -> Result<()> {
        let xau = self.crystal_positions(tau);
        for (isym, rotation) in self.rotations().iter().enumerate() {
            let sy = matmul(self.bg, rotation.map(|col| col.map(f64::from)));
            let sx = matmul(sy, transpose(self.at));
            for (i, &v) in sx.iter().enumerate() {
                for (j, &w) in sx.iter().enumerate() {
                    let expected = if i == j { 1. } else { 0. };
                    if (dot(v, w) - expected).abs() > 1.0e-6 {
                        return Err("checkallsym: nonorthogonal operation".into());
                    }
                }
            }
            let rau = Self::rotate_sites(rotation, &xau);
            if checksym(ityp, &xau, &rau, &self.ft[isym], EPS2)?.is_none() {
                return Err("checkallsym: initial crystal symmetry lost".into());
            }
        }
        Ok(())
    }

    fn sgam_at(
        &mut self,
        xau: &[[f64; 3]],
        ityp: &[usize],
        nofrac: bool,
        accep: f64,
    ) -> Result<[bool; NROT]> {
        let mut sym = [false; NROT];
        let mut fractional_translations = !nofrac;
        if fractional_translations {
            for na in 1..ityp.len() {
                if ityp[na] == ityp[0]
                    && checksym(ityp, xau, xau, &translation(xau[na], xau[0])?, accep)?.is_some()
                {
                    fractional_translations = false;
                    break;
                }
            }
        }
        self.fft_fact = [1; 3];
        for (irot, rotation) in self.s[..self.bravais.len()].iter().enumerate() {
            let rau = Self::rotate_sites(rotation, xau);
            self.ft[irot] = [0.; 3];
            let mut image = checksym(ityp, xau, &rau, &self.ft[irot], accep)?;
            if image.is_none() && fractional_translations {
                for na in 0..ityp.len() {
                    if ityp[na] != ityp[0] {
                        continue;
                    }
                    let ft_ = translation(rau[na], xau[0])?;
                    let Some(nfrac) = denominators(&ft_) else {
                        continue;
                    };
                    image = checksym(ityp, xau, &rau, &ft_, accep)?;
                    if image.is_some() {
                        self.ft[irot] = ft_;
                        for (factor, n) in self.fft_fact.iter_mut().zip(nfrac) {
                            *factor = mcm(*factor, n);
                        }
                        break;
                    }
                }
            }
            if let Some(image) = image {
                sym[irot] = true;
                for (row, site) in self.irt.iter_mut().zip(image) {
                    row[irot] = site;
                }
            }
        }
        Ok(sym)
    }

    /// Move surviving operations to the front in the same order as QE.
    fn copy_sym(&mut self, sym: &[bool; NROT]) -> usize {
        let mut jrot = 0;
        for (irot, &use_sym) in sym[..self.bravais.len()].iter().enumerate() {
            if use_sym {
                self.s.swap(jrot, irot);
                self.ft.swap(jrot, irot);
                for images in &mut self.irt {
                    images.swap(jrot, irot);
                }
                jrot += 1;
            }
        }
        jrot
    }

    fn is_group(&self, table: &[[i32; NROT]; NROT]) -> Result<bool> {
        if self.nsym == 0 {
            return Ok(false);
        }
        for isym in 0..self.nsym {
            for jsym in 0..self.nsym {
                let ksym = table[jsym][isym] as usize - 1;
                if ksym >= self.nsym {
                    return Ok(false);
                }
                let st = std::array::from_fn(|i| {
                    self.ft[jsym][i] + dot(self.s[jsym][i].map(f64::from), self.ft[isym])
                });
                if !eqvect(&self.ft[ksym], &st, &[0.; 3], EPS2)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn find_sym(&mut self, tau: &[[f64; 3]], ityp: &[usize], nofrac: bool) -> Result<()> {
        let xau = self.crystal_positions(tau);
        let mut accep = EPS2;
        for _ in 1..=3 {
            let sym = self.sgam_at(&xau, ityp, nofrac, accep)?;
            self.nsym = self.copy_sym(&sym);
            let table = multable(&self.s[..self.bravais.len()])?;
            if self.is_group(&table)? {
                self.invs = inverse_s(&table, self.bravais.len())?;
                return Ok(());
            }
            accep *= 0.5;
        }
        Err("crystal operations do not form a group".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pw::divide_class::compare_mat;

    #[test]
    fn point_groups_and_fractional_images_follow_the_atomic_basis() -> Result<()> {
        let at = [[-0.5, 0., 0.5], [0., 0.5, 0.5], [-0.5, 0.5, 0.]];
        let bg = crate::lattice::recips(at[0], at[1], at[2]);
        let tau = [[0.; 3], [0.25; 3]];
        let diamond = Symmetry::crystal(at, bg, &tau, &[0, 0], false)?;
        assert_eq!(diamond.nsym, 48);
        assert_eq!(diamond.fft_fact, [4; 3]);
        assert_eq!(diamond.ft.iter().filter(|x| **x != [0.; 3]).count(), 24);
        let two = Symmetry::crystal(at, bg, &tau, &[0, 1], false)?;
        assert_eq!(two.nsym, 24);
        assert_eq!(two.fft_fact, [1; 3]);
        assert_eq!(
            two.rotations(),
            Symmetry::crystal(at, bg, &tau, &[0, 0], true)?.rotations()
        );
        let mut tensor = [[1., 0.1, 0.2], [0.1, 4., 0.3], [0.2, 0.3, 7.]];
        diamond.symmatrix(&mut tensor, &at, &bg)?;
        for (i, row) in tensor.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                let target = if i == j { 4. } else { 0. };
                assert!((v - target).abs() < 1.0e-13);
            }
        }
        Ok(())
    }

    #[test]
    fn hexagonal_rotations_are_orthogonal_and_the_mesh_keeps_crystal_weights() -> Result<()> {
        let at = [[1., 0., 0.], [-0.5, 3.0f64.sqrt() / 2., 0.], [0., 0., 1.7]];
        let bg = crate::lattice::recips(at[0], at[1], at[2]);
        let group = Symmetry::crystal(at, bg, &[[0.; 3]], &[0], false)?;
        assert_eq!(group.nsym, 24);
        // The rotation of a(m) is the sum of s(m,k) a(k).
        let sr = s_axis_to_cart(group.rotations(), &at, &bg);
        for (s, sr) in group.rotations().iter().zip(sr) {
            let image = matmul(at, transpose(s.map(|col| col.map(f64::from))));
            assert!(compare_mat(&matmul(sr, at), &image));
            assert!(compare_mat(&matmul(transpose(sr), sr), &CUBIC));
        }
        let mesh = group.grid([3, 3, 2], [0, 0, 1], false, &bg)?;
        assert!(mesh.nks < 18 && mesh.nks > 1);
        assert!((mesh.wk.unwrap().as_defined_slice()?.iter().sum::<f64>() - 1.).abs() < 1.0e-14);
        Ok(())
    }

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
