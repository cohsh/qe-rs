//! QE 7.6 PHonon/PH/matdyn.f90, Copyright (C) 2001-2012 Quantum ESPRESSO
//! group, and PW/src/wsweight.f90, Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Matrices on pairs of atoms at any q point from their Fourier components
//! on a grid of cells, for the original cell or a supercell. The names with
//! the suffix _blk refer to the original cell. The vectors and the weights
//! that depend only on the two cells are computed once, not at every q.

use super::dynamics::ForceConstants;
use super::geometry::{Cartesian, Tensor, block, difference};
use super::io_dyn_mat::DynMatHeader;
use super::readfc::InteratomicForces;
use super::rgd_blk::rgd_blk;
use super::symmetry::cartesian;
use crate::cell::{dot, transpose, ws::symmetric};
use crate::constants::tpi;
use crate::diagnostics::QeError;
use crate::fortran::format::Format;
use crate::fortran::formatted_write::{formatted, list_integer, list_number, write_formatted};
use crate::fortran::list_read::ListValue;
use crate::fortran::stream::{Result, vector_and_integer};
use crate::fortran::{ArrayError, Complex64 as Z, integer_conversion};
use crate::lattice::recips;
use crate::precision::{
    complex_product, complex_quotient, complex_real_product, complex_sum, square,
};
use crate::pw::geometry::{eqvect, residual};
use crate::upf::read_ps::filename_path;
use std::fs::File;
use std::io::{BufRead, BufWriter, Write};

fn failure(routine: &'static str, message: &'static str, index: usize) -> QeError {
    QeError {
        routine,
        message,
        code: index as i32,
    }
}

/// The components of a vector along the axes with the reciprocal vectors bg.
fn crystal(bg: &Tensor, vector: Cartesian) -> Cartesian {
    bg.map(|bg| dot(bg, vector))
}

/// The (super)cell of the calculation, which consists of nsc original
/// cells. Lengths are in units of alat.
pub struct Supercell {
    pub at: Tensor,
    pub bg: Tensor,
    /// The volume in bohr^3.
    pub omega: f64,
    pub nsc: usize,
    pub tau: Vec<Cartesian>,
    /// The species of each atom, counted from zero.
    pub ityp: Vec<usize>,
    /// The corresponding atom of the original cell, counted from one.
    pub itau_blk: Vec<i32>,
}

impl Supercell {
    /// The cell with the lattice vectors at, still without atoms.
    pub fn new(at: Tensor, header: &DynMatHeader, output: &mut impl Write) -> Result<Self> {
        let omega = check_at(&at, &header.bg, header.celldm[0], output)?;
        let ratio = omega / header.omega;
        let nsc = integer_conversion(ratio, true).ok_or(ArrayError::SizeOverflow)?;
        if (ratio - f64::from(nsc)).abs() > 1.0e-6 {
            return Err(failure("matdyn", "volume ratio not integer", 1).into());
        }
        let [a1, a2, a3] = at;
        Ok(Self {
            at,
            bg: recips(a1, a2, a3),
            omega,
            nsc: usize::try_from(nsc)?,
            tau: Vec::new(),
            ityp: Vec::new(),
            itau_blk: Vec::new(),
        })
    }

    fn push(&mut self, tau: Cartesian, ityp: usize, na_blk: usize) {
        self.tau.push(tau);
        self.ityp.push(ityp);
        self.itau_blk.push(na_blk as i32 + 1);
    }

    /// Generate the atoms from those of the original cells inside.
    pub fn set_tau(&mut self, header: &DynMatHeader) -> Result<()> {
        let small = 1.0e-8;
        let nat = header.nat * self.nsc;
        for cell in symmetric([8; 3]) {
            let r = crystal(&self.bg, cartesian(&header.at, cell.map(f64::from)));
            if !r.iter().all(|&r| r > -small && r < 1.0 - small) {
                continue;
            }
            let r = cartesian(&self.at, r);
            for (na_blk, (tau_blk, &ityp)) in header.tau.iter().zip(&header.ityp).enumerate() {
                if self.tau.len() == nat {
                    return Err(failure("set_tau", "too many atoms", nat + 1).into());
                }
                self.push(std::array::from_fn(|i| tau_blk[i] + r[i]), ityp, na_blk);
            }
        }
        if self.tau.len() != nat {
            let message = "too few atoms: increase NNs";
            return Err(failure("set_tau", message, self.tau.len()).into());
        }
        Ok(())
    }

    /// Read the positions and the species of the atoms. Every position has
    /// to be that of an atom of the original crystal.
    pub fn read_tau(
        &mut self,
        ntyp: usize,
        header: &DynMatHeader,
        input: &mut impl BufRead,
    ) -> Result<()> {
        for na in 1..=header.nat * self.nsc {
            let (tau, ityp) = vector_and_integer(input)?;
            let ityp = usize::try_from(ityp).unwrap_or(0);
            if !(1..=ntyp).contains(&ityp) {
                return Err(failure("read_tau", " wrong atomic type", na).into());
            }
            let mut found = None;
            for (na_blk, &tau_blk) in header.tau.iter().enumerate() {
                let r = crystal(&header.bg, difference(tau, tau_blk));
                if eqvect(&r, &[0.0; 3], &[0.0; 3], 1.0e-6)? {
                    found = Some(na_blk);
                    break;
                }
            }
            let na_blk = found.ok_or(failure("read_tau", " wrong atomic position ", na))?;
            self.push(tau, ityp - 1, na_blk);
        }
        Ok(())
    }

    /// Write the positions and the species to a new file.
    pub fn write_tau(&self, fltau: &str) -> Result<()> {
        let mut file = BufWriter::new(File::create_new(filename_path(fltau.as_bytes())?)?);
        let format = Format::parse(b"(3(f12.6),i3)")?;
        for (tau, &ityp) in self.tau.iter().zip(&self.ityp) {
            let mut atom = tau.map(|tau| ListValue::Real(Some(tau))).to_vec();
            atom.push(ListValue::Integer(Some(ityp as i32 + 1)));
            file.write_all(&write_formatted(&format, &atom)?)?;
        }
        Ok(file.flush()?)
    }
}

/// Check that the vectors at are combinations of the original lattice
/// vectors and return the volume of their cell.
fn check_at(at: &Tensor, bg_blk: &Tensor, alat: f64, output: &mut impl Write) -> Result<f64> {
    let small = 1.0e-6;
    let work = at.map(|at| crystal(bg_blk, at));
    for &x in work.as_flattened() {
        if residual(x)?.abs() > small {
            output.write_all(formatted("(3f9.4)", &[], work.as_flattened()).as_bytes())?;
            return Err(failure("check_at", "at not multiple of at_blk", 1).into());
        }
    }
    let at = |i: usize, j: usize| at[j - 1][i - 1];
    let determinant = at(1, 1) * (at(2, 2) * at(3, 3) - at(3, 2) * at(2, 3))
        - at(1, 2) * (at(2, 1) * at(3, 3) - at(2, 3) * at(3, 1))
        + at(1, 3) * (at(2, 1) * at(3, 2) - at(2, 2) * at(3, 1));
    Ok(alat * alat * alat * determinant.abs())
}

/// The nsc reciprocal vectors of the supercell that differ by more than a
/// reciprocal vector of the original cell. The shortest one stands for all
/// equivalent vectors.
fn q_gen(nsc: usize, at_blk: &Tensor, bg_blk: &Tensor, bg: &Tensor) -> Result<Vec<Cartesian>> {
    let eps = 1.0e-7;
    let mut classes: Vec<(f64, Cartesian)> = Vec::new();
    'vector: for steps in symmetric([4; 3]) {
        let qwork = cartesian(bg, steps.map(f64::from));
        let qnorm = square(qwork[0]) + square(qwork[1]) + square(qwork[2]);
        let qbd = crystal(at_blk, qwork);
        for (shortest, found) in &mut classes {
            if eqvect(found, &qbd, &[0.0; 3], eps)? {
                if *shortest > qnorm {
                    (*shortest, *found) = (qnorm, qbd);
                }
                continue 'vector;
            }
        }
        classes.push((qnorm, qbd));
    }
    if classes.len() != nsc {
        let message = " probably nr1,nr2,nr3 too small ";
        return Err(failure("q_gen", message, classes.len()).into());
    }
    let qbid = classes.into_iter().map(|(_, qbd)| cartesian(bg_blk, qbd));
    Ok(qbid.collect())
}

/// The vectors of the lattice atw with at most two steps along each axis,
/// each after half of its squared length. The limit nrwsx = 200 of the
/// original exceeds their number, 124.
fn wsinit(atw: &Tensor) -> Vec<(f64, Cartesian)> {
    let eps = 1.0e-6;
    symmetric([2; 3])
        .map(|steps| cartesian(atw, steps.map(f64::from)))
        .map(|rws| (0.5 * dot(rws, rws), rws))
        .filter(|&(half, _)| half > eps)
        .collect()
}

/// The weight of a point is one inside the Wigner-Seitz cell of the lattice
/// and zero outside. On the border it is 1/N, where N equivalent points are
/// on the border as well.
fn wsweight(r: Cartesian, rws: &[(f64, Cartesian)]) -> f64 {
    let eps = 1.0e-6;
    let mut nreq = 1;
    for &(half, rws) in rws {
        let rrt = dot(r, rws);
        let ck = rrt - half;
        if ck > rrt * eps {
            return 0.0;
        }
        if ck.abs() < rrt * eps {
            nreq += 1;
        }
    }
    1.0 / f64::from(nreq)
}

/// A cell inside the Wigner-Seitz cell of the grid around a pair of atoms.
struct Image {
    r: Cartesian,
    /// The position of the equivalent cell in the grid.
    cell: usize,
    weight: f64,
}

/// The images for each pair of atoms, the second atom running fastest.
/// With fd the pair is reversed.
fn images(
    constants: &InteratomicForces,
    fd: bool,
    output: &mut impl Write,
) -> Result<Vec<Vec<Image>>> {
    let InteratomicForces { header, nr, .. } = constants;
    let atws: Tensor = std::array::from_fn(|i| header.at[i].map(|at| at * f64::from(nr[i])));
    let rws = wsinit(&atws);
    let cells = f64::from(nr[0]) * f64::from(nr[1]) * f64::from(nr[2]);
    let mut pairs = Vec::with_capacity(header.nat * header.nat);
    for na in 0..header.nat {
        for nb in 0..header.nat {
            let (to, from) = if fd { (nb, na) } else { (na, nb) };
            let (to, from) = (header.tau[to], header.tau[from]);
            let mut total_weight = 0.0;
            let mut found = Vec::new();
            for n in symmetric(nr.map(|nr| 2 * nr)) {
                let r = cartesian(&header.at, n.map(f64::from));
                let r_ws = std::array::from_fn(|i| r[i] + to[i] - from[i]);
                let weight = wsweight(r_ws, &rws);
                total_weight += weight;
                if weight > 0.0 {
                    let m: [i32; 3] = std::array::from_fn(|i| n[i].rem_euclid(nr[i]));
                    let cell = (m[0] + nr[0] * (m[1] + nr[1] * m[2])) as usize;
                    found.push(Image { r, cell, weight });
                }
            }
            if (total_weight - cells).abs() > 1.0e-8 {
                let pair = [na + 1, nb + 1].map(list_integer).concat();
                writeln!(output, "{pair}{}", list_number(total_weight))?;
                return Err(failure("frc_blk", "wrong total_weight", 1).into());
            }
            pairs.push(found);
        }
    }
    Ok(pairs)
}

/// What the interpolation needs to know about the two cells.
pub struct Interpolation {
    images: Vec<Vec<Image>>,
    qbid: Vec<Cartesian>,
    /// For each atom of the supercell the atom of the original cell, counted
    /// from zero, and the vector from this atom.
    atoms: Vec<(usize, Cartesian)>,
    /// The dielectric tensor and the effective charges with the Fortran
    /// columns in the outer index.
    pub epsil: Tensor,
    pub zeu: Vec<Tensor>,
}

impl Interpolation {
    pub fn new(
        constants: &InteratomicForces,
        cell: &Supercell,
        fd: bool,
        output: &mut impl Write,
    ) -> Result<Self> {
        let header = &constants.header;
        let qbid = q_gen(cell.nsc, &header.at, &header.bg, &cell.bg)?;
        let atoms = cell.tau.iter().zip(&cell.itau_blk);
        let atoms = atoms.map(|(&tau, &itau_blk)| {
            let na_blk = itau_blk as usize - 1;
            (na_blk, difference(tau, header.tau[na_blk]))
        });
        Ok(Self {
            images: images(constants, fd, output)?,
            qbid,
            atoms: atoms.collect(),
            epsil: transpose(header.epsil),
            zeu: header.zstareu.iter().map(|&zeu| transpose(zeu)).collect(),
        })
    }

    /// Add to dyn(3,3,nat,nat) of the original cell the matrix at q from
    /// the (short-range part of the) force constants. f_of_q is added to
    /// the force constants of every cell.
    fn frc_blk(
        &self,
        r#dyn: &mut [Z],
        q: Cartesian,
        frc: &ForceConstants,
        f_of_q: Option<&[Z]>,
    ) -> Result<()> {
        let [nr1, nr2, nr3, _, _, nat, _] = frc.shape();
        let cells = nr1 * nr2 * nr3;
        let frc = frc.as_defined_slice()?;
        for na in 0..nat {
            for nb in 0..nat {
                let first = block(nat, na, nb);
                for Image { r, cell, weight } in &self.images[nb + nat * na] {
                    let arg = tpi * dot(q, *r);
                    let phase = Z {
                        re: arg.cos(),
                        im: -arg.sin(),
                    };
                    for entry in first..first + 9 {
                        let mut value = Z::from_real(frc[cell + cells * entry]);
                        if let Some(f_of_q) = f_of_q {
                            value = complex_sum(value, f_of_q[entry]);
                        }
                        let term = complex_real_product(complex_product(value, phase), *weight);
                        r#dyn[entry] = complex_sum(r#dyn[entry], term);
                    }
                }
            }
        }
        Ok(())
    }

    /// Combine the matrices of the original cell at the points q + qbid,
    /// which `matrix` adds to its first argument, to the one of the
    /// supercell at q.
    fn fold(
        &self,
        q: &Cartesian,
        nat_blk: usize,
        mut matrix: impl FnMut(&mut [Z], Cartesian) -> Result<()>,
    ) -> Result<Vec<Z>> {
        let nat = self.atoms.len();
        let nsc = Z::from_real(self.qbid.len() as f64);
        let mut r#dyn = vec![Z::default(); 9 * nat * nat];
        for qbid in &self.qbid {
            let qp = std::array::from_fn(|k| q[k] + qbid[k]);
            let mut dyn_blk = vec![Z::default(); 9 * nat_blk * nat_blk];
            matrix(&mut dyn_blk, qp)?;
            for (na, &(na_blk, first)) in self.atoms.iter().enumerate() {
                for (nb, &(nb_blk, second)) in self.atoms.iter().enumerate() {
                    let arg = tpi * dot(qp, difference(first, second));
                    let phase = Z {
                        re: arg.cos(),
                        im: arg.sin(),
                    };
                    let cfac = complex_quotient(phase, nsc);
                    let dyn_blk = &dyn_blk[block(nat_blk, na_blk, nb_blk)..][..9];
                    let r#dyn = &mut r#dyn[block(nat, na, nb)..][..9];
                    for (r#dyn, &dyn_blk) in r#dyn.iter_mut().zip(dyn_blk) {
                        *r#dyn = complex_sum(*r#dyn, complex_product(cfac, dyn_blk));
                    }
                }
            }
        }
        Ok(r#dyn)
    }

    /// The dynamical matrix dyn(3,3,nat,nat) at q, the analytic part only.
    /// The nonanalytic term f_of_q, if it is present, replaces the
    /// long-range part.
    pub fn setupmat(
        &self,
        q: &Cartesian,
        constants: &InteratomicForces,
        loto_2d: bool,
        f_of_q: Option<&[Z]>,
    ) -> Result<Vec<Z>> {
        let InteratomicForces { header, frc, .. } = constants;
        let [nr1, nr2, nr3] = constants.nr;
        self.fold(q, header.nat, |dyn_blk, qp| {
            self.frc_blk(dyn_blk, qp, frc, f_of_q)?;
            if header.lrigid && f_of_q.is_none() {
                rgd_blk(
                    nr1,
                    nr2,
                    nr3,
                    i32::try_from(header.nat)?,
                    dyn_blk,
                    &qp,
                    &header.tau,
                    &self.epsil,
                    &self.zeu,
                    constants.alph,
                    &header.bg,
                    header.omega,
                    header.celldm[0],
                    loto_2d,
                    1.0,
                )?;
            }
            Ok(())
        })
    }

    /// The matrix gam(3,3,nat,nat) of the phonon linewidths at q.
    pub fn setgam(&self, q: &Cartesian, frcg: &ForceConstants) -> Result<Vec<Z>> {
        let nat_blk = frcg.shape()[5];
        self.fold(q, nat_blk, |gam_blk, qp| {
            self.frc_blk(gam_blk, qp, frcg, None)
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::io_dyn_mat::tests::Scratch;
    use super::super::readfc::tests::chain;
    use super::*;

    const CUBIC: Tensor = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    /// The chain of atoms, or a supercell of it, with its atoms.
    pub(in crate::ph) fn supercell(at: Tensor) -> Supercell {
        let header = chain().header;
        let mut cell = Supercell::new(at, &header, &mut Vec::new()).unwrap();
        cell.set_tau(&header).unwrap();
        cell
    }

    fn qe_error<T>(result: Result<T>) -> (&'static str, &'static str, i32) {
        let error = result.err().unwrap().downcast::<QeError>().unwrap();
        (error.routine, error.message, error.code)
    }

    #[test]
    fn cells_share_the_points_on_their_border() {
        let rws = wsinit(&CUBIC);
        assert_eq!(rws.len(), 124);
        for (r, weight) in [
            ([0.0, 0.0, 0.0], 1.0),
            ([0.4, -0.4, 0.4], 1.0),
            ([0.5, 0.0, 0.0], 0.5),
            ([0.5, 0.5, -0.5], 0.125),
            ([0.6, 0.0, 0.0], 0.0),
        ] {
            assert_eq!(wsweight(r, &rws), weight, "{r:?}");
        }
        // The corner of a hexagon.
        let height = 0.75_f64.sqrt();
        let hexagonal = [[1.0, 0.0, 0.0], [-0.5, height, 0.0], [0.0, 0.0, 1.0]];
        let corner = [0.5, 0.5 / (2.0 * height), 0.0];
        assert_eq!(wsweight(corner, &wsinit(&hexagonal)), 1.0 / 3.0);
    }

    #[test]
    fn a_supercell_contains_the_atoms_of_its_cells() {
        let cell = supercell([[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        assert_eq!((cell.nsc, cell.omega), (2, 250.0));
        assert_eq!(cell.tau, [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        assert_eq!(
            (cell.ityp.as_slice(), cell.itau_blk.as_slice()),
            (&[0; 2][..], &[1; 2][..])
        );
        let qbid = q_gen(2, &CUBIC, &CUBIC, &cell.bg).unwrap();
        assert_eq!(qbid.len(), 2);
        assert!(qbid.contains(&[0.0; 3]));
        // The other vector gives the two atoms opposite phases.
        let other = qbid.iter().find(|&&qbid| qbid != [0.0; 3]).unwrap();
        assert!((dot(*other, cell.tau[1]).abs() - 0.5).abs() < 1.0e-15);
    }

    #[test]
    fn a_wrong_supercell_is_refused() {
        let header = chain().header;
        let mut half = CUBIC;
        half[1][1] = 1.5;
        let mut output = Vec::new();
        let error = qe_error(Supercell::new(half, &header, &mut output));
        assert_eq!(error, ("check_at", "at not multiple of at_blk", 1));
        assert_eq!(
            String::from_utf8(output).unwrap(),
            concat!(
                "   1.0000   0.0000   0.0000\n",
                "   0.0000   1.5000   0.0000\n",
                "   0.0000   0.0000   1.0000\n"
            )
        );
        // The search covers eight cells in each direction.
        let mut long = CUBIC;
        long[0][0] = 10.0;
        let mut cell = Supercell::new(long, &header, &mut Vec::new()).unwrap();
        let error = qe_error(cell.set_tau(&header));
        assert_eq!(error, ("set_tau", "too few atoms: increase NNs", 9));
        let error = qe_error(q_gen(10, &CUBIC, &CUBIC, &cell.bg));
        let message = " probably nr1,nr2,nr3 too small ";
        assert_eq!(error, ("q_gen", message, 9));
    }

    #[test]
    fn positions_are_read_and_written() {
        let header = chain().header;
        let double = [[2.0, 0.0, 0.0], CUBIC[1], CUBIC[2]];
        let read = |text: &str| -> Result<Supercell> {
            let mut cell = Supercell::new(double, &header, &mut Vec::new())?;
            cell.read_tau(2, &header, &mut text.as_bytes())?;
            Ok(cell)
        };
        let cell = read("0 0 0 1\n 3.0 -1 0 2\n").unwrap();
        assert_eq!(cell.tau, [[0.0; 3], [3.0, -1.0, 0.0]]);
        assert_eq!(
            (cell.ityp.as_slice(), cell.itau_blk.as_slice()),
            (&[0, 1][..], &[1; 2][..])
        );
        assert_eq!(
            qe_error(read("0 0 0 1\n 1 0 0 3\n")),
            ("read_tau", " wrong atomic type", 2)
        );
        assert_eq!(
            qe_error(read("0.5 0 0 1\n")),
            ("read_tau", " wrong atomic position ", 1)
        );
        assert!(read("0 0 0 1\n").is_err());

        let scratch = Scratch::new("matdyn-tau");
        let fltau = scratch.file("tau");
        let fltau = fltau.to_str().unwrap();
        cell.write_tau(fltau).unwrap();
        assert_eq!(
            std::fs::read_to_string(fltau).unwrap(),
            concat!(
                "    0.000000    0.000000    0.000000  1\n",
                "    3.000000   -1.000000    0.000000  2\n"
            )
        );
        // The original does not replace a file.
        assert!(cell.write_tau(fltau).is_err());
    }

    #[test]
    fn the_chain_has_its_dispersion() {
        let constants = chain();
        let cell = supercell(CUBIC);
        for fd in [false, true] {
            let interpolation = Interpolation::new(&constants, &cell, fd, &mut Vec::new()).unwrap();
            for x in [0.0, 0.125, 0.5, 1.75] {
                let q = [x, 0.3, -0.2];
                let w2 = (1.0 - (tpi * x).cos()) / 2.0;
                let r#dyn = interpolation.setupmat(&q, &constants, false, None);
                let gam = interpolation.setgam(&q, &constants.frc).unwrap();
                assert_eq!(gam, r#dyn.unwrap());
                for (entry, gam) in gam.iter().enumerate() {
                    let expected = if entry % 4 == 0 { w2 } else { 0.0 };
                    assert!((gam.re - expected).abs() < 1.0e-14);
                    assert!(gam.im.abs() < 1.0e-14);
                }
            }
        }
    }

    #[test]
    fn a_supercell_folds_the_dispersion() {
        let constants = chain();
        let cell = supercell([[2.0, 0.0, 0.0], CUBIC[1], CUBIC[2]]);
        let interpolation = Interpolation::new(&constants, &cell, false, &mut Vec::new()).unwrap();
        for x in [0.0, 0.1, 0.25] {
            let gam = interpolation.setgam(&[x, 0.0, 0.0], &constants.frc);
            let gam = gam.unwrap();
            // The mean and half of the difference of the two folded modes.
            let (mean, half) = (0.5, (tpi * x).cos() / 2.0);
            for i in 0..3 {
                let entry = |na, nb| gam[block(2, na, nb) + 4 * i];
                assert!((entry(0, 0).re - mean).abs() < 1.0e-14);
                assert!((entry(1, 1).re - mean).abs() < 1.0e-14);
                let coupling = entry(0, 1);
                assert!((coupling.re.hypot(coupling.im) - half.abs()).abs() < 1.0e-14);
            }
        }
    }

    #[test]
    fn a_nonanalytic_term_is_added_to_every_cell() {
        let constants = chain();
        let cell = supercell(CUBIC);
        let interpolation = Interpolation::new(&constants, &cell, false, &mut Vec::new()).unwrap();
        let mut f_of_q = [Z::default(); 9];
        f_of_q[1] = Z { re: 0.5, im: 0.25 };
        let sum = |x: f64| {
            let q = [x, 0.0, 0.0];
            let r#dyn = interpolation.setupmat(&q, &constants, false, Some(&f_of_q));
            r#dyn.unwrap()[1]
        };
        // Four cells with the same phase, and with opposite phases in pairs.
        let same = sum(0.0);
        assert!((same.re - 2.0).abs() < 1.0e-14 && (same.im - 1.0).abs() < 1.0e-14);
        let opposite = sum(0.5);
        assert!(opposite.re.abs() < 1.0e-14 && opposite.im.abs() < 1.0e-14);
    }
}
