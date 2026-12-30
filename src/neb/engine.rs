//! NEB/src/engine_to_path_pos.f90 and {engine_to_path,path_to_engine}_fix_atom_pos.f90.
//! NEB/src/engine_to_path_{alat,nat,tot_charge}.f90.
//! Copyright (C) 2002-2009, 2011, 2017 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use crate::basic_algebra_routines::Result;
use crate::diagnostics::QeError;
use crate::fortran::FArray;
use crate::pw::geometry::cryst_to_cart;
use crate::w90_matrix::dimension;

type Lattice = [[f64; 3]; 3];

/// One entry per input image, with positions stored in bohr.
pub struct Images {
    pub alat: f64,
    pub minimum_image: bool,
    pub at: Lattice,
    pub bg: Lattice,
    pub nat: usize,
    pub(super) input_images: usize,
    pub tot_charge: Vec<f64>,
    pub typ: Vec<i32>,
    pub pos: Vec<f64>,
    /// One-based atom, previous image and current image of each large move.
    pub jumps: Vec<(usize, usize, usize)>,
    pub fix_atom_pos: Option<Vec<[i32; 3]>>,
}

fn convert(v: &[f64], basis: &Lattice, iflag: i32) -> Result<Vec<f64>> {
    let n = v.len() / 3;
    let mut input = FArray::from_vec([3, n], [1; 2], v.to_vec())?;
    cryst_to_cart(dimension(n)?, &mut input, basis, iflag)?;
    Ok(input.as_defined_slice()?.to_vec())
}

impl Images {
    pub fn new(alat: f64, minimum_image: bool, at: Lattice, bg: Lattice) -> Self {
        Self {
            alat,
            minimum_image,
            at,
            bg,
            nat: 0,
            input_images: 0,
            tot_charge: Vec::new(),
            typ: Vec::new(),
            pos: Vec::new(),
            jumps: Vec::new(),
            fix_atom_pos: None,
        }
    }

    pub fn engine_to_path_alat(&mut self, alat: f64) -> Result<()> {
        if self.input_images > 0 && self.alat != alat {
            return Err("mismatched image lattice".into());
        }
        self.alat = alat;
        Ok(())
    }
    pub fn engine_to_path_nat(&mut self, nat: usize) -> Result<()> {
        if nat == 0 || (self.nat != 0 && nat != self.nat) {
            return Err("mismatched image atom count".into());
        }
        self.nat = nat;
        Ok(())
    }
    pub fn engine_to_path_tot_charge(&mut self, idx: usize, tot_charge: f64) -> Result<()> {
        let offset = idx.checked_sub(1).ok_or("one-based image index")?;
        *self
            .tot_charge
            .get_mut(offset)
            .ok_or("unallocated image charge")? = tot_charge;
        Ok(())
    }

    /// Append one image in source order. Motion is centered before
    /// applying the pairwise half-cell comparisons in fractional coordinates.
    pub fn engine_to_path_pos(&mut self, tau: &[[f64; 3]], ityp: &[i32]) -> Result<()> {
        let nat = tau.len();
        if nat == 0 || nat != ityp.len() || self.alat == 0. {
            return Err("inconsistent path geometry".into());
        }
        self.engine_to_path_nat(nat)?;
        let width = 3 * nat;
        let idx = self.input_images + 1;
        if !self.tot_charge.is_empty() && idx > self.tot_charge.len() {
            return Err("excess image".into());
        }
        if !self.typ.is_empty() && self.typ != ityp {
            return Err(QeError {
                routine: "engine_to_path_pos",
                message: "inconsistency of atomic species",
                code: dimension(idx)?,
            }
            .into());
        }
        let mut pos: Vec<_> = tau.iter().flatten().map(|x| x * self.alat).collect();
        let fractional = |p: &[f64]| {
            convert(
                &p.iter().map(|x| x / self.alat).collect::<Vec<_>>(),
                &self.bg,
                -1,
            )
        };
        let mut pos1 = fractional(&pos)?;
        if self.minimum_image {
            for p in &mut pos1 {
                *p -= p.round();
            }
        }
        if idx > 1 {
            let pos0 = fractional(&self.pos[(idx - 2) * width..(idx - 1) * width])?;
            for (iat, (a, b)) in pos1
                .chunks_exact_mut(3)
                .zip(pos0.chunks_exact(3))
                .enumerate()
            {
                if self.minimum_image {
                    for (x, y) in a.iter_mut().zip(b) {
                        if *x - y > 0.5 {
                            *x -= 1.;
                        }
                        if *x - y < -0.5 {
                            *x += 1.;
                        }
                    }
                } else if a.iter().zip(b).any(|(x, y)| (x - y).abs() > 0.5) {
                    self.jumps.push((iat + 1, idx - 1, idx));
                }
            }
        }
        if self.minimum_image {
            pos = convert(&pos1, &self.at, 1)?;
            for x in &mut pos {
                *x *= self.alat;
            }
        }
        if idx == 1 {
            self.typ.extend_from_slice(ityp);
        }
        if self.tot_charge.is_empty() {
            self.pos.extend_from_slice(&pos);
        } else {
            self.pos[(idx - 1) * width..idx * width].copy_from_slice(&pos);
        }
        self.input_images = idx;
        Ok(())
    }

    pub fn engine_to_path_fix_atom_pos(&mut self, if_pos: &[[i32; 3]]) -> Result<()> {
        if self.fix_atom_pos.is_some() || if_pos.len() != self.typ.len() {
            return Err("invalid fixed-atom allocation".into());
        }
        self.fix_atom_pos = Some(if_pos.to_vec());
        Ok(())
    }

    pub fn path_to_engine_fix_atom_pos(&self, if_pos: &mut Vec<[i32; 3]>) -> Result<()> {
        if_pos.clone_from(
            self.fix_atom_pos
                .as_ref()
                .ok_or("missing path constraints")?,
        );
        Ok(())
    }
}
