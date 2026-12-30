//! QE 7.6 NEB/src/path_variables.f90, Copyright (C) 2003-2006
//! Quantum ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.

use crate::basic_algebra_routines::Result;

/// Column-major arrays with one column per image.
pub type ImageArray = Vec<f64>;

/// One scalar per image, without a Cartesian dimension.
pub type Profile = Vec<f64>;

/// The image index varies slowest. Allocate the working arrays once per
/// path. The caller supplies the physical inputs before requesting a step.
pub struct Path {
    pub(super) dim1: usize,
    pub(super) num_of_images: usize,
    pub pos: ImageArray,
    pub posold: ImageArray,
    pub grad: ImageArray,
    pub grad_pes: ImageArray,
    pub tangent: ImageArray,
    pub pes: Profile,
    pub k: Profile,
    pub error: Profile,
    pub climbing: Vec<bool>,
    pub frozen: Vec<bool>,
    pub mass: Vec<f64>,
    pub elastic_grad: Vec<f64>,
    pub lang: ImageArray,
}

impl Path {
    /// Rust owns the numerical storage and releases it on drop. Zeroed
    /// buffers are only workspace, never a computed potential or gradient.
    pub fn path_allocation(dim1: usize, num_of_images: usize) -> Result<Self> {
        if dim1 == 0 || num_of_images < 2 {
            return Err("a nonempty path needs two or more images".into());
        }
        let len = dim1
            .checked_mul(num_of_images)
            .ok_or("path size overflow")?;
        let columns = || vec![0.; len];
        let line = || vec![0.; num_of_images];
        let mask = || vec![false; num_of_images];
        Ok(Self {
            dim1,
            num_of_images,
            pos: columns(),
            posold: columns(),
            grad: columns(),
            grad_pes: columns(),
            tangent: columns(),
            pes: line(),
            k: line(),
            error: line(),
            climbing: mask(),
            frozen: mask(),
            mass: vec![0.; dim1],
            elastic_grad: vec![0.; dim1],
            lang: columns(),
        })
    }

    pub(super) fn check(&self) -> Result<()> {
        let n = self.num_of_images;
        if [
            &self.pos,
            &self.posold,
            &self.grad,
            &self.grad_pes,
            &self.tangent,
            &self.lang,
        ]
        .iter()
        .any(|v| v.len() != self.dim1 * n)
            || [
                self.pes.len(),
                self.k.len(),
                self.error.len(),
                self.climbing.len(),
                self.frozen.len(),
            ]
            .iter()
            .any(|&len| len != n)
            || self.mass.len() != self.dim1
            || self.elastic_grad.len() != self.dim1
        {
            return Err("inconsistent path storage".into());
        }
        Ok(())
    }

    pub(super) fn span(&self, i: usize) -> std::ops::Range<usize> {
        i * self.dim1..(i + 1) * self.dim1
    }

    pub(super) fn image(&self, i: usize) -> &[f64] {
        &self.pos[self.span(i)]
    }

    pub(super) fn index(&self, idx: usize) -> Result<usize> {
        self.check()?;
        if idx == 0 || idx > self.num_of_images {
            return Err("invalid one-based image".into());
        }
        Ok(idx - 1)
    }
}
