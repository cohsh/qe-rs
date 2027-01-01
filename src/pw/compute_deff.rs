//! QE 7.6 PW/src/compute_deff.f90, Copyright (C) 2009-2010 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Nonlocal coefficients with the eigenvalue taken into account, which the
//! force and the stress contract with the projections of a state.

use super::nonlocal::{ProjectorError, SiteBlock};
use std::borrow::Cow;

/// The matrices between the projectors of each atom at one k point.
#[derive(Clone, Copy)]
pub(crate) struct Coupling<'a> {
    /// Coefficients of the nonlocal potential in the spin channel.
    pub deeq: &'a [f64],
    /// Integrals of the augmentation charges, None when S is the identity.
    pub qq_at: Option<&'a [f64]>,
}

impl<'a> Coupling<'a> {
    /// The block deeq - et*qq_at of one atom.
    pub fn compute_deff(self, site: &SiteBlock, et: f64) -> Result<Cow<'a, [f64]>, ProjectorError> {
        let deeq = site.block(self.deeq)?;
        let Some(qq_at) = self.qq_at else {
            return Ok(Cow::Borrowed(deeq));
        };
        let qq_at = site.block(qq_at)?;
        Ok(deeq.iter().zip(qq_at).map(|(d, q)| d - et * q).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_atom_reads_its_own_block() {
        let site = |na, nh, start| SiteBlock {
            na,
            ofsbeta: na,
            nh,
            start,
        };
        let deeq = [1.0, 2.0, 3.0, 4.0, 5.0];
        let qq_at = [0.5, 0.0, 1.0, 1.0, 2.0];
        let bare = Coupling {
            deeq: &deeq,
            qq_at: None,
        };
        assert_eq!(*bare.compute_deff(&site(1, 2, 1), 2.0).unwrap(), deeq[1..]);
        let screened = Coupling {
            qq_at: Some(&qq_at),
            ..bare
        };
        assert_eq!(
            *screened.compute_deff(&site(0, 1, 0), 2.0).unwrap(),
            [0.0; 1]
        );
        assert_eq!(
            *screened.compute_deff(&site(1, 2, 1), 2.0).unwrap(),
            [2.0, 1.0, 2.0, 1.0]
        );
        assert!(screened.compute_deff(&site(2, 2, 2), 2.0).is_err());
    }
}
