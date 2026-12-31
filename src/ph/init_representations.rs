//! Small group and displacement patterns of the q points, QE 7.6.
//! PHonon/PH/init_representations.f90, Copyright (C) 2009 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Only init_representations is translated. The patterns stay in memory
//! instead of a file. phq_setup computes the variables of the small group
//! again with the functions of this module, because the treatment of other
//! q points in between changes the order of the operations. The selection
//! of the representations in initialize_grid_variables is not included.

use super::find_mode_sym::ModeLabels;
use super::geometry::{Cartesian, Image, Tensor, Translations};
use super::irreps::find_irrep;
use super::phq_readin::PhononInput;
use super::prepare_sym_analysis::prepare_sym_analysis;
use super::q_points::QPoints;
use super::response::sgam_lr;
use super::set_small_group_of_q::set_small_group_of_q;
use super::symmetry::{ModeSymmetry, QImages, Symmetry, set_giq, symmorphic_or_nzb};
use crate::fortran::{Complex64 as Z, FChar};
use crate::pw::divide_class::RapPointGroup;
use crate::pw::electrons::{Result, StationaryIons};
use crate::pw::nonlocal::dimension;
use crate::pw::random_numbers::RandomNumbers;
use crate::pw::symm_base::{self, s_axis_to_cart};

/// Rust owner for the lr_symm_base variables of one q point. The small
/// group of q consists of the first nsymq operations of the crystal.
pub struct SmallGroup {
    pub nsymq: usize,
    pub minus_q: bool,
    /// The operation irotmq that sends q to -q + G, with its G vector gimq
    /// and the vectors gi of S q = q + G.
    pub images: QImages,
    /// The Bravais vectors rtau associated with every rotated atom.
    pub rtau: Vec<Translations>,
}

impl SmallGroup {
    /// Search for the small group of q and put its operations first in
    /// ions. The order does not change when they already are.
    pub fn new(ions: &mut StationaryIons, xq: Cartesian, lgamma: bool) -> Result<Self> {
        Self::search(&mut ions.symmetry, &ions.cell.tau, xq, lgamma)
    }

    /// The same search for a crystal given by its operations and by the
    /// positions of its atoms.
    pub fn search(
        symmetry: &mut symm_base::Symmetry,
        tau: &[Cartesian],
        xq: Cartesian,
        lgamma: bool,
    ) -> Result<Self> {
        let (nsymq, _, minus_q) = set_small_group_of_q(symmetry, tau, xq, 0)?;
        let view = symmetry.view();
        // Calculate rtau with the new symmetry order.
        let rtau = sgam_lr(&view, symmetry.atom_images(), tau)?;
        let images = set_giq(xq, &view, dimension(nsymq)?, minus_q, lgamma)?;
        Ok(Self {
            nsymq,
            minus_q,
            images,
            rtau,
        })
    }

    /// What the symmetrization of matrices on the atoms reads. group and
    /// irt hold the operations of the crystal and their atom map.
    pub fn context<'a>(
        &'a self,
        group: &'a Symmetry<'a>,
        irt: &'a [Image],
        xq: Cartesian,
    ) -> Result<ModeSymmetry<'a>> {
        Ok(ModeSymmetry {
            group,
            xq,
            rtau: &self.rtau,
            irt,
            nat: dimension(irt.len())?,
            nsymq: dimension(self.nsymq)?,
            irotmq: self.images.irotmq,
            minus_q: self.minus_q,
        })
    }

    /// The representations of the point group of these operations. None at
    /// the zone boundary of a nonsymmorphic crystal, where they do not
    /// classify the modes.
    pub fn mode_representations(
        &self,
        ions: &StationaryIons,
    ) -> Result<Option<ModeRepresentations>> {
        let nsymq = self.nsymq;
        let symmetry = &ions.symmetry;
        let view = symmetry.view();
        let ft = &symmetry.translations()[..nsymq];
        if !symmorphic_or_nzb(view.at, ft, &self.images.gi[..nsymq])? {
            return Ok(None);
        }
        let sr = s_axis_to_cart(&symmetry.rotations()[..nsymq], view.at, view.bg);
        Ok(Some(ModeRepresentations {
            rap: prepare_sym_analysis(dimension(nsymq)?, &sr, view.t_rev, false)?,
            sr,
            num_rap_mode: vec![-1; 3 * ions.cell.tau.len()],
            mode_symmetry: Vec::new(),
        }))
    }
}

/// The irreducible representations of the normal modes, found with
/// search_sym.
pub struct ModeRepresentations {
    /// The point group of the small group of q and its character table.
    pub rap: RapPointGroup,
    /// Its rotations in Cartesian axes.
    pub sr: Vec<Tensor>,
    /// The number of the representation of each normal mode, which
    /// dynmatrix_new sets.
    pub num_rap_mode: Vec<i32>,
    /// What print_mode_sym writes about the normal modes.
    pub mode_symmetry: Vec<u8>,
}

/// The displacement patterns of one q point, one irreducible
/// representation after the other.
pub struct Representations {
    /// Displacement patterns u(3*nat,3*nat), one column per mode.
    pub u: Vec<Z>,
    pub npert: Vec<i32>,
    pub nirr: usize,
    /// The name of the representation of each pattern, blank where the
    /// modes are not classified.
    pub name_rap_mode: Vec<FChar<15>>,
}

/// Find a basis of the irreducible representations of the small group of
/// every q point in turn. The random matrix that separates them restarts
/// the random sequence each time.
pub fn init_representations(
    ions: &mut StationaryIons,
    input: &PhononInput,
    points: &QPoints,
    random: &mut RandomNumbers,
) -> Result<Vec<Representations>> {
    let nmodes = 3 * ions.cell.tau.len();
    let mut found = Vec::with_capacity(points.x_q.len());
    for (&xq, &lgamma) in points.x_q.iter().zip(&points.lgamma_iq) {
        let group = SmallGroup::new(ions, xq, lgamma)?;
        // Check if we can search symmetry for this q point.
        let mut labels = None;
        if input.search_sym {
            labels = group.mode_representations(ions)?;
        }
        let search_sym = labels.as_ref().map(|labels| ModeLabels {
            rap: &labels.rap,
            sr: &labels.sr,
            tau: &ions.cell.tau,
            amass: &input.amass,
            ityp: &ions.cell.ityp,
        });
        let symmetry = &ions.symmetry;
        let view = symmetry.view();
        let mut u = vec![Z::default(); nmodes * nmodes];
        let mut npert = vec![0; nmodes];
        let mut num_rap_mode = vec![-1; nmodes];
        let mut name_rap_mode = vec![FChar::<15>::default(); nmodes];
        let nirr = find_irrep(
            &group.context(&view, symmetry.atom_images(), xq)?,
            view.nsym,
            lgamma,
            false,
            search_sym.as_ref(),
            random,
            &mut u,
            &mut npert,
            &mut num_rap_mode,
            &mut name_rap_mode,
        )?;
        found.push(Representations {
            u,
            npert,
            nirr: usize::try_from(nirr)?,
            name_rap_mode,
        });
    }
    Ok(found)
}
