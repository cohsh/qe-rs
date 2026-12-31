//! Small group and displacement patterns of one q point, QE 7.6.
//! PHonon/PH/init_representations.f90, Copyright (C) 2009 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Only init_representations is translated, for one q point. The patterns
//! stay in memory with the symmetry variables of lr_symm_base, which
//! phq_setup of the original computes once more with the same result. The
//! selection of the representations in initialize_grid_variables is not
//! included.

use super::find_mode_sym::ModeLabels;
use super::geometry::{Cartesian, Image, Tensor, Translations};
use super::irreps::find_irrep;
use super::phonon::PhononInput;
use super::prepare_sym_analysis::prepare_sym_analysis;
use super::response::sgam_lr;
use super::set_small_group_of_q::set_small_group_of_q;
use super::symmetry::{ModeSymmetry, QImages, Symmetry, set_giq, symmorphic_or_nzb};
use crate::fortran::{Complex64 as Z, FChar};
use crate::pw::divide_class::RapPointGroup;
use crate::pw::electrons::{Result, StationaryIons};
use crate::pw::nonlocal::dimension;
use crate::pw::random_numbers::RandomNumbers;
use crate::pw::symm_base::s_axis_to_cart;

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
}

/// The irreducible representations of the modes, found with search_sym.
pub struct ModeRepresentations {
    /// The point group of the small group of q and its character table.
    pub rap: RapPointGroup,
    /// Its rotations in Cartesian axes.
    pub sr: Vec<Tensor>,
    /// The number of the representation of each displacement pattern, and
    /// of each normal mode after dynmatrix_new.
    pub num_rap_mode: Vec<i32>,
    /// The name of the representation of each displacement pattern.
    pub name_rap_mode: Vec<FChar<15>>,
    /// What print_mode_sym writes about the normal modes.
    pub mode_symmetry: Vec<u8>,
}

/// The displacement patterns of one q point, one irreducible
/// representation after the other.
pub struct Representations {
    pub group: SmallGroup,
    /// Displacement patterns u(3*nat,3*nat), one column per mode.
    pub u: Vec<Z>,
    pub npert: Vec<i32>,
    pub nirr: usize,
    /// None without search_sym. The original also switches it off at the
    /// zone boundary of a nonsymmorphic crystal, where the representations
    /// of the point group do not classify the modes.
    pub labels: Option<ModeRepresentations>,
}

/// Put the operations of the small group of q first, in ions as well, and
/// find a basis of its irreducible representations. The random matrix that
/// separates them restarts the random sequence.
pub fn init_representations(
    ions: &mut StationaryIons,
    input: &PhononInput,
    random: &mut RandomNumbers,
) -> Result<Representations> {
    let xq = input.xq;
    let (nsymq, _, minus_q) = set_small_group_of_q(&mut ions.symmetry, &ions.cell.tau, xq, 0)?;
    let symmetry = &ions.symmetry;
    let (irt, view) = (symmetry.atom_images(), symmetry.view());
    // Calculate rtau with the new symmetry order.
    let rtau = sgam_lr(&view, irt, &ions.cell.tau)?;
    let images = set_giq(xq, &view, dimension(nsymq)?, minus_q, input.lgamma)?;
    let group = SmallGroup {
        nsymq,
        minus_q,
        images,
        rtau,
    };
    let nmodes = 3 * ions.cell.tau.len();
    let ft = &symmetry.translations()[..nsymq];
    // Check if the modes can be classified at this q point.
    let mut labels = None;
    if input.search_sym && symmorphic_or_nzb(view.at, ft, &group.images.gi[..nsymq])? {
        let sr = s_axis_to_cart(&symmetry.rotations()[..nsymq], view.at, view.bg);
        labels = Some(ModeRepresentations {
            rap: prepare_sym_analysis(dimension(nsymq)?, &sr, view.t_rev, false)?,
            sr,
            num_rap_mode: Vec::new(),
            name_rap_mode: Vec::new(),
            mode_symmetry: Vec::new(),
        });
    }
    let search_sym = labels.as_ref().map(|found| ModeLabels {
        rap: &found.rap,
        sr: &found.sr,
        tau: &ions.cell.tau,
        amass: &input.amass,
        ityp: &ions.cell.ityp,
    });
    let mut u = vec![Z::default(); nmodes * nmodes];
    let mut npert = vec![0; nmodes];
    let mut num_rap_mode = vec![-1; nmodes];
    let mut name_rap_mode = vec![FChar::<15>::default(); nmodes];
    let nirr = find_irrep(
        &group.context(&view, irt, xq)?,
        view.nsym,
        input.lgamma,
        false,
        search_sym.as_ref(),
        random,
        &mut u,
        &mut npert,
        &mut num_rap_mode,
        &mut name_rap_mode,
    )?;
    if let Some(found) = &mut labels {
        found.num_rap_mode = num_rap_mode;
        found.name_rap_mode = name_rap_mode;
    }
    Ok(Representations {
        group,
        u,
        npert,
        nirr: usize::try_from(nirr)?,
        labels,
    })
}
