//! Phonons at the zone center for scalar norm-conserving insulators and
//! metals with smeared occupations, QE 7.6.
//! PHonon/PH/phq_readin.f90, Copyright (C) 2001-2020 Quantum
//! ESPRESSO group. PHonon/PH/{phq_setup,phq_init,solve_linter,phqscf}.f90,
//! Copyright (C) 2001-2018 Quantum ESPRESSO group. PHonon/PH/do_phonon.f90,
//! Copyright (C) 2001-2013 Quantum ESPRESSO group. PHonon/PH/phonon.f90,
//! Copyright (C) 2001-2009 Quantum ESPRESSO group. PHonon/PH/initialize_ph.f90,
//! Copyright (C) 2009 Quantum ESPRESSO group. PHonon/PH/find_irrep.f90,
//! Copyright (C) 2008-2012 Quantum ESPRESSO group. PHonon/PH/setlocq.f90,
//! Copyright (C) 2023 Quantum ESPRESSO group. PHonon/PH/set_drhoc.f90,
//! Copyright (C) 2001-2016 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The ground state is passed in memory, so q=0 needs no non-self-consistent
//! run. The crystal operations of the ground state are the small group of
//! q: the displacements are grouped by irreducible representation and the
//! response is averaged over the group. With search_sym the displacements
//! and the normal modes have the names of their representations. Without
//! symmetry every Cartesian displacement is its own representation. Wave
//! vectors away from the zone center, the real wave-function algorithm of a
//! single k point at the zone center, tetrahedra, spin polarization,
//! ultrasoft and PAW terms, the electric-field response and restart files
//! are not included.

#![allow(
    non_upper_case_globals,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    reason = "Keep the original names, indices and argument lists"
)]

use super::dfpt::{MixPotential, ResponseControl, ResponseSymmetry, setup_dmuxc, shifted_shells};
use super::dfpt_kernels::{Iteration, dfpt_kernel};
use super::dfpt_type::{allocate_dfpt_data, dfpt_data_type};
use super::find_mode_sym::ModeLabels;
use super::geometry::{Cartesian, Image, Tensor, Translations};
use super::irreps::{PatternSymmetry, find_irrep, find_irrep_sym};
use super::prepare_sym_analysis::prepare_sym_analysis;
use super::response::sgam_lr;
use super::setup_dgc::setup_dgc;
use super::sternheimer::{GroundState, ResponseBuffers};
use super::symmetry::{ModeSymmetry, Symmetry, set_giq, symmorphic_or_nzb};
use crate::constants::tpi;
use crate::diagnostics::QeError;
use crate::fortran::{Complex64 as Z, FChar};
use crate::precision::{complex_product, complex_real_product};
use crate::pw::cartesian_column;
use crate::pw::divide_class::RapPointGroup;
use crate::pw::electrons::{Density, Result, Species, StationaryIons};
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::nonlocal::{dimension, phase, product};
use crate::pw::read_namelists_module::{Section, number, records};
use crate::pw::rhoc_mod::interp_rhc;
use crate::pw::self_consistency::ScfResult;
use crate::pw::symm_base::s_axis_to_cart;

const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// Maximum number of iterations of the response self-consistency.
pub const maxter: usize = 150;

/// The title, the INPUTPH settings used here and the q point.
pub struct PhononInput {
    pub title: String,
    pub tr2_ph: f64,
    pub alpha_mix: Vec<f64>,
    pub niter_ph: usize,
    pub nmix_ph: usize,
    pub search_sym: bool,
    pub fildyn: String,
    /// Atomic masses in amu, one per species.
    pub amass: Vec<f64>,
    /// Wave vector in units of 2 pi / alat.
    pub xq: [f64; 3],
    pub lgamma: bool,
}

/// Read the title line, the INPUTPH namelist and the q point. amass holds
/// the masses of the ground state, which positive INPUTPH values replace.
pub fn phq_readin(text: &str, amass: &[f64]) -> Result<PhononInput> {
    let (first, tail) = text.split_once('\n').unwrap_or((text, ""));
    // A first line that already holds the namelist name is not a title.
    let (title, body) = if first.to_ascii_lowercase().contains("&inputph") {
        ("default".to_owned(), text)
    } else {
        (first.trim().to_owned(), tail)
    };
    let clean = records(body)?;
    let mut rest = clean.as_str();
    let mut inputph = Section::read(&mut rest, "inputph")?;
    let tr2_ph = inputph.optional_real("tr2_ph", 1.0e-12)?;
    let mut amass_input = vec![0.0; amass.len()];
    inputph.indexed_reals("amass", &mut amass_input)?;
    let mut alpha_mix = vec![0.0; maxter];
    alpha_mix[0] = 0.7;
    inputph.indexed_reals("alpha_mix", &mut alpha_mix)?;
    let niter_ph = inputph.optional_integer("niter_ph", dimension(maxter)?)?;
    let nmix_ph = inputph.optional_integer("nmix_ph", 4)?;
    let trans = inputph.logical("trans", true)?;
    let epsil = inputph.logical("epsil", false)?;
    let ldisp = inputph.logical("ldisp", false)?;
    let search_sym = inputph.logical("search_sym", true)?;
    let recover = inputph.logical("recover", false)?;
    // zeu follows epsil, which has to stay false here.
    inputph.logical("zeu", true)?;
    inputph.logical("reduce_io", false)?;
    // The ground state arrives in memory instead of a save directory.
    for key in ["prefix", "outdir"] {
        inputph.0.remove(key);
    }
    let fildyn = inputph
        .0
        .remove("fildyn")
        .unwrap_or_else(|| "matdyn".to_owned());
    inputph.end()?;
    if tr2_ph <= 0.0 {
        return Err("phq_readin:  Wrong tr2_ph ".into());
    }
    for iter in 0..maxter {
        if alpha_mix[iter] < 0.0 || alpha_mix[iter] > 1.0 {
            return Err(format!("phq_readin:  Wrong alpha_mix  ({})", iter + 1).into());
        }
    }
    if niter_ph < 0 || niter_ph > dimension(maxter)? {
        return Err("phq_readin:  Wrong niter_ph ".into());
    }
    if nmix_ph < 1 {
        return Err("phq_readin: nmix_ph must be positive".into());
    }
    if fildyn.trim().is_empty() {
        return Err("phq_readin:  Wrong fildyn ".into());
    }
    if !trans {
        return Err("phq_readin: trans=.false. is not ported".into());
    }
    if epsil {
        return Err("phq_readin: the electric-field response is not ported".into());
    }
    if ldisp {
        return Err("phq_readin: grids of q points are not ported".into());
    }
    if recover {
        return Err("phq_readin: recover is not ported".into());
    }
    // The list-directed read of xq starts on the record after the namelist.
    let rest = rest.split_once('\n').map_or("", |(_, tail)| tail);
    let mut fields = rest
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|field| !field.is_empty());
    let mut xq = [0.0; 3];
    for component in &mut xq {
        *component = number(fields.next().ok_or("phq_readin: reading xq")?)?;
    }
    let lgamma = xq[0] == 0.0 && xq[1] == 0.0 && xq[2] == 0.0;
    let mut amass = amass.to_vec();
    for it in 0..amass.len() {
        if amass_input[it] < 0.0 {
            return Err("phq_readin: masses from the periodic table are not ported".into());
        }
        if amass_input[it] > 0.0 {
            amass[it] = amass_input[it];
        }
        if amass[it] <= 0.0 {
            return Err(format!("phq_readin: Wrong masses ({})", it + 1).into());
        }
    }
    Ok(PhononInput {
        title,
        tr2_ph,
        alpha_mix,
        niter_ph: usize::try_from(niter_ph)?,
        nmix_ph: usize::try_from(nmix_ph)?,
        search_sym,
        fildyn,
        amass,
        xq,
        lgamma,
    })
}

/// The symmetry operations seen by the phonon code with their fractional
/// translations ft in crystal axes, their atom map and the Bravais vectors
/// rtau associated with every rotated atom.
pub(super) struct SmallGroup {
    pub(super) nsym: i32,
    pub(super) s: [[[i32; 3]; 3]; 48],
    pub(super) ft: Translations,
    pub(super) invs: Image,
    pub(super) t_rev: Image,
    pub(super) irt: Vec<Image>,
    pub(super) rtau: Vec<Translations>,
    pub(super) irotmq: i32,
}

impl SmallGroup {
    /// The operations of the ground state in their original order. A ground
    /// state computed without symmetry keeps the identity alone.
    fn new(ions: &StationaryIons) -> Result<Self> {
        let nat = ions.cell.tau.len();
        let mut out = Self {
            nsym: 1,
            s: [[[0; 3]; 3]; 48],
            ft: [[0.0; 3]; 48],
            invs: [0; 48],
            t_rev: [0; 48],
            irt: vec![[0; 48]; nat],
            rtau: Vec::new(),
            irotmq: 0,
        };
        if let Some(group) = ions.symmetry() {
            storage(group.atom_images().len(), nat)?;
            let nsym = group.rotations().len();
            out.nsym = dimension(nsym)?;
            out.s[..nsym].copy_from_slice(group.rotations());
            out.ft[..nsym].copy_from_slice(group.translations());
            out.invs[..nsym].copy_from_slice(group.inverses());
            out.irt.copy_from_slice(group.atom_images());
        } else {
            out.s[0] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
            out.invs[0] = 1;
            for (na, image) in out.irt.iter_mut().enumerate() {
                image[0] = dimension(na + 1)?;
            }
        }
        Ok(out)
    }

    pub(super) fn view<'a>(&'a self, at: &'a Tensor, bg: &'a Tensor) -> Symmetry<'a> {
        Symmetry {
            at,
            bg,
            nsym: self.nsym,
            s: &self.s,
            invs: &self.invs,
            t_rev: &self.t_rev,
        }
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

/// Rust owner of the PHonon module variables of one q point: the
/// displacement patterns, the form factors at q+G, the projections of the
/// ground-state orbitals and the dynamical matrix in the pattern basis.
pub struct Phonon<'a> {
    pub ground: GroundState<'a>,
    /// Valence charge density of the ground state.
    pub rho: &'a Density,
    /// Band weights wg(nbnd,nks).
    pub wg: &'a [f64],
    pub control: ResponseControl,
    pub nat: usize,
    /// Displacement patterns u(3*nat,3*nat), one column per mode.
    pub u: Vec<Z>,
    pub npert: Vec<i32>,
    pub nirr: usize,
    pub eigqts: Vec<Z>,
    /// Local pseudopotential at q+G, one table per species.
    pub vlocq: Vec<Vec<f64>>,
    /// Core charge at q+G, one table per species.
    pub drc: Vec<Vec<f64>>,
    pub nlcc_any: bool,
    /// Projections becp1(ik)%k(nkb,nbnd) of the orbitals.
    pub becp1: Vec<Vec<Z>>,
    /// Projections alphap(ipol,ik)%k(nkb,nbnd) of their gradients.
    pub alphap: Vec<[Vec<Z>; 3]>,
    pub r#dyn: Vec<Z>,
    pub dyn00: Vec<Z>,
    pub dyn_rec: Vec<Z>,
    /// Atomic masses in amu, one per species.
    pub amass: Vec<f64>,
    /// Alpha used in the Ewald sum of the ionic term.
    pub alpha: f64,
    pub(super) group: SmallGroup,
    /// The matrices of the small group of q in the pattern basis.
    pub(super) patterns: PatternSymmetry,
    pub(super) representations: Option<ModeRepresentations>,
}

/// xk + G of the plane waves at the zero-based k point ik, in units of
/// 2 pi / alat.
pub(super) fn kplusg(ions: &StationaryIons, ik: usize) -> Result<Vec<[f64; 3]>> {
    let xk = cartesian_column(&ions.basis.klist().xk, dimension(ik + 1)?)?;
    Ok(ions
        .g_at_k(ik)?
        .into_iter()
        .map(|g| [xk[0] + g[0], xk[1] + g[1], xk[2] + g[2]])
        .collect())
}

/// One table per species on the shells |q+G|^2 in units of (2 pi / alat)^2.
fn species_tables(
    ions: &StationaryIons,
    q: [f64; 3],
    table: impl Fn(&Species, &[f64]) -> Result<Vec<f64>>,
) -> Result<Vec<Vec<f64>>> {
    let qg2 = shifted_shells(ions, q)?;
    ions.species.iter().map(|sp| table(sp, &qg2)).collect()
}

/// Local pseudopotential of every species at q+G.
pub fn init_vlocq(ions: &StationaryIons, xq: [f64; 3]) -> Result<Vec<Vec<f64>>> {
    species_tables(ions, xq, |sp, qg2| {
        Ok(sp.local_table.vloc_of_g(qg2, ions.tpiba2)?)
    })
}

/// Core charge of every species at q+G, zero without a core correction.
pub fn set_drhoc(ions: &StationaryIons, q: [f64; 3]) -> Result<Vec<Vec<f64>>> {
    species_tables(ions, q, |sp, qg2| match &sp.rhocg {
        Some(core) => interp_rhc(&core.tab_rhc, qg2, ions.tpiba2),
        None => Ok(vec![0.0; qg2.len()]),
    })
}

impl<'a> Phonon<'a> {
    /// Set the quantities that do not depend on the perturbation: the
    /// potential derivative, the occupied bands, the small group of q and
    /// the displacement patterns.
    pub fn phq_setup(
        ions: &'a mut StationaryIons,
        evc: &'a [Z],
        et: &'a [f64],
        vrs: &'a [f64],
        rho: &'a Density,
        wg: &'a [f64],
        ef: f64,
        input: &PhononInput,
        noinv: bool,
    ) -> Result<Self> {
        if !input.lgamma {
            return Err("phq_setup: q points away from the zone center are not ported".into());
        }
        let nat = ions.cell.tau.len();
        let nks = ions.points.len();
        if nks == 1 {
            // lgamma_gamma selects the algorithm with real wave functions.
            let xk = cartesian_column(&ions.basis.klist().xk, 1)?;
            if xk.iter().all(|x| x.abs() < 1.0e-12) {
                return Err("phq_setup: a single k point at the zone center is not ported".into());
            }
        }
        if input.amass.len() != ions.species.len() {
            return Err("phq_setup: expected one mass per species".into());
        }
        let nlcc_any = ions.species.iter().any(|sp| sp.rhocg.is_some());
        let dmuxc = setup_dmuxc(ions, rho)?;
        // The thresholds that setup_dgc lowers stay lowered for every later
        // evaluation of the functional.
        let mut dft = ions.dft.clone();
        let gc_lr = setup_dgc(ions, &mut dft, rho)?;
        ions.dft = dft;
        let ions: &'a StationaryIons = ions;
        let ground = GroundState::new(ions, evc, et, vrs, ef)?;
        storage(wg.len(), product(ground.nbnd, nks)?)?;
        let mut group = SmallGroup::new(ions)?;
        let grid = ions.basis.dimensions();
        let nr = [grid.nr1, grid.nr2, grid.nr3];
        if ions.symmetry().is_some_and(|sym| !sym.check_grid_sym(nr)) {
            return Err(QeError {
                routine: "phq_setup",
                message: "FFT grid incompatible with symmetry",
                code: 1,
            }
            .into());
        }
        let time_reversal = !noinv;
        let nmodes = 3 * nat;
        // lgamma: the small group of q is the crystal group.
        let nsymq = usize::try_from(group.nsym)?;
        let mut minus_q = true;
        if !time_reversal {
            minus_q = false;
        }
        let (at, bg) = (&ions.cell.at, &ions.bg);
        let rtau = sgam_lr(&group.view(at, bg), &group.irt, &ions.cell.tau)?;
        group.rtau = rtau;
        let images = set_giq(
            input.xq,
            &group.view(at, bg),
            dimension(nsymq)?,
            minus_q,
            input.lgamma,
        )?;
        group.irotmq = images.irotmq;
        let (ft, gi) = (&group.ft[..nsymq], &images.gi[..nsymq]);
        let search_sym = input.search_sym && symmorphic_or_nzb(at, ft, gi)?;
        let sr = s_axis_to_cart(&group.s[..nsymq], at, bg);
        let rap = if search_sym {
            let t_rev = &group.t_rev;
            Some(prepare_sym_analysis(dimension(nsymq)?, &sr, t_rev, false)?)
        } else {
            None
        };
        let symmetry = (nsymq > 1).then(|| ResponseSymmetry {
            s: group.s[..nsymq].to_vec(),
            ft: ft.to_vec(),
            t_rev: group.t_rev[..nsymq].to_vec(),
            gi: gi.to_vec(),
            at: *at,
            nr,
            upert: Vec::new(),
        });
        let mut u = vec![ZERO; nmodes * nmodes];
        let mut npert = vec![0; nmodes];
        let mut num_rap_mode = vec![-1; nmodes];
        let mut name_rap_mode = vec![FChar::<15>::default(); nmodes];
        let view = group.view(at, bg);
        let context = ModeSymmetry {
            group: &view,
            xq: input.xq,
            rtau: &group.rtau,
            irt: &group.irt,
            nat: dimension(nat)?,
            nsymq: dimension(nsymq)?,
            irotmq: group.irotmq,
            minus_q,
        };
        let labels = rap.as_ref().map(|rap| ModeLabels {
            rap,
            sr: &sr,
            tau: &ions.cell.tau,
            amass: &input.amass,
            ityp: &ions.cell.ityp,
        });
        let nirr = find_irrep(
            &context,
            group.nsym,
            input.lgamma,
            false,
            labels.as_ref(),
            &mut u,
            &mut npert,
            &mut num_rap_mode,
            &mut name_rap_mode,
        )?;
        let nirr = usize::try_from(nirr)?;
        let patterns = find_irrep_sym(&context, &u, &npert, nirr)?;
        let representations = rap.map(|rap| ModeRepresentations {
            rap,
            sr,
            num_rap_mode,
            name_rap_mode,
            mode_symmetry: Vec::new(),
        });
        let mut alpha_mix = input.alpha_mix.clone();
        if alpha_mix.len() < input.niter_ph {
            return Err("phq_setup: truncated alpha_mix".into());
        }
        for it in 1..input.niter_ph {
            if alpha_mix[it] == 0.0 {
                alpha_mix[it] = alpha_mix[it - 1];
            }
        }
        let control = ResponseControl {
            xq: input.xq,
            lgamma: input.lgamma,
            lgamma_gamma: false,
            nsymq,
            minus_q,
            lr_npert: 0,
            symmetry,
            upert_mq: None,
            dmuxc,
            gc_lr,
            alpha_mix,
            niter_ph: input.niter_ph,
            nmix_ph: input.nmix_ph,
            tr2_ph: input.tr2_ph,
            convt: false,
        };
        Ok(Self {
            ground,
            rho,
            wg,
            control,
            nat,
            u,
            npert,
            nirr,
            eigqts: vec![ZERO; nat],
            vlocq: Vec::new(),
            drc: Vec::new(),
            nlcc_any,
            becp1: Vec::new(),
            alphap: Vec::new(),
            r#dyn: vec![ZERO; nmodes * nmodes],
            dyn00: vec![ZERO; nmodes * nmodes],
            dyn_rec: vec![ZERO; nmodes * nmodes],
            amass: input.amass.clone(),
            alpha: 0.0,
            group,
            patterns,
            representations,
        })
    }

    /// The displacement pattern u(:,nu) of the zero-based mode nu.
    pub(super) fn pattern(&self, nu: usize) -> &[Z] {
        let nmodes = 3 * self.nat;
        &self.u[nmodes * nu..nmodes * (nu + 1)]
    }

    pub(super) fn tpiba(&self) -> f64 {
        tpi / self.ground.ions.cell.alat
    }

    /// The projections on the beta functions of f(ig,ibnd) =
    /// weight(psi(ig,ibnd), k+G) at the zero-based k point ik, for
    /// psi(npwx,nbnd) and the vectors kg of kplusg. phq_init, dynmat_us and
    /// drhodv project orbitals multiplied by powers of k+G in this way.
    pub(super) fn weighted_overlaps(
        &self,
        ik: usize,
        kg: &[[f64; 3]],
        psi: &[Z],
        weight: impl Fn(Z, [f64; 3]) -> Z,
    ) -> Result<Vec<Z>> {
        let npwx = self.ground.npwx();
        let nbnd = self.ground.nbnd;
        let npw = self.ground.ngk(ik);
        let size = product(npwx, nbnd)?;
        storage(psi.len(), size)?;
        storage(kg.len(), npw)?;
        let mut aux = vec![ZERO; size];
        for ibnd in 0..nbnd {
            for ig in 0..npw {
                let j = ig + ibnd * npwx;
                aux[j] = weight(psi[j], kg[ig]);
            }
        }
        let vkb = &self.ground.ions.points[ik].projectors;
        Ok(vkb.overlap_matrix(npwx, npw, nbnd, &aux)?)
    }

    /// Compute the quantities that depend on q but not on the mode: the
    /// phases and form factors at q+G, the projections of the orbitals and
    /// of their gradients, and the part of the dynamical matrix that needs
    /// no response.
    pub fn phq_init(&mut self) -> Result<()> {
        let ions = self.ground.ions;
        let xq = self.control.xq;
        for (na, tau) in ions.cell.tau.iter().enumerate() {
            let arg = (xq[0] * tau[0] + xq[1] * tau[1] + xq[2] * tau[2]) * tpi;
            self.eigqts[na] = phase(arg);
        }
        if self.nlcc_any {
            self.drc = set_drhoc(ions, xq)?;
        }
        self.vlocq = init_vlocq(ions, xq)?;
        let npwx = self.ground.npwx();
        let nbnd = self.ground.nbnd;
        let tpiba = self.tpiba();
        self.becp1.clear();
        self.alphap.clear();
        for ik in 0..self.ground.nksq() {
            let ikk = ik;
            let npw = self.ground.ngk(ikk);
            // init_us_2 at k: the projectors of the ground state.
            let vkb = &ions.points[ikk].projectors;
            let evc = self.ground.evc_k(ikk);
            self.becp1.push(vkb.overlap_matrix(npwx, npw, nbnd, evc)?);
            let kg = kplusg(ions, ikk)?;
            let mut alpha: [Vec<Z>; 3] = Default::default();
            for ipol in 0..3 {
                alpha[ipol] = self.weighted_overlaps(ikk, &kg, evc, |psi, kg| {
                    complex_real_product(
                        complex_product(complex_real_product(psi, tpiba), Z { re: 0.0, im: 1.0 }),
                        kg[ipol],
                    )
                })?;
            }
            self.alphap.push(alpha);
        }
        // drho leaves dyn00 at zero without augmentation charges.
        self.dyn00.fill(ZERO);
        self.dynmat0_new()
    }

    /// Solve the response of every irreducible representation in turn and
    /// add its contribution to the dynamical matrix. Returns what the
    /// original prints at every iteration and dyn_rec after each
    /// representation.
    pub fn phqscf(&mut self) -> Result<(Vec<Vec<Iteration>>, Vec<Vec<Z>>)> {
        let ions = self.ground.ions;
        let nksq = self.ground.nksq();
        let size = product(self.ground.npwx(), self.ground.nbnd)?;
        let mut iterations = Vec::with_capacity(self.nirr);
        let mut records = Vec::with_capacity(self.nirr);
        let mut imode0 = 0;
        for irr in 0..self.nirr {
            let npe = usize::try_from(self.npert[irr])?;
            let mut dfpt_data = allocate_dfpt_data(ions, npe, self.control.lgamma)?;
            self.control.lr_npert = npe;
            let (upert, upert_mq) = self.patterns.ph_set_upert_phonon(
                irr,
                npe,
                self.control.nsymq,
                self.control.minus_q,
            )?;
            if let Some(symmetry) = &mut self.control.symmetry {
                symmetry.upert = upert;
            }
            self.control.upert_mq = upert_mq;
            let mut buffers = ResponseBuffers::new(product(npe, nksq)?, size);
            let history = self.solve_linter(irr, imode0, &mut dfpt_data, &mut buffers)?;
            if self.control.convt {
                self.drhodv(imode0, npe, &dfpt_data.drhos, &buffers)?;
            } else {
                return Err(format!(
                    "phqscf: No convergence has been achieved (representation {})",
                    irr + 1
                )
                .into());
            }
            iterations.push(history);
            records.push(self.dyn_rec.clone());
            imode0 += npe;
        }
        Ok((iterations, records))
    }

    /// Driver of the self-consistent response to the displacements of one
    /// irreducible representation, starting at the zero-based mode imode0.
    pub fn solve_linter(
        &mut self,
        _irr: usize,
        imode0: usize,
        dfpt_data: &mut dfpt_data_type,
        buffers: &mut ResponseBuffers,
    ) -> Result<Vec<Iteration>> {
        let ions = self.ground.ions;
        let npe = dfpt_data.npert;
        let nnr = ions.basis.nnr();
        let nksq = self.ground.nksq();
        let iter0 = 0;
        self.control.convt = false;
        let mut dr2 = 0.0;
        storage(buffers.dvpsi.len(), product(npe, nksq)?)?;
        for ik in 0..nksq {
            for ipert in 0..npe {
                let mode = imode0 + ipert;
                let nrec = ipert * nksq + ik;
                self.dvqpsi_us(ik, self.pattern(mode), &mut buffers.dvpsi[nrec])?;
            }
        }
        let mut drhoc = vec![ZERO; product(nnr, npe)?];
        for ipert in 0..npe {
            self.addcore(
                self.pattern(imode0 + ipert),
                &mut drhoc[ipert * nnr..(ipert + 1) * nnr],
            )?;
        }
        dfpt_data.drhoc = Some(drhoc);
        let mut history = Vec::new();
        let mut mixer = MixPotential::default();
        dfpt_kernel(
            &self.ground,
            &mut self.control,
            &mut mixer,
            npe,
            iter0,
            buffers,
            &mut dr2,
            dfpt_data,
            &mut history,
        )?;
        if self.control.convt {
            self.drhodvus();
            if self.nlcc_any {
                self.dynmat_nlcc(imode0, &dfpt_data.drhop, npe)?;
            }
        }
        Ok(history)
    }
}

/// What the phonon calculation at one q point reports.
pub struct PhononOutput {
    pub title: String,
    pub xq: [f64; 3],
    /// Alpha used in the Ewald sum.
    pub alpha: f64,
    /// Order of the small group of q.
    pub nsymq: usize,
    /// Whether time reversal joins the small group of q.
    pub minus_q: bool,
    pub npert: Vec<i32>,
    /// Displacement patterns u(3*nat,3*nat), one column per mode.
    pub u: Vec<Z>,
    /// dyn_rec after dynmat0_new, in the pattern basis.
    pub dyn0: Vec<Z>,
    /// The iterations of each irreducible representation.
    pub iterations: Vec<Vec<Iteration>>,
    /// dyn_rec after each irreducible representation.
    pub dyn_rec: Vec<Vec<Z>>,
    /// Wave vectors of the star of q with the Cartesian dynamical
    /// matrices phi(3,3,nat,nat) in Ry / bohr^2.
    pub star: Vec<(Cartesian, Vec<Z>)>,
    /// Squared frequencies in Ry^2.
    pub w2: Vec<f64>,
    /// Frequencies in THz and cm^-1.
    pub freq: Vec<[f64; 2]>,
    /// Normalized displacements z(3*nat,3*nat), one column per mode.
    pub z: Vec<Z>,
    /// The symmetry of the displacement patterns and of the normal modes,
    /// None without search_sym.
    pub representations: Option<ModeRepresentations>,
}

/// Set up and initialize the phonon variables of one q point.
pub fn initialize_ph<'a>(
    ions: &'a mut StationaryIons,
    scf: &'a ScfResult,
    vrs: &'a [f64],
    input: &PhononInput,
    noinv: bool,
) -> Result<Phonon<'a>> {
    let state = &scf.state;
    let mut ph = Phonon::phq_setup(
        ions,
        &state.evc,
        &state.solver.e,
        vrs,
        &state.rho,
        &state.wg,
        state.ef,
        input,
        noinv,
    )?;
    ph.phq_init()?;
    Ok(ph)
}

/// The phonon calculation at the q point of the input.
pub fn do_phonon(
    ions: &mut StationaryIons,
    scf: &ScfResult,
    input: &PhononInput,
    noinv: bool,
) -> Result<PhononOutput> {
    // The converged ground state holds the potential of its output
    // density, which is what read_file rebuilds from the saved density.
    let vrs = ions.set_vrs(&scf.potential.v)?;
    let mut ph = initialize_ph(ions, scf, &vrs, input, noinv)?;
    let dyn0 = ph.dyn_rec.clone();
    let (iterations, dyn_rec) = ph.phqscf()?;
    let (star, w2, freq, z) = ph.dynmatrix_new()?;
    Ok(PhononOutput {
        title: input.title.clone(),
        xq: input.xq,
        alpha: ph.alpha,
        nsymq: ph.control.nsymq,
        minus_q: ph.control.minus_q,
        npert: ph.npert.clone(),
        u: ph.u.clone(),
        dyn0,
        iterations,
        dyn_rec,
        star,
        w2,
        freq,
        z,
        representations: ph.representations.take(),
    })
}

/// Phonon frequencies and dynamical matrix from a converged ground state
/// and the text of a ph.x input. A gradient-corrected functional keeps the
/// lower density thresholds of the response in ions afterwards.
pub fn phonon(
    ions: &mut StationaryIons,
    scf: &ScfResult,
    text: &str,
    noinv: bool,
) -> Result<PhononOutput> {
    if !scf.converged {
        return Err("phonon: the ground state is not converged".into());
    }
    let mut amass = ions.amass.clone();
    amass.resize(ions.species.len(), 0.0);
    let input = phq_readin(text, &amass)?;
    do_phonon(ions, scf, &input, noinv)
}

#[cfg(test)]
mod tests {
    use super::*;

    const INPUT: &str = "phonons at the zone center\n &inputph\n  prefix='crystal', \
        outdir='./', fildyn='dyn.xml',\n  tr2_ph=1.0d-14, alpha_mix(1)=0.5, amass(2)=3.0\n /\n\
        0.0 0.0 0.0\n";

    #[test]
    fn title_namelist_defaults_and_the_q_point_are_read_in_order() {
        let input = phq_readin(INPUT, &[28.0, 16.0]).unwrap();
        assert_eq!(input.title, "phonons at the zone center");
        assert_eq!(input.tr2_ph, 1.0e-14);
        assert_eq!(input.alpha_mix.len(), maxter);
        assert_eq!(input.alpha_mix[..2], [0.5, 0.0]);
        assert_eq!((input.niter_ph, input.nmix_ph), (maxter, 4));
        assert!(input.search_sym && input.lgamma);
        assert_eq!(input.fildyn, "dyn.xml");
        assert_eq!(input.amass, [28.0, 3.0]);
        assert_eq!(input.xq, [0.0; 3]);
    }

    #[test]
    fn a_missing_title_falls_back_to_the_default_and_keeps_the_namelist() {
        let text = "&INPUTPH tr2_ph=1.0e-10 /\n0.5, 0.0 0.0\n";
        let input = phq_readin(text, &[1.0]).unwrap();
        assert_eq!(input.title, "default");
        assert_eq!(input.tr2_ph, 1.0e-10);
        assert_eq!(input.fildyn, "matdyn");
        assert_eq!(input.xq, [0.5, 0.0, 0.0]);
        assert!(!input.lgamma);
    }

    #[test]
    fn invalid_settings_and_unported_branches_are_rejected() {
        let with = |setting: &str| format!("title\n&inputph {setting} /\n0 0 0\n");
        for setting in [
            "tr2_ph=0.0",
            "alpha_mix(3)=1.5",
            "niter_ph=151",
            "nmix_ph=0",
            "fildyn=' '",
            "trans=.false.",
            "epsil=.true.",
            "ldisp=.true.",
            "recover=.true.",
            "amass(1)=-1.0",
            "nq1=2",
        ] {
            assert!(phq_readin(&with(setting), &[1.0]).is_err(), "{setting}");
        }
        // A species without a mass in either input.
        assert!(phq_readin(&with("tr2_ph=1.0e-12"), &[0.0]).is_err());
        assert!(phq_readin("title\n&inputph /\n0 0\n", &[1.0]).is_err());
    }
}
