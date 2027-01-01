//! Phonons at one wave vector or on a grid of them for scalar
//! norm-conserving insulators and metals with smeared occupations, QE 7.6.
//! PHonon/PH/{phq_setup,phq_init,solve_linter,phqscf}.f90,
//! Copyright (C) 2001-2018 Quantum ESPRESSO group. PHonon/PH/do_phonon.f90,
//! Copyright (C) 2001-2013 Quantum ESPRESSO group. PHonon/PH/phonon.f90,
//! Copyright (C) 2001-2009 Quantum ESPRESSO group. PHonon/PH/initialize_ph.f90,
//! Copyright (C) 2009 Quantum ESPRESSO group. PHonon/PH/find_irrep.f90,
//! Copyright (C) 2008-2012 Quantum ESPRESSO group. PHonon/PH/setlocq.f90,
//! Copyright (C) 2023 Quantum ESPRESSO group. PHonon/PH/set_drhoc.f90,
//! Copyright (C) 2001-2016 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The ground state is passed in memory. At the zone center its bands are
//! used as they are. Another q point, or a new grid of k points, needs the
//! bands of run_nscf at k and k+q. The displacements are grouped by the
//! irreducible representations of the small group of q and the response is
//! averaged over the group. With search_sym the displacements and the
//! normal modes have the names of their representations. Without symmetry
//! every Cartesian displacement is its own representation. The dynamical
//! matrices of every q point are written to the files of the original. The
//! real wave-function algorithm of a single k point at the zone center,
//! tetrahedra, spin polarization, ultrasoft and PAW terms and restart files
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
use super::dynmatrix::write_dynmat;
use super::geometry::{Cartesian, Tensor};
use super::init_representations::{ModeRepresentations, Representations, SmallGroup};
use super::irreps::{PatternSymmetry, find_irrep_sym};
use super::phescf::ElectricField;
use super::phq_readin::{PhononInput, phq_readin};
use super::q_points::{check_initial_status, prepare_q, write_q_points, write_qplot_data};
use super::run_nscf::{Bands, run_nscf};
use super::setup_dgc::setup_dgc;
use super::sternheimer::{GroundState, ResponseBuffers};
use crate::cell::dot;
use crate::constants::{eps8, tpi};
use crate::diagnostics::QeError;
use crate::fortran::{Complex64 as Z, FChar};
use crate::precision::{complex_product, complex_real_product};
use crate::pw::cartesian_column;
use crate::pw::electrons::{Density, Result, Species, StationaryIons};
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::nonlocal::{dimension, k_plus_g, phase, product};
use crate::pw::random_numbers::RandomNumbers;
use crate::pw::rhoc_mod::{init_tab_rhc, interp_rhc};
use crate::pw::self_consistency::{EffectivePotential, ScfResult};

const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// Maximum number of iterations of the response self-consistency.
pub const maxter: usize = 150;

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
    pub name_rap_mode: Vec<FChar<15>>,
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
    /// P_c^+ x |psi> along the crystal axis ipol at record ipol*nksq + ik,
    /// empty until it is needed.
    pub(super) ebar: Vec<Vec<Z>>,
    /// Threshold of the linear systems for ebar.
    pub(super) eth_rps: f64,
    /// Effective charges zstarue0(3*nat,3) in the pattern basis, with the
    /// field along the crystal axes.
    pub zstarue0: Vec<[Z; 3]>,
    /// Atomic masses in amu, one per species.
    pub amass: Vec<f64>,
    /// Alpha used in the Ewald sum of the ionic term.
    pub alpha: f64,
    pub group: SmallGroup,
    /// The matrices of the small group of q in the pattern basis.
    pub(super) patterns: PatternSymmetry,
    pub representations: Option<ModeRepresentations>,
}

/// xk + G of the plane waves at the zero-based k point ik, in units of
/// 2 pi / alat.
pub(super) fn kplusg(ions: &StationaryIons, ik: usize) -> Result<Vec<[f64; 3]>> {
    let (xk, igk) = ions.basis.klist().plane_waves(dimension(ik + 1)?)?;
    Ok(k_plus_g(xk, igk, ions.basis.g())?.0)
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

/// Let the radial tables reach every |q+G|, which init_vlocq and set_drhoc
/// do before they interpolate. A table that is long enough does not change,
/// and neither do the elements of one that is replaced.
fn extend_tables(ions: &mut StationaryIons, xq: [f64; 3]) -> Result<()> {
    let tpiba2 = ions.tpiba2;
    let ecutrho = ions.cell.gcutm * tpiba2;
    let qmax = (tpiba2 * (xq[0].powi(2) + xq[1].powi(2) + xq[2].powi(2))).sqrt() + ecutrho.sqrt();
    let qg2 = shifted_shells(ions, xq)?.into_iter().fold(0.0, f64::max);
    let mut replaced = false;
    for sp in &mut ions.species {
        replaced |= sp.local_table.init_tab_vloc(&sp.atom, qmax)? == -1;
        if let Some(core) = &mut sp.rhocg {
            init_tab_rhc(
                &mut core.tab_rhc,
                &sp.atom,
                (tpiba2 * qg2).sqrt(),
                ions.omega,
            )?;
        }
    }
    if replaced {
        eprintln!("init_vloc: Interpolation table for Vloc re-allocated");
    }
    Ok(())
}

impl<'a> Phonon<'a> {
    /// Set the quantities that do not depend on the perturbation: the
    /// potential derivative, the occupied bands and the matrices of the
    /// small group of q on the displacement patterns.
    pub fn phq_setup(
        ions: &'a mut StationaryIons,
        evc: &'a [Z],
        et: &'a [f64],
        potential: &'a EffectivePotential,
        rho: &'a Density,
        wg: &'a [f64],
        ef: f64,
        input: &PhononInput,
        representations: Representations,
    ) -> Result<Self> {
        let nat = ions.cell.tau.len();
        let nks = ions.points.len();
        if input.amass.len() != ions.species.len() {
            return Err("phq_setup: expected one mass per species".into());
        }
        let nlcc_any = ions.species.iter().any(|sp| sp.rhocg.is_some());
        extend_tables(ions, input.xq)?;
        let dmuxc = setup_dmuxc(ions, rho)?;
        // The thresholds that setup_dgc lowers stay lowered for every later
        // evaluation of the functional.
        let mut dft = ions.dft.clone();
        let gc_lr = setup_dgc(ions, &mut dft, rho)?;
        ions.dft = dft;
        // setup_nscf has already ordered the operations at q /= 0. At the
        // zone center the group is the one of the crystal.
        let group = SmallGroup::new(ions, input.xq, input.lgamma)?;
        let mut labels = None;
        if input.search_sym {
            labels = group.mode_representations(ions)?;
        }
        let ions: &'a StationaryIons = ions;
        let ground = GroundState::new(ions, evc, et, potential, ef, input.lgamma)?;
        storage(wg.len(), product(ground.nbnd, nks)?)?;
        let grid = ions.basis.dimensions();
        let nr = [grid.nr1, grid.nr2, grid.nr3];
        let symmetry = &ions.symmetry;
        if !symmetry.check_grid_sym(nr) {
            return Err(QeError {
                routine: "phq_setup",
                message: "FFT grid incompatible with symmetry",
                code: 1,
            }
            .into());
        }
        let Representations {
            u,
            npert,
            nirr,
            name_rap_mode,
        } = representations;
        let (nsymq, minus_q) = (group.nsymq, group.minus_q);
        let view = symmetry.view();
        // At the zone center the image of q is the real part of the field.
        let response_symmetry = (nsymq > 1 || minus_q && !input.lgamma).then(|| ResponseSymmetry {
            s: symmetry.rotations()[..nsymq].to_vec(),
            ft: symmetry.translations()[..nsymq].to_vec(),
            t_rev: view.t_rev[..nsymq].to_vec(),
            gi: group.images.gi[..nsymq].to_vec(),
            gimq: group.images.gimq,
            irotmq: group.images.irotmq,
            at: *view.at,
            nr,
            upert: Vec::new(),
        });
        let context = group.context(&view, symmetry.atom_images(), input.xq)?;
        let patterns = find_irrep_sym(&context, &u, &npert, nirr)?;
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
            symmetry: response_symmetry,
            upert_mq: None,
            dmuxc,
            gc_lr,
            alpha_mix,
            niter_ph: input.niter_ph,
            nmix_ph: input.nmix_ph,
            tr2_ph: input.tr2_ph,
            convt: false,
        };
        let nmodes = 3 * nat;
        Ok(Self {
            ground,
            rho,
            wg,
            control,
            nat,
            u,
            npert,
            nirr,
            name_rap_mode,
            eigqts: vec![ZERO; nat],
            vlocq: Vec::new(),
            drc: Vec::new(),
            nlcc_any,
            becp1: Vec::new(),
            alphap: Vec::new(),
            r#dyn: vec![ZERO; nmodes * nmodes],
            dyn00: vec![ZERO; nmodes * nmodes],
            dyn_rec: vec![ZERO; nmodes * nmodes],
            ebar: Vec::new(),
            eth_rps: input.eth_rps,
            zstarue0: vec![[ZERO; 3]; nmodes],
            amass: input.amass.clone(),
            alpha: 0.0,
            group,
            patterns,
            representations: labels,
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
            self.eigqts[na] = phase(dot(xq, *tau) * tpi);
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
            let (ikk, ikq) = (self.ground.ikks(ik), self.ground.ikqs(ik));
            if ikk != ikq {
                let xk = &ions.basis.klist().xk;
                let at_k = cartesian_column(xk, dimension(ikk + 1)?)?;
                let at_kplusq = cartesian_column(xk, dimension(ikq + 1)?)?;
                let found: Cartesian = std::array::from_fn(|i| at_kplusq[i] - at_k[i]);
                if (0..3).any(|i| (xq[i] - found[i]).abs() > eps8) {
                    eprintln!("k points {} and {}", ikk + 1, ikq + 1);
                    eprintln!("Expected q {xq:?}, found {found:?}");
                    return Err(QeError {
                        routine: "phq_init",
                        message: "wrong order of k points",
                        code: 1,
                    }
                    .into());
                }
            }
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

    /// Run dfpt_kernel from its first iteration for the bare perturbations
    /// in buffers. control.convt reports convergence.
    pub(super) fn iterate_response(
        &mut self,
        dfpt_data: &mut dfpt_data_type,
        buffers: &mut ResponseBuffers,
    ) -> Result<Vec<Iteration>> {
        let iter0 = 0;
        self.control.convt = false;
        let mut dr2 = 0.0;
        let mut history = Vec::new();
        let mut mixer = MixPotential::default();
        dfpt_kernel(
            &self.ground,
            &mut self.control,
            &mut mixer,
            dfpt_data.npert,
            iter0,
            buffers,
            &mut dr2,
            dfpt_data,
            &mut history,
        )?;
        Ok(history)
    }

    /// Solve the response of every irreducible representation in turn and
    /// add its contribution to the dynamical matrix and, with zue, to the
    /// effective charges. Returns what the original prints at every
    /// iteration and dyn_rec after each representation.
    pub fn phqscf(&mut self, zue: bool) -> Result<(Vec<Vec<Iteration>>, Vec<Vec<Z>>)> {
        let ions = self.ground.ions;
        let nksq = self.ground.nksq();
        let size = product(self.ground.npwx(), self.ground.nbnd)?;
        let mut iterations = Vec::with_capacity(self.nirr);
        let mut records = Vec::with_capacity(self.nirr);
        let mut imode0 = 0;
        for irr in 0..self.nirr {
            let npe = usize::try_from(self.npert[irr])?;
            let mut dfpt_data = allocate_dfpt_data(ions, npe, self.control.lgamma)?;
            let upert = self.patterns.ph_set_upert_phonon(
                irr,
                npe,
                self.control.nsymq,
                self.control.minus_q,
            )?;
            self.control.set_upert(npe, upert);
            let mut buffers = ResponseBuffers::new(product(npe, nksq)?, size);
            let history = self.solve_linter(irr, imode0, &mut dfpt_data, &mut buffers)?;
            if self.control.convt {
                self.drhodv(imode0, npe, &dfpt_data.drhos, &buffers)?;
                if zue {
                    self.add_zstar_ue(imode0, npe, &buffers)?;
                }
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
        storage(buffers.dvpsi.len(), product(npe, nksq)?)?;
        for ik in 0..nksq {
            for ipert in 0..npe {
                let mode = imode0 + ipert;
                let nrec = ipert * nksq + ik;
                self.dvqpsi_us(ik, self.pattern(mode), false, &mut buffers.dvpsi[nrec])?;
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
        let history = self.iterate_response(dfpt_data, buffers)?;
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
    /// The one-based position of the q point in the list.
    pub iq: usize,
    pub xq: [f64; 3],
    /// The bands of run_nscf, None when those of the ground state are used.
    pub nscf: Option<Bands>,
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
    /// The response to an electric field, None without epsil.
    pub electric: Option<ElectricField>,
    /// Effective charges zstarue dF/dE in units of e for each atom, with
    /// the displacement as the first index. None without zue.
    pub zstarue: Option<Vec<Tensor>>,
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
    /// The names of the representations of the displacement patterns.
    pub name_rap_mode: Vec<FChar<15>>,
    /// The symmetry of the normal modes. None without search_sym and where
    /// the representations of the point group do not classify the modes.
    pub representations: Option<ModeRepresentations>,
}

/// Set up and initialize the phonon variables of one q point. The bands
/// are those of the ground state unless nscf replaces them. openfilq.f90
/// keeps the wave functions of the ground state at the zone center even
/// then, except on the k points of a new grid.
pub fn initialize_ph<'a>(
    ions: &'a mut StationaryIons,
    scf: &'a ScfResult,
    nscf: Option<&'a Bands>,
    newgrid: bool,
    potential: &'a EffectivePotential,
    input: &PhononInput,
    representations: Representations,
) -> Result<Phonon<'a>> {
    let state = &scf.state;
    let (mut evc, et, wg, ef) = match nscf {
        Some(bands) => (&bands.evc, &bands.et, &bands.wg, bands.ef),
        None => (&state.evc, &state.solver.e, &state.wg, state.ef),
    };
    if input.lgamma && !newgrid {
        evc = &state.evc;
    }
    let mut ph = Phonon::phq_setup(
        ions,
        evc,
        et,
        potential,
        &state.rho,
        wg,
        ef,
        input,
        representations,
    )?;
    ph.phq_init()?;
    Ok(ph)
}

/// The loop over the q points of the input. The list of a grid and the
/// dynamical matrices of each point go to the files that fildyn names.
/// report receives the results of each point, together with ions while it
/// holds the operations of the crystal in the order of the small group of
/// q and the k points of the response. newgrid selects its automatic grid
/// of k points. Returns the list of q points.
pub fn do_phonon(
    ions: &mut StationaryIons,
    scf: &ScfResult,
    input: &PhononInput,
    newgrid: bool,
    mut report: impl FnMut(&StationaryIons, &PhononOutput) -> Result<()>,
) -> Result<Vec<Cartesian>> {
    let mut random = RandomNumbers::default();
    let (points, representations, range) = check_initial_status(ions, input, &mut random)?;
    if input.ldisp {
        write_q_points(&input.fildyn, input.nq, &points.x_q)?;
    }
    let lgauss = ions.smearing.is_some();
    let mut omega_disp = Vec::new();
    for (iq, representations) in representations.into_iter().enumerate() {
        if !range.contains(&iq) {
            continue;
        }
        let (input, setup_pw) = prepare_q(input, &points, iq, lgauss, newgrid);
        // read_file and init_run evaluate the potential of the saved
        // density. Below the thresholds that setup_dgc has lowered at an
        // earlier q point it has other gradient corrections.
        let potential = ions.set_vrs(&ions.v_of_rho(&scf.state.rho)?.v)?;
        let mut nscf = None;
        if setup_pw {
            nscf = Some(run_nscf(ions, &potential, newgrid, input.xq, &mut random)?);
        }
        let mut ph = initialize_ph(
            ions,
            scf,
            nscf.as_ref(),
            newgrid,
            &potential,
            &input,
            representations,
        )?;
        let dyn0 = ph.dyn_rec.clone();
        // The electric field perturbation precedes the phonon perturbations.
        let mut electric = None;
        if input.epsil {
            electric = Some(ph.phescf(input.zeu)?);
        }
        let (iterations, dyn_rec) = ph.phqscf(input.zue)?;
        let (star, w2, freq, z) = ph.dynmatrix_new()?;
        let mut zstarue = None;
        if input.zue {
            zstarue = Some(ph.sym_and_write_zue()?);
        }
        let output = PhononOutput {
            iq: iq + 1,
            xq: input.xq,
            alpha: ph.alpha,
            nsymq: ph.control.nsymq,
            minus_q: ph.control.minus_q,
            npert: ph.npert,
            u: ph.u,
            dyn0,
            electric,
            zstarue,
            iterations,
            dyn_rec,
            star,
            w2,
            freq,
            z,
            name_rap_mode: ph.name_rap_mode,
            representations: ph.representations,
            nscf,
        };
        write_dynmat(ions, &input, &output)?;
        report(ions, &output)?;
        omega_disp.push(output.w2);
    }
    // The original writes this file only when all q points have been done.
    if input.x_q.is_some() && omega_disp.len() == points.x_q.len() {
        write_qplot_data(&input.fildyn, &points.x_q, &omega_disp)?;
    }
    Ok(points.x_q)
}

/// Phonon frequencies and dynamical matrices from a converged ground state
/// and the text of a ph.x input, one q point after the other as do_phonon
/// describes. Afterwards ions keeps the k points of the last response and,
/// for a gradient-corrected functional, its lower density thresholds.
pub fn phonon(
    ions: &mut StationaryIons,
    scf: &ScfResult,
    text: &str,
    report: impl FnMut(&StationaryIons, &PhononOutput) -> Result<()>,
) -> Result<Vec<Cartesian>> {
    if !scf.converged {
        return Err("phonon: the ground state is not converged".into());
    }
    if ions.nspin != 1 {
        return Err("phonon: spin polarization is not ported".into());
    }
    if ions.okvan() || ions.basis.doublegrid() {
        return Err(
            "phonon: ultrasoft potentials and a density cutoff above 4*ecutwfc are not ported"
                .into(),
        );
    }
    let mut amass = ions.amass.clone();
    amass.resize(ions.species.len(), 0.0);
    let input = phq_readin(text, &amass)?;
    if input.epsil && ions.smearing.is_some() {
        return Err("phq_readin: no elec. field with metals".into());
    }
    let [nk1, nk2, nk3, k1, k2, k3] = input.new_grid;
    let newgrid = ions.start_k.reset_grid(nk1, nk2, nk3, k1, k2, k3);
    if input.lgamma && !input.nogg && ions.points.len() == 1 {
        // lgamma_gamma selects the algorithm with real wave functions.
        let xk = cartesian_column(&ions.basis.klist().xk, 1)?;
        if xk.iter().all(|x| x.abs() < 1.0e-12) {
            return Err("phq_readin: a single k point at the zone center is not ported".into());
        }
    }
    do_phonon(ions, scf, &input, newgrid, report)
}
