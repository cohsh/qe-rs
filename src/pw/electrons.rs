//! Periodic scalar calculations with multiple atomic species and complex k
//! points, for norm-conserving and ultrasoft potentials.
//! PW/src/input.f90, Copyright (C) 2002-2023 Quantum ESPRESSO group.
//! PW/src/hinit1.f90, Copyright (C) 2001-2011 Quantum ESPRESSO group.
//! PW/src/weights.f90, Copyright (C) 2001-2016 Quantum ESPRESSO Foundation.
//! PW/src/wfcinit.f90, Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
//! PW/src/setup.f90, Copyright (C) 2001-2020 Quantum ESPRESSO group.
//! PW/src/{usnldiag,sum_band}.f90, Copyright (C) 2001-2024 Quantum ESPRESSO
//! Foundation. PW/src/c_bands.f90, Copyright (C) 2001-2024 Quantum ESPRESSO
//! group. PW/src/setlocal.f90, Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! The diagnostic accepts unrotated columns. Standard-input calculations
//! start from atomic orbitals, random columns or both, rotated with the
//! initial Hamiltonian.

use super::addusdens::Augmentation;
use super::compute_becsum::Becsum;
use super::d_matrix::{DMatrices, d_matrix};
use super::davidson::{DavidsonOutput, cegterg};
use super::fft_scalar_FFTW::storage;
use super::gk_sort::k_plus_g_squared;
use super::hamiltonian::{LocalHamiltonian, PlaneWaveBasis};
use super::klist::KlistState;
use super::nonlocal::{
    AtomicProjectors, AugmentationOverlap, Projectors, SiteBlock, dimension, product, s_psi,
    struc_fact,
};
use super::paw_symmetry::{PAW_symmetrize, PawSymmetry};
use super::paw_variables::{Paw, PawAtoms};
use super::random_numbers::RandomNumbers;
use super::read_namelists_module::{Smearing, StartingWfc};
use super::self_consistency::EffectivePotential;
use super::start_k::StartK;
use super::symm_base::Symmetry;
use super::vloc_mod::LocalTable;
use super::{BandGrid, FftDimensions, IntegerWeights, PwKernelError, gweights};
use crate::cell::volume;
use crate::constants::{degspin, eps8, tpi};
use crate::fortran::{Complex64 as Z, FArray};
use crate::lattice::recips;
use crate::precision::{complex_product, complex_sum, real_complex_product, scale_parts};
use std::path::{Path, PathBuf};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const CUBIC: [[f64; 3]; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

/// Independent inputs for a cubic cell. Cutoffs are in units of (2π/alat)².
/// ngm is the expected size of the complete reciprocal sphere.
#[derive(Clone, Copy)]
pub struct CubicCell {
    pub alat: f64,
    pub nr: i32,
    pub ngm: i32,
    pub gcutm: f64,
    pub gcutw: f64,
    pub tau: [f64; 3],
    pub xk: [f64; 3],
}

impl CubicCell {
    /// Small diagnostic grid. No convergence with respect to cutoff is implied.
    pub fn diagnostic() -> Self {
        Self {
            alat: 8.,
            nr: 8,
            ngm: 179,
            gcutm: 12.5,
            gcutw: 3.125,
            tau: [0.; 3],
            xk: [0.25, 0.125, 0.0625],
        }
    }

    pub fn prepare(self, upf: &Path) -> Result<StationaryIons> {
        let Self {
            alat,
            nr,
            ngm,
            gcutm,
            gcutw,
            tau,
            xk,
        } = self;
        if !alat.is_finite()
            || alat <= 0.
            || nr <= 0
            || !(nr as usize).is_power_of_two()
            || gcutm < 4. * gcutw
            || gcutm >= (0.5 * f64::from(nr)).powi(2)
            || xk.iter().chain(&tau).any(|v| !v.is_finite())
            || xk.iter().any(|v| v.abs() > 0.5)
        {
            return Err("invalid cell or insufficient density grid".into());
        }
        let start_k = StartK::init_start_k(0, 0, 0, 0, 0, 0, "tpiba", &[xk], &[1.], &CUBIC)?;
        let mut symmetry = Symmetry::crystal(CUBIC, CUBIC, &[tau], &[0], true)?;
        symmetry.apply_switches(false, true, false);
        Crystal {
            input_dft: "PZ".into(),
            ibrav: 1,
            atm: vec![String::new()],
            alat,
            at: CUBIC,
            tau: vec![tau],
            ityp: vec![0],
            gcutm,
            gcutw,
        }
        .setup(
            vec![upf.to_owned()],
            None,
            None,
            0,
            false,
            start_k,
            false,
            symmetry,
            Some((
                FftDimensions {
                    nr1: nr,
                    nr2: nr,
                    nr3: nr,
                },
                ngm,
            )),
        )
    }
}

/// Primitive vectors and Cartesian positions in units of alat.
#[derive(PartialEq)]
pub struct Crystal {
    pub input_dft: String,
    /// Index of the Bravais lattice, zero for vectors from the input.
    pub ibrav: i32,
    /// Label of each species.
    pub atm: Vec<String>,
    pub alat: f64,
    pub at: [[f64; 3]; 3],
    pub tau: Vec<[f64; 3]>,
    /// Species index for each input atom, zero-based.
    pub ityp: Vec<usize>,
    pub gcutm: f64,
    pub gcutw: f64,
}

impl Crystal {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn setup(
        self,
        upf: Vec<PathBuf>,
        smearing: Option<Smearing>,
        mut starting_magnetization: Option<Vec<f64>>,
        mut nbnd: usize,
        diago_full_acc: bool,
        start_k: StartK,
        lbands: bool,
        mut symmetry: Symmetry,
        grid: Option<(FftDimensions, i32)>,
    ) -> Result<StationaryIons> {
        if !matches!(self.input_dft.as_str(), "PZ" | "PBE") {
            return Err("supported input_dft values are PZ and PBE".into());
        }
        let mut settings = crate::xc::dft_setting_routines::XcSettings::new();
        settings.xclib_set_dft_from_name(self.input_dft.as_bytes())?;
        settings.xclib_set_auxiliary_flags(false)?;
        let omega = volume(self.alat, self.at).omega;
        if !omega.is_finite()
            || omega <= 0.
            || self.tau.is_empty()
            || self.tau.iter().flatten().any(|x| !x.is_finite())
            || self.gcutm < 4. * self.gcutw
        {
            return Err("invalid cell, positions or cutoffs".into());
        }
        let tpiba = tpi / self.alat;
        let tpiba2 = tpiba * tpiba;
        let bg = recips(self.at[0], self.at[1], self.at[2]);
        let lattice = |a: [[f64; 3]; 3]| FArray::from_vec([3, 3], [1, 1], a.concat());
        let positions = FArray::from_vec([3, self.tau.len()], [1, 1], self.tau.concat())?;
        super::geometry::check_atoms(dimension(self.tau.len())?, &positions, &bg)?;
        // nosym does not change the number nrot of rotations of the lattice.
        let nrot_ = if symmetry.nosym { 1 } else { symmetry.nrot };
        let mut klist = start_k.starting_points(nrot_, &symmetry, false)?;
        let one = normalize(&mut klist, lbands)?;
        if !one.is_finite() || one <= 0. {
            return Err("invalid k weights".into());
        }
        if !lbands {
            symmetry.irreducible_BZ(nrot_, symmetry.nsym, symmetry.time_reversal, &mut klist)?;
        }
        let nspin = if starting_magnetization.is_some() {
            2
        } else {
            1
        };
        let isk = spin_points(nspin, &mut klist)?;
        let at = lattice(self.at)?;
        let reciprocal = lattice(bg)?;
        let basis = match grid {
            Some((dims, ngm)) => {
                PlaneWaveBasis::new(&at, &reciprocal, self.gcutm, self.gcutw, dims, ngm, klist)?
            }
            None => PlaneWaveBasis::with_fft_factors(
                &at,
                &reciprocal,
                self.gcutm,
                self.gcutw,
                klist,
                Some(&symmetry.fft_fact),
            )?,
        };
        if basis.gstart() != 2 || basis.npwx() < 1 {
            return Err("missing G=0 or empty basis".into());
        }
        if !symmetry.nosym {
            symmetry.sym_rho_init(&basis)?;
        }
        let lda = basis.npwx() as usize;
        storage(self.ityp.len(), self.tau.len())?;
        if self.ityp.iter().any(|&nt| nt >= upf.len()) {
            return Err("unknown species index".into());
        }
        let qmax = (self.gcutm * tpiba2).sqrt();
        let gl = basis.gg();
        let qmax_rho = qmax.max((tpiba2 * gl.iter().copied().fold(0., f64::max)).sqrt());
        let mut species = Vec::new();
        let mut blocks = Vec::new();
        let mut nkb = 0usize;
        let mut start = 0usize;
        let mut pseudo = Vec::new();
        for (nt, file) in upf.iter().enumerate() {
            let atom = AtomicProjectors::from_upf(file, (self.gcutw * tpiba2).sqrt(), omega)?;
            pseudo.push(file.canonicalize()?);
            let zv = atom.upf.zp.ok_or("missing valence")?;
            let nh = atom.indv.len();
            let strf = vec![Z::default(); gl.len()];
            let mut count = 0;
            for (na, &ityp) in self.ityp.iter().enumerate() {
                if ityp != nt {
                    continue;
                }
                blocks.push(SiteBlock {
                    na,
                    ofsbeta: nkb,
                    nh,
                    start,
                });
                nkb = nkb.checked_add(nh).ok_or("projector count overflow")?;
                start = start
                    .checked_add(atom.dvan.len())
                    .ok_or("coupling size overflow")?;
                count += 1;
            }
            if count == 0 {
                return Err("unused atomic species".into());
            }
            let local = LocalTable::new(&atom, qmax, omega)?;
            let vloc = local.vloc_of_g(gl, tpiba2)?;
            let (rhoatg, rhocg) =
                super::rhoat_mod::density_shells(&atom, qmax_rho, omega, gl, tpiba2)?;
            species.push(Species {
                atom,
                zv,
                strf,
                vloc,
                local_table: local,
                rhoatg,
                rhocg,
            });
        }
        let lengths = [qmax, omega, tpiba];
        let augmentation = Augmentation::new(&mut species, &self.ityp, &blocks, &basis, lengths)?;
        let dvan = super::dfunct::newd_nous(&species, &self.ityp, &blocks);
        if let Some(values) = &mut starting_magnetization {
            magnetization_iosys(values, &species)?;
        }
        let nelec = self.ityp.iter().fold(0., |sum, &nt| sum + species[nt].zv);
        if !nelec.is_finite()
            || nelec <= 0.
            || nelec > 2. * lda as f64
            || smearing.is_none() && nelec % 2. != 0.
        {
            return Err("invalid valence or odd electron count with fixed occupations".into());
        }
        let min_bands = (nelec / 2.).round() as usize;
        if nbnd == 0 {
            nbnd = min_bands;
            if smearing.is_some() {
                nbnd = (nbnd + 4).max((1.2 * nelec / 2.).round() as usize);
            }
        }
        if nbnd < min_bands || nbnd > lda {
            return Err("invalid number of bands".into());
        }
        let mut ions = StationaryIons {
            cell: self,
            pseudo,
            symmetry,
            start_k,
            david: 2,
            dft: settings.params,
            bg,
            basis,
            omega,
            tpiba2,
            nelec,
            nspin,
            isk,
            starting_magnetization,
            species,
            phases: Vec::new(),
            blocks,
            dvan,
            augmentation,
            random: RandomNumbers::default(),
            nbnd,
            smearing,
            diago_full_acc,
            starting_wfc: StartingWfc::default(),
            core: None,
            points: Vec::new(),
            vltot: Vec::new(),
            v_of_0: 0.,
            amass: Vec::new(),
            paw: None,
        };
        ions.hinit1()?;
        ions.paw_init()?;
        Ok(ions)
    }
}

/// Return the sum of the k weights, which have to be nonnegative, and
/// divide them by it for a band calculation. irreducible_BZ normalizes the
/// weights of all other calculations.
fn normalize(klist: &mut KlistState, lbands: bool) -> Result<f64> {
    let nks = usize::try_from(klist.nks)?;
    let wk = klist.wk.as_mut().ok_or("missing weights")?;
    let weights = wk.defined_prefix_mut(nks)?;
    let one = weights.iter().sum::<f64>();
    if weights.iter().any(|&x| x < 0.) {
        return Err("negative k weight".into());
    }
    if lbands && one > 0. {
        for w in weights {
            *w /= one;
        }
    }
    Ok(one)
}

/// The spin channel of every k point. One channel holds two electrons per
/// band, two channels have their own k points.
fn spin_points(nspin: usize, klist: &mut KlistState) -> Result<FArray<i32, 1>> {
    if nspin == 2 {
        return Ok(klist.set_kup_and_kdw()?);
    }
    let nks = usize::try_from(klist.nks)?;
    let wk = klist.wk.as_mut().ok_or("missing weights")?;
    for w in wk.defined_prefix_mut(nks)? {
        *w *= degspin;
    }
    Ok(FArray::from_vec([nks], [1], vec![1; nks])?)
}

pub struct KPoint {
    pub projectors: Projectors,
    /// Number of plane waves.
    pub npw: usize,
}

/// The part of an effective potential for one spin channel.
#[derive(Clone, Copy)]
pub(crate) struct SpinPotential<'a> {
    pub vrs: &'a [f64],
    pub deeq: &'a [f64],
}

pub(crate) struct Species {
    pub atom: AtomicProjectors,
    pub zv: f64,
    pub strf: Vec<Z>,
    pub vloc: Vec<f64>,
    pub local_table: LocalTable,
    pub rhoatg: Vec<f64>,
    pub rhocg: Option<super::rhoat_mod::CoreShells>,
}

pub struct StationaryIons {
    pub cell: Crystal,
    pub pseudo: Vec<PathBuf>,
    pub(crate) symmetry: Symmetry,
    pub(crate) start_k: StartK,
    /// Dimension of the Davidson subspace in units of the number of bands.
    pub(crate) david: usize,
    pub(crate) dft: crate::xc::dft_setting_params::DftSettingParams,
    pub bg: [[f64; 3]; 3],
    pub basis: PlaneWaveBasis,
    pub omega: f64,
    pub tpiba2: f64,
    pub nelec: f64,
    pub nbnd: usize,
    pub smearing: Option<Smearing>,
    pub(super) diago_full_acc: bool,
    /// starting_wfc of module starting_scf, the choice made by init_wfc.
    pub starting_wfc: StartingWfc,
    pub(crate) species: Vec<Species>,
    pub(crate) blocks: Vec<SiteBlock>,
    /// The unscreened nonlocal coefficients of all atoms, in their blocks.
    pub dvan: Vec<f64>,
    pub(super) augmentation: Option<Augmentation>,
    /// The random sequence of the run, from which the starting orbitals
    /// are drawn.
    pub(super) random: RandomNumbers,
    pub(crate) phases: Vec<super::nonlocal::StructureFactors>,
    pub(crate) core: Option<Density>,
    pub nspin: usize,
    isk: FArray<i32, 1>,
    pub(super) starting_magnetization: Option<Vec<f64>>,
    /// Collinear spin channels share the same scalar projectors.
    pub points: Vec<std::rc::Rc<KPoint>>,
    pub vltot: Vec<f64>,
    pub v_of_0: f64,
    /// Atomic masses in amu from ATOMIC_SPECIES, one per species. Empty
    /// when the cell was not built from input cards.
    pub amass: Vec<f64>,
    /// The one-center integration of the PAW method and the matrices that
    /// rotate the harmonics, when a species is PAW. The coefficients
    /// ddd_paw belong to each potential.
    pub(super) paw: Option<(Paw, DMatrices)>,
}

/// In QE the convention is set once for the entire species array.
fn magnetization_iosys(values: &mut [f64], species: &[Species]) -> Result<()> {
    storage(values.len(), species.len())?;
    let absolute = values.iter().any(|v| v.abs() >= 1.);
    for (v, sp) in values.iter_mut().zip(species) {
        if absolute {
            if sp.zv == 0. {
                return Err("invalid zero-valence magnetic species".into());
            }
            *v /= sp.zv;
        }
        *v = v.clamp(-1., 1.);
    }
    Ok(())
}

/// Superpose species-resolved radial functions with the same structure
/// factors for the local potential and the two atomic densities.
pub(super) fn superpose(
    species: &[Species],
    factors: Option<&[f64]>,
    field: impl Fn(&Species) -> Option<&[f64]>,
) -> Vec<Z> {
    let mut aux = vec![Z::default(); species[0].strf.len()];
    for (nt, sp) in species.iter().enumerate() {
        if let Some(values) = field(sp) {
            for ((v, &s), &r) in aux.iter_mut().zip(&sp.strf).zip(values) {
                let z = if let Some(fac) = factors {
                    scale_parts(s, fac[nt])
                } else {
                    s
                };
                *v = complex_sum(*v, scale_parts(z, r));
            }
        }
    }
    aux
}

fn setlocal(basis: &PlaneWaveBasis, species: &[Species]) -> Result<(Vec<f64>, f64)> {
    let aux = superpose(species, None, |sp| Some(&sp.vloc));
    let v_of_0 = if basis.gg()[0] < eps8 { aux[0].re } else { 0. };
    Ok((basis.density_grid()?.rho_g2r_1spin(&aux)?, v_of_0))
}

/// Add the diagonal of one matrix between the projectors, deeq in h_diag
/// or qq_at in s_diag.
fn usnldiag_k(
    diag: &mut [f64],
    p: &Projectors,
    lda: usize,
    blocks: &[SiteBlock],
    matrix: &[f64],
) -> Result<()> {
    storage(p.vkb.len(), product(lda, p.nkb)?)?;
    for site in blocks {
        let block = site.block(matrix)?;
        for (ig, d) in diag.iter_mut().enumerate() {
            for (ikb, jkb, value) in site.pairs(block) {
                let vkb = |ikb: usize| p.vkb[ig + ikb * lda];
                let ar = complex_product(vkb(ikb), vkb(jkb).conj()).re;
                *d += value * ar;
            }
        }
    }
    Ok(())
}

/// Active charge and longitudinal magnetization columns from
/// PW/src/scf_mod.f90, Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
#[allow(non_camel_case_types, reason = "Preserve the Fortran type name")]
#[derive(Default)]
pub struct scf_type {
    pub of_r: Vec<f64>,
    pub of_g: Vec<Z>,
    /// Occupations of the projectors for the one-center terms of the PAW
    /// method: becsum, symmetrized. Empty without PAW.
    pub bec: Becsum,
}

pub use scf_type as Density;

/// The rotated columns of wfcinit and those of the previous ionic step
/// are used with the first-iteration Davidson flag.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Subspace {
    Retained,
    Diagonalize,
}

pub struct ElectronicState {
    pub solver: DavidsonOutput,
    pub evc: Vec<Z>,
    pub hpsi: Vec<Z>,
    pub spsi: Vec<Z>,
    pub wg: Vec<f64>,
    pub ef: f64,
    pub demet: f64,
    pub eband: f64,
    pub rho: Density,
    /// Occupations of the projectors with augmentation charges.
    pub becsum: Becsum,
    pub charge: f64,
}

impl StationaryIons {
    /// Update every field that depends on atomic positions, retaining
    /// the FFT and orbital bases and all radial tables at a fixed cell.
    pub(super) fn hinit1(&mut self) -> Result<()> {
        let basis = &self.basis;
        let cell = &self.cell;
        let blocks = &self.blocks;
        let species = &mut self.species;
        let phases = cell
            .tau
            .iter()
            .map(|&tau| struc_fact(tau, &self.bg, basis.mill()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for sp in species.iter_mut() {
            sp.strf.fill(Z::default());
        }
        for (&nt, phase) in cell.ityp.iter().zip(&phases) {
            for (s, &z) in species[nt].strf.iter_mut().zip(&phase.strf) {
                *s = complex_sum(*s, z);
            }
        }
        let nkb = blocks.last().map_or(0, |site| site.ofsbeta + site.nh);
        let (vltot, v_of_0) = setlocal(basis, species)?;
        let core = super::rhoat_mod::set_rhoc(basis, species)?;
        let list = basis.klist();
        let mut points = Vec::new();
        for ik in 1..=list.nks / self.nspin as i32 {
            let (xk, igk) = list.plane_waves(ik)?;
            let vkb = super::uspp_init::ProjectorSet {
                basis,
                cell,
                species,
                phases: &phases,
                blocks,
                igk,
                xk,
            }
            .columns()?;
            points.push(std::rc::Rc::new(KPoint {
                projectors: Projectors { nkb, vkb },
                npw: igk.len(),
            }));
        }
        if self.nspin == 2 {
            points.extend_from_within(..);
        }
        self.vltot = vltot;
        self.v_of_0 = v_of_0;
        self.phases = phases;
        self.core = core;
        self.points = points;
        Ok(())
    }

    /// The spin channel of a one-based k point, counted from zero.
    pub(crate) fn current_spin(&self, ik: i32) -> Result<usize> {
        Ok(usize::try_from(*self.isk.get([ik])? - 1)?)
    }

    pub(crate) fn spin_potential<'a>(
        &self,
        ik: i32,
        potential: &'a EffectivePotential,
    ) -> Result<SpinPotential<'a>> {
        let spin = self.current_spin(ik)?;
        let channel = |values: &'a [f64], n: usize| -> Result<&'a [f64]> {
            storage(values.len(), product(self.nspin, n)?)?;
            Ok(&values[spin * n..(spin + 1) * n])
        };
        Ok(SpinPotential {
            vrs: channel(&potential.vrs, self.basis.nnrs())?,
            deeq: channel(&potential.deeq, self.dvan.len())?,
        })
    }

    /// Whether a species has augmentation charges, okvan of the original.
    pub fn okvan(&self) -> bool {
        self.augmentation.is_some()
    }

    /// Whether a species is PAW, okpaw of the original.
    pub fn okpaw(&self) -> bool {
        self.paw.is_some()
    }

    /// The sum of the core energies when every atom is PAW. The original
    /// then prints the total energy with it as the all-electron energy.
    pub fn total_core_energy(&self) -> Option<f64> {
        let (paw, _) = self.paw.as_ref()?;
        paw.only_paw.then_some(paw.total_core_energy)
    }

    /// What the PAW routines read from the species and the atoms.
    fn paw_atoms<T>(&self, run: impl FnOnce(PawAtoms<'_>) -> Result<T>) -> Result<T> {
        let species: Vec<_> = self.species.iter().map(|sp| &sp.atom).collect();
        let us = self.augmentation.as_ref();
        let us = us.ok_or("PAW data without augmentation charges")?;
        run(PawAtoms {
            species: &species,
            ityp: &self.cell.ityp,
            aa: &us.aa,
            nspin: self.nspin,
        })
    }

    /// The part of setup and init_run for the PAW method. d_matrix takes
    /// its directions from the random sequence of the run, before the
    /// starting occupations and orbitals.
    fn paw_init(&mut self) -> Result<()> {
        if !self
            .species
            .iter()
            .any(|sp| sp.atom.upf.tpawp == Some(true))
        {
            return Ok(());
        }
        let d = d_matrix(&self.symmetry, &mut self.random)?;
        let mut paw = Paw::default();
        self.paw_atoms(|atoms| paw.PAW_init_onecenter(atoms, &self.dft))?;
        self.paw = Some((paw, d));
        Ok(())
    }

    /// Run with the one-center data, the atoms and the operations of the
    /// crystal. Nothing happens without PAW.
    pub(super) fn with_paw<T>(
        &self,
        run: impl FnOnce(&Paw, PawAtoms<'_>, PawSymmetry<'_>) -> Result<T>,
    ) -> Result<Option<T>> {
        let Some((paw, d)) = &self.paw else {
            return Ok(None);
        };
        // The collinear magnetic symmetry is not analysed: colin_mag=-1.
        let symmetry = PawSymmetry {
            symm: &self.symmetry,
            d,
            colin_mag: -1,
        };
        self.paw_atoms(|atoms| run(paw, atoms, symmetry)).map(Some)
    }

    /// The occupations rho%bec of the PAW method: becsum symmetrized, so
    /// that they reflect the whole Brillouin zone. Empty without PAW.
    pub(super) fn paw_bec(&self, becsum: &Becsum) -> Result<Becsum> {
        let symmetrized = self.with_paw(|_, atoms, symmetry| {
            let mut bec = becsum.clone();
            PAW_symmetrize(atoms, symmetry, &mut bec)?;
            Ok(bec)
        })?;
        Ok(symmetrized.unwrap_or_default())
    }

    /// Integrals of the augmentation charges between the projectors, None
    /// when S is the identity.
    pub(super) fn qq_at(&self) -> Option<&[f64]> {
        self.augmentation.as_ref().map(|us| us.qq_at.as_slice())
    }

    /// The diagonals h_diag and s_diag at the one-based k point ik.
    pub fn diagonals(
        &self,
        ik: i32,
        potential: &EffectivePotential,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let h = self.basis.at_k(ik, self.tpiba2)?;
        let deeq = self.spin_potential(ik, potential)?.deeq;
        self.usnldiag(&self.points[ik as usize - 1], &h, deeq)
    }

    fn usnldiag(
        &self,
        point: &KPoint,
        h: &LocalHamiltonian<'_>,
        deeq: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let lda = self.basis.npwx() as usize;
        let mut h_diag: Vec<_> = h.g2kin().iter().map(|&g| g + self.v_of_0).collect();
        let mut s_diag = vec![1.; point.npw];
        usnldiag_k(&mut h_diag, &point.projectors, lda, &self.blocks, deeq)?;
        if let Some(qq_at) = self.qq_at() {
            usnldiag_k(&mut s_diag, &point.projectors, lda, &self.blocks, qq_at)?;
        }
        Ok((h_diag, s_diag))
    }

    pub fn has_nlcc(&self) -> bool {
        self.core.is_some()
    }

    /// The operations that symmetrize the ground state, None with nosym.
    pub(crate) fn symmetry(&self) -> Option<&Symmetry> {
        (!self.symmetry.nosym).then_some(&self.symmetry)
    }

    /// Continue on the same grids with another list of k points, whose
    /// weights add up to one. The plane waves and the projectors follow the
    /// new list as in init_run.
    pub(crate) fn set_klist(&mut self, mut klist: KlistState) -> Result<()> {
        self.isk = spin_points(self.nspin, &mut klist)?;
        self.basis.set_klist(self.cell.gcutw, klist)?;
        self.hinit1()
    }

    pub(crate) fn site(&self, na: usize) -> &Species {
        &self.species[self.cell.ityp[na]]
    }

    /// Starting columns of the one-based k point ik in Fortran
    /// (npwx,n_starting_wfc) order, before rotate_wfc. All atomic orbitals
    /// are returned even if there are fewer bands, and random columns
    /// complete a shorter list. The generator continues over the k points.
    pub fn init_wfc(&self, ik: i32, nbnd: usize, random: &mut RandomNumbers) -> Result<Vec<Z>> {
        let (xk, igk) = self.basis.klist().plane_waves(ik)?;
        let lda = self.basis.npwx() as usize;
        let mut wfcatom = match self.starting_wfc {
            StartingWfc::Random => Vec::new(),
            StartingWfc::Atomic | StartingWfc::AtomicRandom => self.atomic_wfc(ik)?,
        };
        let atomic = wfcatom.len();
        let bands = product(lda, nbnd)?;
        if self.starting_wfc == StartingWfc::AtomicRandom && atomic >= bands {
            // A small randomization prevents a possible loss of states.
            for column in wfcatom.chunks_exact_mut(lda) {
                for z in &mut column[..igk.len()] {
                    let noise = real_complex_product(0.05, random_coefficient(random, 1.));
                    *z = complex_product(*z, complex_sum(Z::from_real(1.), noise));
                }
            }
        }
        wfcatom.resize(atomic.max(bands), Z::default());
        for column in wfcatom[atomic..].chunks_exact_mut(lda) {
            for (z, &iig) in column.iter_mut().zip(igk) {
                let q2 = k_plus_g_squared::<false>(&xk, self.basis.g(), || Ok(iig))?;
                *z = random_coefficient(random, q2 + 1.);
            }
        }
        Ok(wfcatom)
    }

    /// Starting orbitals (npwx,nbnd) of every k point, rotated with the
    /// given potential. A non-self-consistent run of the original starts
    /// each k point just before its diagonalization, with the same result.
    pub(crate) fn wfcinit(
        &self,
        nbnd: usize,
        potential: &EffectivePotential,
        random: &mut RandomNumbers,
    ) -> Result<Vec<Z>> {
        let mut evc = Vec::new();
        for ik in 1..=dimension(self.points.len())? {
            let wfcatom = self.init_wfc(ik, nbnd, random)?;
            evc.extend(self.rotate_wfc(ik, nbnd, &wfcatom, potential)?.0);
        }
        Ok(evc)
    }

    /// H psi and S psi at the first k point.
    pub fn apply(&self, potential: &EffectivePotential, psi: &[Z]) -> Result<[Vec<Z>; 2]> {
        self.apply_at(1, potential, psi)
    }

    /// H psi and S psi of all columns psi(npwx,m) at the one-based k point.
    pub fn apply_at(
        &self,
        ik: i32,
        potential: &EffectivePotential,
        psi: &[Z],
    ) -> Result<[Vec<Z>; 2]> {
        let h = self.basis.at_k(ik, self.tpiba2)?;
        let [mut hpsi, mut spsi] = [(); 2].map(|()| vec![Z::default(); psi.len()]);
        let lda = self.basis.npwx() as usize;
        self.action(
            &self.points[ik as usize - 1],
            &h,
            self.spin_potential(ik, potential)?,
            lda,
            psi.len() / lda,
            psi,
            &mut hpsi,
            Some(&mut spsi),
        )?;
        Ok([hpsi, spsi])
    }

    /// Serial h_psi, and s_psi with the same projections of the columns.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn action(
        &self,
        point: &KPoint,
        h: &LocalHamiltonian<'_>,
        potential: SpinPotential<'_>,
        lda: usize,
        m: usize,
        psi: &[Z],
        hpsi: &mut [Z],
        spsi: Option<&mut [Z]>,
    ) -> std::result::Result<(), PwKernelError> {
        h.h_psi(lda, m, psi, potential.vrs, hpsi)?;
        let (p, n, blocks) = (&point.projectors, point.npw, &self.blocks[..]);
        let becp;
        let mut us = None;
        if p.nkb > 0 {
            becp = p.overlaps(lda, n, m, psi)?;
            p.add_vuspsi_k(lda, n, m, hpsi, &becp, blocks, potential.deeq)?;
            us = self.qq_at().map(|qq_at| AugmentationOverlap {
                projectors: p,
                becp: &becp,
                blocks,
                qq_at,
            });
        }
        if let Some(spsi) = spsi {
            s_psi(lda, n, m, psi, spsi, us)?;
        }
        Ok(())
    }

    pub fn fixed(
        &self,
        evc: Vec<Z>,
        potential: &EffectivePotential,
        ethr: f64,
    ) -> Result<ElectronicState> {
        self.bands(evc, potential, ethr, Subspace::Diagonalize, false, &[])
    }

    /// PW/src/non_scf.f90, Copyright (C) 2001-2013 Quantum ESPRESSO group.
    /// Transfer the converged density in memory for a second k-point list.
    /// No persisted restart or occupation search is performed in bands mode.
    pub fn non_scf(
        &self,
        source: &StationaryIons,
        scf: &super::self_consistency::ScfResult,
        nbnd: usize,
        ethr: f64,
    ) -> Result<DavidsonOutput> {
        if !scf.converged
            || self.cell != source.cell
            || self.nspin != source.nspin
            || self.pseudo != source.pseudo
            || self.basis.mill().as_defined_slice()? != source.basis.mill().as_defined_slice()?
        {
            return Err(
                "bands require a converged state on the same lattice, species and density basis"
                    .into(),
            );
        }
        self.bands_from_density(&scf.state.rho, nbnd, ethr)
    }

    pub fn bands_from_density(
        &self,
        rho: &Density,
        nbnd: usize,
        ethr: f64,
    ) -> Result<DavidsonOutput> {
        let potential = self.set_vrs(&self.v_of_rho(rho)?)?;
        Ok(self
            .c_bands_nscf(nbnd, &potential, ethr, &mut self.random.clone())?
            .1)
    }

    /// The lowest nbnd states (npwx,nbnd,nks) and their energies in a fixed
    /// potential. The starting orbitals continue the given random sequence.
    pub(crate) fn c_bands_nscf(
        &self,
        nbnd: usize,
        potential: &EffectivePotential,
        ethr: f64,
        random: &mut RandomNumbers,
    ) -> Result<(Vec<Z>, DavidsonOutput)> {
        if nbnd == 0 || self.points.iter().any(|point| nbnd > point.npw / 2) {
            return Err("unsupported number of bands for this basis".into());
        }
        let mut evc = self.wfcinit(nbnd, potential, random)?;
        let solver =
            self.solve_columns(&mut evc, potential, ethr, Subspace::Retained, false, &[])?;
        Ok((evc, solver))
    }

    fn solve_columns(
        &self,
        evc: &mut [Z],
        potential: &EffectivePotential,
        ethr: f64,
        subspace: Subspace,
        lscf: bool,
        btype: &[i32],
    ) -> Result<DavidsonOutput> {
        let lda = self.basis.npwx() as usize;
        let nks = self.points.len();
        let nbnd = evc.len() / lda / nks;
        if !ethr.is_finite()
            || ethr <= 0.
            || nbnd == 0
            || nbnd < (self.nelec / 2.).round() as usize
            || !btype.is_empty() && btype.len() != nbnd * nks
            || self.points.iter().any(|p| nbnd > p.npw / 2)
            || evc.len() != lda * nbnd * nks
            || evc.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
            || [&potential.vrs, &potential.deeq]
                .into_iter()
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err("invalid initial subspace, scalar potential or threshold".into());
        }
        let mut solver = DavidsonOutput {
            e: Vec::with_capacity(nbnd * nks),
            notcnv: 0,
            dav_iter: 0,
            nhpsi: 0,
        };
        let occupied = vec![1; nbnd];
        for (i, columns) in evc.chunks_exact_mut(lda * nbnd).enumerate() {
            let types = if btype.is_empty() {
                &occupied[..]
            } else {
                &btype[i * nbnd..(i + 1) * nbnd]
            };
            let ik = dimension(i + 1)?;
            let h = self.basis.at_k(ik, self.tpiba2)?;
            let out = self.diag_bands_k(
                &self.points[i],
                &h,
                self.spin_potential(ik, potential)?,
                nbnd,
                columns,
                ethr,
                subspace != Subspace::Diagonalize,
                lscf,
                types,
            )?;
            solver.notcnv += out.notcnv;
            solver.e.extend(out.e);
            solver.dav_iter += out.dav_iter;
            solver.nhpsi += out.nhpsi;
        }
        Ok(solver)
    }

    pub(super) fn bands(
        &self,
        mut evc: Vec<Z>,
        potential: &EffectivePotential,
        ethr: f64,
        subspace: Subspace,
        lscf: bool,
        btype: &[i32],
    ) -> Result<ElectronicState> {
        let solver = self.solve_columns(&mut evc, potential, ethr, subspace, lscf, btype)?;
        let lda = self.basis.npwx() as usize;
        let nks = self.points.len();
        let nbnd = solver.e.len() / nks;
        let [mut hpsi, mut spsi] = [(); 2].map(|()| Vec::with_capacity(evc.len()));
        for (i, columns) in evc.chunks_exact(lda * nbnd).enumerate() {
            let [h, s] = self.apply_at(dimension(i + 1)?, potential, columns)?;
            hpsi.extend(h);
            spsi.extend(s);
        }
        let (wg, ef, demet) = self.weights(&solver.e)?;
        let eband = e_band(&wg, &solver.e);
        let (rho, becsum) = self.sum_band(&evc, &wg, nbnd)?;
        let charge = self.omega * rho.of_g[0].re;
        if !eband.is_finite() || !charge.is_finite() {
            return Err("nonfinite electronic state".into());
        }
        Ok(ElectronicState {
            solver,
            evc,
            hpsi,
            spsi,
            wg,
            ef,
            demet,
            eband,
            rho,
            becsum,
            charge,
        })
    }

    /// Return (wg, ef, demet) in band-major order. Both energies are in Ry.
    pub fn weights(&self, et: &[f64]) -> Result<(Vec<f64>, f64, f64)> {
        let nks = self.points.len();
        if nks == 0 || et.is_empty() || et.len() % nks != 0 || et.iter().any(|x| !x.is_finite()) {
            return Err("expected a finite spectrum at every k point".into());
        }
        let nbnd = et.len() / nks;
        let et = FArray::from_vec([nbnd, nks], [1, 1], et.to_vec())?;
        let bands = BandGrid {
            et: &et,
            nbnd: dimension(nbnd)?,
            nks: dimension(nks)?,
            wk: self.basis.klist().wk.as_ref().ok_or("missing k weight")?,
            is: 0,
            isk: &self.isk,
        };
        let mut weights = FArray::uninitialized([nbnd, nks], [1, 1])?;
        let mut state = IntegerWeights {
            noncolin: false,
            nelec: self.nelec,
            two_fermi_energies: None,
            ef: 0.,
            ef_up: 0.,
            ef_dw: 0.,
            demet: 0.,
        };
        if let Some(Smearing { degauss, ngauss }) = self.smearing {
            for warning in gweights(
                &bands,
                self.nelec,
                degauss,
                ngauss,
                &mut state.ef,
                &mut state.demet,
                &mut weights,
            )? {
                eprintln!("efermig: {warning:?}");
            }
        } else {
            state.weights(&bands, &mut weights)?;
        }
        Ok((weights.as_defined_slice()?.to_vec(), state.ef, state.demet))
    }

    /// sum_band updates the empty-state flags for the next diagonalization.
    pub(super) fn band_types(&self, wg: &[f64]) -> Result<Vec<i32>> {
        let wk = self.basis.klist().wk.as_ref().ok_or("missing k weight")?;
        let mut btype = vec![1; wg.len()];
        let nbnd = wg.len() / self.points.len();
        if !self.diago_full_acc {
            for ik in 0..self.points.len() {
                let weight = *wk.get([dimension(ik + 1)?])?;
                if weight > 0. {
                    for j in ik * nbnd..(ik + 1) * nbnd {
                        if wg[j] / weight < 0.01 {
                            btype[j] = 0;
                        }
                    }
                }
            }
        }
        Ok(btype)
    }

    /// The nbnd lowest states (npwx,nbnd) and energies in Ry of the
    /// Hamiltonian in the span of the columns psi at k point ik.
    pub(crate) fn rotate_wfc(
        &self,
        ik: i32,
        nbnd: usize,
        psi: &[Z],
        potential: &EffectivePotential,
    ) -> Result<(Vec<Z>, Vec<f64>)> {
        let [hpsi, spsi] = self.apply_at(ik, potential, psi)?;
        let lda = self.basis.npwx() as usize;
        let npw = self.points[ik as usize - 1].npw;
        let nstart = psi.len() / lda;
        let applied = [&hpsi[..], &spsi[..]];
        Ok(super::davidson::rotate_wfc_k(
            lda, npw, nstart, nbnd, psi, applied,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    fn diag_bands_k(
        &self,
        point: &KPoint,
        h: &LocalHamiltonian<'_>,
        potential: SpinPotential<'_>,
        nbnd: usize,
        evc: &mut [Z],
        ethr: f64,
        lrot: bool,
        lscf: bool,
        btype: &[i32],
    ) -> Result<DavidsonOutput> {
        let (h_diag, s_diag) = self.usnldiag(point, h, potential.deeq)?;
        for ntry in 1..=6 {
            let out = cegterg(
                |lda, m, psi, hpsi, spsi| self.action(point, h, potential, lda, m, psi, hpsi, spsi),
                self.okvan(),
                point.npw,
                self.basis.npwx() as usize,
                nbnd,
                self.david * nbnd,
                evc,
                ethr,
                btype,
                lrot,
                &h_diag,
                &s_diag,
            )?;
            if test_exit_cond(lscf, ntry, out.notcnv) {
                if !lscf && out.notcnv > 0 {
                    break;
                }
                return Ok(out);
            }
        }
        Err("Davidson did not converge".into())
    }

    /// The density of the bands with the augmentation charges, and the
    /// occupations of the projectors.
    fn sum_band(&self, evc: &[Z], wg: &[f64], nbnd: usize) -> Result<(Density, Becsum)> {
        let rho = self.sum_band_k(evc, wg, nbnd)?;
        let (becsum, bec) = self.compute_becsum(evc, wg, nbnd)?;
        let ngm = self.basis.gg().len();
        let smooth = self.basis.smooth_grid()?;
        let mut of_g = Vec::with_capacity(product(self.nspin, ngm)?);
        for channel in rho.chunks_exact(self.basis.nnrs()) {
            let start = of_g.len();
            of_g.extend(smooth.rho_r2g_1spin(channel)?);
            of_g.resize(start + ngm, Z::default());
        }
        self.addusdens(&becsum, &mut of_g)?;
        if let Some(sym) = self.symmetry() {
            for spin in of_g.chunks_exact_mut(ngm) {
                sym.sym_rho(spin)?;
            }
        }
        let of_r = self
            .basis
            .density_grid()?
            .rho_g2r_Nspin(&of_g, self.nspin)?;
        let mut result = Density { of_r, of_g, bec };
        if self.nspin == 2 {
            result.rhoz_or_updw();
        }
        Ok((result, becsum))
    }

    /// The density (nnrs,nspin) of the orbitals on their own grid. The
    /// occupations of the projectors follow in compute_becsum.
    fn sum_band_k(&self, evc: &[Z], wg: &[f64], nbnd: usize) -> Result<Vec<f64>> {
        let nnrs = self.basis.nnrs();
        let mut rho = vec![0.; product(self.nspin, nnrs)?];
        let mut psic = vec![Z::default(); nnrs];
        let lda = self.basis.npwx() as usize;
        for (i, weights) in wg.chunks_exact(nbnd).enumerate() {
            let ik = dimension(i + 1)?;
            let h = self.basis.at_k(ik, self.tpiba2)?;
            let npw = self.points[i].npw;
            let spin = self.current_spin(ik)?;
            let evc = &evc[lda * nbnd * i..lda * nbnd * (i + 1)];
            let channel = &mut rho[spin * nnrs..(spin + 1) * nnrs];
            for (column, &weight) in evc.chunks_exact(lda).zip(weights) {
                h.wave().wave_g2r(&column[..npw], &mut psic)?;
                get_rho_k(channel, weight / self.omega, &psic);
            }
        }
        Ok(rho)
    }
}

/// Random complex number of init_wfc, with a modulus below 1/damping.
fn random_coefficient(random: &mut RandomNumbers, damping: f64) -> Z {
    let rr1 = random.randy(None);
    let rr2 = random.randy(None);
    let rr1 = rr1 / damping;
    let arg = tpi * rr2;
    Z {
        re: rr1 * arg.cos(),
        im: rr1 * arg.sin(),
    }
}

/// Ordinary PW band retry rule. A provisional density may be mixed during
/// SCF. The final state still requires convergence of every occupied band.
fn test_exit_cond(lscf: bool, ntry: usize, notconv: usize) -> bool {
    !(ntry <= 5 && ((!lscf && notconv > 0) || (lscf && notconv > 5)))
}

fn get_rho_k(rho_loc: &mut [f64], w1_loc: f64, psic_loc: &[Z]) {
    for (rho, z) in rho_loc.iter_mut().zip(psic_loc) {
        *rho += w1_loc * (z.re * z.re + z.im * z.im);
    }
}

fn e_band(wg: &[f64], et: &[f64]) -> f64 {
    let mut e = 0.;
    for (&w, &energy) in wg.iter().zip(et) {
        e += w * energy;
    }
    e
}
