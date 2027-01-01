//! QE 7.6 atomic/src/ld1inc.f90, Copyright (C) 2004-2007 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The variables of the atomic program as the fields of one value, which the
//! routines receive as an argument. This part has the variables of the
//! all-electron calculation and those that write_ae_pseudo sets for its file.
//! The others, which only the test and the generation of pseudopotentials
//! use, belong here, too, when these are translated. No routine uses zeta,
//! um, du and tr_s, and they are left out.
//!
//! All arrays start at zero: the state n, the spin and the point i of the
//! original have the indices n-1, isw(n)-1 and i-1. The number of a state is
//! the first index, and the point of the grid the last one. The variable
//! average_kli_potential belongs to the module kli, and qestdin to io_global.

use super::el_config::States;
use super::ld1_parameters::{nwfsx, nwfx};
use crate::fortran::list_read::RecordFile;
use crate::fortran::stream::Result;
use crate::fortran::{FChar, extent, integer_conversion};
use crate::precision::square;
use crate::upf::atomic_number::atom_name;
use crate::upf::radial_grids::{Points, RadialError, ndmx, radial_grid_type};
use std::error::Error;
use std::io::Write;
use std::ops::Deref;

pub const lmx: usize = 3;
pub const lmx2: usize = 2 * lmx;

pub struct Ld1inc {
    //
    //    variables for the all-electron calculation
    //
    /// The main quantum number.
    pub nn: [i32; nwfx],
    /// The orbital angular momentum.
    pub ll: [i32; nwfx],
    /// The number of wavefunctions.
    pub nwf: usize,
    /// Spin of the wfc, 1 or 2. Without lsd all 1 (default).
    pub isw: [usize; nwfx],
    /// 1 (default) or 2 (with lsd).
    pub nspin: usize,
    /// The label of the states.
    pub el: [FChar<2>; nwfx],
    /// The total angular momentum.
    pub jj: [f64; nwfx],
    /// The occupations of the all-electron atom.
    pub oc: [f64; nwfx],
    /// The ionic charge.
    pub zed: f64,
    /// The number of electrons.
    pub enne: f64,
    /// Angular factors sl3(0:lmx2,0:lmx2,0:lmx2) of the exchange integrals.
    pub sl3: [[[f64; lmx2 + 1]; lmx2 + 1]; lmx2 + 1],
    /// The energies of the all-electron atom.
    pub enl: [f64; nwfx],
    /// The all-electron (dirac) wavefunctions: psi[n][0] is the major and
    /// psi[n][1] the minor component for state n.
    pub psi: Vec<[Vec<f64>; 2]>,
    /// The all-electron density, spin-up and spin-down.
    pub rho: [Vec<f64>; 2],
    // relativistic perturbative terms
    /// p^4 ("velocity") correction.
    pub evel: [f64; nwfx],
    /// Darwin term.
    pub edar: [f64; nwfx],
    /// Spin-orbit splitting.
    pub eso: [f64; nwfx],
    /// If true the state is in the core.
    pub core_state: [bool; nwfx],
    /// The parameters of the logarithmic mesh.
    pub grid: radial_grid_type,
    //
    //    the variables for computing logarithmic derivatives
    //
    /// Computes the log der of the last nld wavefunctions.
    pub nld: i32,
    /// Number of energy points.
    pub npte: i32,
    /// The radius of logarithmic derivatives.
    pub rlderiv: f64,
    /// The minimum energy.
    pub eminld: f64,
    /// The maximum energy.
    pub emaxld: f64,
    /// The deltae of energy.
    pub deld: f64,
    /// The radius of the partial wave expansion.
    pub rpwe: f64,
    //
    //   the variables which define the pseudopotential
    //
    /// The number of pseudo wavefunctions.
    pub nwfs: usize,
    /// The number of projectors.
    pub nbeta: usize,
    /// The l component considered as local.
    pub lloc: i32,
    /// Cut-off for local potential.
    pub rcloc: f64,
    /// Suggested cut-off for the charge.
    pub ecutrho: f64,
    /// Suggested cut-off for the wavefunctions.
    pub ecutwfc: f64,
    /// The ionic pseudo charge.
    pub zval: f64,
    /// The pseudo density.
    pub rhos: [Vec<f64>; 2],
    /// The maximum angular momentum.
    pub lmax: i32,
    /// If true generate or test a PAW dataset.
    pub lpaw: bool,
    //
    // for tests
    //
    /// The angular momentum of pseudopotential.
    pub llts: [i32; nwfsx],
    /// The number of pseudo wavefunctions.
    pub nwfts: usize,
    /// The pseudo wavefunctions.
    pub phits: Vec<Vec<f64>>,
    /// The occupation numbers.
    pub octs: [f64; nwfsx],
    /// The label of the states.
    pub elts: [FChar<2>; nwfsx],
    //
    //    The control of the run
    //
    /// Iteration conter.
    pub iter: i32,
    /// If 1 lsd calculation.
    pub lsd: i32,
    /// If not 0 uses self-interaction correction.
    pub isic: i32,
    /// If not 0 Latter's correction is applied.
    pub latt: i32,
    /// Control the type of run.
    pub iswitch: i32,
    /// Maximum number of wavefunctions written on the wavefunctions file.
    pub max_out_wfc: i32,
    /// 0 nonrelativistic calculation, 1 scalar relativistic calculation,
    /// 2 calculation with the full dirac equation.
    pub rel: i32,
    /// If true writes the small component on file.
    pub lsmall: bool,
    /// Compute relativistic perturbative corrections.
    pub relpert: bool,
    /// If true the all-electron calculation is frozen core.
    pub frozen_core: bool,
    /// Write the bare Coulomb potential and starting wavefunctions to X.UPF,
    /// where X is the atomic symbol.
    pub write_coulomb: bool,
    /// If true a hydrogenic atom is solved. The charge density is not
    /// computed.
    pub noscf: bool,
    /// If 'high' writes more information on output.
    pub verbosity: FChar<4>,
    /// The mixing parameter.
    pub beta: f64,
    /// The required precision of the scf.
    pub tr2: f64,
    /// The reached precision of the scf.
    pub eps0: f64,
    //
    //   the energy parameters
    //
    /// Total energy.
    pub etot: f64,
    /// Saved value of the total energy.
    pub etot0: f64,
    /// Kinetic energy.
    pub ekin: f64,
    /// Nuclear Coulomb energy.
    pub encl: f64,
    /// Hartree energy.
    pub ehrt: f64,
    /// Exchange-correlation energy.
    pub ecxc: f64,
    /// External field energy.
    pub evxt: f64,
    /// The separate energies of the core and of the valence states.
    pub core_valence: CoreValence,
    /// Hartree sic energy.
    pub dhrsic: f64,
    /// Exchange sic energy.
    pub dxcsic: f64,
    /// Total pseudopotential energy.
    pub etots: f64,
    /// Saved value of the total pseudopotential energy.
    pub etots0: f64,
    /// The core charge.
    pub rhoc: Vec<f64>,
    /// If true nlcc pseudopotential.
    pub nlcc: bool,
    //
    //  the potential for the scf
    //
    /// The coulomb potential.
    pub v0: Vec<f64>,
    /// The all-electron scf potential.
    pub vpot: [Vec<f64>; 2],
    /// The external potential.
    pub vxt: Vec<f64>,
    /// The hartree potential.
    pub vh: Vec<f64>,
    /// The exchange and correlation potential.
    pub vxc: [Vec<f64>; 2],
    /// The exchange and correlation energy.
    pub exc: Vec<f64>,
    /// The GGA exchange and correlation energy.
    pub excgga: Vec<f64>,
    /// The OEP-X potential (when needed).
    pub vx: [Vec<f64>; 2],
    pub enzero: [f64; 2],
    /// < i| Vx^{KLI}| i>, which the module kli keeps between its calls.
    pub average_kli_potential: [f64; nwfx],
    /// Kinetic energy density for metaGGA.
    pub tau: [Vec<f64>; 2],
    /// Potential for metaGGA.
    pub vtau: Vec<f64>,
    /// Potentials for SIC, without elements when they are not allocated:
    /// vsic of every state, then vsicnew, vhn1 and egc.
    pub vsic: Vec<Vec<f64>>,
    pub vsicnew: Vec<f64>,
    pub vhn1: Vec<f64>,
    pub egc: Vec<f64>,
    //
    // conversion factor
    //
    /// Conversion from Ry and eV. A value different from default can be used
    /// to reproduce results of old papers.
    pub rytoev_fact: f64,
    /// Speed of light in atomic units.
    pub cau_fact: f64,
    //
    //  file names
    //
    /// The input file, open from ld1_readin to ld1_writeout.
    pub qestdin: Option<RecordFile>,
    /// The title of the run.
    pub title: FChar<75>,
    /// The author of the pseudopotential.
    pub author: FChar<75>,
    /// Prefix for file names.
    pub prefix: FChar<240>,
    /// Output file where the pseudopot is written.
    pub file_pseudopw: FChar<256>,
    /// All-electron total charge only.
    pub file_charge: FChar<256>,
    // the following filenames are determined by "prefix", not read from input
    /// All-electron results for orbitals.
    pub file_wavefunctions: FChar<256>,
    /// All-electron logarithmic derivatives.
    pub file_logder: FChar<256>,
    //
    // vdw calculation
    //
    /// Optional variable.
    pub vdw: bool,
}

/// The energies that elsd_highv calculates for a division of the states into
/// core and valence.
#[derive(Default)]
pub struct CoreValence {
    /// Core kinetic energy.
    pub ekinc: f64,
    /// Valence kinetic energy.
    pub ekinv: f64,
    /// Nuclear Coulomb energy of valence and core.
    pub enclv: f64,
    pub enclc: f64,
    /// Valence-valence Hartree energy.
    pub ehrtvv: f64,
    /// Core-valence Hartree energy.
    pub ehrtcv: f64,
    /// Core-core Hartree energy.
    pub ehrtcc: f64,
    /// Frozen core energy calculated with all-electron char.
    pub ae_fc_energy: f64,
}

/// The variables of a module start as zeros, and the characters as blanks.
impl Default for Ld1inc {
    fn default() -> Self {
        let radial = || vec![0.0; extent(ndmx)];
        let spins = || [radial(), radial()];
        Self {
            nn: [0; nwfx],
            ll: [0; nwfx],
            nwf: 0,
            isw: [0; nwfx],
            nspin: 0,
            el: [FChar::blank(); nwfx],
            jj: [0.0; nwfx],
            oc: [0.0; nwfx],
            zed: 0.0,
            enne: 0.0,
            sl3: [[[0.0; lmx2 + 1]; lmx2 + 1]; lmx2 + 1],
            enl: [0.0; nwfx],
            psi: (0..nwfx).map(|_| spins()).collect(),
            rho: spins(),
            evel: [0.0; nwfx],
            edar: [0.0; nwfx],
            eso: [0.0; nwfx],
            core_state: [false; nwfx],
            grid: radial_grid_type::default(),
            nld: 0,
            npte: 0,
            rlderiv: 0.0,
            eminld: 0.0,
            emaxld: 0.0,
            deld: 0.0,
            rpwe: 0.0,
            nwfs: 0,
            nbeta: 0,
            lloc: 0,
            rcloc: 0.0,
            ecutrho: 0.0,
            ecutwfc: 0.0,
            zval: 0.0,
            rhos: spins(),
            lmax: 0,
            lpaw: false,
            llts: [0; nwfsx],
            nwfts: 0,
            phits: vec![radial(); nwfsx],
            octs: [0.0; nwfsx],
            elts: [FChar::blank(); nwfsx],
            iter: 0,
            lsd: 0,
            isic: 0,
            latt: 0,
            iswitch: 0,
            max_out_wfc: 0,
            rel: 0,
            lsmall: false,
            relpert: false,
            frozen_core: false,
            write_coulomb: false,
            noscf: false,
            verbosity: FChar::blank(),
            beta: 0.0,
            tr2: 0.0,
            eps0: 0.0,
            etot: 0.0,
            etot0: 0.0,
            ekin: 0.0,
            encl: 0.0,
            ehrt: 0.0,
            ecxc: 0.0,
            evxt: 0.0,
            core_valence: CoreValence::default(),
            dhrsic: 0.0,
            dxcsic: 0.0,
            etots: 0.0,
            etots0: 0.0,
            rhoc: radial(),
            nlcc: false,
            v0: radial(),
            vpot: spins(),
            vxt: radial(),
            vh: radial(),
            vxc: spins(),
            exc: radial(),
            excgga: radial(),
            vx: spins(),
            enzero: [0.0; 2],
            average_kli_potential: [0.0; nwfx],
            tau: spins(),
            vtau: radial(),
            vsic: Vec::new(),
            vsicnew: Vec::new(),
            vhn1: Vec::new(),
            egc: Vec::new(),
            rytoev_fact: 0.0,
            cau_fact: 0.0,
            qestdin: None,
            title: FChar::blank(),
            author: FChar::blank(),
            prefix: FChar::blank(),
            file_pseudopw: FChar::blank(),
            file_charge: FChar::blank(),
            file_wavefunctions: FChar::blank(),
            file_logder: FChar::blank(),
            vdw: false,
        }
    }
}

impl Ld1inc {
    /// Number of spin channels for the input value of lsd.
    pub(super) fn spin_channels(&self) -> usize {
        if self.lsd == 1 { 2 } else { 1 }
    }

    /// Each call to atom_name also reports an out-of-range nuclear charge.
    pub(super) fn atomic_symbol(&self, output: &mut impl Write) -> Result<FChar<2>> {
        let (atom, warning) = atom_name(integer_conversion(self.zed, true).unwrap_or_default());
        output.write_all(&warning)?;
        Ok(atom)
    }

    /// Is more information wanted on output?
    pub(super) fn verbose(&self) -> bool {
        self.verbosity.trimmed_bytes() == b"high"
    }

    /// The states of the atom for the routines that define or split them.
    pub(super) fn states(&mut self) -> States<'_> {
        States {
            nwf: &mut self.nwf,
            el: &mut self.el,
            nn: &mut self.nn,
            ll: &mut self.ll,
            oc: &mut self.oc,
            isw: &mut self.isw,
            jj: &mut self.jj,
        }
    }
}

/// Density on the radial grid before multiplication by the occupation.
/// SCF includes both components. SIC uses the small component only for Dirac states.
pub(super) fn orbital_density(psi: &[Vec<f64>; 2], i: usize, small: bool) -> f64 {
    let density = square(psi[0][i]);
    if small {
        density + square(psi[1][i])
    } else {
        density
    }
}

/// The fatal errors of the module radial_grids stop the program.
pub(super) fn fatal(error: RadialError) -> Box<dyn Error> {
    match error {
        RadialError::Qe(error) => {
            // All these calls use upf_error, which does not write CRASH.
            match crate::upf::error::upf_error(
                error.routine.as_bytes(),
                error.message.as_bytes(),
                error.code,
            ) {
                Err(stop) => stop.into(),
                Ok(()) => error.into(),
            }
        }
        error => error.into(),
    }
}

/// The logarithmic grid of the atom: its arrays and its parameters.
pub(super) struct LogGrid<'a> {
    arrays: Points<'a>,
    pub mesh: usize,
    pub xmin: f64,
    pub dx: f64,
}

impl<'a> Deref for LogGrid<'a> {
    type Target = Points<'a>;

    fn deref(&self) -> &Points<'a> {
        &self.arrays
    }
}

/// The values of a grid, where grid%r(i) is r[i - 1].
pub(super) fn points(grid: &radial_grid_type) -> Result<LogGrid<'_>> {
    let arrays = grid.points()?;
    let undefined = "the radial grid is not logarithmic";
    Ok(LogGrid {
        mesh: extent(arrays.mesh),
        xmin: grid.xmin.ok_or(undefined)?,
        dx: grid.dx.ok_or(undefined)?,
        arrays,
    })
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::outward::largest;
    use super::super::set_sl3::set_sl3;
    use super::*;
    use crate::upf::radial_grids::{do_mesh_gnu_reference, nullify_radial_grid};
    use crate::xc::funct::Funct;

    /// The default grid of a nonrelativistic calculation for the charge zed.
    pub fn coulomb_grid(zed: f64) -> radial_grid_type {
        let mut grid = radial_grid_type::default();
        nullify_radial_grid(&mut grid);
        do_mesh_gnu_reference(100.0, zed, &mut -7.0, 0.008, 0, &mut grid).unwrap();
        grid
    }

    /// The same grid with the potential of the nucleus.
    pub fn nucleus(zed: f64) -> (radial_grid_type, Vec<f64>) {
        let grid = coulomb_grid(zed);
        let r = points(&grid).unwrap().r.to_vec();
        (grid, r.iter().map(|r| -2.0 * zed / r).collect())
    }

    /// The potential of the density of one electron in the state 1s.
    pub fn repulsion(zed: f64, r: f64) -> f64 {
        2.0 / r * (1.0 - (-2.0 * zed * r).exp() * (1.0 + zed * r))
    }

    /// The functional with this name.
    pub fn functional(dft: &str) -> Funct {
        let mut funct = Funct::default();
        let result = funct.set_dft_from_name(dft.as_bytes(), &mut Vec::new());
        result.unwrap();
        funct
    }

    /// Two functions agree if their difference is small in comparison with
    /// the largest expected value.
    pub fn close(found: &[f64], expected: &[f64], tolerance: f64) {
        let limit = tolerance * largest(expected);
        for (i, (found, expected)) in found.iter().zip(expected).enumerate() {
            assert!((found - expected).abs() < limit, "{i}: {found} {expected}");
        }
    }

    /// The states with n = l + 1 in the potential -2 zed/r. Their
    /// wavefunctions are r**n exp(-zed r/n) times a constant.
    pub fn circular_state(zed: f64, n: i32, r: &[f64]) -> Vec<f64> {
        let factorial: f64 = (1..=2 * n).map(f64::from).product();
        let zeta = zed / f64::from(n);
        let norm = ((2.0 * zeta).powi(2 * n + 1) / factorial).sqrt();
        r.iter()
            .map(|r| norm * r.powi(n) * (-zeta * r).exp())
            .collect()
    }

    /// An atom with such states, given by n, the occupation and the spin.
    pub fn bare_atom(zed: f64, states: &[(i32, f64, usize)]) -> Ld1inc {
        let (grid, potential) = nucleus(zed);
        let r = points(&grid).unwrap().r.to_vec();
        let mut ld1 = Ld1inc {
            zed,
            grid,
            nwf: states.len(),
            ..Ld1inc::default()
        };
        set_sl3(&mut ld1.sl3, lmx);
        ld1.nspin = states.iter().map(|state| state.2).max().unwrap();
        ld1.lsd = i32::from(ld1.nspin == 2);
        for (i, &(n, oc, isw)) in states.iter().enumerate() {
            (ld1.nn[i], ld1.ll[i], ld1.oc[i], ld1.isw[i]) = (n, n - 1, oc, isw);
            ld1.enl[i] = -square(zed / f64::from(n));
            ld1.enne += oc;
            for (k, psi) in circular_state(zed, n, &r).into_iter().enumerate() {
                ld1.psi[i][0][k] = psi;
                ld1.rho[isw - 1][k] += oc * psi * psi;
            }
        }
        for vpot in &mut ld1.vpot {
            vpot[..r.len()].copy_from_slice(&potential);
        }
        ld1
    }

    #[test]
    fn the_arrays_belong_to_one_logarithmic_grid() {
        let grid = coulomb_grid(2.0);
        let grid = points(&grid).unwrap();
        // int((log(200) + 7) / 0.008) + 1 = 1538, made odd.
        assert_eq!((grid.mesh, grid.r.len()), (1539, 1539));
        assert_eq!((grid.xmin, grid.dx), (-7.0, 0.008));
        assert_eq!(grid.r[0], (-7.0_f64).exp() / 2.0);
        for i in [0, 700, 1538] {
            assert_eq!(grid.r2[i], grid.r[i] * grid.r[i]);
            assert_eq!(grid.rab[i], grid.r[i] * grid.dx);
            assert_eq!(grid.sqr[i], grid.r[i].sqrt());
            assert_eq!(grid.rm1[i], 1.0 / grid.r[i]);
        }
    }
}
