//! QE 7.6 upflib/paw_variables.f90, part of Quantum ESPRESSO (the file has
//! no copyright notice of its own). GPL-2.0-or-later. Rust translation,
//! 2026-12-31.
//!
//! Constants, types and state of the one-center part of the PAW method. The
//! variables of the module belong to `Paw`, which the caller owns; okpaw is
//! a function of the species. vs_rad is needed for noncollinear
//! magnetization only, which is not ported.

#![allow(
    non_camel_case_types,
    non_upper_case_globals,
    reason = "Keep the original names"
)]

use super::compute_becsum::Becsum;
use super::electrons::Result;
use super::fft_scalar_FFTW::storage;
use super::nonlocal::{AtomicProjectors, nhm};
use super::uspp::ClebschGordan;
use crate::upf::upf_to_internal::need;
use crate::xc::dft_setting_params::DftSettingParams;

/// The energy of exchange and correlation is integrated up to
/// lm_fact*lmax_rho, or lm_fact_x*lmax_rho with a gradient correction.
pub const lm_fact: i32 = 3;
pub const lm_fact_x: i32 = 3;
/// Angular momenta added for the gradient correction.
pub const xlm: i32 = 2;
/// Algorithm of the radial derivative, 0 or 1.
pub const radial_grad_style: i32 = 0;

/// Directions that integrate the angular part of the one-center terms.
/// Arrays of harmonics have the dimensions (nx,lm_max).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct paw_radial_integrator {
    /// Number of directions.
    pub nx: usize,
    /// Weight of each direction.
    pub ww: Vec<f64>,
    pub cos_phi: Vec<f64>,
    pub sin_phi: Vec<f64>,
    pub cos_th: Vec<f64>,
    pub sin_th: Vec<f64>,
    /// Like dylmt and dylmp, for functionals with a gradient correction only.
    pub cotg_th: Vec<f64>,
    /// Largest l that is integrated correctly, including ladd.
    pub lmax: i32,
    /// Additional l for the gradient correction.
    pub ladd: i32,
    /// (lmax+1)**2
    pub lm_max: i32,
    pub ylm: Vec<f64>,
    /// ww*ylm
    pub wwylm: Vec<f64>,
    /// Components of the gradient of ylm along theta and phi.
    pub dylmt: Vec<f64>,
    pub dylmp: Vec<f64>,
}

impl paw_radial_integrator {
    /// One harmonic, or one of its derivatives, in all directions.
    pub(super) fn harmonic<'a>(&self, values: &'a [f64], lm: usize) -> &'a [f64] {
        &values[self.nx * lm..][..self.nx]
    }
}

/// Indices and dimensions of one atom. The number of beta functions belongs
/// to the arrays, and the flag ae of the original selects the small
/// component of the partial waves, which is not ported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct paw_info {
    /// Index of the atom, counted from zero.
    pub a: usize,
    /// Its type, counted from zero.
    pub t: usize,
    /// Points of the radial mesh.
    pub m: usize,
    /// lmax_rho+1, so that l**2 harmonics describe the density.
    pub l: usize,
}

/// What the PAW routines read from the modules uspp, uspp_param, atom,
/// ions_base and lsda_mod.
#[derive(Clone, Copy)]
pub struct PawAtoms<'a> {
    pub species: &'a [&'a AtomicProjectors],
    /// Species of each atom, counted from zero.
    pub ityp: &'a [usize],
    pub aa: &'a ClebschGordan,
    pub nspin: usize,
}

impl PawAtoms<'_> {
    pub(super) fn tpawp(&self, nt: usize) -> Result<bool> {
        Ok(need(self.species[nt].upf.tpawp, "tpawp")?)
    }

    /// At least one species is PAW.
    pub fn okpaw(&self) -> Result<bool> {
        for nt in 0..self.species.len() {
            if self.tpawp(nt)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Largest number of projectors of a species.
    pub fn nhm(&self) -> usize {
        nhm(self.species.iter().copied())
    }

    /// Leading dimension nhm*(nhm+1)/2 of arrays such as becsum(ijh,na,is).
    pub(super) fn leading(&self) -> usize {
        let nhm = self.nhm();
        nhm * (nhm + 1) / 2
    }

    /// Start of a column of such an array. For arrays with one more
    /// dimension ipert the last index is is+nspin*ipert.
    pub(super) fn start(&self, na: usize, is: usize) -> usize {
        self.leading() * (na + self.ityp.len() * is)
    }

    /// The columns of an atom for all spins.
    pub(super) fn columns<'b>(&self, becsum: &'b Becsum, na: usize) -> Result<Vec<&'b [f64]>> {
        storage(becsum.values.len(), self.start(0, self.nspin))?;
        Ok((0..self.nspin).map(|is| becsum.atom(na, is)).collect())
    }

    /// Only one or two collinear spin channels are ported.
    pub(super) fn check_spin(&self) -> Result<()> {
        if !matches!(self.nspin, 1 | 2) {
            return Err("PAW: noncollinear magnetization is not ported".into());
        }
        Ok(())
    }

    /// Refuse the cases that the one-center routines do not cover.
    pub(super) fn check(&self, dft: &DftSettingParams) -> Result<()> {
        self.check_spin()?;
        if dft.ismeta {
            return Err("PAW: meta-GGA functionals are not ported".into());
        }
        if dft.ishybrid {
            return Err("PAW: exact exchange (paw_exx) is not ported".into());
        }
        Ok(())
    }
}

/// The variables of the module that the initialization and the
/// self-consistency change.
#[derive(Clone, Debug, Default)]
pub struct Paw {
    pub paw_is_init: bool,
    /// To be added to the total energy to obtain the all-electron one.
    pub total_core_energy: f64,
    /// All atoms are PAW.
    pub only_paw: bool,
    /// The angular integration of each species that is PAW and present.
    pub rad: Vec<Option<paw_radial_integrator>>,
    /// Coefficients D1-~D1 of the Hartree and xc potential.
    pub ddd_paw: Becsum,
}

/// A species with analytic partial waves for the tests of the PAW modules.
#[cfg(test)]
pub(super) mod example {
    use super::*;
    use crate::fortran::FArray;
    use crate::pw::addusdens::pairs;
    use crate::pw::nonlocal::init_us_1;
    use crate::pw::random_numbers::RandomNumbers;
    use crate::pw::uspp::aainit;
    use crate::upf::pseudo_types::{pseudo_upf, reset_upf};

    const MESH: usize = 401;
    /// The partial waves vanish from this point on.
    const KKBETA: usize = 267;

    pub fn radius(i: usize) -> f64 {
        (-6.0 + 0.025 * i as f64).exp()
    }

    /// Projectors with the angular momenta lll. The number of points is odd
    /// up to both limits, so that integrals up to kkbeta and up to the end
    /// of the mesh have the same weights.
    pub fn species(lll: &[i32]) -> AtomicProjectors {
        let nbeta = lll.len();
        let r: Vec<f64> = (0..MESH).map(radius).collect();
        let vector = |values: Vec<f64>| FArray::from_vec([values.len()], [1], values).unwrap();
        let lmax = lll.iter().copied().max().unwrap();
        let mut upf = pseudo_upf::default();
        reset_upf(&mut upf);
        upf.mesh = Some(MESH as i32);
        upf.kkbeta = Some(KKBETA as i32);
        upf.xmin = Some(-6.0);
        upf.dx = Some(0.025);
        upf.zmesh = Some(1.0);
        upf.rab = Some(vector(r.iter().map(|r| 0.025 * r).collect()));
        upf.r = Some(vector(r.clone()));
        upf.nbeta = Some(nbeta as i32);
        upf.lmax = Some(lmax);
        upf.lmax_rho = Some(2 * lmax);
        upf.lll = Some(FArray::from_vec([nbeta], [1], lll.to_vec()).unwrap());
        upf.dion =
            Some(FArray::from_vec([nbeta, nbeta], [1, 1], vec![0.0; nbeta * nbeta]).unwrap());
        let mut atom = init_us_1(upf).unwrap();

        let cut = |r: f64| (1.0 - (r / radius(KKBETA - 1)).powi(2)).max(0.0).powi(3);
        let wave = |nb: usize, r: f64, tail: f64| {
            r.powi(lll[nb] + 1) * (1.0 + 0.3 * nb as f64 * r) * (-tail * r).exp() * cut(r)
        };
        let products = |tail: f64| {
            let mut values = Vec::new();
            for mb in 0..nbeta {
                for nb in 0..nbeta {
                    values.extend(r.iter().map(|&r| wave(nb, r, tail) * wave(mb, r, tail)));
                }
            }
            FArray::from_vec([MESH, nbeta, nbeta], [1; 3], values).unwrap()
        };
        let mut qfuncl = Vec::new();
        for l in 0..=2 * lmax {
            for nmb in 0..nbeta * (nbeta + 1) / 2 {
                let size = 0.1 / (1.0 + nmb as f64);
                qfuncl.extend(r.iter().map(|&r| size * r.powi(l + 2) * cut(r)));
            }
        }
        let shape = [MESH, nbeta * (nbeta + 1) / 2, 2 * lmax as usize + 1];
        let upf = &mut atom.upf;
        upf.tpawp = Some(true);
        upf.qfuncl = Some(FArray::from_vec(shape, [1, 1, 0], qfuncl).unwrap());
        upf.rho_atc = Some(vector(r.iter().map(|r| 0.3 * (-2.0 * r).exp()).collect()));
        upf.paw.ae_rho_atc = Some(vector(r.iter().map(|r| 0.9 * (-3.0 * r).exp()).collect()));
        upf.paw.pfunc = Some(products(2.0));
        upf.paw.ptfunc = Some(products(1.0));
        upf.paw.oc = Some(vector(
            (0..nbeta).map(|nb| 2.0 / (1.0 + nb as f64)).collect(),
        ));
        upf.paw.core_energy = Some(-10.0);
        atom
    }

    /// Run a test with the atoms ityp of three species. The first one is PAW
    /// with the momenta lll, the second one is PAW with one s projector and
    /// the third one is not PAW.
    pub fn with_atoms(lll: &[i32], ityp: &[usize], nspin: usize, run: impl FnOnce(PawAtoms<'_>)) {
        let (first, second) = (species(lll), species(&[0]));
        let mut third = species(&[0]);
        third.upf.tpawp = Some(false);
        let aa = aainit(first.lmaxkb + 1, &mut RandomNumbers::default()).unwrap();
        run(PawAtoms {
            species: &[&first, &second, &third],
            ityp,
            aa: &aa,
            nspin,
        });
    }

    /// Occupations with a positive density that is not spherical.
    pub fn becsum(atoms: PawAtoms<'_>) -> Becsum {
        let mut becsum = Becsum::new(atoms.nhm(), atoms.ityp.len(), atoms.nspin);
        for (na, &nt) in atoms.ityp.iter().enumerate() {
            for is in 0..atoms.nspin {
                let start = atoms.start(na, is);
                for (ijh, (ih, jh)) in pairs(atoms.species[nt].indv.len()).enumerate() {
                    becsum.values[start + ijh] = if ih == jh {
                        (1.0 + 0.1 * ih as f64) / (1.0 + 0.4 * is as f64)
                    } else {
                        0.3 * ((ijh + 3 * is + 7 * na) as f64).sin()
                    };
                }
            }
        }
        becsum
    }

    /// The local part of PBE. Unlike the interpolation of Perdew and
    /// Zunger it has no small steps, which would disturb differences.
    pub fn lda() -> DftSettingParams {
        DftSettingParams {
            iexch: 1,
            icorr: 4,
            igcx: 0,
            igcc: 0,
            ..Default::default()
        }
    }

    pub fn pbe() -> DftSettingParams {
        DftSettingParams {
            iexch: 1,
            icorr: 4,
            igcx: 3,
            igcc: 4,
            isgradient: true,
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_follow_atoms_spins_and_perturbations() {
        example::with_atoms(&[0, 1], &[0, 2, 0], 2, |atoms| {
            assert!(atoms.okpaw().unwrap());
            let other = PawAtoms {
                species: &atoms.species[2..],
                ..atoms
            };
            assert!(!other.okpaw().unwrap());
            assert_eq!((atoms.nhm(), atoms.leading()), (4, 10));
            let starts = [(1, 0), (0, 1), (2, 3)].map(|(na, is)| atoms.start(na, is));
            assert_eq!(starts, [10, 30, 110]);
        });
    }

    #[test]
    fn cases_that_are_not_ported_have_named_errors() {
        let (mut meta, mut hybrid) = (example::pbe(), example::pbe());
        (meta.ismeta, hybrid.ishybrid) = (true, true);
        let cases = [
            (4, example::pbe(), "noncollinear"),
            (1, meta, "meta-GGA"),
            (1, hybrid, "exact exchange"),
        ];
        example::with_atoms(&[0], &[0], 2, |atoms| {
            atoms.check(&example::pbe()).unwrap();
            for (nspin, dft, message) in &cases {
                let nspin = *nspin;
                let error = PawAtoms { nspin, ..atoms }.check(dft).unwrap_err();
                assert!(error.to_string().contains(message));
            }
        });
    }
}
