//! One-center terms of the PAW method for GaAs and for a pair of As atoms on
//! the same sites: directions, D matrices, occupations, potentials,
//! symmetrizations and the linear response.
pub mod probe_values;

use probe_values::{
    complex_pairs, complex_words, fields, integer_fields, parse_values, word_record,
};
use qe_rs::fortran::Complex64;
use qe_rs::ph::irreps::PatternSymmetry;
use qe_rs::ph::symmetry::{ModeSymmetry, Symmetry as SmallGroup};
use qe_rs::pw::{
    add_paw_to_deeq::add_paw_to_deeq,
    compute_becsum::Becsum,
    d_matrix::d_matrix,
    nonlocal::{AtomicProjectors, init_us_1},
    paw_init::PAW_atomic_becsum,
    paw_symmetry::{
        PAW_desymmetrize, PAW_dumqsymmetrize, PAW_dusymmetrize, PAW_symmetrize, PAW_symmetrize_ddd,
        PawSymmetry,
    },
    paw_variables::{Paw, PawAtoms},
    random_numbers::RandomNumbers,
    read_namelists_module::StartingWfc,
    read_pseudo_mod::readpp,
    symm_base::Symmetry,
    uspp::aainit,
};
use qe_rs::xc::{dft_setting_params::DftSettingParams, dft_setting_routines::XcSettings};
use std::error::Error;
use std::path::Path;

/// The zinc blende cell, and its reciprocal vectors.
const AT: [[f64; 3]; 3] = [[-0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [-0.5, 0.5, 0.0]];
const BG: [[f64; 3]; 3] = [[-1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, -1.0]];
const TAU: [[f64; 3]; NAT] = [[0.0; 3], [0.25; 3]];

const NAT: usize = 2;
/// Projectors of Ga, the larger species, and their pairs for all atoms.
const NHM: usize = 18;
const COLUMNS: usize = NHM * (NHM + 1) / 2 * NAT;
/// Perturbations of one representation, and representations.
const NPERTX: usize = 3;
const MODES: usize = 3 * NAT;

/// Offsets of the arrays in a record. All arrays have two spin channels.
const CHANGE: usize = 14;
const OTHER: usize = CHANGE + 2 * COLUMNS;
const DBECSUM: usize = OTHER + 2 * COLUMNS;
const T: usize = DBECSUM + 2 * 2 * COLUMNS * NPERTX;
const TMQ: usize = T + 2 * NPERTX * NPERTX * 48;
const RTAU: usize = TMQ + 2 * NPERTX * NPERTX;
const WORDS: usize = RTAU + 3 * 48 * NAT;

type Row = Result<Vec<f64>, Box<dyn Error>>;

/// Append values and zeros up to the given length.
fn padded(row: &mut Vec<f64>, values: impl IntoIterator<Item = f64>, length: usize) {
    let end = row.len() + length;
    row.extend(values);
    assert!(row.len() <= end, "too many values");
    row.resize(end, 0.0);
}

/// Append an array (size,nspin,npe) in the shape (size,2,perturbations).
fn perturbed(
    row: &mut Vec<f64>,
    values: &[Complex64],
    size: usize,
    nspin: usize,
    perturbations: usize,
) {
    for ipert in 0..perturbations {
        for is in 0..2 {
            let start = size * (is + nspin * ipert);
            let channel = if is < nspin {
                values.get(start..start + size)
            } else {
                None
            };
            padded(row, complex_words(channel.unwrap_or_default()), 2 * size);
        }
    }
}

/// One species. The projectors do not depend on the PAW data, which their
/// setup may refuse.
fn species(path: &Path) -> Result<AtomicProjectors, Box<dyn Error>> {
    let mut upf = readpp(path)?;
    let tpawp = upf.tpawp.replace(false);
    let mut atom = init_us_1(upf)?;
    atom.upf.tpawp = tpawp;
    Ok(atom)
}

/// The input of one record and the state that all tasks share.
struct Record<'a> {
    v: &'a [f64],
    atoms: PawAtoms<'a>,
    dft: &'a DftSettingParams,
    paw: &'a Paw,
    symmetry: PawSymmetry<'a>,
    starting_wfc: StartingWfc,
}

impl Record<'_> {
    /// An array like becsum with the values from the given word on.
    fn becsum(&self, start: usize) -> Becsum {
        let mut becsum = Becsum::new(NHM, NAT, self.atoms.nspin);
        let length = becsum.values.len();
        becsum
            .values
            .copy_from_slice(&self.v[start..start + length]);
        becsum
    }

    /// The occupations of the free atoms, and their sum with the change of
    /// the record.
    fn occupations(&self, random: &mut RandomNumbers) -> Result<(Becsum, Becsum), Box<dyn Error>> {
        let mut atomic = Becsum::default();
        PAW_atomic_becsum(
            self.atoms,
            self.symmetry,
            self.starting_wfc,
            &self.v[9..11],
            random,
            &mut atomic,
        )?;
        let mut density = self.becsum(CHANGE);
        for (density, atomic) in density.values.iter_mut().zip(&atomic.values) {
            *density += atomic;
        }
        Ok((atomic, density))
    }

    /// Dimensions, operations with their D matrices, and directions.
    fn setup(&self) -> Row {
        let (symm, d) = (self.symmetry.symm, self.symmetry.d);
        let mut row = Vec::new();
        for (sp, rad) in self.atoms.species.iter().zip(&self.paw.rad) {
            row.push(sp.indv.len() as f64);
            for value in [sp.upf.lmax_rho, sp.upf.kkbeta, sp.upf.mesh] {
                row.push(f64::from(value.ok_or("undefined dimension")?));
            }
            let angular = rad.as_ref().map_or([0; 4], |rad| {
                [rad.lmax, rad.ladd, rad.lm_max, rad.nx as i32]
            });
            row.extend(angular.map(f64::from));
        }
        row.extend([self.atoms.nhm() as f64, symm.nsym as f64]);
        for images in symm.atom_images() {
            padded(
                &mut row,
                images[..symm.nsym].iter().map(|&x| f64::from(x)),
                48,
            );
        }
        let elements = symm.rotations().iter().flatten().flatten();
        padded(&mut row, elements.map(|&x| f64::from(x)), 9 * 48);
        padded(&mut row, symm.inverses().iter().map(|&x| f64::from(x)), 48);
        for l in 1..=3 {
            let size = usize::try_from(2 * l + 1)?;
            let mut matrices = Vec::new();
            for isym in 0..symm.nsym {
                for n in 0..size {
                    matrices.extend_from_slice(d.column(l, n, isym)?);
                }
            }
            padded(&mut row, matrices, size * size * 48);
        }
        for rad in self.paw.rad.iter().flatten() {
            for values in [
                &rad.ww,
                &rad.ylm,
                &rad.wwylm,
                &rad.cos_phi,
                &rad.sin_phi,
                &rad.cos_th,
                &rad.sin_th,
                &rad.cotg_th,
            ] {
                row.extend_from_slice(values);
            }
        }
        for rad in self.paw.rad.iter().flatten() {
            row.extend_from_slice(&rad.dylmt);
            row.extend_from_slice(&rad.dylmp);
        }
        Ok(row)
    }

    /// Potentials and energies of the atomic occupations and of the changed
    /// ones, scalar products, and symmetrizations.
    fn state(&self, random: &mut RandomNumbers) -> Row {
        let (atoms, symmetry, paw) = (self.atoms, self.symmetry, self.paw);
        let (atomic, density) = self.occupations(random)?;
        let other = self.becsum(OTHER);
        let potentials = [
            paw.PAW_potential(atoms, self.dft, &atomic)?,
            paw.PAW_potential(atoms, self.dft, &density)?,
        ];
        let overlaps = [
            paw.PAW_ddot(atoms, &atomic, &density)?,
            paw.PAW_ddot(atoms, &other, &density)?,
        ];
        let mut symmetrized = density;
        PAW_symmetrize(atoms, symmetry, &mut symmetrized)?;
        let mut ddd = other.clone();
        PAW_symmetrize_ddd(atoms, symmetry, &mut ddd)?;

        let mut row = Vec::new();
        padded(&mut row, atomic.values, 2 * COLUMNS);
        for potential in &potentials {
            padded(&mut row, potential.d.values.clone(), 2 * COLUMNS);
        }
        row.push(paw.total_core_energy);
        for potential in &potentials {
            row.push(potential.energy);
            // e_cmp(nat,H:XC,AE:PS)
            for i_what in 0..2 {
                for term in 0..2 {
                    row.extend(potential.e_cmp.iter().map(|e_cmp| e_cmp[term][i_what]));
                }
            }
        }
        row.extend(overlaps);
        padded(&mut row, symmetrized.values, 2 * COLUMNS);
        padded(&mut row, ddd.values, 2 * COLUMNS);

        let mut deeq = Vec::new();
        for is in 1..=atoms.nspin {
            for na in 1..=NAT {
                for jh in 1..=NHM {
                    let block = 0.5 * na as f64 + 0.25 * is as f64;
                    deeq.extend((1..=NHM).map(|ih| (ih * jh) as f64 + block));
                }
            }
        }
        add_paw_to_deeq(atoms, &other, &mut deeq)?;
        padded(&mut row, deeq, 2 * NHM * NHM * NAT);
        Ok(row)
    }

    /// The change of the coefficients D, and the symmetrizations of a change
    /// of the occupations.
    fn response(&self, random: &mut RandomNumbers, [npe, irr, nsymq, irotmq]: [i32; 4]) -> Row {
        let (v, atoms, symmetry) = (self.v, self.atoms, self.symmetry);
        let (nspin, symm) = (atoms.nspin, symmetry.symm);
        let (npe, irr) = (usize::try_from(npe)?, usize::try_from(irr - 1)?);
        let (_, density) = self.occupations(random)?;
        let changes = complex_pairs::<f64>(&v[DBECSUM..T]);
        // The spin channels and perturbations in use.
        let dbecsum = |npe: usize| -> Vec<Complex64> {
            let perturbations = changes.chunks_exact(2 * COLUMNS).take(npe);
            perturbations
                .flat_map(|change| change[..nspin * COLUMNS].iter().copied())
                .collect()
        };
        let n = npe.min(2);
        let int3 = self
            .paw
            .PAW_dpotential(atoms, self.dft, &dbecsum(n), &density, n)?;
        let mut row = Vec::new();
        perturbed(&mut row, &int3, NHM * NHM * NAT, nspin, 2);

        let mut field = dbecsum(NPERTX);
        PAW_desymmetrize(atoms, symmetry, &mut field)?;
        perturbed(&mut row, &field, COLUMNS, nspin, NPERTX);

        // Only the matrices of the representation irr differ from zero.
        let mut patterns = PatternSymmetry {
            npertx: NPERTX,
            t: vec![Complex64::default(); NPERTX * NPERTX * 48 * MODES],
            tmq: vec![Complex64::default(); NPERTX * NPERTX * MODES],
        };
        let (t, tmq) = (
            complex_pairs::<f64>(&v[T..TMQ]),
            complex_pairs::<f64>(&v[TMQ..RTAU]),
        );
        let (first, first_mq) = (
            patterns.t_index(0, 0, 0, irr),
            patterns.tmq_index(0, 0, irr),
        );
        patterns.t[first..first + t.len()].copy_from_slice(&t);
        patterns.tmq[first_mq..first_mq + tmq.len()].copy_from_slice(&tmq);
        let mut s = [[[0; 3]; 3]; 48];
        s[..symm.nsym].copy_from_slice(symm.rotations());
        let mut invs = [0; 48];
        invs[..symm.nsym].copy_from_slice(symm.inverses());
        let rtau: [[[f64; 3]; 48]; NAT] = std::array::from_fn(|na| {
            std::array::from_fn(|isym| {
                std::array::from_fn(|ipol| v[RTAU + ipol + 3 * (isym + 48 * na)])
            })
        });
        let context = ModeSymmetry {
            group: &SmallGroup {
                at: &AT,
                bg: &BG,
                nsym: i32::try_from(symm.nsym)?,
                s: &s,
                invs: &invs,
                t_rev: &[0; 48],
            },
            xq: v[11..14].try_into()?,
            rtau: &rtau,
            irt: symm.atom_images(),
            nat: NAT as i32,
            nsymq,
            irotmq,
            minus_q: true,
        };
        for symmetrize in [PAW_dusymmetrize, PAW_dumqsymmetrize] {
            let mut change = dbecsum(npe);
            symmetrize(atoms, symmetry, &context, &patterns, irr, npe, &mut change)?;
            perturbed(&mut row, &change, COLUMNS, nspin, NPERTX);
        }
        Ok(row)
    }
}

fn main() -> probe_values::ProbeResult {
    let input = std::env::var_os("QE_RS_PAW_INPUT").ok_or("missing PAW input")?;
    let directory = Path::new(&input);
    let ga = species(&directory.join("Ga.upf"))?;
    let arsenic = species(&directory.join("As.upf"))?;
    // The coefficients use the random numbers of their own module.
    let lmaxkb = ga.lmaxkb.max(arsenic.lmaxkb);
    let aa = aainit(lmaxkb + 1, &mut RandomNumbers::default())?;
    let mut settings = XcSettings::new();
    settings.xclib_set_dft_from_name(b"PBE")?;
    settings.xclib_set_auxiliary_flags(false)?;
    probe_values::records(|line, _, output| {
        let words = fields::<WORDS>(line).ok_or("wrong length of a PAW record")?;
        let v = parse_values(words)?;
        let [
            task,
            structure,
            nspin,
            starting_wfc,
            seed,
            npe,
            irr,
            nsymq,
            irotmq,
        ] = integer_fields(&v[..9])?;
        let ityp = if structure == 0 { [0, 1] } else { [1, 1] };
        let atoms = PawAtoms {
            species: &[&ga, &arsenic],
            ityp: &ityp,
            aa: &aa,
            nspin: usize::try_from(nspin)?,
        };
        let dft = &settings.params;
        let mut paw = Paw::default();
        paw.PAW_init_onecenter(atoms, dft)?;
        let symm = Symmetry::crystal(AT, BG, &TAU, &ityp, false)?;
        let mut random = RandomNumbers::default();
        random.randy(Some(seed));
        let d = d_matrix(&symm, &mut random)?;
        let record = Record {
            v: &v,
            atoms,
            dft,
            paw: &paw,
            symmetry: PawSymmetry {
                symm: &symm,
                d: &d,
                colin_mag: 0,
            },
            starting_wfc: match starting_wfc {
                0 => StartingWfc::Atomic,
                1 => StartingWfc::AtomicRandom,
                2 => StartingWfc::Random,
                _ => return Err("unknown starting_wfc".into()),
            },
        };
        let row = match task {
            0 => record.setup()?,
            1 => record.state(&mut random)?,
            2 => record.response(&mut random, [npe, irr, nsymq, irotmq])?,
            _ => return Err("unknown PAW task".into()),
        };
        word_record(output, row)?;
        Ok(())
    })
}
