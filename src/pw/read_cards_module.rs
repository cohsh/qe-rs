//! Scalar SCF cards from QE 7.6 Modules/read_cards.f90.
//! Copyright (C) 2002-2023 Quantum ESPRESSO group. Original version by
//! Carlo Cavazzoni. GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::electrons::{Crystal, Result, StationaryIons};
use super::geometry::cryst_to_cart;
use super::klist::KlistState;
use super::read_namelists_module::{Namelists, number};
use super::symm_base::Symmetry;
use super::{SetCutoffContext, set_cutoff};
use crate::cell::latgen_lib;
use crate::constants::tpi;
use crate::fortran::FArray;
use crate::fortran::list_read::parse_i32;
use crate::lattice::recips;
use std::path::Path;

type Lattice = [[f64; 3]; 3];
type Records<'a> = std::vec::IntoIter<&'a str>;

fn row<'a>(input: &mut Records<'a>, n: usize) -> Result<Vec<&'a str>> {
    let fields: Vec<_> = input
        .next()
        .ok_or("missing card record")?
        .split_whitespace()
        .collect();
    if fields.len() != n {
        return Err(format!("expected {n} fields in a card record").into());
    }
    Ok(fields)
}

fn vector(fields: &[&str]) -> Result<[f64; 3]> {
    Ok([number(fields[0])?, number(fields[1])?, number(fields[2])?])
}

fn card_atomic_species(input: &mut Records<'_>) -> Result<(String, f64, String)> {
    let fields = row(input, 3)?;
    let mass = number(fields[1])?;
    if mass <= 0. {
        return Err("invalid mass".into());
    }
    Ok((fields[0].to_string(), mass, fields[2].to_string()))
}

fn card_atomic_positions(input: &mut Records<'_>, nat: usize) -> Result<Vec<(String, [f64; 3])>> {
    let mut positions = Vec::new();
    for _ in 0..nat {
        let fields = row(input, 4)?;
        positions.push((fields[0].to_string(), vector(&fields[1..])?));
    }
    Ok(positions)
}

fn card_cell_parameters(input: &mut Records<'_>) -> Result<Lattice> {
    let mut at = [[0.; 3]; 3];
    for a in &mut at {
        *a = vector(&row(input, 3)?)?;
    }
    Ok(at)
}

enum Points {
    Automatic([i32; 6]),
    Explicit(Vec<[f64; 3]>, Vec<f64>, bool),
}

fn card_kpoints(input: &mut Records<'_>, mode: &str) -> Result<Points> {
    if mode == "automatic" {
        let mut mesh = [0; 6];
        for (p, f) in mesh.iter_mut().zip(row(input, 6)?) {
            *p = parse_i32(f.as_bytes())?;
        }
        return Ok(Points::Automatic(mesh));
    }
    if !matches!(mode, "crystal" | "tpiba" | "") {
        return Err("unsupported K_POINTS convention".into());
    }
    let nks = parse_i32(row(input, 1)?[0].as_bytes())?;
    if nks > super::parameters::npk {
        return Err("too many k points".into());
    }
    if nks < 1 {
        return Err("empty K_POINTS".into());
    }
    let mut points = Vec::new();
    let mut weights = Vec::new();
    for _ in 0..nks {
        let fields = row(input, 4)?;
        points.push(vector(&fields)?);
        weights.push(number(fields[3])?);
    }
    Ok(Points::Explicit(points, weights, mode == "crystal"))
}

impl Points {
    fn grid(self, bg: &Lattice, noinv: bool, symmetry: Option<&Symmetry>) -> Result<KlistState> {
        Ok(match self {
            Self::Automatic([a, b, c, i, j, k]) => {
                Symmetry::automatic(symmetry, [a, b, c], [i, j, k], noinv, bg)?
            }
            Self::Explicit(points, weights, crystal) => {
                if symmetry.is_some() {
                    return Err("symmetry requires an automatic mesh".into());
                }
                let n = points.len();
                let mut xk = FArray::from_vec([3, n], [1, 1], points.concat())?;
                if crystal {
                    cryst_to_cart(n as i32, &mut xk, bg, 1)?;
                }
                let mut list = KlistState::new(n as i32, xk);
                list.wk = Some(FArray::from_vec([n], [1], weights)?);
                list.nkstot = Some(n as i32);
                list
            }
        })
    }
}

/// Resolve relative pseudopotential paths from the run directory, as in PW.
pub fn read_cards(text: &str, params: &Namelists, run: &Path) -> Result<StationaryIons> {
    let mut input = text
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .into_iter();
    let (mut species, mut positions, mut points, mut vectors) = (None, None, None, None);
    let mut amass = Vec::new();
    while let Some(line) = input.next() {
        let lower = line.to_ascii_lowercase();
        let mut fields = lower.split_whitespace();
        let card = fields.next().ok_or("missing card")?;
        let mode = fields
            .next()
            .unwrap_or("")
            .trim_matches(['{', '}', '(', ')']);
        if fields.next().is_some() {
            return Err("unexpected card options".into());
        }
        match card {
            "atomic_species" if species.is_none() && mode.is_empty() => {
                let mut table = Vec::new();
                for _ in 0..params.ntyp {
                    let (label, mass, file) = card_atomic_species(&mut input)?;
                    if table.iter().any(|(name, _)| name == &label) {
                        return Err("duplicate atomic species".into());
                    }
                    amass.push(mass);
                    table.push((label, run.join(&params.pseudo_dir).join(file)));
                }
                species = Some(table)
            }
            "atomic_positions" if positions.is_none() => {
                positions = Some((
                    mode.to_string(),
                    card_atomic_positions(&mut input, params.nat)?,
                ))
            }
            "k_points" if points.is_none() => points = Some(card_kpoints(&mut input, mode)?),
            "cell_parameters" if vectors.is_none() && params.ibrav == 0 && mode == "alat" => {
                vectors = Some(card_cell_parameters(&mut input)?)
            }
            _ => return Err(format!("unsupported or duplicate card {line}").into()),
        }
    }
    let mut at = if params.ibrav == 0 {
        vectors.ok_or("missing CELL_PARAMETERS alat")?
    } else {
        [[0.; 3]; 3]
    };
    let mut celldm = params.celldm;
    let lat = latgen_lib(params.ibrav, &mut celldm, &mut at);
    let alat = celldm[0];
    if lat.ierr != 0
        || !lat.errormsg.is_empty()
        || alat <= 0.
        || !lat.omega.is_finite()
        || lat.omega <= 0.
    {
        return Err("invalid crystal lattice".into());
    }
    for a in at.iter_mut().flatten() {
        *a /= alat;
    }
    let bg = recips(at[0], at[1], at[2]);
    let species = species.ok_or("missing ATOMIC_SPECIES")?;
    let (mode, atoms) = positions.ok_or("missing ATOMIC_POSITIONS")?;
    let ityp = atoms
        .iter()
        .map(|(symbol, _)| {
            species
                .iter()
                .position(|(label, _)| label == symbol)
                .ok_or("unknown atomic species")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let upf = species.into_iter().map(|(_, path)| path).collect();
    let mut tau = FArray::from_vec(
        [3, params.nat],
        [1, 1],
        atoms.into_iter().flat_map(|(_, v)| v).collect(),
    )?;
    match mode.as_str() {
        "crystal" => cryst_to_cart(params.nat as i32, &mut tau, &at, 1)?,
        "alat" | "" => (),
        "bohr" => {
            for x in tau.defined_prefix_mut(3 * params.nat)? {
                *x /= alat;
            }
        }
        _ => return Err("expected crystal, alat or bohr positions".into()),
    }
    let tau: Vec<[f64; 3]> = tau
        .as_defined_slice()?
        .chunks_exact(3)
        .map(|v| [v[0], v[1], v[2]])
        .collect();
    let points = points.ok_or("missing K_POINTS")?;
    let symmetry = if params.nosym {
        None
    } else {
        let mut group = Symmetry::crystal(at, bg, &tau, &ityp, params.nofrac)?;
        if params.allfrac {
            group.fft_fact = [1; 3];
        }
        Some(group)
    };
    let klist = points.grid(&bg, params.noinv, symmetry.as_ref())?;
    let (mut ecutwfc, mut ecutrho) = (params.ecutwfc, params.ecutrho);
    let mut cutoff = SetCutoffContext::default();
    set_cutoff(
        &mut ecutwfc,
        &mut ecutrho,
        0.,
        0.,
        0,
        0,
        0,
        0,
        0,
        0,
        &mut cutoff,
    )?;
    if cutoff.dual != 4. {
        return Err(
            "only a common dense and smooth grid with ecutrho=4*ecutwfc is supported".into(),
        );
    }
    let tpiba2 = (tpi / alat).powi(2);
    let cell = Crystal {
        input_dft: params.input_dft.clone(),
        alat,
        at,
        tau,
        ityp,
        gcutw: ecutwfc / tpiba2,
        gcutm: cutoff.dual * ecutwfc / tpiba2,
    };
    let mut ions = cell.setup(
        upf,
        params.smearing,
        params.starting_magnetization.clone(),
        params.nbnd,
        params.diago_full_acc,
        klist,
        symmetry,
        None,
    )?;
    ions.amass = amass;
    Ok(ions)
}
