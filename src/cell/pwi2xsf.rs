//! QE 7.6 PW/tools/pwi2xsf.f90, adapted in QE from the pwi2xsf.f file
//! of the XCRYSDEN distribution. GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Read the preprocessed SYSTEM namelist and source-order image cards.
//! The input and historical bohr conversion belong to the converter.
#![allow(
    non_snake_case,
    non_upper_case_globals,
    reason = "Keep PW converter spellings"
)]

use super::{
    ibrav2cell::read_system,
    latgen,
    wrappers::{real_field, write_info},
};
use crate::fortran::{
    FArray, FChar,
    formatted_write::integer_field,
    list_read::{
        ListValue::{Character, Real},
        RecordFile,
    },
    stream::{Result, reals},
    trim,
};
use crate::pw::{geometry::cryst_to_cart, read_namelists_module::Section};
use crate::upf::upf_utils::matches;
use std::io::{BufRead, Write};

const bohr: f64 = 0.52917720859;
const maxatom: usize = 10000;
const maximage: usize = 50;
type Basis = [[f64; 3]; 3];
type Atoms = Vec<(FChar<3>, [f64; 3])>;

fn string_length(word: &mut &[u8]) -> usize {
    while let Some(tail) = word.strip_prefix(b" ") {
        *word = tail;
    }
    trim(word).len()
}

fn line(input: &mut impl BufRead) -> Result<Option<Vec<u8>>> {
    let mut buffer = Vec::new();
    loop {
        buffer.clear();
        if input.read_until(b'\n', &mut buffer)? == 0 {
            return Ok(None);
        }
        let record = RecordFile::from_bytes(&buffer)
            .read_record()
            .unwrap_or_default();
        let mut word = &record[..record.len().min(120)];
        let len = string_length(&mut word);
        if len > 0 {
            return Ok(Some(word[..len].to_vec()));
        }
    }
}

fn required(input: &mut impl BufRead) -> Result<Vec<u8>> {
    line(input)?.ok_or_else(|| "missing preprocessed image record".into())
}

fn read_atoms(nat: usize, input: &mut impl BufRead) -> Result<Atoms> {
    let mut atoms = Vec::with_capacity(nat);
    for _ in 0..nat {
        let row = required(input)?;
        let mut fields = [
            Character {
                width: 3,
                value: None,
            },
            Real(None),
            Real(None),
            Real(None),
        ];
        let mut record = RecordFile::from_internal_bytes(&row);
        let status = record.read_values(&mut fields).iostat;
        let [
            Character {
                value: Some(atm), ..
            },
            Real(Some(x)),
            Real(Some(y)),
            Real(Some(z)),
        ] = fields
        else {
            return Err("missing atomic coordinates".into());
        };
        if status != 0 {
            return Err("invalid atomic coordinates".into());
        }
        atoms.push((FChar::from_bytes(&atm), [x, y, z]));
    }
    Ok(atoms)
}

#[derive(Clone, Copy)]
enum Unit {
    Alat,
    Bohr,
    Crystal,
    Angstrom,
}

fn unit(card: &[u8], default: Unit) -> Unit {
    for (label, mode) in [
        (b"ALAT".as_slice(), Unit::Alat),
        (b"BOHR", Unit::Bohr),
        (b"CRYSTAL", Unit::Crystal),
        (b"ANGSTROM", Unit::Angstrom),
    ] {
        if matches(label, card) {
            return mode;
        }
    }
    default
}

fn latgen_conventional(ibrav: i32, celldm: &[f64; 6], pv: Basis) -> Basis {
    match ibrav {
        2 | 3 | 7 | 10 | 11 => {
            let b = if matches!(ibrav, 10 | 11) {
                celldm[1]
            } else {
                1.
            };
            let c = if matches!(ibrav, 2 | 3) {
                1.
            } else {
                celldm[2]
            };
            [[1., 0., 0.], [0., b, 0.], [0., 0., c]]
        }
        _ => pv,
    }
}

fn label(out: &mut impl Write, name: &[u8], i: usize) -> Result<()> {
    out.write_all(name)?;
    out.write_all(&integer_field(i as i32, 5, None)?)?;
    out.write_all(b"\n")?;
    Ok(())
}

fn atom_count(output: &mut impl Write, nat: usize) -> Result<()> {
    for n in [nat as i32, 1] {
        output.write_all(&integer_field(n, 12, None)?)?;
    }
    output.write_all(b"\n")?;
    Ok(())
}

fn write_XSF_header(
    num_of_images: usize,
    alat: f64,
    p: Basis,
    c: Basis,
    nat: usize,
    output: &mut impl Write,
) -> Result<()> {
    if num_of_images > 1 {
        label(output, b" ANIMSTEPS ", num_of_images)?;
    }
    writeln!(output, " CRYSTAL")?;
    for (name, basis) in [("PRIMVEC", p), ("CONVVEC", c)] {
        writeln!(output, " {name}")?;
        for vector in basis {
            let [x, y, z] = vector.map(|coord| real_field(alat * coord, 15, 10));
            writeln!(output, "{x}  {y}  {z}")?;
        }
    }
    if num_of_images == 1 {
        writeln!(output, " PRIMCOORD")?;
        atom_count(output, nat)?;
    }
    Ok(())
}

fn write_image(atoms: &Atoms, output: &mut impl Write, iim: Option<usize>) -> Result<()> {
    if let Some(i) = iim {
        label(output, b" PRIMCOORD ", i)?;
        atom_count(output, atoms.len())?;
    }
    for (symbol, tau) in atoms {
        output.write_all(symbol.as_bytes())?;
        output.write_all(b"  ")?;
        output.write_all(super::wrappers::vector_line(*tau, 15, 10).as_bytes())?;
    }
    Ok(())
}

fn interpolate(images: &[Atoms], num_of_images: usize, output: &mut impl Write) -> Result<()> {
    if num_of_images == 1 {
        return write_image(&images[0], output, None);
    }
    if images.len() < 2 {
        return Err("insufficient path images".into());
    }
    // This converter uses a left-to-right Cartesian sum and linear weights,
    // whereas the NEB optimizer uses DNRM2 and normalized cubic splines.
    let mut old_dist = vec![0.; images.len()];
    let mut old_total_dist = 0.;
    for (i, pair) in images.windows(2).enumerate() {
        let mut dist = 0.;
        for ((_, left), (_, right)) in pair[0].iter().zip(&pair[1]) {
            for j in 0..3 {
                let delta = right[j] - left[j];
                dist += delta * delta;
            }
        }
        old_total_dist += dist.sqrt();
        old_dist[i + 1] = old_total_dist;
    }
    let new_dist = old_total_dist / (num_of_images - 1) as f64;
    let mut new_total_dist = 0.;
    for iim in 1..num_of_images {
        if let Some(i) = old_dist
            .windows(2)
            .position(|span| new_total_dist >= span[0] && new_total_dist < span[1] + 1.0e-10)
        {
            let length = old_dist[i + 1] - old_dist[i];
            if length == 0. {
                return Err("coincident image positions".into());
            }
            let w1 = (old_dist[i + 1] - new_total_dist) / length;
            let w2 = 1. - w1;
            let atoms = images[i]
                .iter()
                .zip(&images[i + 1])
                .map(|((name, left), (_, right))| {
                    (*name, std::array::from_fn(|j| w1 * left[j] + w2 * right[j]))
                })
                .collect();
            write_image(&atoms, output, Some(iim))?;
        }
        new_total_dist += new_dist;
    }
    write_image(&images[images.len() - 1], output, Some(num_of_images))
}

fn optional(fields: &mut Section, key: &str) -> Result<f64> {
    if fields.0.contains_key(key) {
        fields.real(key)
    } else {
        Ok(0.)
    }
}

pub fn pwi2xsf(input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    let mut fields = read_system(input)?;
    let calculation = fields
        .0
        .remove("calculation")
        .unwrap_or_else(|| "scf".to_owned());
    let path = calculation.starts_with("NEB") || calculation.starts_with("SMD");
    let nat = if fields.0.contains_key("nat") {
        usize::try_from(fields.integer("nat")?)?
    } else {
        0
    };
    if nat == 0 {
        writeln!(output, " ERROR: while reading INPUT !!!")?;
        return Ok(());
    }
    let ibrav = if fields.0.contains_key("ibrav") {
        fields.integer("ibrav")?
    } else {
        0
    };
    let num_of_images = if fields.0.contains_key("num_of_images") {
        usize::try_from(fields.integer("num_of_images")?)?
    } else {
        1
    };
    if nat > maxatom || num_of_images == 0 {
        return Err("invalid converter size".into());
    }
    let mut celldm = fields.real_array::<6>("celldm")?;
    let a = optional(&mut fields, "a")?;
    let b = optional(&mut fields, "b")?;
    let c = optional(&mut fields, "c")?;
    let cosab = optional(&mut fields, "cosab")?;
    let cosac = optional(&mut fields, "cosac")?;
    let cosbc = optional(&mut fields, "cosbc")?;
    fields.end()?;
    if celldm[0] == 0. && a != 0. {
        celldm = [a / bohr, b / a, c / a, cosab, cosac, cosbc];
    } else if celldm[0] != 0. && a != 0. {
        writeln!(output, " ERROR: do not specify both celldm and a,b,c !!!")?;
    }
    let alat = bohr * celldm[0];
    let mut pv = None;
    let mut images = Vec::new();
    let mut mode = Unit::Alat;
    while let Some(record) = line(input)? {
        if let Some(card) = record.strip_prefix(b"CELL_PARAMETERS") {
            let cell_f = match unit(card, Unit::Alat) {
                Unit::Bohr => 1. / celldm[0],
                Unit::Angstrom => 1. / alat,
                _ => 1.,
            };
            let data = reals::<9>(input)?;
            pv = Some(std::array::from_fn(|i| {
                std::array::from_fn(|j| cell_f * data[3 * i + j])
            }));
        } else if let Some(card) = record.strip_prefix(b"ATOMIC_POSITIONS") {
            mode = unit(card, Unit::Alat);
            images.clear();
            images.push(read_atoms(nat, input)?);
            if path {
                loop {
                    let last = matches(b"LAST_IMAGE", &required(input)?);
                    let record = required(input)?;
                    if let Some(card) = record.strip_prefix(b"ATOMIC_POSITIONS") {
                        mode = unit(card, mode);
                    }
                    if images.len() >= maximage {
                        return Err("too many input images".into());
                    }
                    images.push(read_atoms(nat, input)?);
                    if last {
                        break;
                    }
                }
            }
        }
    }
    if celldm[0] == 0. {
        writeln!(output, " ERROR while reading INPUT: celldm(1)==0.0d0 !!!")?;
        return Ok(());
    }
    let (pv, cv) = if ibrav != 0 {
        // QE's converter passes obsolete extra arguments to the external
        // latgen. Only the defined primitive vectors are consumed here.
        let mut p = [[0.; 3]; 3];
        for message in latgen(ibrav, &mut celldm, &mut p)?.messages {
            write_info(output, message)?;
        }
        let p = p.map(|column| column.map(|x| x / celldm[0]));
        (p, latgen_conventional(ibrav, &celldm, p))
    } else {
        let p = pv.ok_or("missing cell vectors")?;
        (p, p)
    };
    if images.is_empty() {
        return Err("missing atomic positions".into());
    }
    write_XSF_header(num_of_images, alat, pv, cv, nat, output)?;
    for atoms in &mut images {
        if let Unit::Crystal = mode {
            let points = atoms.iter().flat_map(|(_, v)| *v).collect();
            let mut tau = FArray::from_vec([3, nat], [1; 2], points)?;
            cryst_to_cart(nat as i32, &mut tau, &pv.map(|a| a.map(|x| alat * x)), 1)?;
            for ((_, v), col) in atoms
                .iter_mut()
                .zip(tau.as_defined_slice()?.chunks_exact(3))
            {
                v.copy_from_slice(col);
            }
        } else {
            let factor = match mode {
                Unit::Bohr => bohr,
                Unit::Alat => alat,
                _ => 1.,
            };
            for (_, position) in atoms {
                for x in position {
                    *x *= factor;
                }
            }
        }
    }
    interpolate(&images, num_of_images, output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_frames_retain_the_last_input_label() {
        let mut out = Vec::new();
        let atoms = |s: &str, v: f64| vec![(FChar::<3>::from(s), [v, 0., 0.])];
        interpolate(&[atoms("A", 0.), atoms("B", 1.)], 3, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text.matches(" PRIMCOORD").count(), 3);
        assert!(text.contains("A       0.5000000000"));
        assert!(text.contains("B       1.0000000000"));
    }
}
