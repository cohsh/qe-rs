// SPDX-License-Identifier: GPL-2.0-or-later
//! Validation process for the pure Rust functional-name table module.
use qe_rs::fortran::FChar;
use qe_rs::xc::qe_dft_list::DftList;
use std::fmt::Write as _;
use std::io::{self, Read, Write};

fn hex(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return "-".into();
    }
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(&mut output, "{byte:02X}").unwrap();
    }
    output
}
fn unhex(value: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if value == "-" {
        return Ok(Vec::new());
    }
    if value.len() % 2 != 0 {
        return Err("odd input hex length".into());
    }
    (0..value.len())
        .step_by(2)
        .map(|i| Ok(u8::from_str_radix(&value[i..i + 2], 16)?))
        .collect()
}
fn ids(words: &mut std::str::SplitWhitespace<'_>) -> Result<[i32; 6], Box<dyn std::error::Error>> {
    let mut result = [0; 6];
    for value in &mut result {
        *value = words.next().ok_or("missing ID")?.parse()?;
    }
    Ok(result)
}
fn id_text(ids: &[i32]) -> String {
    ids.iter().map(|value| format!(" {value}")).collect()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut lines = input.lines();
    let count: usize = lines.next().ok_or("missing command count")?.parse()?;
    let mut tables = DftList::default();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for step in 0..count {
        let mut words = lines.next().ok_or("missing command")?.split_whitespace();
        match words.next().ok_or("missing command kind")? {
            "T" => {
                for (family, data) in [
                    (1, tables.dft_LDAx_name.as_slice()),
                    (2, tables.dft_LDAc_name.as_slice()),
                    (3, tables.dft_GGAx_name.as_slice()),
                    (4, tables.dft_GGAc_name.as_slice()),
                    (5, tables.dft_MGGA_name.as_slice()),
                ] {
                    writeln!(out, "@@SHAPE {step} {family} 0 {}", data.len())?;
                    for (index, name) in data.iter().enumerate() {
                        writeln!(
                            out,
                            "@@TERM {step} {family} {index} {}",
                            hex(name.as_bytes())
                        )?;
                    }
                }
                writeln!(out, "@@FULL_SHAPE {step} 1 {}", tables.dft_full.len())?;
                for (i, entry) in tables.dft_full.iter().enumerate() {
                    writeln!(
                        out,
                        "@@LABEL {step} {} {} {}{}",
                        i + 1,
                        hex(entry.name.as_bytes()),
                        hex(entry.name2.as_bytes()),
                        id_text(&entry.IDs)
                    )?;
                }
            }
            "N" => {
                let name = unhex(words.next().ok_or("lookup name")?)?;
                let mut actual = [0; 8];
                for value in &mut actual {
                    *value = words.next().ok_or("seed ID")?.parse()?;
                }
                let target: &mut [i32; 6] = (&mut actual[1..7]).try_into()?;
                tables.get_IDs_from_shortname(&name, target);
                writeln!(out, "@@N {step}{}", id_text(&actual))?;
            }
            "I" => {
                let width: usize = words.next().ok_or("name width")?.parse()?;
                let name = unhex(words.next().ok_or("seed name")?)?;
                if name.len() != width {
                    return Err("seed name width mismatch".into());
                }
                let input_ids = ids(&mut words)?;
                let present: i32 = words.next().ok_or("present flag")?.parse()?;
                let seed: i32 = words.next().ok_or("seed output index")?.parse()?;
                let mut storage = vec![0xa1, 0xb2, 0xc3, 0xd4];
                storage.extend(name);
                storage.extend([0xd4, 0xc3, 0xb2, 0xa1]);
                let mut position = Some(seed);
                tables.get_shortname_from_IDs(
                    &input_ids,
                    &mut storage[4..4 + width],
                    (present != 0).then_some(&mut position),
                );
                let status = if present == 0 {
                    "ABSENT".into()
                } else {
                    position.map_or_else(|| "UNDEFINED".into(), |id| format!("DEFINED {id}"))
                };
                writeln!(
                    out,
                    "@@I {step} {} {status}{}",
                    hex(&storage),
                    id_text(&input_ids)
                )?;
            }
            "M" => {
                let index: usize = words.next().ok_or("label index")?.parse()?;
                let name = unhex(words.next().ok_or("primary name")?)?;
                let alias = unhex(words.next().ok_or("alias name")?)?;
                let new_ids = ids(&mut words)?;
                let entry = tables
                    .dft_full
                    .get_mut(index.checked_sub(1).ok_or("index 0")?)
                    .ok_or("label bounds")?;
                entry.name.assign(&name);
                entry.name2.assign(&alias);
                entry.IDs = new_ids;
                writeln!(
                    out,
                    "@@M {step} {index} {} {}{}",
                    hex(entry.name.as_bytes()),
                    hex(entry.name2.as_bytes()),
                    id_text(&entry.IDs)
                )?;
            }
            "S" => {
                let family: usize = words.next().ok_or("family")?.parse()?;
                let index: usize = words.next().ok_or("term index")?.parse()?;
                let name = unhex(words.next().ok_or("term name")?)?;
                let table = match family {
                    1 => tables.dft_LDAx_name.as_mut_slice(),
                    2 => tables.dft_LDAc_name.as_mut_slice(),
                    3 => tables.dft_GGAx_name.as_mut_slice(),
                    4 => tables.dft_GGAc_name.as_mut_slice(),
                    5 => tables.dft_MGGA_name.as_mut_slice(),
                    _ => return Err("term family bounds".into()),
                };
                let term = table.get_mut(index).ok_or("term index bounds")?;
                *term = FChar::from_bytes(&name);
                writeln!(out, "@@S {step} {family} {index} {}", hex(term.as_bytes()))?;
            }
            "R" => {
                tables = DftList::default();
                writeln!(out, "@@R {step}")?;
            }
            _ => return Err("unknown command".into()),
        }
        if words.next().is_some() {
            return Err("unexpected command tail".into());
        }
    }
    if lines.next().is_some() {
        return Err("unexpected protocol tail".into());
    }
    Ok(())
}
