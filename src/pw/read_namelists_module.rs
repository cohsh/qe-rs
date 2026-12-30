//! Restricted SCF input from QE 7.6 Modules/read_namelists.f90.
//! Copyright (C) 2002-2020 Quantum ESPRESSO group. GPL-2.0-or-later.
//! Rust translation, 2026-12-30. Only scalar settings used by the
//! serial NC calculation and its file interface are accepted.

use super::electrons::Result;
use super::self_consistency::ScfControl;
use crate::fortran::list_read::{parse_f64, parse_i32, parse_logical};
use std::collections::BTreeMap;
use std::path::PathBuf;

pub struct Namelists {
    pub pseudo_dir: PathBuf,
    pub tprnfor: bool,
    pub input_dft: String,
    pub bands: Option<usize>,
    pub nat: usize,
    pub ibrav: i32,
    pub celldm: [f64; 6],
    pub ecutwfc: f64,
    pub ecutrho: f64,
    pub noinv: bool,
    pub nosym: bool,
    pub control: ScfControl,
    pub mixing_ndim: usize,
}

/// Remove comments outside quotes. Preserve slashes in quoted directory names.
pub(crate) fn records(text: &str) -> Result<String> {
    let mut clean = String::new();
    for line in text.lines() {
        let mut quote = None;
        for c in line.chars() {
            match (quote, c) {
                (None, '!') => break,
                (None, '\'' | '"') => quote = Some(c),
                (Some(q), _) if q == c => quote = None,
                _ => {}
            }
            clean.push(c);
        }
        if quote.is_some() {
            return Err("unterminated input string".into());
        }
        clean.push('\n');
    }
    Ok(clean)
}

pub(crate) struct Section(pub(crate) BTreeMap<String, String>);
impl Section {
    pub(crate) fn read(text: &mut &str, name: &str) -> Result<Self> {
        let mut fields = BTreeMap::new();
        let mut s = text
            .trim_start()
            .strip_prefix('&')
            .ok_or("expected a namelist")?;
        let n = s
            .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .ok_or("invalid namelist")?;
        if !s[..n].eq_ignore_ascii_case(name) {
            return Err(format!("expected &{name}").into());
        }
        s = &s[n..];
        loop {
            s = s.trim_start_matches(|c: char| c == ',' || c.is_whitespace());
            if let Some(tail) = s.strip_prefix('/') {
                *text = tail;
                break;
            }
            let n = s
                .find(|c: char| !c.is_ascii_alphanumeric() && !"_()".contains(c))
                .ok_or("unterminated namelist")?;
            let key = s[..n].to_ascii_lowercase();
            s = s[n..]
                .trim_start()
                .strip_prefix('=')
                .ok_or("expected '='")?
                .trim_start();
            let value = if let Some(delim @ ('\'' | '"')) = s.chars().next() {
                let end = s[1..].find(delim).ok_or("unclosed quoted value")? + 1;
                let v = &s[1..end];
                s = &s[end + 1..];
                v
            } else {
                let end = s
                    .find(|c: char| c == ',' || c == '/' || c.is_whitespace())
                    .ok_or("missing namelist end")?;
                let v = &s[..end];
                s = &s[end..];
                v
            };
            if value.is_empty() || fields.insert(key.clone(), value.to_owned()).is_some() {
                return Err(format!("missing or duplicate {key}").into());
            }
        }
        Ok(Self(fields))
    }
    pub(crate) fn required(&mut self, key: &str) -> Result<String> {
        self.0
            .remove(key)
            .ok_or_else(|| format!("required setting {key}").into())
    }
    fn fixed(&mut self, key: &str, expected: &str, required: bool) -> Result<()> {
        match self.0.remove(key) {
            Some(s) if s.eq_ignore_ascii_case(expected) => Ok(()),
            None if !required => Ok(()),
            _ => Err(format!("only {key}='{expected}' is supported").into()),
        }
    }
    pub(crate) fn integer(&mut self, key: &str) -> Result<i32> {
        Ok(parse_i32(self.required(key)?.as_bytes())?)
    }
    pub(crate) fn real(&mut self, key: &str) -> Result<f64> {
        number(&self.required(key)?)
    }
    pub(crate) fn real_array<const N: usize>(&mut self, name: &str) -> Result<[f64; N]> {
        let mut values = [0.; N];
        for (i, x) in values.iter_mut().enumerate() {
            if let Some(value) = self.0.remove(&format!("{name}({})", i + 1)) {
                *x = number(&value)?;
            }
        }
        Ok(values)
    }
    pub(crate) fn end(self) -> Result<()> {
        if let Some(k) = self.0.keys().next() {
            return Err(format!("unsupported setting {k}").into());
        }
        Ok(())
    }
}

pub(crate) fn number(s: &str) -> Result<f64> {
    let x = parse_f64(s.as_bytes())?;
    if !x.is_finite() {
        return Err("expected a finite real".into());
    }
    Ok(x)
}

pub fn read_namelists(text: &mut &str) -> Result<Namelists> {
    let mut general = Section::read(text, "control")?;
    let lbands = match general.0.remove("calculation").as_deref() {
        Some(s) if s.eq_ignore_ascii_case("bands") => true,
        Some(s) if !s.eq_ignore_ascii_case("scf") => return Err("expected scf or bands".into()),
        _ => false,
    };
    let pseudo_dir = PathBuf::from(
        general
            .0
            .remove("pseudo_dir")
            .ok_or("supply pseudo_dir explicitly")?,
    );
    // The diagnostic emits a single result on stdout and writes no restart files.
    for key in ["prefix", "outdir", "verbosity", "disk_io"] {
        general.0.remove(key);
    }
    let tprnfor = general
        .0
        .remove("tprnfor")
        .map(|s| parse_logical(s.as_bytes()))
        .transpose()?
        .unwrap_or(false);
    general.end()?;
    let mut system = Section::read(text, "system")?;
    let nat = usize::try_from(system.integer("nat")?)?;
    if nat == 0 || system.integer("ntyp")? != 1 {
        return Err("one species and at least one atom required".into());
    }
    let ibrav = system.integer("ibrav")?;
    let celldm = system.real_array::<6>("celldm")?;
    let ecutwfc = system.real("ecutwfc")?;
    let ecutrho = if system.0.contains_key("ecutrho") {
        system.real("ecutrho")?
    } else {
        0.
    };
    system.fixed("occupations", "fixed", false)?;
    let input_dft = system.required("input_dft")?.to_ascii_uppercase();
    let nosym = system
        .0
        .remove("nosym")
        .map(|s| parse_logical(s.as_bytes()))
        .transpose()?
        .unwrap_or(false);
    let noinv = system
        .0
        .remove("noinv")
        .map(|s| parse_logical(s.as_bytes()))
        .transpose()?
        .unwrap_or(false);
    let bands = if lbands {
        Some(usize::try_from(system.integer("nbnd")?)?)
    } else {
        None
    };
    system.end()?;
    let mut elec = Section::read(text, "electrons")?;
    elec.fixed("startingpot", if lbands { "file" } else { "atomic" }, false)?;
    if lbands && !parse_logical(elec.required("diago_full_acc")?.as_bytes())? {
        return Err("bands requires diago_full_acc=.true.".into());
    }
    elec.fixed("startingwfc", "random", true)?;
    elec.fixed("diagonalization", "david", false)?;
    elec.fixed("mixing_mode", "plain", false)?;
    let control = ScfControl {
        ethr: elec.real("diago_thr_init")?,
        tr2: elec.real("conv_thr")?,
        alphamix: elec.real("mixing_beta")?,
        electron_maxstep: if elec.0.contains_key("electron_maxstep") {
            usize::try_from(elec.integer("electron_maxstep")?)?
        } else {
            100
        },
    };
    let mixing_ndim = usize::try_from(elec.integer("mixing_ndim")?)?;
    if control.ethr <= 0.
        || control.tr2 <= 0.
        || control.alphamix <= 0.
        || control.alphamix > 1.
        || control.electron_maxstep == 0
    {
        return Err("invalid SCF controls".into());
    }
    elec.end()?;
    Ok(Namelists {
        nat,
        ibrav,
        celldm,
        ecutwfc,
        ecutrho,
        pseudo_dir,
        tprnfor,
        input_dft,
        bands,
        noinv,
        nosym,
        control,
        mixing_ndim,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn comments_and_quoted_paths_do_not_terminate_a_group() {
        let s = records(" &Control prefix='a!b/c',! comment\npseudo_dir='./' /\nATOMIC_SPECIES")
            .unwrap();
        let mut tail = s.as_str();
        let mut values = Section::read(&mut tail, "control").unwrap();
        assert_eq!(values.required("prefix").unwrap(), "a!b/c");
        assert_eq!(tail.trim(), "ATOMIC_SPECIES");
        assert!(records("prefix='a").is_err());
    }
}

pub fn split_input(text: &str) -> Result<(Namelists, String)> {
    let data = records(text)?;
    let mut tail = data.as_str();
    let params = read_namelists(&mut tail)?;
    Ok((params, tail.to_owned()))
}
