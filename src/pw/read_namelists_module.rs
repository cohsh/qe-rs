//! Restricted SCF input from QE 7.6 Modules/read_namelists.f90.
//! PW/src/set_occupations.f90, Copyright (C) 2019 Quantum ESPRESSO Foundation.
//! Copyright (C) 2002-2020 Quantum ESPRESSO group. GPL-2.0-or-later.
//! Rust translation, 2026-12-30. Only scalar settings used by the
//! serial NC calculation and its file interface are accepted.

use super::electrons::Result;
use super::self_consistency::ScfControl;
use crate::fortran::FChar;
use crate::fortran::list_read::{parse_f64, parse_i32, parse_logical};
use std::collections::BTreeMap;
use std::io::BufRead;
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Smearing {
    pub ngauss: i32,
    pub degauss: f64,
}

/// startingwfc values that need no saved orbitals.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum StartingWfc {
    Random,
    Atomic,
    #[default]
    AtomicRandom,
}

/// Fixed-cell BFGS controls from CONTROL and IONS.
#[derive(Clone, Copy, Debug)]
pub struct RelaxControl {
    pub nstep: usize,
    pub etot_conv_thr: f64,
    pub forc_conv_thr: f64,
    pub trust_radius_ini: f64,
    pub trust_radius_min: f64,
    pub trust_radius_max: f64,
    pub w_1: f64,
    pub w_2: f64,
    pub upscale: f64,
    pub atomic_extrapolation: bool,
}

pub struct Namelists {
    pub relax: Option<RelaxControl>,
    pub starting_magnetization: Option<Vec<f64>>,
    pub ntyp: usize,
    pub smearing: Option<Smearing>,
    pub nbnd: usize,
    pub lnscf: bool,
    pub diago_full_acc: bool,
    pub starting_wfc: StartingWfc,
    pub pseudo_dir: PathBuf,
    pub tprnfor: bool,
    pub tstress: bool,
    pub input_dft: String,
    pub bands: Option<usize>,
    pub nat: usize,
    pub ibrav: i32,
    pub celldm: [f64; 6],
    pub ecutwfc: f64,
    pub ecutrho: f64,
    pub noinv: bool,
    pub nosym: bool,
    pub nofrac: bool,
    pub allfrac: bool,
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
    /// Read the namelist `name` from the records of `input` and leave those
    /// after its slash. Text before the namelist is skipped, and the result
    /// is None if the input ends without one.
    pub(crate) fn from_input(input: &mut impl BufRead, name: &str) -> Result<Option<Self>> {
        let group = format!("&{}", name.to_ascii_lowercase());
        let mut text = String::new();
        let mut result = Ok(None);
        for line in input.lines() {
            text.push_str(&records(&line?)?);
            let Some(start) = text.to_ascii_lowercase().find(&group) else {
                text.clear();
                continue;
            };
            // Until the slash arrives the namelist is incomplete.
            match Self::read(&mut &text[start..], name) {
                Ok(section) => return Ok(Some(section)),
                Err(error) => result = Err(error),
            }
        }
        result
    }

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
            let mut n = s
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .ok_or("unterminated namelist")?;
            // The subscripts of an array element are part of the key.
            if s[n..].starts_with('(') {
                n += s[n..].find(')').ok_or("unterminated subscript")? + 1;
            }
            let key = s[..n].to_ascii_lowercase().replace(char::is_whitespace, "");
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
                if v.is_empty() {
                    return Err(format!("missing value of {key}").into());
                }
                s = &s[end..];
                v
            };
            if fields.insert(key.clone(), value.to_owned()).is_some() {
                return Err(format!("duplicate {key}").into());
            }
        }
        Ok(Self(fields))
    }
    pub(crate) fn required(&mut self, key: &str) -> Result<String> {
        self.0
            .remove(key)
            .ok_or_else(|| format!("required setting {key}").into())
    }
    pub(crate) fn logical(&mut self, key: &str, default: bool) -> Result<bool> {
        match self.0.remove(key) {
            Some(s) => Ok(parse_logical(s.as_bytes())?),
            None => Ok(default),
        }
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
    pub(crate) fn optional_real(&mut self, key: &str, default: f64) -> Result<f64> {
        self.0
            .remove(key)
            .map(|s| number(&s))
            .unwrap_or(Ok(default))
    }
    pub(crate) fn optional_integer(&mut self, key: &str, default: i32) -> Result<i32> {
        if self.0.contains_key(key) {
            self.integer(key)
        } else {
            Ok(default)
        }
    }
    pub(crate) fn real_array<const N: usize>(&mut self, name: &str) -> Result<[f64; N]> {
        let mut values = [0.; N];
        self.indexed_reals(name, &mut values)?;
        Ok(values)
    }
    pub(crate) fn indexed_reals(&mut self, name: &str, values: &mut [f64]) -> Result<bool> {
        let mut found = false;
        for (i, x) in values.iter_mut().enumerate() {
            if let Some(value) = self.0.remove(&format!("{name}({})", i + 1)) {
                *x = number(&value)?;
                found = true;
            }
        }
        Ok(found)
    }
    pub(crate) fn end(self) -> Result<()> {
        if let Some(k) = self.0.keys().next() {
            return Err(format!("unsupported setting {k}").into());
        }
        Ok(())
    }
}

/// A CHARACTER(N) variable of a namelist without its trailing blanks.
pub(crate) fn text<const N: usize>(settings: &mut Section, key: &str, default: &str) -> String {
    let value = settings.0.remove(key);
    FChar::<N>::from(value.as_deref().unwrap_or(default)).to_string()
}

pub(crate) fn number(s: &str) -> Result<f64> {
    let x = parse_f64(s.as_bytes())?;
    if !x.is_finite() {
        return Err("expected a finite real".into());
    }
    Ok(x)
}

/// Restrict occupations to the two serial methods connected to weights.
fn set_occupations(system: &mut Section) -> Result<Option<Smearing>> {
    let occupations = system
        .0
        .remove("occupations")
        .unwrap_or_else(|| "fixed".into());
    let smearing = system
        .0
        .remove("smearing")
        .unwrap_or_else(|| "gaussian".into());
    let degauss = system.optional_real("degauss", 0.)?;
    match occupations.to_ascii_lowercase().as_str() {
        "fixed" => return Ok(None),
        "smearing" if degauss > 0. => (),
        "smearing" => return Err("smearing requires a positive degauss".into()),
        _ => return Err("expected fixed or smearing occupations".into()),
    }
    let ngauss = match smearing.to_ascii_lowercase().as_str() {
        "gaussian" | "gauss" => 0,
        "methfessel-paxton" | "m-p" | "mp" => 1,
        "marzari-vanderbilt" | "cold" | "m-v" | "mv" => -1,
        "fermi-dirac" | "f-d" | "fd" => -99,
        _ => return Err("unknown smearing".into()),
    };
    Ok(Some(Smearing { ngauss, degauss }))
}

fn relax_control(text: &mut &str, general: &mut Section) -> Result<RelaxControl> {
    let mut ions = Section::read(text, "ions")?;
    ions.fixed("ion_dynamics", "bfgs", false)?;
    ions.fixed("wfc_extrapolation", "none", false)?;
    if ions.optional_integer("bfgs_ndim", 1)? != 1 {
        return Err("only bfgs_ndim=1 is supported".into());
    }
    let atomic_extrapolation = match ions.0.remove("pot_extrapolation").as_deref() {
        None | Some("atomic") => true,
        Some("none") => false,
        _ => return Err("expected atomic or none for pot_extrapolation".into()),
    };
    let control = RelaxControl {
        nstep: usize::try_from(general.optional_integer("nstep", 50)?)?,
        etot_conv_thr: general.optional_real("etot_conv_thr", 1.0e-4)?,
        forc_conv_thr: general.optional_real("forc_conv_thr", 1.0e-3)?,
        trust_radius_ini: ions.optional_real("trust_radius_ini", 0.5)?,
        trust_radius_min: ions.optional_real("trust_radius_min", 1.0e-4)?,
        trust_radius_max: ions.optional_real("trust_radius_max", 0.8)?,
        w_1: ions.optional_real("w_1", 0.01)?,
        w_2: ions.optional_real("w_2", 0.5)?,
        upscale: ions.optional_real("upscale", 100.)?,
        atomic_extrapolation,
    };
    ions.end()?;
    if control.nstep == 0
        || control.etot_conv_thr <= 0.
        || control.forc_conv_thr <= 0.
        || control.upscale < 1.
        || control.trust_radius_min <= 0.
        || control.trust_radius_ini <= 0.
        || control.trust_radius_max < control.trust_radius_min
        || control.w_1 <= 0.
        || control.w_1 >= control.w_2
        || control.w_2 >= 1.
    {
        return Err("invalid BFGS control".into());
    }
    Ok(control)
}

pub fn read_namelists(text: &mut &str) -> Result<Namelists> {
    let mut general = Section::read(text, "control")?;
    let (lbands, lnscf, lrelax) = match general.0.remove("calculation").as_deref() {
        Some(s) if s.eq_ignore_ascii_case("bands") => (true, false, false),
        Some(s) if s.eq_ignore_ascii_case("nscf") => (false, true, false),
        Some(s) if s.eq_ignore_ascii_case("relax") => (false, false, true),
        Some(s) if !s.eq_ignore_ascii_case("scf") => {
            return Err("expected scf, relax, nscf or bands".into());
        }
        _ => (false, false, false),
    };
    let pseudo_dir = PathBuf::from(
        general
            .0
            .remove("pseudo_dir")
            .ok_or("supply pseudo_dir explicitly")?,
    );
    // The explicit --density path controls charge-density.dat transfers.
    for key in ["prefix", "outdir", "verbosity", "disk_io"] {
        general.0.remove(key);
    }
    let tstress = general.logical("tstress", false)?;
    let tprnfor = general.logical("tprnfor", false)?;
    let mut system = Section::read(text, "system")?;
    let nat = usize::try_from(system.integer("nat")?)?;
    let ntyp = usize::try_from(system.integer("ntyp")?)?;
    if ntyp > super::parameters::nsx as usize {
        return Err("ntyp too large, increase NSX".into());
    }
    if ntyp == 0 || nat < ntyp {
        return Err("expected at least one atom of each species".into());
    }
    let ibrav = system.integer("ibrav")?;
    let celldm = system.real_array::<6>("celldm")?;
    let ecutwfc = system.real("ecutwfc")?;
    let ecutrho = system.optional_real("ecutrho", 0.)?;
    let smearing = set_occupations(&mut system)?;
    let input_dft = system.required("input_dft")?.to_ascii_uppercase();
    let starting_magnetization = match system.optional_integer("nspin", 1)? {
        1 => None,
        2 => {
            if smearing.is_none() || lrelax || lnscf || lbands {
                return Err("nspin=2 requires an SCF calculation with smearing".into());
            }
            let mut values = vec![0.; ntyp];
            if !system.indexed_reals("starting_magnetization", &mut values)? {
                return Err("supply starting_magnetization for at least one species".into());
            }
            Some(values)
        }
        _ => return Err("unsupported spin configuration".into()),
    };
    let nofrac = system.logical("force_symmorphic", false)?;
    let allfrac = system.logical("use_all_frac", false)?;
    let nosym = system.logical("nosym", false)?;
    let noinv = system.logical("noinv", false)?;
    let nbnd = usize::try_from(system.optional_integer("nbnd", 0)?)?;
    let bands = (lbands || lnscf).then_some(nbnd);
    if bands == Some(0) {
        return Err("supply nbnd for a fixed-density calculation".into());
    }
    system.end()?;
    let mut elec = Section::read(text, "electrons")?;
    elec.fixed(
        "startingpot",
        if bands.is_some() { "file" } else { "atomic" },
        false,
    )?;
    let diago_full_acc = elec.logical("diago_full_acc", false)?;
    if bands.is_some() && !diago_full_acc {
        return Err("fixed-density calculations require diago_full_acc=.true.".into());
    }
    let starting_wfc = match elec.0.remove("startingwfc").as_deref() {
        None | Some("atomic+random") => StartingWfc::AtomicRandom,
        Some("atomic") => StartingWfc::Atomic,
        Some("random") => StartingWfc::Random,
        _ => return Err("expected atomic, atomic+random or random for startingwfc".into()),
    };
    elec.fixed("diagonalization", "david", false)?;
    elec.fixed("mixing_mode", "plain", false)?;
    let control = ScfControl {
        ethr: elec.real("diago_thr_init")?,
        tr2: elec.real("conv_thr")?,
        alphamix: elec.real("mixing_beta")?,
        electron_maxstep: usize::try_from(elec.optional_integer("electron_maxstep", 100)?)?,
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
    let relax = if lrelax {
        if tstress {
            return Err("stress output during relaxation is unsupported".into());
        }
        Some(relax_control(text, &mut general)?)
    } else {
        None
    };
    general.end()?;
    Ok(Namelists {
        relax,
        lnscf,
        nbnd,
        ntyp,
        smearing,
        starting_magnetization,
        diago_full_acc,
        starting_wfc,
        nat,
        ibrav,
        celldm,
        ecutwfc,
        ecutrho,
        pseudo_dir,
        tprnfor,
        tstress,
        input_dft,
        bands,
        noinv,
        nosym,
        nofrac,
        allfrac,
        control,
        mixing_ndim,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_namelist_of_a_program_leaves_the_cards_after_it() {
        let text = "title\n&other x=1 /\n &INPUT at( 1, 2 ) = 0.5, file='a/b' ! c\n\
                    blank = '',, /\n4 4 4\n";
        let mut input = text.as_bytes();
        let mut settings = Section::from_input(&mut input, "input").unwrap().unwrap();
        assert_eq!(settings.real("at(1,2)").unwrap(), 0.5);
        assert_eq!(settings.required("file").unwrap(), "a/b");
        assert_eq!(settings.required("blank").unwrap(), "");
        settings.end().unwrap();
        assert_eq!(input, b"4 4 4\n");
        for (text, absent) in [("no namelist\n", true), ("&input x=1\n", false)] {
            let found = Section::from_input(&mut text.as_bytes(), "input");
            assert_eq!(found.is_ok_and(|found| found.is_none()), absent);
        }
    }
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
