//! QE 7.6 atomic/src/ld1_readin.f90, Copyright (C) 2004-2012 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The namelist input and the electronic configuration. The input for the
//! generation and the test of pseudopotentials (iswitch = 2, 3 and 4) with
//! the namelists inputp and test is not translated yet. The broadcasts
//! bcast_* between processors are not included.

use super::default_conf::default_conf;
use super::el_config::{el_config, read_config};
use super::ld1_parameters::nwfsx;
use super::ld1inc::{Ld1inc, fatal};
use super::occ_spin::{occ_spin, occ_spinorb};
use crate::constants::{C_AU, RYTOEV};
use crate::diagnostics::{QeError, named_error};
use crate::fortran::formatted_write::formatted;
use crate::fortran::list_read::RecordFile;
use crate::fortran::stream::Result;
use crate::fortran::{FChar, integer_conversion};
use crate::pw::read_namelists_module::{Section, text};
use crate::tools::open_close_input_file::open_input_file;
use crate::upf::atomic_number::atomic_number;
use crate::upf::radial_grids::{do_mesh_gnu_reference, nullify_radial_grid};
use crate::xc::funct::Funct;
use std::ffi::OsString;
use std::io::{BufRead, Write};

/// The variables of the namelist input that are not in the module ld1inc.
struct Input {
    /// The minimum x of the linear mesh.
    xmin: f64,
    /// Parameters of the mesh.
    dx: f64,
    /// The maximum r of the mesh.
    rmax: f64,
    /// Atomic symbol - can be specified instead of zed.
    atom: FChar<2>,
    /// A string with electron configuration.
    config: FChar<80>,
    /// LDA, GGA, exchange only or Hartree ?
    dft: FChar<37>,
    /// 'energy' or 'average'. Distribution of electrons in relativistic
    /// case.
    rel_dist: FChar<25>,
}

impl Input {
    /// Read the namelist and set the default values.
    fn new(mut settings: Section, ld1: &mut Ld1inc) -> Result<Self> {
        let list = &mut settings;
        let input = Self {
            xmin: list.optional_real("xmin", 0.0)?,
            dx: list.optional_real("dx", 0.0)?,
            rmax: list.optional_real("rmax", 100.0)?,
            atom: FChar::from(text::<2>(list, "atom", "").as_str()),
            config: FChar::from(text::<80>(list, "config", "").as_str()),
            dft: FChar::from(text::<37>(list, "dft", "LDA").as_str()),
            rel_dist: FChar::from(text::<25>(list, "rel_dist", "energy").as_str()),
        };
        ld1.zed = list.optional_real("zed", 0.0)?;
        ld1.beta = list.optional_real("beta", 0.2)?;
        ld1.tr2 = list.optional_real("tr2", 1.0e-14)?;
        ld1.iswitch = list.optional_integer("iswitch", 1)?;

        ld1.rpwe = list.optional_real("rpwe", 0.0)?;
        ld1.rlderiv = list.optional_real("rlderiv", 4.0)?;
        ld1.eminld = list.optional_real("eminld", -3.0)?;
        ld1.emaxld = list.optional_real("emaxld", 3.0)?;
        ld1.nld = list.optional_integer("nld", 0)?;
        ld1.deld = list.optional_real("deld", 0.03)?;

        ld1.rytoev_fact = list.optional_real("rytoev_fact", RYTOEV)?;
        ld1.cau_fact = list.optional_real("cau_fact", C_AU)?;
        ld1.rel = list.optional_integer("rel", 5)?;
        ld1.lsd = list.optional_integer("lsd", 0)?;
        ld1.lsmall = list.logical("lsmall", false)?;
        ld1.isic = list.optional_integer("isic", 0)?;
        ld1.latt = list.optional_integer("latt", 0)?;
        ld1.title = FChar::from(text::<75>(list, "title", "").as_str());
        ld1.max_out_wfc = list.optional_integer("max_out_wfc", 7)?;

        ld1.verbosity = FChar::from(text::<4>(list, "verbosity", "low").as_str());
        ld1.prefix = FChar::from(text::<240>(list, "prefix", "ld1").as_str());
        ld1.file_charge = FChar::from(text::<256>(list, "file_charge", "").as_str());

        ld1.vdw = list.logical("vdw", false)?;
        ld1.noscf = list.logical("noscf", false)?;
        ld1.write_coulomb = list.logical("write_coulomb", false)?;
        ld1.relpert = list.logical("relpert", false)?;
        settings.end()?;
        Ok(input)
    }
}

/// This routine reads the input parameters of the calculation. The input
/// comes from the file that args name or from the standard input.
pub fn ld1_readin(
    args: &[OsString],
    input: &mut impl BufRead,
    output: &mut impl Write,
    ld1: &mut Ld1inc,
    funct: &mut Funct,
) -> Result<()> {
    let failure = |message, code| QeError {
        routine: "ld1_readin",
        message,
        code,
    };
    let check = |wrong: bool, message| {
        if wrong {
            return Err(failure(message, 1));
        }
        Ok(())
    };
    ld1.file_pseudopw = FChar::blank();
    //
    // nullify grid object before it is used
    //
    nullify_radial_grid(&mut ld1.grid);
    ld1.lpaw = false;
    ld1.author = FChar::from("anonymous");

    // check if reading from file. The input is kept until ld1_writeout at
    // the end of run, because a pseudopotential file contains it.

    let Some(qestdin) = open_input_file(args, input, output)? else {
        return Err(failure("opening input file ", 1).into());
    };
    ld1.qestdin = Some(RecordFile::from_bytes(&qestdin));
    let mut input = qestdin.as_slice();

    // read the namelist input

    let unreadable = |_| failure("reading input namelist ", 5010);
    let settings = Section::from_input(&mut input, "input")
        .map_err(unreadable)?
        .ok_or(failure("reading input namelist ", 1))?;
    let Input {
        mut xmin,
        mut dx,
        rmax,
        atom,
        mut config,
        dft,
        rel_dist,
    } = Input::new(settings, ld1).map_err(unreadable)?;
    //
    if ld1.iswitch != 2 {
        funct.set_dft_from_name(dft.as_bytes(), output)?;
    }

    if ld1.zed != 0.0 && atom == FChar::blank() {
        if ld1.zed <= 0.0 || ld1.zed > 103.0 {
            let zdum = formatted("(f6.2)", &[], &[ld1.zed]);
            let message = format!("wrong nuclear charge zed: {}", zdum.trim_end());
            return Err(named_error("ld1_readin", message, 1).into());
        }
        // Nothing needs the symbol, only its message for a charge near zero.
        ld1.atomic_symbol(output)?;
    } else {
        let (number, warning) = atomic_number(atom.as_bytes())?;
        output.write_all(&warning)?;
        if ld1.zed == 0.0 && atom != FChar::blank() {
            ld1.zed = f64::from(number);
        } else if Some(number) != integer_conversion(ld1.zed, true) && number > 0 {
            return Err(failure("inconsistent Z/atom specification", number).into());
        }
    }
    // with LDA-1/2 now iswitch <=4
    check(!(1..=4).contains(&ld1.iswitch), "wrong iswitch")?;
    check(ld1.eminld > ld1.emaxld, "eminld or emaxld wrong")?;
    check(ld1.deld < 0.0, "negative deld")?;
    check(ld1.nld > nwfsx as i32, "too many nld")?;

    if ld1.nld > 0 && ld1.rpwe == 0.0 {
        ld1.rpwe = ld1.rlderiv;
    }

    check(
        ld1.noscf && ld1.iswitch != 1,
        "hydrogenic levels available only with iswitch=1",
    )?;
    check(
        ld1.noscf && ld1.lsd == 1,
        "hydrogenic levels available only with lsd=0",
    )?;

    check(
        ld1.isic == 1 && ld1.latt == 1,
        "isic and latter correction not allowed",
    )?;
    check(
        ld1.isic == 1 && ld1.iswitch != 1,
        "SIC available with all-electron only",
    )?;

    if ld1.relpert {
        // The default of rel is still 5 here.
        check(
            ld1.iswitch > 1 || ld1.rel > 0,
            "perturbative SO-splitting for AE calculations with rel=0 only",
        )?;
        check(
            ld1.lsd != 0,
            "spin-polarized perturbative corrections not available",
        )?;
    }

    if ld1.rel == 5 {
        ld1.rel = if ld1.zed < 19.0 { 0 } else { 1 };
    }
    check(ld1.rel < 0 || ld1.rel > 2, "wrong rel")?;
    //
    //     No lsda with pseudopotential generation
    //
    if ld1.iswitch > 2 {
        ld1.lsd = 0;
    }
    check(!matches!(ld1.lsd, 0 | 1), "lsd not correct")?;
    ld1.nspin = ld1.spin_channels();
    check(
        ld1.lsd == 1 && ld1.rel == 2,
        "local spin density and spin-orbit not allowed",
    )?;

    if config == FChar::from("default") {
        default_conf(ld1.zed, &mut config)?;
    }

    if config == FChar::blank() {
        read_config(&mut input, ld1.rel, ld1.lsd, ld1.states())?;
    } else {
        el_config(config.as_bytes(), ld1.rel, ld1.lsd, true, ld1.states())?;
    }
    //
    //  In the spin polarized or relativistic case adjust the occupations
    //
    if ld1.lsd == 1 && ld1.iswitch == 1 {
        occ_spin(ld1.states())?;
    } else if ld1.rel == 2 {
        occ_spinorb(ld1.states(), &FChar::from_bytes(rel_dist.as_bytes()))?;
    }
    if xmin == 0.0 {
        if ld1.iswitch == 1 && !ld1.vdw && ld1.rel > 0 {
            xmin = -8.0;
        } else {
            xmin = -7.0;
        }
    }
    if dx == 0.0 {
        if ld1.iswitch == 1 && !ld1.vdw {
            dx = 0.008;
        } else {
            dx = 0.0125;
        }
    }
    check(xmin > -2.0, "wrong xmin")?;
    check(dx <= 0.0, "wrong dx")?;
    //
    // generate the radial grid - note that if iswitch = 2 or 4
    // the radial grid is not generated but read from the pseudopotential file
    //
    if ld1.iswitch == 1 || ld1.iswitch == 3 {
        do_mesh_gnu_reference(rmax, ld1.zed, &mut xmin, dx, 0, &mut ld1.grid).map_err(fatal)?;
        ld1.rhoc.fill(0.0);
    }
    //
    if ld1.iswitch != 1 {
        return Err("ld1_readin: only all-electron calculations (iswitch=1) are supported".into());
    }
    //
    ld1.frozen_core = false;
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// The variables after reading an input from the standard input.
    pub fn read(input: &str) -> Result<(Ld1inc, Funct, Vec<u8>)> {
        let (mut ld1, mut funct) = (Ld1inc::default(), Funct::default());
        let mut output = Vec::new();
        ld1_readin(
            &[],
            &mut input.as_bytes(),
            &mut output,
            &mut ld1,
            &mut funct,
        )?;
        Ok((ld1, funct, output))
    }

    #[test]
    fn the_symbol_or_the_charge_of_the_nucleus_is_enough() {
        for (input, zed, rel, mesh) in [
            (" &input atom='Ar', config='[Ar]' /\n", 18.0, 0, 1813),
            (" &input\n zed=29.\n config='default' /\n", 29.0, 1, 1997),
            (
                "text\n &INPUT ZED=2, Atom='he', dx=0.0125 xmin=-6 rmax=40\n/\n1\n1S 1 0 2.0\n",
                2.0,
                0,
                831,
            ),
        ] {
            let (ld1, _, output) = read(input).unwrap();
            assert_eq!((ld1.zed, ld1.rel, ld1.grid.mesh), (zed, rel, Some(mesh)));
            assert_eq!(ld1.oc[..ld1.nwf].iter().sum::<f64>(), zed);
            assert_eq!((ld1.nspin, ld1.beta, ld1.tr2), (1, 0.2, 1.0e-14));
            assert_eq!(
                output,
                b"     Waiting for input...\n     Reading input from standard input\n"
            );
            // The input remains for the pseudopotential file.
            let first = ld1.qestdin.unwrap().read_record();
            assert_eq!(first.as_deref(), input.lines().next().map(str::as_bytes));
        }
    }

    #[test]
    fn a_charge_near_zero_has_no_symbol() {
        let (ld1, _, output) = read(" &input zed=0.25 config='1s1' /\n").unwrap();
        assert_eq!((ld1.zed, ld1.nwf), (0.25, 1));
        let message = format!(" Invalid atomic number: {:>12}\n", 0);
        assert!(output.ends_with(message.as_bytes()));
    }

    #[test]
    fn wrong_settings_stop_with_the_original_messages() {
        for (settings, message) in [
            ("zed=104", "wrong nuclear charge zed: 104.00 (1)"),
            ("zed=-1", "wrong nuclear charge zed:  -1.00 (1)"),
            ("zed=2 atom='H'", "inconsistent Z/atom specification (1)"),
            ("zed=2 iswitch=5", "wrong iswitch (1)"),
            ("zed=2 eminld=4", "eminld or emaxld wrong (1)"),
            ("zed=2 deld=-1", "negative deld (1)"),
            ("zed=2 nld=18", "too many nld (1)"),
            (
                "zed=2 noscf=.true. lsd=1",
                "hydrogenic levels available only with lsd=0 (1)",
            ),
            (
                "zed=2 isic=1 latt=1",
                "isic and latter correction not allowed (1)",
            ),
            (
                "zed=2 relpert=.true.",
                "perturbative SO-splitting for AE calculations with rel=0 only (1)",
            ),
            ("zed=2 rel=3", "wrong rel (1)"),
            ("zed=2 lsd=2", "lsd not correct (1)"),
            (
                "zed=2 lsd=1 rel=2",
                "local spin density and spin-orbit not allowed (1)",
            ),
            ("zed=2 config='1s2' xmin=-1", "wrong xmin (1)"),
            ("zed=2 config='1s2' dx=-1", "wrong dx (1)"),
            ("zed=2 unknown=1", "reading input namelist  (5010)"),
            ("zed=2 rel=x", "reading input namelist  (5010)"),
        ] {
            let Err(error) = read(&format!(" &input {settings} /\n")) else {
                panic!("{settings}");
            };
            assert_eq!(error.to_string(), format!("ld1_readin: {message}"));
        }
        for input in ["", " &other /\n"] {
            let Err(error) = read(input) else {
                panic!("{input}");
            };
            assert_eq!(error.to_string(), "ld1_readin: reading input namelist  (1)");
        }
        let Err(error) = read(" &input zed=2 config='1s2' dx=0.001 /\n") else {
            panic!("the grid is too large");
        };
        let stop = error.downcast_ref::<crate::upf::error::UpfStop>().unwrap();
        assert_eq!(stop.routine, b"do_mesh");
        assert_eq!(stop.message, b"ndmx is too small");
        assert_eq!(stop.code, 1);
        // Pseudopotentials stop explicitly after the common settings.
        assert!(read(" &input zed=2 iswitch=3 config='1s2' /\n").is_err());
    }
}
