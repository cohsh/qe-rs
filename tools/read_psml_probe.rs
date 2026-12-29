//! Validation-only PSML direct-reader process; no production subprocess path.
#[path = "upf_dump.rs"]
mod dump;
use qe_rs::fortran::FChar;
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::radial_grids::radial_grid_type;
use qe_rs::upf::read_psml_module::{PsmlError, ReadPsml, libxc_to_qe};
use qe_rs::upf::upf_auxtools::upf_check_atwfc_norm;
use qe_rs::upf::upf_to_internal::{add_upf_grid, set_upf_q};
use std::io::{self, Write};
fn real(out: &mut impl Write, value: f64) -> io::Result<()> {
    if value.is_nan() {
        writeln!(out, "NAN")
    } else {
        writeln!(out, "{:016X}", value.to_bits())
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut stdout = io::stdout().lock();
    if args.first().is_some_and(|s| s == "libxc") {
        let n: i32 = args[1].parse()?;
        let ids: Vec<i32> = args[2..]
            .iter()
            .map(|s| s.parse())
            .collect::<Result<_, _>>()?;
        let result: FChar<25> = libxc_to_qe(n, &ids)?;
        writeln!(
            stdout,
            "{}",
            result
                .as_bytes()
                .iter()
                .map(|x| format!("{x:02X}"))
                .collect::<String>()
        )?;
        return Ok(());
    }
    let integrate = args.first().is_some_and(|s| s == "--integrate");
    let path = &args[usize::from(integrate)];
    let mut upf = pseudo_upf::default();
    dump::seed_upf(&mut upf);
    let mut reader = ReadPsml::default();
    let result = reader.read_psml(std::path::Path::new(path), &mut upf);
    for line in reader.messages {
        stdout.write_all(&line)?;
        stdout.write_all(b"\n")?;
    }
    let ierr = match result {
        Ok(ierr) => ierr,
        Err(PsmlError::OriginalStop { .. }) => return Ok(()),
        Err(error) => {
            writeln!(stdout, "@@PSML_SAFE_ERROR {error:?}")?;
            stdout.flush()?;
            std::process::exit(2);
        }
    };
    let mut grid = radial_grid_type::default();
    if integrate {
        set_upf_q(&mut upf)?;
        add_upf_grid(&upf, &mut grid)?;
        match upf_check_atwfc_norm(&mut upf, None) {
            Ok(report) => stdout.write_all(&report.stdout_bytes())?,
            Err(error) => {
                for line in error.messages {
                    stdout.write_all(&line.stdout_bytes())?;
                }
                writeln!(stdout, "@@PSML_INTEGRATION_SAFE_ERROR {:?}", error.kind)?;
                return Ok(());
            }
        }
    }
    writeln!(stdout, "@@UPF_DUMP_BEGIN")?;
    stdout.write_all(&dump::dump_upf_psml(&upf, ierr))?;
    writeln!(stdout, "PSML_OC")?;
    if let Some(a) = &upf.oc {
        for i in 0..a.len() {
            if a.defined()[i] {
                real(&mut stdout, a.data()[i])?;
            } else {
                writeln!(stdout, "UNDEFINED")?;
            }
        }
    } else {
        writeln!(stdout, "UNALLOCATED")?;
    }
    if integrate {
        writeln!(stdout, "GRID")?;
        writeln!(stdout, "{}", grid.mesh.ok_or("undefined mesh")?)?;
        for value in [grid.dx, grid.xmin, grid.zmesh] {
            real(&mut stdout, value.ok_or("undefined grid scalar")?)?;
        }
        writeln!(stdout, "rmax SKIP original-OUT-unassigned")?;
        for (name, a) in [
            ("r", &grid.r),
            ("r2", &grid.r2),
            ("rab", &grid.rab),
            ("sqr", &grid.sqr),
            ("rm1", &grid.rm1),
            ("rm2", &grid.rm2),
            ("rm3", &grid.rm3),
        ] {
            writeln!(stdout, "{name}")?;
            for value in a.borrow()?.as_defined_slice()? {
                real(&mut stdout, *value)?;
            }
        }
    }
    writeln!(stdout, "@@UPF_DUMP_END")?;
    writeln!(stdout, "@@PSML_RETURNED")?;
    Ok(())
}
