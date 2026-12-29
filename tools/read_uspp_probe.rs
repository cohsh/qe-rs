//! Independent validation process for the original VAN/RRKJ3 readers.
#[path = "upf_dump.rs"]
mod dump;
use qe_rs::fortran::FArray;
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::radial_grids::radial_grid_type;
use qe_rs::upf::read_uspp_module::{ReadUspp, UsppError};
use qe_rs::upf::upf_auxtools::upf_check_atwfc_norm;
use qe_rs::upf::upf_invmat::InvmatError;
use qe_rs::upf::upf_to_internal::add_upf_grid;
use std::io::{self, Write};

fn real(out: &mut impl Write, v: f64) -> io::Result<()> {
    if v.is_nan() {
        writeln!(out, "NAN")
    } else {
        writeln!(out, "{:016X}", v.to_bits())
    }
}
fn extra<const R: usize>(
    out: &mut impl Write,
    name: &str,
    a: &Option<FArray<f64, R>>,
) -> io::Result<()> {
    if let Some(a) = a {
        writeln!(out, "uspp.{name} A")?;
        for d in a.shape() {
            writeln!(out, "{d}")?;
        }
        for d in a.lower_bounds() {
            writeln!(out, "{d}")?;
        }
        for (v, defined) in a.data().iter().zip(a.defined()) {
            if *defined {
                real(out, *v)?
            } else {
                writeln!(out, "UNDEFINED")?
            }
        }
    } else {
        writeln!(out, "uspp.{name} U")?
    }
    Ok(())
}
fn grid(out: &mut impl Write, g: &radial_grid_type) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(out, "grid.mesh {}", g.mesh.ok_or("grid mesh")?)?;
    for (name, v) in [("dx", g.dx), ("xmin", g.xmin), ("zmesh", g.zmesh)] {
        write!(out, "grid.{name} ")?;
        real(out, v.ok_or("grid scalar")?)?;
    }
    writeln!(out, "grid.rmax UNDEFINED")?;
    for (name, p) in [
        ("r", &g.r),
        ("r2", &g.r2),
        ("rab", &g.rab),
        ("sqr", &g.sqr),
        ("rm1", &g.rm1),
        ("rm2", &g.rm2),
        ("rm3", &g.rm3),
    ] {
        let a = p.borrow()?;
        writeln!(out, "grid.{name} A")?;
        writeln!(out, "{}", a.shape()[0])?;
        writeln!(out, "{}", a.lower_bounds()[0])?;
        for (v, d) in a.data().iter().zip(a.defined()) {
            if *d {
                real(out, *v)?
            } else {
                writeln!(out, "UNDEFINED")?
            }
        }
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 4 {
        return Err(
            "expected reader(van/rrkj) stage(read/grid/norm/observe) version filename".into(),
        );
    }
    let version: i32 = args[2].parse()?;
    let bytes = std::fs::read(&args[3])?;
    let mut p = pseudo_upf::default();
    dump::seed_upf(&mut p);
    let mut reader = ReadUspp::from_bytes(&bytes);
    let result = if args[0] == "van" {
        reader.readvan(&mut p)
    } else if args[0] == "rrkj" {
        reader.readrrkj(&mut p)
    } else {
        return Err("unknown reader".into());
    };
    let mut out = io::stdout().lock();
    out.write_all(&reader.stdout)?;
    let ierr = match result {
        Ok(v) => v,
        Err(e) => {
            if let UsppError::Inverse(InvmatError::Stop(stop)) = &e {
                out.write_all(&stop.stdout)?;
                out.flush()?;
                eprintln!("STOP 1");
                std::process::exit(1);
            }
            writeln!(out, "SAFE_ERROR {e:?}")?;
            writeln!(out, "CURSOR {}", reader.file.position())?;
            return Err(e.into());
        }
    };
    let cursor = reader.file.position();
    if args[1] == "observe" {
        writeln!(out, "OBSERVED_IERR {ierr}")?;
        writeln!(out, "CURSOR {cursor}")?;
        return Ok(());
    }
    let mut g = radial_grid_type::default();
    if ierr == 0 && args[1] != "read" {
        add_upf_grid(&p, &mut g)?;
        if args[1] == "norm" {
            let report = upf_check_atwfc_norm(&mut p, None)?;
            out.write_all(&report.stdout_bytes())?;
        }
    }
    let mut body = Vec::new();
    writeln!(&mut body, "STAGE {}", args[1])?;
    writeln!(&mut body, "CURSOR {cursor}")?;
    body.extend(dump::dump_upf_uspp(&p, ierr, version));
    if ierr == 0 {
        extra(&mut body, "beta", &p.beta)?;
        extra(&mut body, "qqq", &p.qqq)?;
        extra(&mut body, "rinner", &p.rinner)?;
        extra(&mut body, "rab", &p.rab)?;
        if args[1] != "read" {
            grid(&mut body, &g)?;
        }
    }
    writeln!(out, "@@UPF_DUMP_BEGIN")?;
    out.write_all(&body)?;
    writeln!(out, "@@UPF_DUMP_END")?;
    Ok(())
}
