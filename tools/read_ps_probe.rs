//! Independent differential caller for the Rust pseudopotential dispatcher.
#[path = "upf_dump.rs"]
mod dump;
use qe_rs::fortran::FArray;
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::read_ps::{ReadPs, ReadPsError};
use qe_rs::upf::read_psml_module::PsmlError;
use qe_rs::upf::read_uspp_module::UsppError;
use qe_rs::upf::upf_invmat::InvmatError;
use std::io::{self, Write};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 4 {
        return Err("expected mode version printout raw-filename".into());
    }
    let mode = args[0].to_str().ok_or("mode encoding")?;
    let version: i32 = args[1].to_str().ok_or("version encoding")?.parse()?;
    let printout = args[2] == "1";
    #[cfg(unix)]
    let filename = args[3].as_bytes();
    #[cfg(not(unix))]
    let filename = args[3].to_str().ok_or("filename encoding")?.as_bytes();
    let mut p = pseudo_upf::default();
    dump::seed_upf(&mut p);
    p.r = Some(FArray::from_vec([2], [1], vec![99.; 2])?);
    p.paw.ae_rho_atc = Some(FArray::from_vec([2], [1], vec![88.; 2])?);
    let mut reader = ReadPs::new();
    let result = reader.read_ps_new(filename, &mut p, printout);
    let mut out = io::stdout().lock();
    out.write_all(&reader.stdout)?;
    let ierr = match result {
        Ok(ierr) => ierr,
        Err(ReadPsError::Psml(PsmlError::OriginalStop { .. })) => return Ok(()),
        Err(ReadPsError::Uspp(UsppError::Inverse(InvmatError::Stop(stop)))) => {
            out.write_all(&stop.stdout)?;
            out.flush()?;
            eprintln!("STOP 1");
            std::process::exit(1);
        }
        Err(error) => {
            writeln!(out, "@@DISPATCH_SAFE_ERROR {error:?}")?;
            writeln!(out, "FALLBACK_CONNECTED {}", reader.fallback_connected())?;
            out.flush()?;
            std::process::exit(2);
        }
    };
    if mode == "undefined-ierr" {
        writeln!(out, "@@DISPATCH_RETURNED_UNDEFINED_CONTROL")?;
        return Ok(());
    }
    writeln!(out, "@@UPF_DUMP_BEGIN")?;
    writeln!(out, "DISPATCH_IERR {ierr}")?;
    let normalized = if (-7..=-1).contains(&ierr) && ierr != -2 {
        0
    } else {
        ierr
    };
    let body = match ierr {
        -1 => dump::dump_upf_v1(&p, normalized),
        -3 => dump::dump_upf_psml(&p, normalized),
        -4 | -5 => dump::dump_upf_uspp(&p, normalized, version),
        -6 => dump::dump_upf_ncpp(&p, normalized),
        _ => dump::dump_upf(&p, normalized),
    };
    out.write_all(&body)?;
    writeln!(out, "@@UPF_DUMP_END")?;
    writeln!(out, "@@DISPATCH_RETURNED")?;
    Ok(())
}
