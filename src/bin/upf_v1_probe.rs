//! Independent-process UPF v1 reader probe; no reference linkage.
#[path = "../../tools/upf_dump.rs"]
mod dump;
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::read_upf_v1_module::ReadUpfV1;
use std::io::{self, Write};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("expected UPF filename")?;
    let mut upf = pseudo_upf::default();
    dump::seed_upf(&mut upf);
    let input = std::fs::read(path)?;
    let mut reader = ReadUpfV1::from_bytes(&input);
    let result = reader.read_upf_v1(&mut upf);
    let mut stdout = io::stdout().lock();
    for message in reader.messages {
        stdout.write_all(&message)?;
        stdout.write_all(b"\n")?;
    }
    match result {
        Ok(Some(ierr)) => {
            writeln!(stdout, "@@UPF_DUMP_BEGIN")?;
            stdout.write_all(&dump::dump_upf_v1(&upf, ierr))?;
            writeln!(stdout, "@@UPF_DUMP_END")?;
        }
        Ok(None) => {
            writeln!(stdout, "@@UPF_UNDEFINED_IERR")?;
        }
        Err(error) => {
            writeln!(stdout, "@@UPF_SAFE_ERROR {error}")?;
            stdout.flush()?;
            std::process::exit(2);
        }
    }
    Ok(())
}
