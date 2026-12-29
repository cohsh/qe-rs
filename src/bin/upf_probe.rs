//! Standalone UPF reader oracle probe. Not a QE application.
#[path = "../../tools/upf_dump.rs"]
mod dump;

use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::read_upf_new_module::ReadUpfNew;
use std::io::{self, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("expected UPF filename")?;
    let mut upf = pseudo_upf::default();
    dump::seed_upf(&mut upf);
    let mut reader = ReadUpfNew::default();
    let status = reader.read_upf_new(std::path::Path::new(&path), &mut upf);
    let mut stdout = io::stdout().lock();
    for message in reader.message_bytes {
        stdout.write_all(&message)?;
        stdout.write_all(b"\n")?;
    }
    match status {
        Ok(ierr) => {
            writeln!(stdout, "@@UPF_DUMP_BEGIN")?;
            stdout.write_all(&dump::dump_upf(&upf, ierr))?;
            writeln!(stdout, "@@UPF_DUMP_END")?;
        }
        Err(error) => {
            writeln!(stdout, "@@UPF_SAFE_ERROR {error}")?;
            stdout.flush()?;
            std::process::exit(2);
        }
    }
    Ok(())
}
