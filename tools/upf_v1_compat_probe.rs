//! Validation-only recovery -> optional normalization -> complete UPF dump.
#[path = "upf_dump.rs"]
mod dump;
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::read_upf_v1_module::{
    V1Compatibility, V1RecoveryEvent, read_upf_v1_compatible_bytes,
};
use qe_rs::upf::upf_auxtools::upf_check_atwfc_norm;
use std::io::{self, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut upf = pseudo_upf::default();
    dump::seed_upf(&mut upf);
    let result = read_upf_v1_compatible_bytes(
        &std::fs::read(&args[0])?,
        &mut upf,
        V1Compatibility::MissingBetaTailFromPpInfo,
    )?;
    for event in result.recovery {
        match event {
            V1RecoveryEvent::MissingBetaTail {
                projector,
                closing_record,
            } => {
                eprintln!("RECOVERY missing {projector} {closing_record}");
            }
            V1RecoveryEvent::RecoveredFromPpInfo {
                projector,
                record,
                label,
                rcut,
                rcutus,
            } => {
                let [a, b] = label.as_bytes();
                eprintln!(
                    "RECOVERY info {projector} {record} {a:02X}{b:02X} {:016X} {:016X}",
                    rcut.to_bits(),
                    rcutus.to_bits()
                );
            }
        }
    }
    let mut stdout = io::stdout().lock();
    for message in result.read.events {
        stdout.write_all(&message)?;
        stdout.write_all(b"\n")?;
    }
    let ierr = result.read.ierr.ok_or("original undefined IERR")?;
    if args.get(1).is_some_and(|s| s == "norm") && ierr == 0 {
        stdout
            .write_all(&upf_check_atwfc_norm(&mut upf, Some(b"reference.UPF"))?.stdout_bytes())?;
    }
    writeln!(stdout, "@@UPF_DUMP_BEGIN")?;
    stdout.write_all(&dump::dump_upf_v1(&upf, ierr))?;
    writeln!(stdout, "@@UPF_DUMP_END")?;
    Ok(())
}
