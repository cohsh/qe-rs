//! Read complete legacy sections without the file-wide feature scan or recovery.
#[path = "upf_dump.rs"]
mod dump;

use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::read_upf_v1_module::{ReadUpfV1, V1Error};
use std::io::{self, BufRead, Write};

type ReadSection = fn(&mut ReadUpfV1, &mut pseudo_upf) -> Result<i32, V1Error>;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = io::stdin()
        .lock()
        .lines()
        .next()
        .ok_or("missing fixture")??;
    let mut reader = ReadUpfV1::from_bytes(&std::fs::read(path)?);
    let mut upf = pseudo_upf::default();
    dump::seed_upf(&mut upf);
    let sections: [(&[u8], ReadSection); 6] = [
        (b"HEADER", ReadUpfV1::read_pseudo_header),
        (b"MESH", ReadUpfV1::read_pseudo_mesh),
        (b"LOCAL", ReadUpfV1::read_pseudo_local),
        (b"NONLOCAL", ReadUpfV1::read_pseudo_nl),
        (b"PSWFC", ReadUpfV1::read_pseudo_pswfc),
        (b"RHOATOM", ReadUpfV1::read_pseudo_rhoatom),
    ];
    for (tag, read) in sections {
        if reader.scan_begin(tag, true) != Some(0)
            || read(&mut reader, &mut upf)? != 0
            || reader.scan_end(tag) != 0
        {
            return Err(format!("invalid UPF section {}", String::from_utf8_lossy(tag)).into());
        }
    }
    if !reader.messages.is_empty() {
        return Err("unexpected legacy section diagnostic".into());
    }
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "@@UPF_DUMP_BEGIN")?;
    stdout.write_all(&dump::dump_upf_v1(&upf, 0))?;
    writeln!(stdout, "@@UPF_DUMP_END")?;
    Ok(())
}
