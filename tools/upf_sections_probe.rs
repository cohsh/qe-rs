//! Independent legacy sections without the file-wide feature scan.
#[path = "upf_dump.rs"]
mod dump;

use qe_rs::fortran::{FArray, FChar};
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::read_upf_v1_module::{ReadUpfV1, V1Error};
use std::io::{self, BufRead, Write};

type ReadSection = fn(&mut ReadUpfV1, &mut pseudo_upf) -> std::result::Result<i32, V1Error>;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn emit(output: &mut impl Write, state: &pseudo_upf) -> Result<()> {
    writeln!(output, "@@UPF_DUMP_BEGIN")?;
    output.write_all(&dump::dump_upf_v1(state, 0))?;
    writeln!(output, "@@UPF_DUMP_END")?;
    writeln!(output, "@@SECTION_END")?;
    Ok(())
}

fn observe(path: &str, complete: bool, output: &mut impl Write) -> Result<()> {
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
    if complete {
        return emit(output, &upf);
    }

    // The READ of the radii fails at the closing tag of these records.
    // The reference observation of this state executes no failed READ, so
    // require here what the reader keeps: the zeros and the blank labels
    // assigned before that READ.
    let nbeta = upf.nbeta.ok_or("missing projector count")?;
    let n = usize::try_from(nbeta)?;
    for array in [&upf.rcut, &upf.rcutus] {
        let radii = array.as_ref().ok_or("unallocated projector radii")?;
        if radii.shape() != [n]
            || radii.lower_bounds() != [1]
            || radii
                .as_defined_slice()?
                .iter()
                .any(|&radius| radius != 0.0)
        {
            return Err("unexpected radius in an incomplete BETA record".into());
        }
    }
    let labels = upf
        .els_beta
        .as_ref()
        .ok_or("unallocated projector labels")?;
    if labels.shape() != [n]
        || labels
            .as_defined_slice()?
            .iter()
            .any(|label| *label != FChar::blank())
    {
        return Err("unexpected label in incomplete BETA record".into());
    }
    // Match the selected numerical fields, leaving BETA metadata out of
    // this state. The comparison of the complete reader covers them.
    let numerical = pseudo_upf {
        rcut: None,
        rcutus: None,
        els_beta: None,
        ..upf
    };
    emit(output, &numerical)?;

    // PP_INFO has its own independently defined fixed-width record. Never
    // copy these fields into the numerical or file-wide reader state.
    let mut info = pseudo_upf::default();
    dump::seed_upf(&mut info);
    info.nbeta = Some(nbeta);
    info.rcut = Some(FArray::uninitialized([n], [1])?);
    info.rcutus = Some(FArray::uninitialized([n], [1])?);
    info.els_beta = Some(FArray::uninitialized([n], [1])?);
    if reader.scan_begin(b"INFO", true) != Some(0)
        || reader.read_pseudo_ppinfo(&mut info)? != 0
        || !reader.messages.is_empty()
    {
        return Err("invalid PP_INFO record".into());
    }
    emit(output, &info)
}

fn main() -> Result<()> {
    let mut stdout = io::stdout().lock();
    for request in io::stdin().lock().lines() {
        let request = request?;
        let (mode, path) = request.split_once(' ').ok_or("missing section input")?;
        let complete = match mode {
            "0" => true,
            "1" => false,
            _ => return Err("unknown section request".into()),
        };
        observe(path, complete, &mut stdout)?;
    }
    Ok(())
}
