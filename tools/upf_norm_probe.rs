//! Validation-only independent process: construct/read UPF, normalize, serialize.
#[path = "upf_dump.rs"]
mod dump;
use qe_rs::fortran::{FArray, FChar};
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::read_upf_new_module::ReadUpfNew;
use qe_rs::upf::read_upf_v1_module::ReadUpfV1;
use qe_rs::upf::upf_auxtools::upf_check_atwfc_norm;
use std::io::{self, Read, Write};
fn unhex(s: &str) -> Vec<u8> {
    if s == "_" {
        return vec![];
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}
fn ints(s: &str) -> Vec<i32> {
    s.split_whitespace()
        .filter(|s| *s != "_")
        .map(|s| s.parse().unwrap())
        .collect()
}
fn reals(s: &str) -> Vec<f64> {
    s.split_whitespace()
        .filter(|s| *s != "_")
        .map(|s| f64::from_bits(u64::from_str_radix(s, 16).unwrap()))
        .collect()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut upf = pseudo_upf::default();
    dump::seed_upf(&mut upf);
    let mut stdout = io::stdout().lock();
    let mut legacy = false;
    let ierr;
    let psfile;
    if args.is_empty() {
        let mut input = String::new();
        io::stdin().read_to_string(&mut input)?;
        let lines: Vec<_> = input.lines().collect();
        let p: Vec<_> = lines[0].split_whitespace().collect();
        let mesh: i32 = p[0].parse()?;
        let nb: i32 = p[1].parse()?;
        let nw: i32 = p[2].parse()?;
        let k: i32 = p[3].parse()?;
        let tv = p[4] == "1";
        let so = p[5] == "1";
        psfile = if p[6] == "-" { None } else { Some(unhex(p[6])) };
        upf.psd = Some(FChar::from_bytes(&unhex(p[7])));
        upf.mesh = Some(mesh);
        upf.nbeta = Some(nb);
        upf.nwfc = Some(nw);
        upf.kkbeta = Some(k);
        upf.tvanp = Some(tv);
        upf.has_so = Some(so);
        let m = usize::try_from(mesh).unwrap_or(0);
        let b = usize::try_from(nb).unwrap_or(0);
        let w = usize::try_from(nw).unwrap_or(0);
        upf.lchi = Some(FArray::from_vec([w], [1], ints(lines[1]))?);
        upf.jchi = Some(FArray::from_vec([w], [1], reals(lines[2]))?);
        upf.oc = Some(FArray::from_vec([w], [1], reals(lines[3]))?);
        upf.els = Some(FArray::from_vec(
            [w],
            [1],
            lines[4]
                .split_whitespace()
                .filter(|s| *s != "_")
                .map(|s| FChar::from_bytes(&unhex(s)))
                .collect(),
        )?);
        upf.lll = Some(FArray::from_vec([b], [1], ints(lines[5]))?);
        upf.jjj = Some(FArray::from_vec([b], [1], reals(lines[6]))?);
        upf.rab = Some(FArray::from_vec([m], [1], reals(lines[7]))?);
        upf.chi = Some(FArray::from_vec([m, w], [1; 2], reals(lines[8]))?);
        upf.beta = Some(FArray::from_vec([m, b], [1; 2], reals(lines[9]))?);
        upf.qqq = Some(FArray::from_vec([b, b], [1; 2], reals(lines[10]))?);
        ierr = 0;
    } else {
        legacy = args[0] == "v1";
        psfile = if args.get(2).is_some_and(|s| s != "-") {
            Some(unhex(&args[2]))
        } else {
            None
        };
        if legacy {
            let mut reader = ReadUpfV1::from_bytes(&std::fs::read(&args[1])?);
            let result = reader.read_upf_v1(&mut upf);
            for message in reader.messages {
                stdout.write_all(&message)?;
                stdout.write_all(b"\n")?;
            }
            ierr = result?.ok_or("original undefined IERR")?;
        } else {
            let mut reader = ReadUpfNew::default();
            let result = reader.read_upf_new(std::path::Path::new(&args[1]), &mut upf);
            for message in reader.message_bytes {
                stdout.write_all(&message)?;
                stdout.write_all(b"\n")?;
            }
            ierr = result?;
        }
    }
    if ierr == 0 || (!legacy && ierr == -2) {
        match upf_check_atwfc_norm(&mut upf, psfile.as_deref()) {
            Ok(report) => stdout.write_all(&report.stdout_bytes())?,
            Err(error) => {
                for message in error.messages {
                    stdout.write_all(&message.stdout_bytes())?;
                }
                writeln!(stdout, "@@NORM_SAFE_ERROR {:?}", error.kind)?;
                return Ok(());
            }
        }
    }
    writeln!(stdout, "@@UPF_DUMP_BEGIN")?;
    stdout.write_all(&if legacy {
        dump::dump_upf_v1(&upf, ierr)
    } else {
        dump::dump_upf(&upf, ierr)
    })?;
    writeln!(stdout, "@@UPF_DUMP_END")?;
    Ok(())
}
