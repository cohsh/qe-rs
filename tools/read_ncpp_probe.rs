//! Validation-only independent process for the complete old-NC reader.
#[path = "upf_dump.rs"]
mod dump;
use qe_rs::fortran::FArray;
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::radial_grids::radial_grid_type;
use qe_rs::upf::read_ncpp::{ReadNcpp, bachel};
use qe_rs::upf::upf_auxtools::upf_check_atwfc_norm;
use qe_rs::upf::upf_to_internal::add_upf_grid;
use std::io::{self, Read, Write};

fn real(out: &mut impl Write, v: f64) -> io::Result<()> {
    if v.is_nan() {
        writeln!(out, "NAN")
    } else {
        writeln!(out, "{:016X}", v.to_bits())
    }
}
fn beta(out: &mut impl Write, p: &pseudo_upf) -> io::Result<()> {
    if let Some(a) = &p.beta {
        writeln!(out, "ncpp.beta A")?;
        for d in a.shape() {
            writeln!(out, "{d}")?;
        }
        for d in a.lower_bounds() {
            writeln!(out, "{d}")?;
        }
        for (v, defined) in a.data().iter().zip(a.defined()) {
            if *defined {
                real(out, *v)?;
            } else {
                writeln!(out, "UNDEFINED")?;
            }
        }
    } else {
        writeln!(out, "ncpp.beta U")?;
    }
    Ok(())
}
fn grid(out: &mut impl Write, g: &radial_grid_type) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(out, "grid.mesh {}", g.mesh.unwrap())?;
    for (name, v) in [("dx", g.dx), ("xmin", g.xmin), ("zmesh", g.zmesh)] {
        write!(out, "grid.{name} ")?;
        real(out, v.unwrap())?;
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
        for (v, defined) in a.data().iter().zip(a.defined()) {
            if *defined {
                real(out, *v)?;
            } else {
                writeln!(out, "UNDEFINED")?;
            }
        }
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or("expected mode")?;
    if mode == "bachel" {
        let mut text = String::new();
        io::stdin().read_to_string(&mut text)?;
        let mut words = text.split_whitespace();
        let n: i32 = words.next().ok_or("npseu")?.parse()?;
        let mut lmax = Vec::new();
        for _ in 0..n {
            lmax.push(words.next().ok_or("lmax")?.parse()?);
        }
        let mut a = Vec::new();
        for _ in 0..12 * n {
            a.push(f64::from_bits(u64::from_str_radix(
                words.next().ok_or("alps")?,
                16,
            )?));
        }
        let mut p = Vec::new();
        for _ in 0..24 * n {
            p.push(f64::from_bits(u64::from_str_radix(
                words.next().ok_or("aps")?,
                16,
            )?));
        }
        let alps = FArray::from_vec([3, 4, n as usize], [-3, -4, -5], a)?;
        let mut aps = FArray::from_vec([6, 4, n as usize], [-7, -8, -9], p)?;
        bachel(
            n,
            &FArray::from_vec([n as usize], [-1], lmax)?,
            &alps,
            &mut aps,
        )?;
        let mut out = io::stdout().lock();
        for v in aps.as_defined_slice()? {
            real(&mut out, *v)?;
        }
        return Ok(());
    }
    let path = args.next().ok_or("expected filename")?;
    let bytes = std::fs::read(path)?;
    let mut p = pseudo_upf::default();
    dump::seed_upf(&mut p);
    let mut reader = ReadNcpp::from_bytes(&bytes);
    let result = reader.read_ncpp(&mut p);
    let mut out = io::stdout().lock();
    for m in &reader.messages {
        out.write_all(m)?;
        out.write_all(b"\n")?;
    }
    let ierr = match result {
        Ok(v) => v,
        Err(e) => {
            writeln!(out, "SAFE_ERROR {e:?}")?;
            return Err(e.into());
        }
    };
    if mode == "observe" {
        writeln!(out, "OBSERVED_IERR {ierr}")?;
        return Ok(());
    }
    let mut g = radial_grid_type::default();
    if ierr == 0 {
        add_upf_grid(&p, &mut g)?;
        if mode == "norm" {
            let report = upf_check_atwfc_norm(&mut p, None)?;
            out.write_all(&report.stdout_bytes())?;
        }
    }
    let mut body = Vec::new();
    writeln!(
        &mut body,
        "STAGE {}",
        if mode == "norm" && ierr == 0 {
            "norm"
        } else {
            "reader"
        }
    )?;
    body.extend(dump::dump_upf_ncpp(&p, ierr));
    if ierr == 0 {
        beta(&mut body, &p)?;
        grid(&mut body, &g)?;
    }
    writeln!(out, "@@UPF_DUMP_BEGIN")?;
    out.write_all(&body)?;
    writeln!(out, "@@UPF_DUMP_END")?;
    Ok(())
}
