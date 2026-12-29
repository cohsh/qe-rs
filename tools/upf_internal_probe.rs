//! Independent-process probe for the complete UPF internal conversion module.
#[path = "upf_dump.rs"]
mod dump;
use qe_rs::fortran::FArray;
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::radial_grids::radial_grid_type;
use qe_rs::upf::read_upf_new_module::ReadUpfNew;
use qe_rs::upf::upf_auxtools::upf_check_atwfc_norm;
use qe_rs::upf::upf_to_internal::{
    GnuRetainedSuffix, add_upf_grid, set_upf_q, set_upf_q_gnu_reference,
};
use std::io::{self, Read, Write};

struct Tokens<'a>(std::str::SplitWhitespace<'a>);
impl Tokens<'_> {
    fn integer(&mut self) -> i32 {
        self.0.next().unwrap().parse().unwrap()
    }
    fn real(&mut self) -> f64 {
        f64::from_bits(u64::from_str_radix(self.0.next().unwrap(), 16).unwrap())
    }
    fn reals(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.real()).collect()
    }
}
fn real(out: &mut Vec<u8>, value: f64) {
    if value.is_nan() {
        writeln!(out, "NAN").unwrap();
    } else {
        writeln!(out, "{:016X}", value.to_bits()).unwrap();
    }
}
fn dump_grid(out: &mut Vec<u8>, grid: &radial_grid_type) {
    writeln!(out, "GRID").unwrap();
    writeln!(out, "{}", grid.mesh.unwrap()).unwrap();
    for value in [grid.dx, grid.xmin, grid.zmesh] {
        real(out, value.unwrap());
    }
    writeln!(out, "rmax SKIP original-OUT-unassigned").unwrap();
    for (name, pointer) in [
        ("r", &grid.r),
        ("r2", &grid.r2),
        ("rab", &grid.rab),
        ("sqr", &grid.sqr),
        ("rm1", &grid.rm1),
        ("rm2", &grid.rm2),
        ("rm3", &grid.rm3),
    ] {
        let a = pointer.borrow().unwrap();
        writeln!(out, "{name} {} {}", a.shape()[0], a.lower_bounds()[0]).unwrap();
        for (value, defined) in a.data().iter().zip(a.defined()) {
            if *defined {
                real(out, *value);
            } else {
                writeln!(out, "UNDEFINED").unwrap();
            }
        }
    }
}
fn dump_q(out: &mut Vec<u8>, upf: &pseudo_upf) {
    if let Some(a) = &upf.qfuncl {
        writeln!(out, "Q A").unwrap();
        for value in a.shape() {
            writeln!(out, "{value}").unwrap();
        }
        for value in a.lower_bounds() {
            writeln!(out, "{value}").unwrap();
        }
        for (value, defined) in a.data().iter().zip(a.defined()) {
            if *defined {
                real(out, *value);
            } else {
                writeln!(out, "UNDEFINED").unwrap();
            }
        }
    } else {
        writeln!(out, "Q U").unwrap();
    }
}
fn output(upf: &pseudo_upf, grid: Option<&radial_grid_type>, ierr: i32) -> Vec<u8> {
    let mut out = dump::dump_upf_internal(upf, ierr, false);
    dump_q(&mut out, upf);
    if let Some(grid) = grid {
        dump_grid(&mut out, grid);
    }
    out
}
fn print_observations(out: &mut impl Write, events: &[GnuRetainedSuffix]) -> io::Result<()> {
    for event in events {
        writeln!(
            out,
            "GNU_RETAINED {} {} {} {} {} {}",
            event.nb, event.mb, event.packed_pair, event.l, event.first, event.last
        )?;
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let first = args.next();
    let gnu_reference = first.as_ref().is_some_and(|arg| arg == "--gnu");
    let path = if gnu_reference {
        Some(args.next().ok_or("expected filename after --gnu")?)
    } else {
        first
    };
    if let Some(path) = path {
        let mut upf = pseudo_upf::default();
        dump::seed_upf(&mut upf);
        let mut reader = ReadUpfNew::default();
        let ierr = reader.read_upf_new(std::path::Path::new(&path), &mut upf)?;
        let mut out = io::stdout().lock();
        for message in reader.message_bytes {
            out.write_all(&message)?;
            out.write_all(b"\n")?;
        }
        if ierr == 0 || ierr == -2 {
            if gnu_reference {
                let report = set_upf_q_gnu_reference(&mut upf)?;
                print_observations(&mut out, &report.observations)?;
            } else {
                set_upf_q(&mut upf)?;
            }
            let mut grid = radial_grid_type::default();
            add_upf_grid(&upf, &mut grid)?;
            let report = upf_check_atwfc_norm(&mut upf, None)?;
            out.write_all(&report.stdout_bytes())?;
            writeln!(out, "@@UPF_DUMP_BEGIN")?;
            out.write_all(&output(&upf, Some(&grid), ierr))?;
            writeln!(out, "@@UPF_DUMP_END")?;
        } else {
            writeln!(out, "@@UPF_DUMP_BEGIN")?;
            out.write_all(&dump::dump_upf_internal(&upf, ierr, false))?;
            writeln!(out, "@@UPF_DUMP_END")?;
        }
        return Ok(());
    }
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut out = io::stdout().lock();
    for line in input.lines() {
        let mut tokens = Tokens(line.split_whitespace());
        let mode = tokens.0.next().unwrap();
        let id = tokens.integer();
        let mut upf = pseudo_upf::default();
        dump::seed_upf(&mut upf);
        writeln!(out, "CASE {id}")?;
        match mode {
            "G" => {
                let mesh = tokens.integer();
                upf.mesh = Some(mesh);
                upf.dx = Some(tokens.real());
                upf.xmin = Some(tokens.real());
                upf.zmesh = Some(tokens.real());
                upf.rmax = Some(tokens.real());
                upf.r = Some(FArray::from_vec(
                    [mesh as usize],
                    [1],
                    tokens.reals(mesh as usize),
                )?);
                upf.rab = Some(FArray::from_vec(
                    [mesh as usize],
                    [1],
                    tokens.reals(mesh as usize),
                )?);
                let mut grid = radial_grid_type::default();
                grid.r.allocate([1], [1])?;
                grid.r.set([1], 17.0)?;
                let alias = grid.r.clone();
                add_upf_grid(&upf, &mut grid)?;
                let mut data = output(&upf, Some(&grid), 0);
                writeln!(&mut data, "OLD_ALIAS")?;
                real(&mut data, alias.get([1])?);
                out.write_all(&data)?;
            }
            "Q" | "QG" => {
                let mesh = tokens.integer();
                let nbeta = tokens.integer();
                let nqlc = tokens.integer();
                let nqf = tokens.integer();
                let kkbeta = tokens.integer();
                upf.mesh = Some(mesh);
                upf.nbeta = Some(nbeta);
                upf.nqlc = Some(nqlc);
                upf.nqf = Some(nqf);
                upf.kkbeta = Some(kkbeta);
                upf.tvanp = Some(tokens.integer() != 0);
                upf.q_with_l = Some(tokens.integer() != 0);
                let coefficient_lower = tokens.integer();
                let count = nbeta.max(0) as usize;
                let angular = nqlc.max(0) as usize;
                let pairs = (nbeta * (nbeta + 1) / 2).max(0) as usize;
                upf.lll = Some(FArray::from_vec(
                    [count],
                    [1],
                    (0..count).map(|_| tokens.integer()).collect(),
                )?);
                upf.r = Some(FArray::from_vec(
                    [mesh as usize],
                    [1],
                    tokens.reals(mesh as usize),
                )?);
                upf.qfunc = Some(FArray::from_vec(
                    [mesh as usize, pairs],
                    [1, 1],
                    tokens.reals(mesh as usize * pairs),
                )?);
                upf.rinner = Some(FArray::from_vec([angular], [1], tokens.reals(angular))?);
                upf.qfcoef = Some(FArray::from_vec(
                    [nqf.max(0) as usize, angular, count, count],
                    [coefficient_lower, 1, 1, 1],
                    tokens.reals(nqf.max(0) as usize * angular * count * count),
                )?);
                if mode == "QG" {
                    let report = set_upf_q_gnu_reference(&mut upf)?;
                    print_observations(&mut out, &report.observations)?;
                } else {
                    set_upf_q(&mut upf)?;
                }
                out.write_all(&output(&upf, None, 0))?;
            }
            _ => panic!("unknown case mode"),
        }
    }
    Ok(())
}
