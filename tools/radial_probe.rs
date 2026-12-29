//! Validation process for the complete radial module and pointer lifecycle.
use qe_rs::fortran::FPointer;
use qe_rs::upf::radial_grids::*;
use std::io::{self, Read, Write};
struct Input {
    words: std::vec::IntoIter<String>,
}
impl Input {
    fn word(&mut self) -> String {
        self.words.next().unwrap()
    }
    fn int(&mut self) -> i32 {
        self.word().parse().unwrap()
    }
    fn real(&mut self) -> f64 {
        f64::from_bits(u64::from_str_radix(&self.word(), 16).unwrap())
    }
    fn values(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.real()).collect()
    }
}
fn line(name: &str, values: &[f64]) {
    print!("{name}");
    for &v in values {
        print!(" {:016X}", v.to_bits());
    }
    println!();
}
fn scalar(value: Option<f64>) -> String {
    value.map_or("?".into(), |v| format!("{:016X}", v.to_bits()))
}
fn dump(g: &radial_grid_type) -> Result<(), RadialError> {
    println!(
        "@ grid {} {} {} {} {}",
        g.mesh.unwrap(),
        scalar(g.xmin),
        scalar(g.rmax),
        scalar(g.zmesh),
        scalar(g.dx)
    );
    for (name, p) in [
        ("r", &g.r),
        ("r2", &g.r2),
        ("rab", &g.rab),
        ("sqr", &g.sqr),
        ("rm1", &g.rm1),
        ("rm2", &g.rm2),
        ("rm3", &g.rm3),
    ] {
        line(
            name,
            p.borrow()?
                .as_defined_slice()
                .map_err(qe_rs::fortran::PointerError::from)?,
        );
    }
    Ok(())
}
fn load(p: &FPointer<f64, 1>, values: Vec<f64>) -> Result<(), RadialError> {
    for (i, v) in values.into_iter().enumerate() {
        p.set_linear(i, v)?;
    }
    Ok(())
}
fn lifecycle() -> Result<(), RadialError> {
    let mut g = radial_grid_type::default();
    nullify_radial_grid(&mut g);
    allocate_radial_grid(&mut g, 3)?;
    g.r.fill(7.)?;
    let mut alias = g.r.clone();
    alias.set([2], 11.)?;
    println!("@ alias {:016X}", g.r.get([2])?.to_bits());
    allocate_radial_grid(&mut g, 2)?;
    println!("@ retained {:016X}", alias.get([2])?.to_bits());
    for p in [&g.r, &g.r2, &g.rab, &g.sqr, &g.rm1, &g.rm2, &g.rm3] {
        p.fill(5.)?;
    }
    g.xmin = Some(-1.);
    g.rmax = Some(2.);
    g.zmesh = Some(3.);
    g.dx = Some(0.1);
    let mut h = radial_grid_type::default();
    nullify_radial_grid(&mut h);
    radial_grid_COPY(&g, &mut h)?;
    h.r.set([1], 17.)?;
    println!(
        "@ deepcopy {:016X} {:016X}",
        g.r.get([1])?.to_bits(),
        h.r.get([1])?.to_bits()
    );
    deallocate_radial_grid_s(&mut h)?;
    println!("@ freed {}", h.mesh.unwrap());
    g.r.nullify();
    deallocate_radial_grid_s(&mut g)?;
    println!(
        "@ nullify {} {:016X}",
        g.mesh.unwrap(),
        alias.get([2])?.to_bits()
    );
    alias.deallocate()?;
    let mut gs = [radial_grid_type::default(), radial_grid_type::default()];
    for g in &mut gs {
        nullify_radial_grid(g);
        allocate_radial_grid(g, 0)?;
    }
    deallocate_radial_grid_v(&mut gs)?;
    println!("@ vector {} {}", gs[0].mesh.unwrap(), gs[1].mesh.unwrap());
    Ok(())
}
fn execute(input: &mut Input) -> Result<(), RadialError> {
    let op = input.word();
    match op.as_str() {
        "MESH" | "STRICT" => {
            let rmax = input.real();
            let zmesh = input.real();
            let mut xmin = input.real();
            let dx = input.real();
            let ib = input.int();
            let initial = input.int();
            let mut g = radial_grid_type::default();
            nullify_radial_grid(&mut g);
            if initial != 0 {
                allocate_radial_grid(&mut g, 2)?;
            }
            if op == "STRICT" {
                let result = do_mesh(rmax, zmesh, &mut xmin, dx, ib, &mut g);
                println!(
                    "@ strict {} {} {:?}",
                    scalar(g.xmin),
                    scalar(Some(xmin)),
                    result
                );
                return Ok(());
            }
            do_mesh_gnu_reference(rmax, zmesh, &mut xmin, dx, ib, &mut g)?;
            println!("@ provenance UsedGnuPointerRetention");
            line("xmin", &[xmin]);
            dump(&g)?;
        }
        "SERIES" => {
            let f = input.values(4);
            let r = input.values(4);
            let r2 = input.values(4);
            let mut b = input.values(6);
            series(&f, &r, &r2, &mut b)?;
            line("b", &b);
        }
        "HARTREE" | "HARTREE_MISMATCH" | "CHECK" => {
            let k = input.int();
            let nst = input.int();
            let m = input.int();
            let dx = input.real();
            let n = usize::try_from(m).unwrap_or(0);
            let mut g = radial_grid_type::default();
            nullify_radial_grid(&mut g);
            allocate_radial_grid(&mut g, m)?;
            g.dx = Some(dx);
            load(&g.r, input.values(n))?;
            load(&g.r2, input.values(n))?;
            load(&g.sqr, input.values(n))?;
            if op == "CHECK" {
                load(&g.rab, input.values(n))?;
                check_mesh(&g)?;
                println!("@ check ok");
            } else {
                if op == "HARTREE_MISMATCH" {
                    g.mesh = Some(m + 1);
                }
                let f = input.values(n);
                let mut vh = input.values(n + 2);
                hartree(k, nst, m, &g, &f, &mut vh)?;
                line("vh", &vh);
            }
        }
        "LIFECYCLE" => lifecycle()?,
        _ => panic!("unknown operation"),
    };
    println!("@ returned");
    Ok(())
}
fn main() {
    let mut data = String::new();
    io::stdin().read_to_string(&mut data).unwrap();
    let mut input = Input {
        words: data
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>()
            .into_iter(),
    };
    if let Err(error) = execute(&mut input) {
        match error {
            RadialError::Qe(e) => {
                let p = "%".repeat(78);
                print!(
                    "\n {p}\n     Error in routine {} ({}):\n     {}\n {p}\n\n     stopping ...\n",
                    e.routine,
                    e.code,
                    e.message.trim_end_matches(' ')
                );
                std::process::exit(1);
            }
            RadialError::OriginalStop { stdout } => {
                io::stdout().write_all(&stdout).unwrap();
            }
            other => {
                println!("@ safe-error {other:?}");
                std::process::exit(2);
            }
        }
    }
}
