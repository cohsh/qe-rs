//! Additional validation glue for the canonical Rust beef_interface API.
//! No original Fortran/C procedure is replaced. Enabled ensemble/normal FP
//! routines are never called by this program.
#![forbid(unsafe_code)]

use qe_rs::xc::beef_interface::{
    self, BeefInterfaceConfiguration, BeefInterfaceContext, BeefInterfaceError,
};
use qe_rs::xc::beefun::{BeefNormrandDrawOrder, BeefState};
use qe_rs::xc::glibc_random::{self, GlibcRandomHost};
use std::cell::Cell;
use std::error::Error;
use std::io::{self, Read, Write};

const ROWS: usize = 48;
const CANARY: u64 = 0x7FF8_0000_0000_0101;
const RAW: [u64; 8] = [
    0,
    0x8000_0000_0000_0000,
    1,
    0x000F_FFFF_FFFF_FFFF,
    0x0010_0000_0000_0000,
    0x7FEF_FFFF_FFFF_FFFF,
    0x7FF8_0000_0000_0123,
    0x7FF0_0000_0000_0456,
];

struct Row {
    mode: i32,
    addlda: i32,
    raw: [u64; 3],
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn integer(value: &str) -> io::Result<i32> {
    let result: i32 = value.parse().map_err(|_| invalid("integer parse"))?;
    if result.to_string() != value {
        return Err(invalid("noncanonical integer"));
    }
    Ok(result)
}

fn raw_word(value: &str) -> io::Result<u64> {
    if value.len() != 16
        || !value
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'A'..=b'F').contains(&c))
    {
        return Err(invalid("raw hex word spelling"));
    }
    u64::from_str_radix(value, 16).map_err(|_| invalid("raw hex word"))
}

fn input() -> io::Result<Vec<Row>> {
    let mut bytes = Vec::new();
    io::stdin().take(16 * 1024 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > 16 * 1024
        || !bytes.ends_with(b"\n")
        || !bytes.iter().all(|c| *c == b'\n' || (32..=126).contains(c))
    {
        return Err(invalid("bounded canonical ASCII input"));
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| invalid("input UTF-8"))?;
    let mut lines = text.split_terminator('\n');
    if lines.next() != Some("BEEF_INTERFACE_COMPUTE_V1") || lines.next() != Some("ROWS 48") {
        return Err(invalid("input header"));
    }
    let mut result = Vec::with_capacity(ROWS);
    for id in 0..ROWS {
        let values: Vec<_> = lines
            .next()
            .ok_or_else(|| invalid("incomplete input"))?
            .split(' ')
            .collect();
        if values.len() != 7
            || values.iter().any(|s| s.is_empty())
            || values[0] != "ROW"
            || integer(values[1])? != id as i32
        {
            return Err(invalid("row shape/id"));
        }
        let mode = integer(values[2])?;
        let addlda = integer(values[3])?;
        if ![-4, -3, -2, -1, 0, 29].contains(&mode) || ![0, 1].contains(&addlda) {
            return Err(invalid("source-defined mode/addlda"));
        }
        result.push(Row {
            mode,
            addlda,
            raw: [
                raw_word(values[4])?,
                raw_word(values[5])?,
                raw_word(values[6])?,
            ],
        });
    }
    if lines.next() != Some("END") || lines.next().is_some() {
        return Err(invalid("input END/extra data"));
    }
    // Exact prospective input SHA remains a controller obligation.
    Ok(result)
}

fn emit<W: Write>(out: &mut W, id: usize, name: &str, cells: &[&Cell<f64>]) -> io::Result<()> {
    write!(out, "RESULT {id} {name}")?;
    for cell in cells {
        write!(out, " {:016X}", cell.get().to_bits())?;
    }
    writeln!(out)
}

fn compute(context: &BeefInterfaceContext<'_>, rows: &[Row]) -> Result<(), Box<dyn Error>> {
    let mut out = io::stdout().lock();
    let tbeef = Cell::new(0);
    let ionode = Cell::new(false);
    if !beef_interface::beef_set_type(context, Some(&tbeef), Some(&ionode), &mut out)? {
        return Err(invalid("initial enabled type").into());
    }
    writeln!(out, "BEGIN BEEF_INTERFACE_COMPUTE_V1 48")?;
    for (id, row) in rows.iter().enumerate() {
        let mode = Cell::new(row.mode);
        let addlda = Cell::new(row.addlda);
        beef_interface::beefsetmode(context, Some(&mode))?;
        // Every original scalar actual is distinct, initialized, and mutable.
        // Recreate the bank before each call; no C-only alias domain is used.
        for name in ["beefx", "beeflocalcorr", "beeflocalcorrspin"] {
            let r = Cell::new(f64::from_bits(row.raw[0]));
            let g = Cell::new(f64::from_bits(row.raw[1]));
            let z = Cell::new(f64::from_bits(row.raw[2]));
            let e = Cell::new(f64::from_bits(CANARY));
            let dr = Cell::new(f64::from_bits(CANARY));
            let drup = Cell::new(f64::from_bits(CANARY));
            let drdown = Cell::new(f64::from_bits(CANARY));
            let dg = Cell::new(f64::from_bits(CANARY));
            match name {
                "beefx" => {
                    beef_interface::beefx(
                        context,
                        Some(&r),
                        Some(&g),
                        Some(&e),
                        Some(&dr),
                        Some(&dg),
                        Some(&addlda),
                    )?;
                    emit(&mut out, id, name, &[&e, &dr, &dg])?;
                }
                "beeflocalcorr" => {
                    beef_interface::beeflocalcorr(
                        context,
                        Some(&r),
                        Some(&g),
                        Some(&e),
                        Some(&dr),
                        Some(&dg),
                        Some(&addlda),
                    )?;
                    emit(&mut out, id, name, &[&e, &dr, &dg])?;
                }
                "beeflocalcorrspin" => {
                    beef_interface::beeflocalcorrspin(
                        context,
                        Some(&r),
                        Some(&z),
                        Some(&g),
                        Some(&e),
                        Some(&drup),
                        Some(&drdown),
                        Some(&dg),
                        Some(&addlda),
                    )?;
                    emit(&mut out, id, name, &[&e, &drup, &drdown, &dg])?;
                }
                _ => return Err(invalid("internal routine selector").into()),
            }
        }
    }
    writeln!(out, "END 48")?;
    Ok(())
}

fn controls(context: &BeefInterfaceContext<'_>) -> Result<(), Box<dyn Error>> {
    let mut out = io::stdout().lock();
    let mut metadata = io::stderr().lock();
    writeln!(metadata, "BEGIN BEEF_INTERFACE_CONTROLS_V1 4")?;
    for (id, (typ, node)) in [(7, false), (0, true), (7, false), (0, false)]
        .into_iter()
        .enumerate()
    {
        let tbeef = Cell::new(typ);
        let ionode = Cell::new(node);
        metadata.flush()?;
        let ok = beef_interface::beef_set_type(context, Some(&tbeef), Some(&ionode), &mut out)?;
        writeln!(
            metadata,
            "SET {id} {typ} {} {}",
            if node { 1 } else { 0 },
            if ok { 1 } else { 0 }
        )?;
    }
    writeln!(metadata, "END 4")?;
    Ok(())
}

fn bank<W: Write>(out: &mut W, label: &str, values: &[Cell<f64>]) -> io::Result<()> {
    write!(out, "{label}")?;
    for value in values {
        write!(out, " {:016X}", value.get().to_bits())?;
    }
    writeln!(out)
}

fn noops(context: &BeefInterfaceContext<'_>) -> Result<(), Box<dyn Error>> {
    let values: Vec<_> = RAW
        .into_iter()
        .map(|v| Cell::new(f64::from_bits(v)))
        .collect();
    let beefxc: Vec<_> = (1_u64..=35)
        .map(|i| Cell::new(f64::from_bits(0x7FF8_0000_0000_1000 + i)))
        .collect();
    let ensemble: Vec<_> = (1_u64..=2003)
        .map(|i| Cell::new(f64::from_bits(0x7FF8_0000_0000_2000 + i)))
        .collect();
    let mode = Cell::new(i32::MIN);
    let seed = Cell::new(-1);
    let addlda = Cell::new(-7);
    let mut out = io::stdout().lock();
    writeln!(out, "BEGIN BEEF_INTERFACE_NOBEEF_V1 7")?;
    bank(&mut out, "BANK_BEFORE", &values)?;
    bank(&mut out, "BEEFXC_BEFORE", &beefxc)?;
    bank(&mut out, "ENSEMBLE_BEFORE", &ensemble)?;
    beef_interface::beefx(
        context,
        Some(&values[0]),
        Some(&values[1]),
        Some(&values[3]),
        Some(&values[4]),
        Some(&values[7]),
        Some(&addlda),
    )?;
    beef_interface::beeflocalcorr(
        context,
        Some(&values[0]),
        Some(&values[1]),
        Some(&values[3]),
        Some(&values[4]),
        Some(&values[7]),
        Some(&addlda),
    )?;
    beef_interface::beeflocalcorrspin(
        context,
        Some(&values[0]),
        Some(&values[2]),
        Some(&values[1]),
        Some(&values[3]),
        Some(&values[5]),
        Some(&values[6]),
        Some(&values[7]),
        Some(&addlda),
    )?;
    beef_interface::beefsetmode(context, Some(&mode))?;
    beef_interface::beefrandinit(context, Some(&seed))?;
    beef_interface::beefrandinitdef(context)?;
    beef_interface::beefensemble(context, Some(&beefxc), Some(&ensemble))?;
    bank(&mut out, "BANK_AFTER", &values)?;
    bank(&mut out, "BEEFXC_AFTER", &beefxc)?;
    bank(&mut out, "ENSEMBLE_AFTER", &ensemble)?;
    writeln!(out, "INTS {} {} {}", mode.get(), seed.get(), addlda.get())?;
    writeln!(out, "END 7")?;
    Ok(())
}

fn integers(
    context: &BeefInterfaceContext<'_>,
    host: &GlibcRandomHost,
    enabled: bool,
) -> Result<(), Box<dyn Error>> {
    let mut out = io::stdout().lock();
    writeln!(out, "BEGIN BEEF_INTERFACE_INTEGER_V1 6 8")?;
    for stage in 0..6 {
        if !enabled {
            // Additional real provider setup; never a substitute QE routine.
            glibc_random::srandom(7, host);
        }
        if stage == 0 {
            beef_interface::beefrandinitdef(context)?;
        } else {
            let seed = Cell::new([0, 1, -1, i32::MIN, 2][stage - 1]);
            beef_interface::beefrandinit(context, Some(&seed))?;
        }
        for draw in 0..8 {
            let value = glibc_random::random(host);
            writeln!(out, "DRAW {stage} {draw} {value}")?;
        }
    }
    writeln!(out, "END 48")?;
    Ok(())
}

fn fatal(context: &BeefInterfaceContext<'_>) -> Result<(), Box<dyn Error>> {
    let tbeef = Cell::new(0);
    let ionode = Cell::new(false);
    let mut out = io::stdout().lock();
    match beef_interface::beef_set_type(context, Some(&tbeef), Some(&ionode), &mut out) {
        Err(BeefInterfaceError::Stop(stop)) => {
            out.write_all(&stop.stdout)?;
            out.flush()?;
            eprintln!("RUST_STOP_REQUEST code={} exit=1", stop.code);
            // Validation glue maps the real structured fatal request to a
            // process status. This does not simulate Fortran MPI_ABORT.
            std::process::exit(1);
        }
        Err(error) => Err(error.into()),
        Ok(_) => Err(invalid("disabled fatal unexpectedly returned").into()),
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 || !["enabled", "nobeef"].contains(&args[1].as_str()) {
        return Err(invalid("expected enabled|nobeef COMMAND").into());
    }
    let enabled = args[1] == "enabled";
    let command = args[2].as_str();
    if !["controls", "compute", "integer", "fatal"].contains(&command)
        || command == "compute" && !enabled
        || command == "fatal" && enabled
    {
        return Err(invalid("unsupported command/configuration").into());
    }
    let rows = if command == "compute" {
        Some(input()?)
    } else {
        None
    };
    let state = BeefState::default();
    let host = GlibcRandomHost::default();
    let configuration = if enabled {
        BeefInterfaceConfiguration::Enabled {
            state: &state,
            host: &host,
            // Required data only: none of these commands executes normrand or
            // enabled ensemble, so this does not select an approved FP order.
            draw_order: BeefNormrandDrawOrder::RadiusThenAngle,
        }
    } else {
        BeefInterfaceConfiguration::NoBeef
    };
    let context = BeefInterfaceContext::new(configuration);
    eprintln!(
        "PROFILE BEEF_INTERFACE_V1 language=Rust configuration={}",
        args[1]
    );
    eprintln!("REPRESENTATION i32=32 f64=64 logical=semantic-bool");
    match command {
        "controls" if enabled => controls(&context),
        "controls" => noops(&context),
        "compute" => compute(
            &context,
            rows.as_deref()
                .ok_or_else(|| invalid("missing parsed rows"))?,
        ),
        "integer" => integers(&context, &host, enabled),
        "fatal" => fatal(&context),
        _ => Err(invalid("internal dispatch").into()),
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("HARNESS_ERROR {error}");
        std::process::exit(2);
    }
}
