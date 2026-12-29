//! Separate-process caller of the four complex-vector update translations.
//! Raw-word transport and integer domain checks contain no expected FP results.

use qe_rs::blas::complex_update::{ZAXPY, ZCOPY, ZDSCAL, ZSCAL};
use qe_rs::fortran::Complex64;
use std::cell::Cell;
use std::io::{self, Read, Write};

const MAX_INPUT: u64 = 4 * 1024 * 1024;
const MAX_CASES: usize = 1024;
const MAX_STORAGE: usize = 1024;

struct Bank {
    offset: usize,
    length: usize,
    words: Vec<[u64; 2]>,
}

struct Case {
    id: usize,
    routine: String,
    n: i32,
    incx: i32,
    incy: i32,
    alpha: [u64; 3],
    x: Bank,
    y: Bank,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn require(condition: bool, message: &str) -> Result<(), io::Error> {
    if condition {
        Ok(())
    } else {
        Err(invalid(message))
    }
}

fn decimal<T>(text: &str) -> Result<T, io::Error>
where
    T: std::str::FromStr + std::fmt::Display,
{
    let value: T = text.parse().map_err(|_| invalid("decimal integer"))?;
    require(value.to_string() == text, "canonical decimal integer")?;
    Ok(value)
}

fn word(text: &str) -> Result<u64, io::Error> {
    require(
        text.len() == 16
            && text
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'A'..=b'F').contains(&b)),
        "uppercase16HEX word",
    )?;
    u64::from_str_radix(text, 16).map_err(|_| invalid("raw word"))
}

fn bank(line: &str, tag: &str, offset: &str, length: &str, count: &str) -> Result<Bank, io::Error> {
    let count = decimal::<usize>(count)?;
    let offset = decimal::<usize>(offset)?;
    let length = decimal::<usize>(length)?;
    require(count <= MAX_STORAGE, "bank word count")?;
    require(
        offset < count && offset.checked_add(length).is_some_and(|end| end <= count),
        "argument within guarded bank",
    )?;
    let fields: Vec<_> = line.split(' ').collect();
    require(
        fields.len() == 1 + 2 * count && fields[0] == tag,
        "complete word bank",
    )?;
    let mut words = Vec::with_capacity(count);
    for pair in fields[1..].chunks_exact(2) {
        words.push([word(pair[0])?, word(pair[1])?]);
    }
    Ok(Bank {
        offset,
        length,
        words,
    })
}

fn extent(n: i64, inc: i64, length: usize, scale: bool) -> Result<(), io::Error> {
    let limit = i64::from(i32::MAX);
    let start = if inc < 0 { (-n + 1) * inc + 1 } else { 1 };
    let last = start + (n - 1) * inc;
    let post = start + n * inc;
    require(
        start >= 1
            && start <= limit
            && last >= 1
            && last <= limit
            && post >= i64::from(i32::MIN)
            && post <= limit,
        "original INTEGER32 index arithmetic",
    )?;
    if scale {
        require(n * inc <= limit, "original NINCX arithmetic")?;
    }
    require(
        usize::try_from(start.max(last)).is_ok_and(|needed| needed <= length),
        "reached original array extent",
    )
}

fn domain(case: &Case) -> Result<(), io::Error> {
    require(
        matches!(
            case.routine.as_str(),
            "ZCOPY" | "ZAXPY" | "ZSCAL" | "ZDSCAL"
        ),
        "original routine name",
    )?;
    if case.n <= 0 {
        return Ok(());
    }
    let scale = matches!(case.routine.as_str(), "ZSCAL" | "ZDSCAL");
    if scale && case.incx <= 0 {
        return Ok(());
    }
    // DCABS1(ZA)==0 is exactly this pair of raw signed-zero classes.
    // This integer test only bounds a no-array-read branch before any FP call.
    if case.routine == "ZAXPY"
        && case.alpha[0] & 0x7fff_ffff_ffff_ffff == 0
        && case.alpha[1] & 0x7fff_ffff_ffff_ffff == 0
    {
        return Ok(());
    }
    require(case.n <= 128, "bounded live loop")?;
    let n = i64::from(case.n);
    extent(n, i64::from(case.incx), case.x.length, scale)?;
    if !scale {
        extent(n, i64::from(case.incy), case.y.length, false)?;
    }
    Ok(())
}

fn parse(raw: &[u8]) -> Result<Vec<Case>, io::Error> {
    require(
        !raw.is_empty() && raw.len() as u64 <= MAX_INPUT && raw.ends_with(b"\n"),
        "complete bounded LF input",
    )?;
    require(
        raw.iter().all(|b| *b == b'\n' || (b' '..=b'~').contains(b)),
        "ASCII input",
    )?;
    let text = std::str::from_utf8(raw).map_err(|_| invalid("ASCII input"))?;
    let lines: Vec<_> = text[..text.len() - 1].split('\n').collect();
    let header: Vec<_> = lines[0].split(' ').collect();
    require(
        header.len() == 2 && header[0] == "COMPLEX_UPDATE_INPUT_V1",
        "input header",
    )?;
    let count = decimal::<usize>(header[1])?;
    require(count > 0 && count <= MAX_CASES, "bounded case count")?;
    require(
        lines.len() == 2 + 5 * count && lines[lines.len() - 1] == format!("END_INPUT {count}"),
        "complete input frame",
    )?;
    let mut cases = Vec::with_capacity(count);
    for id in 0..count {
        let header: Vec<_> = lines[1 + 5 * id].split(' ').collect();
        require(
            header.len() == 12 && header[0] == "CASE" && decimal::<usize>(header[1])? == id,
            "case header and contiguous ID",
        )?;
        let alpha: Vec<_> = lines[2 + 5 * id].split(' ').collect();
        require(alpha.len() == 4 && alpha[0] == "ALPHA", "coefficient frame")?;
        require(
            lines[5 + 5 * id] == format!("END_CASE {id}"),
            "case terminator",
        )?;
        let case = Case {
            id,
            routine: header[2].to_owned(),
            n: decimal(header[3])?,
            incx: decimal(header[4])?,
            incy: decimal(header[5])?,
            alpha: [word(alpha[1])?, word(alpha[2])?, word(alpha[3])?],
            x: bank(lines[3 + 5 * id], "XWORDS", header[6], header[7], header[8])?,
            y: bank(
                lines[4 + 5 * id],
                "YWORDS",
                header[9],
                header[10],
                header[11],
            )?,
        };
        domain(&case)?;
        cases.push(case);
    }
    Ok(cases)
}

fn storage(bank: &Bank) -> Vec<Cell<Complex64>> {
    bank.words
        .iter()
        .map(|w| {
            Cell::new(Complex64 {
                re: f64::from_bits(w[0]),
                im: f64::from_bits(w[1]),
            })
        })
        .collect()
}

fn emit_bank(output: &mut impl Write, tag: &str, bank: &[Cell<Complex64>]) -> io::Result<()> {
    write!(output, "{tag}")?;
    for cell in bank {
        let z = cell.get();
        write!(output, " {:016X} {:016X}", z.re.to_bits(), z.im.to_bits())?;
    }
    writeln!(output)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    require(
        cfg!(all(
            target_os = "linux",
            target_env = "gnu",
            target_arch = "x86_64"
        )) && std::env::args_os().len() == 1,
        "Linux GNU x86_64 stdin-only profile",
    )?;
    let mut raw = Vec::new();
    io::stdin()
        .lock()
        .take(MAX_INPUT + 1)
        .read_to_end(&mut raw)?;
    // All input/domain checks finish before raw values become FP storage.
    let cases = parse(&raw)?;
    let mut errors = io::stderr().lock();
    writeln!(errors, "PROFILE COMPLEX_UPDATE_V1 language=Rust")?;
    writeln!(
        errors,
        "KINDS {} {} {} {} {}",
        i32::BITS,
        std::mem::size_of::<std::ffi::c_int>() * 8,
        std::mem::size_of::<f64>() * 8,
        std::mem::size_of::<Complex64>() * 8,
        std::mem::size_of::<std::ffi::c_long>() * 8
    )?;
    writeln!(
        errors,
        "FP_CONTROLS unobserved fresh_default_startup_assumption=1"
    )?;
    errors.flush()?;
    let count = cases.len();
    let mut output = io::BufWriter::new(io::stdout().lock());
    writeln!(output, "COMPLEX_UPDATE_RESULTS_V1 {count}")?;
    for case in cases {
        let x = storage(&case.x);
        let y = storage(&case.y);
        let za = Cell::new(Complex64 {
            re: f64::from_bits(case.alpha[0]),
            im: f64::from_bits(case.alpha[1]),
        });
        let da = Cell::new(f64::from_bits(case.alpha[2]));
        let zx = &x[case.x.offset..case.x.offset + case.x.length];
        let zy = &y[case.y.offset..case.y.offset + case.y.length];
        match case.routine.as_str() {
            "ZCOPY" => ZCOPY(case.n, zx, case.incx, zy, case.incy)?,
            "ZAXPY" => ZAXPY(case.n, &za, zx, case.incx, zy, case.incy)?,
            "ZSCAL" => ZSCAL(case.n, &za, zx, case.incx)?,
            "ZDSCAL" => ZDSCAL(case.n, &da, zx, case.incx)?,
            _ => return Err(invalid("unreachable routine").into()),
        }
        writeln!(
            output,
            "CASE {} {} {} {} {} {} {} {} {} {} {}",
            case.id,
            case.routine,
            case.n,
            case.incx,
            case.incy,
            case.x.offset,
            case.x.length,
            x.len(),
            case.y.offset,
            case.y.length,
            y.len()
        )?;
        writeln!(output, "RESULT VOID")?;
        let post = za.get();
        writeln!(
            output,
            "ALPHA {:016X} {:016X} {:016X}",
            post.re.to_bits(),
            post.im.to_bits(),
            da.get().to_bits()
        )?;
        emit_bank(&mut output, "XWORDS", &x)?;
        emit_bank(&mut output, "YWORDS", &y)?;
        writeln!(output, "END_CASE {}", case.id)?;
    }
    writeln!(output, "END_RESULTS {count}")?;
    output.flush()?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("HARNESS_ERROR {error}");
        std::process::exit(2);
    }
}
