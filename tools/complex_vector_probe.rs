//! Separate-process raw-word probe of the four canonical complex-vector APIs.
//! No Fortran ABI, floating-point model, RNG, or embedded numerical outputs.

use qe_rs::blas::{DCABS1, DZASUM, DZNRM2, IZAMAX};
use qe_rs::fortran::Complex64;
use std::io::{self, Read, Write};

const CASES: usize = 370;
const MAX_INPUT: u64 = 1024 * 1024;

struct Case {
    id: usize,
    routine: String,
    n: i32,
    incx: i32,
    offset: usize,
    length: usize,
    words: Vec<[u64; 2]>,
}

enum ResultWord {
    F64(u64),
    I32(i32),
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn decimal<T>(text: &str) -> Result<T, io::Error>
where
    T: std::str::FromStr + std::fmt::Display,
{
    let value: T = text
        .parse()
        .map_err(|_| invalid("invalid decimal integer"))?;
    if value.to_string() != text {
        return Err(invalid("noncanonical decimal integer"));
    }
    Ok(value)
}

fn word(text: &str) -> Result<u64, io::Error> {
    if text.len() != 16
        || !text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'A'..=b'F').contains(&b))
    {
        return Err(invalid("expected uppercase16HEX word"));
    }
    u64::from_str_radix(text, 16).map_err(|_| invalid("invalid raw word"))
}

fn domain(case: &Case) -> Result<(), io::Error> {
    let valid = |condition: bool| {
        if condition {
            Ok(())
        } else {
            Err(invalid(
                "outside frozen original-defined integer/storage domain",
            ))
        }
    };
    valid(case.words.len() <= 1024 && case.offset <= case.words.len())?;
    valid(
        case.offset
            .checked_add(case.length)
            .is_some_and(|end| end <= case.words.len()),
    )?;
    if case.routine == "DCABS1" {
        return valid(case.n == 0 && case.incx == 0 && case.length >= 1);
    }
    valid(matches!(
        case.routine.as_str(),
        "DZASUM" | "IZAMAX" | "DZNRM2"
    ))?;
    if case.n <= 0 || case.incx <= 0 || case.routine == "IZAMAX" && case.n == 1 {
        return Ok(());
    }
    let n = i64::from(case.n);
    let incx = i64::from(case.incx);
    let upper = 1 + (n - 1) * incx;
    valid(n <= 128 && upper <= i64::from(i32::MAX) && n * incx < i64::from(i32::MAX))?;
    if case.routine == "DZASUM" && case.incx != 1 {
        valid(n * incx <= i64::from(i32::MAX))?;
    }
    valid(usize::try_from(upper).is_ok_and(|extent| extent <= case.length))
}

fn parse(raw: &[u8]) -> Result<Vec<Case>, io::Error> {
    if raw.is_empty() || raw.len() as u64 > MAX_INPUT || !raw.ends_with(b"\n") {
        return Err(invalid("complete bounded LF input required"));
    }
    if !raw.iter().all(|b| *b == b'\n' || (b' '..=b'~').contains(b)) {
        return Err(invalid("canonical ASCII input required"));
    }
    let text = std::str::from_utf8(raw).map_err(|_| invalid("ASCII input"))?;
    let lines: Vec<_> = text[..text.len() - 1].split('\n').collect();
    if lines.len() != 2 + 3 * CASES
        || lines[0] != format!("COMPLEX_VECTOR_INPUT_V1 {CASES}")
        || lines[lines.len() - 1] != format!("END_INPUT {CASES}")
    {
        return Err(invalid("complete370case frame required"));
    }
    let mut cases = Vec::with_capacity(CASES);
    for id in 0..CASES {
        let header: Vec<_> = lines[1 + 3 * id].split(' ').collect();
        if header.len() != 8 || header[0] != "CASE" || decimal::<usize>(header[1])? != id {
            return Err(invalid("case header/id"));
        }
        let count = decimal::<usize>(header[7])?;
        if count > 1024 {
            return Err(invalid("storage bound"));
        }
        let data: Vec<_> = lines[2 + 3 * id].split(' ').collect();
        if data.len() != 1 + 2 * count
            || data[0] != "WORDS"
            || lines[3 + 3 * id] != format!("END_CASE {id}")
        {
            return Err(invalid("complete raw-word case frame"));
        }
        let mut words = Vec::with_capacity(count);
        for pair in data[1..].chunks_exact(2) {
            words.push([word(pair[0])?, word(pair[1])?]);
        }
        let case = Case {
            id,
            routine: header[2].to_owned(),
            n: decimal(header[3])?,
            incx: decimal(header[4])?,
            offset: decimal(header[5])?,
            length: decimal(header[6])?,
            words,
        };
        domain(&case)?;
        cases.push(case);
    }
    Ok(cases)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    if !cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        target_arch = "x86_64"
    )) {
        return Err(invalid("validation profile requires Linux GNU x86_64").into());
    }
    let mut raw = Vec::new();
    io::stdin()
        .lock()
        .take(MAX_INPUT + 1)
        .read_to_end(&mut raw)?;
    // Every byte, case, word and original-defined extent is checked before
    // raw storage is converted or any of the four actual APIs is called.
    let cases = parse(&raw)?;
    let mut errors = io::stderr().lock();
    writeln!(errors, "PROFILE COMPLEX_VECTOR_V1 language=Rust")?;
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
    let mut output = io::BufWriter::new(io::stdout().lock());
    writeln!(output, "COMPLEX_VECTOR_RESULTS_V1 {CASES}")?;
    for case in cases {
        let bank: Vec<_> = case
            .words
            .iter()
            .map(|value| Complex64 {
                re: f64::from_bits(value[0]),
                im: f64::from_bits(value[1]),
            })
            .collect();
        let argument = &bank[case.offset..case.offset + case.length];
        let result = match case.routine.as_str() {
            "DCABS1" => ResultWord::F64(DCABS1(&argument[0]).to_bits()),
            "DZASUM" => ResultWord::F64(DZASUM(case.n, argument, case.incx)?.to_bits()),
            "IZAMAX" => ResultWord::I32(IZAMAX(case.n, argument, case.incx)?),
            "DZNRM2" => ResultWord::F64(DZNRM2(case.n, argument, case.incx)?.to_bits()),
            _ => return Err(invalid("unreachable unknown routine").into()),
        };
        writeln!(
            output,
            "CASE {} {} {} {} {} {} {}",
            case.id,
            case.routine,
            case.n,
            case.incx,
            case.offset,
            case.length,
            bank.len()
        )?;
        match result {
            ResultWord::F64(value) => writeln!(output, "RESULT F64 {value:016X}")?,
            ResultWord::I32(value) => writeln!(output, "RESULT I32 {value}")?,
        }
        write!(output, "WORDS")?;
        for value in &bank {
            write!(
                output,
                " {:016X} {:016X}",
                value.re.to_bits(),
                value.im.to_bits()
            )?;
        }
        writeln!(output)?;
        writeln!(output, "END_CASE {}", case.id)?;
    }
    writeln!(output, "END_RESULTS {CASES}")?;
    output.flush()?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("HARNESS_ERROR {error}");
        std::process::exit(2);
    }
}
