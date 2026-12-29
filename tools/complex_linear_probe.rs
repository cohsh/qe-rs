//! Separate-process raw-word caller of the seven real complex BLAS APIs.
//! Input/domain validation uses integers only and finishes before FP storage
//! or any kernel call. No numerical result, golden or reference is supplied.

use qe_rs::blas::{ZDOTC, ZDOTU, ZGEMM, ZGEMV, ZGERC, ZGERU, ZSWAP};
use qe_rs::fortran::Complex64;
use std::cell::Cell;
use std::io::{self, Read, Write};

const MAX_INPUT: u64 = 4 * 1024 * 1024;
const MAX_CASES: usize = 1024;
const MAX_STORAGE: usize = 1024;
const MAX_LINE: usize = 8192;
const EXPECTED_CASES: usize = 598;

struct Bank {
    offset: usize,
    length: usize,
    words: Vec<[u64; 2]>,
}

struct Case {
    id: usize,
    routine: String,
    // M,N,K,INCX,INCY,LDA,LDB,LDC,TRANSA,TRANSB, then OFF/LEN/COUNT
    // for each of A/B/C. Unused controls are preserved as raw integers.
    controls: [i32; 19],
    coefficients: [u64; 4],
    a: Bank,
    b: Bank,
    c: Bank,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn require(condition: bool, message: &str) -> io::Result<()> {
    if condition {
        Ok(())
    } else {
        Err(invalid(message))
    }
}

fn decimal<T>(text: &str) -> io::Result<T>
where
    T: std::str::FromStr + std::fmt::Display,
{
    let value: T = text.parse().map_err(|_| invalid("decimal integer"))?;
    require(value.to_string() == text, "canonical decimal integer")?;
    Ok(value)
}

fn word(text: &str) -> io::Result<u64> {
    require(
        text.len() == 16
            && text
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'A'..=b'F').contains(&b)),
        "uppercase16HEX raw word",
    )?;
    u64::from_str_radix(text, 16).map_err(|_| invalid("raw word"))
}

fn bank(line: &str, tag: &str, controls: &[i32]) -> io::Result<Bank> {
    let [offset, length, count] = controls else {
        return Err(invalid("three bank controls"));
    };
    require(
        *offset == 2
            && *length >= 0
            && *count >= 4
            && usize::try_from(*count).is_ok_and(|n| n <= MAX_STORAGE)
            && i64::from(*offset) + i64::from(*length) + 2 == i64::from(*count),
        "argument and two prefix/suffix guards within bounded bank",
    )?;
    let count = usize::try_from(*count).map_err(|_| invalid("bank count"))?;
    let fields: Vec<_> = line.split(' ').collect();
    require(
        fields.len() == 1 + 2 * count && fields[0] == tag,
        "complete raw bank",
    )?;
    let mut words = Vec::with_capacity(count);
    for pair in fields[1..].chunks_exact(2) {
        words.push([word(pair[0])?, word(pair[1])?]);
    }
    Ok(Bank {
        offset: usize::try_from(*offset).map_err(|_| invalid("bank offset"))?,
        length: usize::try_from(*length).map_err(|_| invalid("argument length"))?,
        words,
    })
}

fn zero(words: &[u64]) -> bool {
    words[0] & 0x7fff_ffff_ffff_ffff == 0 && words[1] & 0x7fff_ffff_ffff_ffff == 0
}

fn one(words: &[u64]) -> bool {
    words[0] == 0x3ff0_0000_0000_0000 && words[1] & 0x7fff_ffff_ffff_ffff == 0
}

fn source_i32(value: i64) -> io::Result<i64> {
    require(
        i32::try_from(value).is_ok(),
        "reached original INTEGER32 arithmetic",
    )?;
    Ok(value)
}

fn start(length: i64, increment: i64, dot_form: bool) -> io::Result<i64> {
    require((1..=5).contains(&length), "bounded active length")?;
    if increment >= 0 {
        return Ok(1);
    }
    if dot_form {
        let product = source_i32(source_i32(source_i32(-length)? + 1)? * increment)?;
        source_i32(product + 1)
    } else {
        let product = source_i32(source_i32(length - 1)? * increment)?;
        source_i32(1 - product)
    }
}

fn position(index: i64, available: usize) -> io::Result<()> {
    require(
        index >= 1 && usize::try_from(index).is_ok_and(|p| p <= available),
        "reached logical argument storage",
    )
}

fn vector(
    length: i64,
    increment: i64,
    available: usize,
    dot_form: bool,
    explicit_post: bool,
) -> io::Result<()> {
    let mut index = start(length, increment, dot_form)?;
    source_i32(length + 1)?;
    require(
        explicit_post || increment == 1,
        "original unit-index branch",
    )?;
    for i in 1..=length {
        position(index, available)?;
        index = if explicit_post {
            source_i32(index + increment)?
        } else {
            i + 1
        };
    }
    Ok(())
}

fn matrix(rows: i64, columns: i64, leading: i64, available: usize) -> io::Result<()> {
    if rows == 0 || columns == 0 {
        return Ok(());
    }
    // Array addressing uses native-size offsets, not a source INTEGER32
    // multiplication. Small dimensions and i32 leading dimensions fit i64.
    let last = (columns - 1)
        .checked_mul(leading)
        .and_then(|v| v.checked_add(rows))
        .ok_or_else(|| invalid("native matrix address overflow"))?;
    position(last, available)
}

fn domain(case: &Case) -> io::Result<()> {
    let [m, n, k, ix, iy, lda, ldb, ldc, ..] = case.controls.map(i64::from);
    let ta = u8::try_from(case.controls[8])
        .map_err(|_| invalid("character control byte"))?
        .to_ascii_uppercase();
    let tb = u8::try_from(case.controls[9])
        .map_err(|_| invalid("character control byte"))?
        .to_ascii_uppercase();
    let azero = zero(&case.coefficients[..2]);
    let bone = one(&case.coefficients[2..]);
    match case.routine.as_str() {
        "ZSWAP" | "ZDOTU" | "ZDOTC" => {
            if n <= 0 {
                return Ok(());
            }
            require(n <= 5, "bounded vector N")?;
            let unit = ix == 1 && iy == 1;
            vector(n, ix, case.a.length, true, !unit)?;
            vector(n, iy, case.b.length, true, !unit)?;
        }
        "ZGEMM" => {
            require(
                b"NTC".contains(&ta) && b"NTC".contains(&tb),
                "valid GEMM flags",
            )?;
            require(
                (0..=4).contains(&m) && (0..=4).contains(&n) && (0..=5).contains(&k),
                "small defined GEMM dimensions",
            )?;
            require(
                lda >= 1.max(if ta == b'N' { m } else { k })
                    && ldb >= 1.max(if tb == b'N' { k } else { n })
                    && ldc >= 1.max(m),
                "original GEMM leading dimensions",
            )?;
            if m == 0 || n == 0 || ((azero || k == 0) && bone) {
                return Ok(());
            }
            matrix(m, n, ldc, case.c.length)?;
            if !azero && k > 0 {
                if ta == b'N' {
                    matrix(m, k, lda, case.a.length)?;
                } else {
                    matrix(k, m, lda, case.a.length)?;
                }
                if tb == b'N' {
                    matrix(k, n, ldb, case.b.length)?;
                } else {
                    matrix(n, k, ldb, case.b.length)?;
                }
            }
        }
        "ZGEMV" => {
            require(b"NTC".contains(&ta), "valid GEMV flag")?;
            require(
                (0..=4).contains(&m) && (0..=4).contains(&n),
                "small GEMV dimensions",
            )?;
            require(
                lda >= 1.max(m) && ix != 0 && iy != 0,
                "original GEMV argument domain",
            )?;
            if m == 0 || n == 0 || (azero && bone) {
                return Ok(());
            }
            let (lenx, leny) = if ta == b'N' { (n, m) } else { (m, n) };
            // These starts precede the ALPHA-zero return in the source.
            let kx = start(lenx, ix, false)?;
            let ky = start(leny, iy, false)?;
            require(kx >= 1 && ky >= 1, "original GEMV KX/KY")?;
            if !bone {
                vector(leny, iy, case.c.length, false, iy != 1)?;
            }
            if azero {
                return Ok(());
            }
            matrix(m, n, lda, case.a.length)?;
            vector(lenx, ix, case.b.length, false, ta == b'N' || ix != 1)?;
            vector(leny, iy, case.c.length, false, ta != b'N' || iy != 1)?;
        }
        "ZGERU" | "ZGERC" => {
            require(
                (0..=4).contains(&m) && (0..=4).contains(&n),
                "small GER dimensions",
            )?;
            require(
                lda >= 1.max(m) && ix != 0 && iy != 0,
                "original GER argument domain",
            )?;
            if m == 0 || n == 0 || azero {
                return Ok(());
            }
            let mut py = start(n, iy, false)?;
            let kx = start(m, ix, false)?;
            require(kx >= 1, "GER KX before zero-Y column tests")?;
            for j in 1..=n {
                position(py, case.c.length)?;
                let py_index = usize::try_from(py - 1).map_err(|_| invalid("Y subscript"))?;
                let y = case.c.words[case.c.offset + py_index];
                // Y is immutable and separate from A/X. Only this raw zero
                // classification controls reached storage; no FP is evaluated.
                if !zero(&y) {
                    vector(m, ix, case.b.length, false, ix != 1)?;
                    position((j - 1) * lda + m, case.a.length)?;
                }
                py = source_i32(py + iy)?;
            }
        }
        _ => return Err(invalid("original routine name")),
    }
    Ok(())
}

fn parse(raw: &[u8]) -> io::Result<Vec<Case>> {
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
    require(
        lines.iter().all(|line| {
            !line.is_empty()
                && line.len() < MAX_LINE
                && !line.starts_with(' ')
                && !line.ends_with(' ')
                && !line.contains("  ")
        }),
        "bounded canonical input records",
    )?;
    let header: Vec<_> = lines[0].split(' ').collect();
    require(
        header.len() == 2 && header[0] == "COMPLEX_LINEAR_INPUT_V1",
        "input header",
    )?;
    let count = decimal::<usize>(header[1])?;
    require(
        count == EXPECTED_CASES && count <= MAX_CASES,
        "fixed finite case count within bound",
    )?;
    require(
        lines.len() == 2 + 6 * count && lines[lines.len() - 1] == format!("END_INPUT {count}"),
        "complete six-line input frame",
    )?;
    let mut cases = Vec::with_capacity(count);
    for id in 0..count {
        let base = 1 + 6 * id;
        let header: Vec<_> = lines[base].split(' ').collect();
        require(
            header.len() == 22 && header[0] == "CASE" && decimal::<usize>(header[1])? == id,
            "CASE header and contiguous ID",
        )?;
        let mut controls = [0_i32; 19];
        for (value, field) in controls.iter_mut().zip(&header[3..]) {
            *value = decimal(field)?;
        }
        let coefficients: Vec<_> = lines[base + 1].split(' ').collect();
        require(
            coefficients.len() == 5 && coefficients[0] == "COEFFICIENTS",
            "four-word coefficient frame",
        )?;
        let case = Case {
            id,
            routine: header[2].to_owned(),
            controls,
            coefficients: [
                word(coefficients[1])?,
                word(coefficients[2])?,
                word(coefficients[3])?,
                word(coefficients[4])?,
            ],
            a: bank(lines[base + 2], "AWORDS", &controls[10..13])?,
            b: bank(lines[base + 3], "BWORDS", &controls[13..16])?,
            c: bank(lines[base + 4], "CWORDS", &controls[16..19])?,
        };
        domain(&case)?;
        require(
            lines[base + 5] == format!("END_CASE {id}"),
            "END_CASE ID and extent",
        )?;
        cases.push(case);
    }
    Ok(cases)
}

fn storage(bank: &Bank) -> Vec<Complex64> {
    bank.words
        .iter()
        .map(|words| Complex64 {
            re: f64::from_bits(words[0]),
            im: f64::from_bits(words[1]),
        })
        .collect()
}

fn emit_bank(output: &mut impl Write, tag: &str, values: &[Complex64]) -> io::Result<()> {
    write!(output, "{tag}")?;
    for value in values {
        write!(
            output,
            " {:016X} {:016X}",
            value.re.to_bits(),
            value.im.to_bits()
        )?;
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
    require(
        std::mem::size_of::<std::ffi::c_int>() == 4
            && std::mem::size_of::<f64>() == 8
            && std::mem::size_of::<Complex64>() == 16
            && std::mem::size_of::<std::ffi::c_long>() == 8,
        "default INTEGER32 and LP64 complex-binary64 storage",
    )?;
    let mut raw = Vec::new();
    io::stdin()
        .lock()
        .take(MAX_INPUT + 1)
        .read_to_end(&mut raw)?;
    // No raw word becomes f64 storage, and no kernel is called, until every
    // frame and reached original integer/storage domain has been validated.
    let cases = parse(&raw)?;
    let mut errors = io::stderr().lock();
    writeln!(errors, "PROFILE COMPLEX_LINEAR_V1 language=Rust")?;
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
    writeln!(output, "COMPLEX_LINEAR_RESULTS_V1 {count}")?;
    for case in cases {
        let mut a = storage(&case.a);
        let mut b = storage(&case.b);
        let mut c = storage(&case.c);
        let alpha = Complex64 {
            re: f64::from_bits(case.coefficients[0]),
            im: f64::from_bits(case.coefficients[1]),
        };
        let beta = Complex64 {
            re: f64::from_bits(case.coefficients[2]),
            im: f64::from_bits(case.coefficients[3]),
        };
        let [m, n, k, incx, incy, lda, ldb, ldc, transa, transb, ..] = case.controls;
        let ar = case.a.offset..case.a.offset + case.a.length;
        let br = case.b.offset..case.b.offset + case.b.length;
        let cr = case.c.offset..case.c.offset + case.c.length;
        let result = match case.routine.as_str() {
            "ZSWAP" => {
                let zx = Cell::from_mut(&mut a[ar]).as_slice_of_cells();
                let zy = Cell::from_mut(&mut b[br]).as_slice_of_cells();
                ZSWAP(n, zx, incx, zy, incy)?;
                None
            }
            "ZDOTU" => Some(ZDOTU(n, &a[ar], incx, &b[br], incy)?),
            "ZDOTC" => Some(ZDOTC(n, &a[ar], incx, &b[br], incy)?),
            "ZGEMM" => {
                ZGEMM(
                    u8::try_from(transa)?,
                    u8::try_from(transb)?,
                    m,
                    n,
                    k,
                    alpha,
                    &a[ar],
                    lda,
                    &b[br],
                    ldb,
                    beta,
                    &mut c[cr],
                    ldc,
                )?;
                None
            }
            "ZGEMV" => {
                ZGEMV(
                    u8::try_from(transa)?,
                    m,
                    n,
                    alpha,
                    &a[ar],
                    lda,
                    &b[br],
                    incx,
                    beta,
                    &mut c[cr],
                    incy,
                )?;
                None
            }
            "ZGERU" => {
                ZGERU(m, n, alpha, &b[br], incx, &c[cr], incy, &mut a[ar], lda)?;
                None
            }
            "ZGERC" => {
                ZGERC(m, n, alpha, &b[br], incx, &c[cr], incy, &mut a[ar], lda)?;
                None
            }
            _ => return Err(invalid("unreachable routine").into()),
        };
        write!(output, "CASE {} {}", case.id, case.routine)?;
        for value in case.controls {
            write!(output, " {value}")?;
        }
        writeln!(output)?;
        if let Some(value) = result {
            writeln!(
                output,
                "RESULT C128 {:016X} {:016X}",
                value.re.to_bits(),
                value.im.to_bits()
            )?;
        } else {
            writeln!(output, "RESULT VOID")?;
        }
        writeln!(
            output,
            "COEFFICIENTS {:016X} {:016X} {:016X} {:016X}",
            alpha.re.to_bits(),
            alpha.im.to_bits(),
            beta.re.to_bits(),
            beta.im.to_bits()
        )?;
        emit_bank(&mut output, "AWORDS", &a)?;
        emit_bank(&mut output, "BWORDS", &b)?;
        emit_bank(&mut output, "CWORDS", &c)?;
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
