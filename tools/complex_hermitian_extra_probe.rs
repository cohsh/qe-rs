//! Separate-process raw-word caller of the complete ZHEMV/ZHPR/ZHPR2 APIs.
//! Input/domain validation uses integers only and finishes before FP storage
//! or any kernel call. No numerical result, golden or reference is supplied.

use qe_rs::blas::{ZHEMV, ZHPR, ZHPR2};
use qe_rs::fortran::Complex64;
use std::io::{self, Read, Write};

const MAX_INPUT: u64 = 4 * 1024 * 1024;
const MAX_CASES: usize = 768;
const MAX_STORAGE: usize = 128;
const MAX_LINE: usize = 8192;
const EXPECTED_CASES: usize = 550;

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

fn zero_word(value: u64) -> bool {
    value & 0x7fff_ffff_ffff_ffff == 0
}

fn zero_pair(words: [u64; 2]) -> bool {
    zero_word(words[0]) && zero_word(words[1])
}

fn source_i32(value: i64) -> io::Result<i64> {
    require(
        i32::try_from(value).is_ok(),
        "reached original INTEGER32 arithmetic",
    )?;
    Ok(value)
}

fn start(length: i64, increment: i64) -> io::Result<i64> {
    require(
        (1..=5).contains(&length) && increment != 0,
        "bounded active vector",
    )?;
    if increment > 0 {
        return Ok(1);
    }
    let product = source_i32(source_i32(length - 1)? * increment)?;
    source_i32(1 - product)
}

fn position(index: i64, available: usize) -> io::Result<()> {
    require(
        index >= 1 && usize::try_from(index).is_ok_and(|p| p <= available),
        "reached logical argument storage",
    )
}

fn raw_vector(bank: &Bank, index: i64) -> io::Result<[u64; 2]> {
    position(index, bank.length)?;
    let offset = usize::try_from(index - 1).map_err(|_| invalid("vector index"))?;
    let physical = bank
        .offset
        .checked_add(offset)
        .ok_or_else(|| invalid("physical vector address"))?;
    bank.words
        .get(physical)
        .copied()
        .ok_or_else(|| invalid("physical vector storage"))
}

fn matrix_position(row: i64, column: i64, leading: i64, available: usize) -> io::Result<()> {
    // Native-size column-major address calculation, separate from explicit
    // source INTEGER32 starts/updates. Only reached triangular cells are used.
    let index = column
        .checked_sub(1)
        .and_then(|j| j.checked_mul(leading))
        .and_then(|value| value.checked_add(row))
        .ok_or_else(|| invalid("matrix address overflow"))?;
    require(
        row >= 1 && column >= 1 && leading >= 1,
        "one-based matrix position",
    )?;
    position(index, available)
}

fn one_pair(words: [u64; 2]) -> bool {
    words[0] == 0x3ff0_0000_0000_0000 && zero_word(words[1])
}

fn packed_position(case: &Case, index: i64) -> io::Result<()> {
    position(index, case.a.length)
}

fn matrix_vector_domain(case: &Case) -> io::Result<()> {
    let n = i64::from(case.controls[1]);
    let incx = i64::from(case.controls[3]);
    let incy = i64::from(case.controls[4]);
    let lda = i64::from(case.controls[5]);
    let uplo = u8::try_from(case.controls[8])
        .map_err(|_| invalid("UPLO byte"))?
        .to_ascii_uppercase();
    require(b"UL".contains(&uplo), "source ZHEMV INFO1 UPLO")?;
    require(n >= 0, "source ZHEMV INFO2 N")?;
    require(lda >= 1.max(n), "source ZHEMV INFO5 LDA")?;
    require(incx != 0, "source ZHEMV INFO7 INCX")?;
    require(incy != 0, "source ZHEMV INFO10 INCY")?;
    let alpha_zero = zero_pair([case.coefficients[0], case.coefficients[1]]);
    let beta_one = one_pair([case.coefficients[2], case.coefficients[3]]);
    if n == 0 || alpha_zero && beta_one {
        return Ok(());
    }
    require(n <= 5, "frozen active N bound")?;
    let kx = start(n, incx)?;
    let ky = start(n, incy)?;
    // Both starts precede beta scaling and the later ALPHA-zero return.
    if !beta_one {
        let mut iy = ky;
        for i in 1..=n {
            position(if incy == 1 { i } else { iy }, case.c.length)?;
            if incy != 1 {
                iy = source_i32(iy + incy)?;
            }
            source_i32(i + 1)?;
        }
    }
    if alpha_zero {
        return Ok(());
    }
    let unit = incx == 1 && incy == 1;
    let (mut jx, mut jy) = (kx, ky);
    for j in 1..=n {
        raw_vector(&case.b, jx)?;
        if uplo == b'U' {
            let (mut ix, mut iy) = (kx, ky);
            let last = source_i32(j - 1)?;
            for i in 1..=last {
                position(if unit { i } else { iy }, case.c.length)?;
                matrix_position(i, j, lda, case.a.length)?;
                matrix_position(i, j, lda, case.a.length)?;
                raw_vector(&case.b, if unit { i } else { ix })?;
                if !unit {
                    ix = source_i32(ix + incx)?;
                    iy = source_i32(iy + incy)?;
                }
                source_i32(i + 1)?;
            }
            position(jy, case.c.length)?;
            matrix_position(j, j, lda, case.a.length)?;
        } else {
            position(jy, case.c.length)?;
            matrix_position(j, j, lda, case.a.length)?;
            let (mut ix, mut iy) = (jx, jy);
            let first = source_i32(j + 1)?;
            for i in first..=n {
                if !unit {
                    ix = source_i32(ix + incx)?;
                    iy = source_i32(iy + incy)?;
                }
                position(if unit { i } else { iy }, case.c.length)?;
                matrix_position(i, j, lda, case.a.length)?;
                matrix_position(i, j, lda, case.a.length)?;
                raw_vector(&case.b, if unit { i } else { ix })?;
                source_i32(i + 1)?;
            }
            position(jy, case.c.length)?;
        }
        if unit {
            jx = j + 1;
            jy = j + 1;
        } else {
            jx = source_i32(jx + incx)?;
            jy = source_i32(jy + incy)?;
        }
        source_i32(j + 1)?;
    }
    Ok(())
}

fn packed_domain(case: &Case, rank_two: bool) -> io::Result<()> {
    let n = i64::from(case.controls[1]);
    let incx = i64::from(case.controls[3]);
    let incy = i64::from(case.controls[4]);
    let uplo = u8::try_from(case.controls[8])
        .map_err(|_| invalid("UPLO byte"))?
        .to_ascii_uppercase();
    require(b"UL".contains(&uplo), "source packed INFO1 UPLO")?;
    require(n >= 0, "source packed INFO2 N")?;
    require(incx != 0, "source packed INFO5 INCX")?;
    if rank_two {
        require(incy != 0, "source ZHPR2 INFO7 INCY")?;
    }
    let alpha_zero = if rank_two {
        zero_pair([case.coefficients[0], case.coefficients[1]])
    } else {
        zero_word(case.coefficients[0])
    };
    if n == 0 || alpha_zero {
        return Ok(());
    }
    require(n <= 5, "frozen active N bound")?;
    let unit = incx == 1 && (!rank_two || incy == 1);
    let kx = if unit { 1 } else { start(n, incx)? };
    let ky = if !rank_two || unit {
        1
    } else {
        start(n, incy)?
    };
    let (mut jx, mut jy, mut kk) = (kx, ky, 1);
    for j in 1..=n {
        let active = !zero_pair(raw_vector(&case.b, jx)?)
            || rank_two && !zero_pair(raw_vector(&case.c, jy)?);
        if active {
            if rank_two {
                raw_vector(&case.c, jy)?;
            }
            raw_vector(&case.b, jx)?;
        }
        if uplo == b'U' {
            if active {
                if unit {
                    let mut k = kk;
                    let last = source_i32(j - 1)?;
                    for i in 1..=last {
                        packed_position(case, k)?;
                        raw_vector(&case.b, i)?;
                        if rank_two {
                            raw_vector(&case.c, i)?;
                        }
                        k = source_i32(k + 1)?;
                        source_i32(i + 1)?;
                    }
                } else {
                    let (mut ix, mut iy) = (kx, ky);
                    let last = source_i32(source_i32(kk + j)? - 2)?;
                    for k in kk..=last {
                        packed_position(case, k)?;
                        raw_vector(&case.b, ix)?;
                        if rank_two {
                            raw_vector(&case.c, iy)?;
                        }
                        ix = source_i32(ix + incx)?;
                        if rank_two {
                            iy = source_i32(iy + incy)?;
                        }
                        source_i32(k + 1)?;
                    }
                }
            }
            let diagonal = source_i32(source_i32(kk + j)? - 1)?;
            packed_position(case, diagonal)?;
            if active {
                raw_vector(&case.b, jx)?;
                if rank_two {
                    raw_vector(&case.c, jy)?;
                }
            }
        } else {
            packed_position(case, kk)?;
            if active {
                raw_vector(&case.b, jx)?;
                if rank_two {
                    raw_vector(&case.c, jy)?;
                }
                if unit {
                    let mut k = source_i32(kk + 1)?;
                    let first = source_i32(j + 1)?;
                    for i in first..=n {
                        packed_position(case, k)?;
                        raw_vector(&case.b, i)?;
                        if rank_two {
                            raw_vector(&case.c, i)?;
                        }
                        k = source_i32(k + 1)?;
                        source_i32(i + 1)?;
                    }
                } else {
                    let (mut ix, mut iy) = (jx, jy);
                    let first = source_i32(kk + 1)?;
                    let last = source_i32(source_i32(kk + n)? - j)?;
                    for k in first..=last {
                        ix = source_i32(ix + incx)?;
                        if rank_two {
                            iy = source_i32(iy + incy)?;
                        }
                        packed_position(case, k)?;
                        raw_vector(&case.b, ix)?;
                        if rank_two {
                            raw_vector(&case.c, iy)?;
                        }
                        source_i32(k + 1)?;
                    }
                }
            }
        }
        if !unit {
            jx = source_i32(jx + incx)?;
            if rank_two {
                jy = source_i32(jy + incy)?;
            }
        } else {
            jx = j + 1;
            jy = j + 1;
        }
        kk = if uplo == b'U' {
            source_i32(kk + j)?
        } else {
            source_i32(source_i32(source_i32(kk + n)? - j)? + 1)?
        };
        source_i32(j + 1)?;
    }
    Ok(())
}

fn domain(case: &Case) -> io::Result<()> {
    u8::try_from(case.controls[9]).map_err(|_| invalid("unused character byte"))?;
    match case.routine.as_str() {
        "ZHEMV" => matrix_vector_domain(case),
        "ZHPR" => packed_domain(case, false),
        "ZHPR2" => packed_domain(case, true),
        _ => Err(invalid("original Hermitian extra routine name")),
    }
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
        header.len() == 2 && header[0] == "COMPLEX_HERMITIAN_EXTRA_INPUT_V1",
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

fn emit_raw_bank(output: &mut impl Write, tag: &str, bank: &Bank) -> io::Result<()> {
    write!(output, "{tag}")?;
    for words in &bank.words {
        write!(output, " {:016X} {:016X}", words[0], words[1])?;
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
    // Every input frame and reached integer/storage domain is validated
    // before the first from_bits conversion or production kernel call.
    let cases = parse(&raw)?;
    let mut errors = io::stderr().lock();
    writeln!(errors, "PROFILE COMPLEX_HERMITIAN_EXTRA_V1 language=Rust")?;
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
    writeln!(output, "COMPLEX_HERMITIAN_EXTRA_RESULTS_V1 {count}")?;
    for case in cases {
        let mut a = storage(&case.a);
        let b = storage(&case.b);
        let n = case.controls[1];
        let incx = case.controls[3];
        let incy = case.controls[4];
        let lda = case.controls[5];
        let uplo = u8::try_from(case.controls[8])?;
        let ar = case.a.offset..case.a.offset + case.a.length;
        let br = case.b.offset..case.b.offset + case.b.length;
        let cr = case.c.offset..case.c.offset + case.c.length;
        let mut coefficients = case.coefficients;
        let c_after = match case.routine.as_str() {
            "ZHEMV" => {
                let mut c = storage(&case.c);
                let alpha = Complex64 {
                    re: f64::from_bits(coefficients[0]),
                    im: f64::from_bits(coefficients[1]),
                };
                let beta = Complex64 {
                    re: f64::from_bits(coefficients[2]),
                    im: f64::from_bits(coefficients[3]),
                };
                ZHEMV(
                    uplo, n, alpha, &a[ar], lda, &b[br], incx, beta, &mut c[cr], incy,
                )?;
                coefficients = [
                    alpha.re.to_bits(),
                    alpha.im.to_bits(),
                    beta.re.to_bits(),
                    beta.im.to_bits(),
                ];
                Some(c)
            }
            "ZHPR" => {
                let alpha = f64::from_bits(coefficients[0]);
                ZHPR(uplo, n, alpha, &b[br], incx, &mut a[ar])?;
                coefficients[0] = alpha.to_bits();
                // C is not a ZHPR formal: keep all its unused sNaNs as u64.
                None
            }
            "ZHPR2" => {
                let c = storage(&case.c);
                let alpha = Complex64 {
                    re: f64::from_bits(coefficients[0]),
                    im: f64::from_bits(coefficients[1]),
                };
                ZHPR2(uplo, n, alpha, &b[br], incx, &c[cr], incy, &mut a[ar])?;
                coefficients[0] = alpha.re.to_bits();
                coefficients[1] = alpha.im.to_bits();
                Some(c)
            }
            _ => return Err(invalid("unreachable routine").into()),
        };
        write!(output, "CASE {} {}", case.id, case.routine)?;
        for value in case.controls {
            write!(output, " {value}")?;
        }
        writeln!(output)?;
        writeln!(output, "RESULT VOID")?;
        write!(output, "COEFFICIENTS")?;
        for value in coefficients {
            write!(output, " {value:016X}")?;
        }
        writeln!(output)?;
        emit_bank(&mut output, "AWORDS", &a)?;
        emit_bank(&mut output, "BWORDS", &b)?;
        if let Some(c) = c_after {
            emit_bank(&mut output, "CWORDS", &c)?;
        } else {
            emit_raw_bank(&mut output, "CWORDS", &case.c)?;
        }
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
