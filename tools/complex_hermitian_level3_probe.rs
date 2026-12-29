//! Direct separate-process caller of complete ZHEMM/ZHERK/ZHER2K APIs.
//! Every raw frame, source INTEGER/storage domain and EOF is checked before
//! input FP construction or any canonical call. No answer model is supplied.

use qe_rs::blas::{ZHEMM, ZHER2K, ZHERK};
use qe_rs::fortran::Complex64;
use std::io::{self, Read, Write};

const MAX_INPUT: u64 = 4 * 1024 * 1024;
const MAX_CASES: usize = 1600;
const MAX_STORAGE: usize = 128;
const MAX_LINE: usize = 8192;
const EXPECTED_CASES: usize = 1418;

struct Bank {
    offset: usize,
    length: usize,
    words: Vec<[u64; 2]>,
}

struct Case {
    id: usize,
    routine: String,
    // M,N,K,INCX,INCY,LDA,LDB,LDC,flag1,flag2; A/B/C OFF,LEN,COUNT.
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

fn position(index: i64, available: usize) -> io::Result<()> {
    require(
        index >= 1 && usize::try_from(index).is_ok_and(|p| p <= available),
        "reached logical argument storage",
    )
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

// Additional INTEGER-only validation helpers, not implementations of BLAS.
fn touch(bank: &Bank, row: i64, column: i64, leading: i64) -> io::Result<()> {
    matrix_position(row, column, leading, bank.length)
}

fn raw_matrix(bank: &Bank, row: i64, column: i64, leading: i64) -> io::Result<[u64; 2]> {
    touch(bank, row, column, leading)?;
    let index = (column - 1)
        .checked_mul(leading)
        .and_then(|value| value.checked_add(row - 1))
        .and_then(|value| usize::try_from(value).ok())
        .and_then(|value| bank.offset.checked_add(value))
        .ok_or_else(|| invalid("native-size raw matrix address"))?;
    bank.words
        .get(index)
        .copied()
        .ok_or_else(|| invalid("raw matrix storage"))
}

fn flag(value: i32) -> io::Result<u8> {
    u8::try_from(value)
        .map(|v| v.to_ascii_uppercase())
        .map_err(|_| invalid("character-byte control"))
}

fn hemm_domain(case: &Case) -> io::Result<()> {
    let (m, n, lda, ldb, ldc) = (
        i64::from(case.controls[0]),
        i64::from(case.controls[1]),
        i64::from(case.controls[5]),
        i64::from(case.controls[6]),
        i64::from(case.controls[7]),
    );
    let (side, uplo) = (flag(case.controls[8])?, flag(case.controls[9])?);
    let nrowa = if side == b'L' { m } else { n };
    require(b"LR".contains(&side), "ZHEMM INFO1 SIDE")?;
    require(b"UL".contains(&uplo), "ZHEMM INFO2 UPLO")?;
    require(m >= 0, "ZHEMM INFO3 M")?;
    require(n >= 0, "ZHEMM INFO4 N")?;
    require(lda >= 1.max(nrowa), "ZHEMM INFO7 LDA")?;
    require(ldb >= 1.max(m), "ZHEMM INFO9 LDB")?;
    require(ldc >= 1.max(m), "ZHEMM INFO12 LDC")?;
    let az = zero_pair([case.coefficients[0], case.coefficients[1]]);
    let bz = zero_pair([case.coefficients[2], case.coefficients[3]]);
    let bo = one_pair([case.coefficients[2], case.coefficients[3]]);
    if m == 0 || n == 0 || az && bo {
        return Ok(());
    }
    require(
        m <= 4 && n <= 4,
        "frozen active M/N after source global quick",
    )?;
    if az {
        for j in 1..=n {
            for i in 1..=m {
                if !bz {
                    touch(&case.c, i, j, ldc)?;
                }
                touch(&case.c, i, j, ldc)?;
                source_i32(i + 1)?;
            }
            source_i32(j + 1)?;
        }
        return Ok(());
    }
    if side == b'L' {
        for j in 1..=n {
            let mut i = if uplo == b'U' { 1 } else { m };
            while if uplo == b'U' { i <= m } else { i >= 1 } {
                touch(&case.b, i, j, ldb)?;
                let (first, last) = if uplo == b'U' {
                    (1, source_i32(i - 1)?)
                } else {
                    (source_i32(i + 1)?, m)
                };
                for k in first..=last {
                    touch(&case.c, k, j, ldc)?;
                    touch(&case.a, k, i, lda)?;
                    touch(&case.c, k, j, ldc)?;
                    touch(&case.b, k, j, ldb)?;
                    touch(&case.a, k, i, lda)?;
                    source_i32(k + 1)?;
                }
                if !bz {
                    touch(&case.c, i, j, ldc)?;
                }
                touch(&case.a, i, i, lda)?;
                touch(&case.c, i, j, ldc)?;
                i = source_i32(if uplo == b'U' { i + 1 } else { i - 1 })?;
            }
            source_i32(j + 1)?;
        }
    } else {
        for j in 1..=n {
            touch(&case.a, j, j, lda)?;
            for i in 1..=m {
                if !bz {
                    touch(&case.c, i, j, ldc)?;
                }
                touch(&case.b, i, j, ldb)?;
                touch(&case.c, i, j, ldc)?;
                source_i32(i + 1)?;
            }
            for k in 1..=source_i32(j - 1)? {
                if uplo == b'U' {
                    touch(&case.a, k, j, lda)?;
                } else {
                    touch(&case.a, j, k, lda)?;
                }
                for i in 1..=m {
                    touch(&case.c, i, j, ldc)?;
                    touch(&case.b, i, k, ldb)?;
                    touch(&case.c, i, j, ldc)?;
                    source_i32(i + 1)?;
                }
                source_i32(k + 1)?;
            }
            for k in source_i32(j + 1)?..=n {
                if uplo == b'U' {
                    touch(&case.a, j, k, lda)?;
                } else {
                    touch(&case.a, k, j, lda)?;
                }
                for i in 1..=m {
                    touch(&case.c, i, j, ldc)?;
                    touch(&case.b, i, k, ldb)?;
                    touch(&case.c, i, j, ldc)?;
                    source_i32(i + 1)?;
                }
                source_i32(k + 1)?;
            }
            source_i32(j + 1)?;
        }
    }
    Ok(())
}

fn herk_conjugate_cell(
    case: &Case,
    i: i64,
    j: i64,
    k: i64,
    lda: i64,
    ldc: i64,
    bz: bool,
) -> io::Result<()> {
    for l in 1..=k {
        touch(&case.a, l, i, lda)?;
        touch(&case.a, l, j, lda)?;
        source_i32(l + 1)?;
    }
    if !bz {
        touch(&case.c, i, j, ldc)?;
    }
    touch(&case.c, i, j, ldc)
}

fn rank_domain(case: &Case) -> io::Result<()> {
    let (n, k, lda, ldb, ldc) = (
        i64::from(case.controls[1]),
        i64::from(case.controls[2]),
        i64::from(case.controls[5]),
        i64::from(case.controls[6]),
        i64::from(case.controls[7]),
    );
    let (uplo, trans) = (flag(case.controls[8])?, flag(case.controls[9])?);
    let nrowa = if trans == b'N' { n } else { k };
    let herk = case.routine == "ZHERK";
    require(b"UL".contains(&uplo), "rank INFO1 UPLO")?;
    require(b"NC".contains(&trans), "rank INFO2 TRANS")?;
    require(n >= 0, "rank INFO3 N")?;
    require(k >= 0, "rank INFO4 K")?;
    require(lda >= 1.max(nrowa), "rank INFO7 LDA")?;
    if !herk {
        require(ldb >= 1.max(nrowa), "ZHER2K INFO9 LDB")?;
    }
    require(ldc >= 1.max(n), "rank source LDC priority")?;
    let az = if herk {
        zero_word(case.coefficients[0])
    } else {
        zero_pair([case.coefficients[0], case.coefficients[1]])
    };
    let bz = zero_word(case.coefficients[2]);
    let bo = case.coefficients[2] == 0x3ff0_0000_0000_0000;
    if n == 0 || (az || k == 0) && bo {
        return Ok(());
    }
    require(n <= 4, "frozen active N only after source global quick")?;
    if az {
        for j in 1..=n {
            if bz {
                let first = if uplo == b'U' { 1 } else { j };
                let last = if uplo == b'U' { j } else { n };
                for i in first..=last {
                    touch(&case.c, i, j, ldc)?;
                    source_i32(i + 1)?;
                }
            } else {
                if uplo == b'L' {
                    touch(&case.c, j, j, ldc)?;
                    touch(&case.c, j, j, ldc)?;
                }
                let (first, last) = if uplo == b'U' {
                    (1, source_i32(j - 1)?)
                } else {
                    (source_i32(j + 1)?, n)
                };
                for i in first..=last {
                    touch(&case.c, i, j, ldc)?;
                    touch(&case.c, i, j, ldc)?;
                    source_i32(i + 1)?;
                }
                if uplo == b'U' {
                    touch(&case.c, j, j, ldc)?;
                    touch(&case.c, j, j, ldc)?;
                }
            }
            source_i32(j + 1)?;
        }
        return Ok(());
    }
    require(
        k <= 4,
        "frozen rank K cap follows ALPHA-zero scaling return",
    )?;
    if trans == b'N' {
        for j in 1..=n {
            if bz {
                let first = if uplo == b'U' { 1 } else { j };
                let last = if uplo == b'U' { j } else { n };
                for i in first..=last {
                    touch(&case.c, i, j, ldc)?;
                    source_i32(i + 1)?;
                }
            } else if !bo {
                if herk && uplo == b'L' {
                    touch(&case.c, j, j, ldc)?;
                    touch(&case.c, j, j, ldc)?;
                }
                let (first, last) = if uplo == b'U' {
                    (1, source_i32(j - 1)?)
                } else {
                    (source_i32(j + 1)?, n)
                };
                for i in first..=last {
                    touch(&case.c, i, j, ldc)?;
                    touch(&case.c, i, j, ldc)?;
                    source_i32(i + 1)?;
                }
                if !herk || uplo == b'U' {
                    touch(&case.c, j, j, ldc)?;
                    touch(&case.c, j, j, ldc)?;
                }
            } else {
                touch(&case.c, j, j, ldc)?;
                touch(&case.c, j, j, ldc)?;
            }
            for l in 1..=k {
                let a = raw_matrix(&case.a, j, l, lda)?;
                let mut active = !zero_pair(a);
                if !herk {
                    active |= !zero_pair(raw_matrix(&case.b, j, l, ldb)?);
                }
                if active {
                    if !herk {
                        touch(&case.b, j, l, ldb)?;
                    }
                    touch(&case.a, j, l, lda)?;
                    if herk && uplo == b'L' {
                        touch(&case.c, j, j, ldc)?;
                        touch(&case.a, j, l, lda)?;
                        touch(&case.c, j, j, ldc)?;
                    }
                    let (mut i, end) = if uplo == b'U' {
                        (1, source_i32(j - 1)?)
                    } else {
                        (source_i32(j + 1)?, n)
                    };
                    while i <= end {
                        touch(&case.c, i, j, ldc)?;
                        touch(&case.a, i, l, lda)?;
                        if !herk {
                            touch(&case.b, i, l, ldb)?;
                        }
                        touch(&case.c, i, j, ldc)?;
                        i = source_i32(i + 1)?;
                    }
                    if !herk || uplo == b'U' {
                        touch(&case.c, j, j, ldc)?;
                        touch(&case.a, if herk { i } else { j }, l, lda)?;
                        if !herk {
                            touch(&case.b, j, l, ldb)?;
                        }
                        touch(&case.c, j, j, ldc)?;
                    }
                }
                source_i32(l + 1)?;
            }
            source_i32(j + 1)?;
        }
    } else if herk {
        for j in 1..=n {
            if uplo == b'L' {
                herk_conjugate_cell(case, j, j, k, lda, ldc, bz)?;
            }
            let (first, last) = if uplo == b'U' {
                (1, source_i32(j - 1)?)
            } else {
                (source_i32(j + 1)?, n)
            };
            for i in first..=last {
                herk_conjugate_cell(case, i, j, k, lda, ldc, bz)?;
                source_i32(i + 1)?;
            }
            if uplo == b'U' {
                herk_conjugate_cell(case, j, j, k, lda, ldc, bz)?;
            }
            source_i32(j + 1)?;
        }
    } else {
        for j in 1..=n {
            let first = if uplo == b'U' { 1 } else { j };
            let last = if uplo == b'U' { j } else { n };
            for i in first..=last {
                for l in 1..=k {
                    touch(&case.a, l, i, lda)?;
                    touch(&case.b, l, j, ldb)?;
                    touch(&case.b, l, i, ldb)?;
                    touch(&case.a, l, j, lda)?;
                    source_i32(l + 1)?;
                }
                if !bz {
                    touch(&case.c, i, j, ldc)?;
                }
                touch(&case.c, i, j, ldc)?;
                source_i32(i + 1)?;
            }
            source_i32(j + 1)?;
        }
    }
    Ok(())
}

fn domain(case: &Case) -> io::Result<()> {
    match case.routine.as_str() {
        "ZHEMM" => hemm_domain(case),
        "ZHERK" | "ZHER2K" => rank_domain(case),
        _ => Err(invalid("original Level3 Hermitian routine name")),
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
        header.len() == 2 && header[0] == "COMPLEX_HERMITIAN_LEVEL3_INPUT_V1",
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
    // All input frames, reached integer/storage domains and EOF precede FP.
    let cases = parse(&raw)?;
    let mut errors = io::stderr().lock();
    writeln!(errors, "PROFILE COMPLEX_HERMITIAN_LEVEL3_V1 language=Rust")?;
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
    writeln!(output, "COMPLEX_HERMITIAN_LEVEL3_RESULTS_V1 {count}")?;
    for case in cases {
        let a = storage(&case.a);
        // HERK has no B dummy: keep the entire unused bank as raw integers.
        let b = if case.routine == "ZHERK" {
            None
        } else {
            Some(storage(&case.b))
        };
        let mut c = storage(&case.c);
        let [m, n, k, _, _, lda, ldb, ldc, first, second, ..] = case.controls;
        let (first, second) = (u8::try_from(first)?, u8::try_from(second)?);
        let ar = case.a.offset..case.a.offset + case.a.length;
        let br = case.b.offset..case.b.offset + case.b.length;
        let cr = case.c.offset..case.c.offset + case.c.length;
        let mut coefficients = case.coefficients;
        match case.routine.as_str() {
            "ZHEMM" => {
                let alpha = Complex64 {
                    re: f64::from_bits(coefficients[0]),
                    im: f64::from_bits(coefficients[1]),
                };
                let beta = Complex64 {
                    re: f64::from_bits(coefficients[2]),
                    im: f64::from_bits(coefficients[3]),
                };
                let actual_b = b.as_deref().ok_or_else(|| invalid("live ZHEMM B bank"))?;
                ZHEMM(
                    first,
                    second,
                    m,
                    n,
                    alpha,
                    &a[ar],
                    lda,
                    &actual_b[br],
                    ldb,
                    beta,
                    &mut c[cr],
                    ldc,
                )?;
                coefficients = [
                    alpha.re.to_bits(),
                    alpha.im.to_bits(),
                    beta.re.to_bits(),
                    beta.im.to_bits(),
                ];
            }
            "ZHERK" => {
                let alpha = f64::from_bits(coefficients[0]);
                let beta = f64::from_bits(coefficients[2]);
                ZHERK(
                    first, second, n, k, alpha, &a[ar], lda, beta, &mut c[cr], ldc,
                )?;
                coefficients[0] = alpha.to_bits();
                coefficients[2] = beta.to_bits();
            }
            "ZHER2K" => {
                let alpha = Complex64 {
                    re: f64::from_bits(coefficients[0]),
                    im: f64::from_bits(coefficients[1]),
                };
                let beta = f64::from_bits(coefficients[2]);
                let actual_b = b.as_deref().ok_or_else(|| invalid("live ZHER2K B bank"))?;
                ZHER2K(
                    first,
                    second,
                    n,
                    k,
                    alpha,
                    &a[ar],
                    lda,
                    &actual_b[br],
                    ldb,
                    beta,
                    &mut c[cr],
                    ldc,
                )?;
                coefficients[0] = alpha.re.to_bits();
                coefficients[1] = alpha.im.to_bits();
                coefficients[2] = beta.to_bits();
            }
            _ => return Err(invalid("unreachable routine").into()),
        }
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
        if let Some(actual_b) = &b {
            emit_bank(&mut output, "BWORDS", actual_b)?;
        } else {
            emit_raw_bank(&mut output, "BWORDS", &case.b)?;
        }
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
