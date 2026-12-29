//! Integer transport for separate-process BLAS probes. Keep unused banks as raw
//! words and validate every frame before constructing floating-point storage.

use crate::probe_values::invalid;
use qe_rs::fortran::Complex64;
use std::cell::Cell;
use std::io::{self, Read, Write};

pub struct Bank<T> {
    pub offset: usize,
    pub length: usize,
    pub words: Vec<T>,
}

pub fn require(condition: bool, message: &str) -> io::Result<()> {
    if condition {
        Ok(())
    } else {
        Err(invalid(message))
    }
}

pub fn decimal<T>(text: &str) -> io::Result<T>
where
    T: std::str::FromStr + std::fmt::Display,
{
    let value: T = text.parse().map_err(|_| invalid("decimal integer"))?;
    require(value.to_string() == text, "canonical decimal integer")?;
    Ok(value)
}

pub fn parse_word(text: &str, message: &str) -> io::Result<u64> {
    require(
        text.len() == 16
            && text
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'A'..=b'F').contains(&b)),
        message,
    )?;
    crate::probe_values::raw_word(text).map_err(|_| invalid("raw word"))
}

pub fn word(text: &str) -> io::Result<u64> {
    parse_word(text, "uppercase16HEX raw word")
}

pub fn guarded(
    controls: &[i32],
    max_storage: usize,
    message: &str,
) -> io::Result<(usize, usize, usize)> {
    let [offset, length, count] = controls else {
        return Err(invalid("three bank controls"));
    };
    require(
        *offset == 2
            && *length >= 0
            && *count >= 4
            && usize::try_from(*count).is_ok_and(|n| n <= max_storage)
            && i64::from(*offset) + i64::from(*length) + 2 == i64::from(*count),
        message,
    )?;
    Ok((*offset as usize, *length as usize, *count as usize))
}

pub fn pairs(
    line: &str,
    tag: &str,
    count: usize,
    message: &str,
    parse: fn(&str) -> io::Result<u64>,
) -> io::Result<Vec<[u64; 2]>> {
    let fields: Vec<_> = line.split(' ').collect();
    require(fields.len() == 1 + 2 * count && fields[0] == tag, message)?;
    fields[1..]
        .chunks_exact(2)
        .map(|pair| Ok([parse(pair[0])?, parse(pair[1])?]))
        .collect()
}

pub fn complex(words: &[u64]) -> Complex64 {
    Complex64 {
        re: f64::from_bits(words[0]),
        im: f64::from_bits(words[1]),
    }
}

pub fn complex_bank(
    line: &str,
    tag: &str,
    controls: &[i32],
    max_storage: usize,
) -> io::Result<Bank<[u64; 2]>> {
    let (offset, length, count) = guarded(
        controls,
        max_storage,
        "argument and two prefix/suffix guards within bounded bank",
    )?;
    let words = pairs(line, tag, count, "complete raw bank", word)?;
    Ok(Bank {
        offset,
        length,
        words,
    })
}

pub fn complex_storage(bank: &Bank<[u64; 2]>) -> Vec<Complex64> {
    bank.words.iter().map(|pair| complex(pair)).collect()
}

pub fn real_bank(
    line: &str,
    tag: &str,
    controls: &[i32],
    max_storage: usize,
) -> io::Result<Bank<u64>> {
    let (offset, length, count) = guarded(controls, max_storage, "guarded bounded bank")?;
    let words = flat(line, tag, count, "flat raw bank", word)?;
    Ok(Bank {
        offset,
        length,
        words,
    })
}

fn flat(
    line: &str,
    tag: &str,
    count: usize,
    message: &str,
    parse: fn(&str) -> io::Result<u64>,
) -> io::Result<Vec<u64>> {
    let fields: Vec<_> = line.split(' ').collect();
    require(fields.len() == count + 1 && fields[0] == tag, message)?;
    fields[1..].iter().map(|word| parse(word)).collect()
}

pub fn triangular_bank(line: &str, tag: &str, count: usize) -> io::Result<Vec<u64>> {
    flat(line, tag, count, "bank framing", |s| {
        parse_word(s, "uppercase16HEX word")
    })
}

pub fn integer(text: &str) -> io::Result<i32> {
    let value: i32 = text.parse().map_err(|_| invalid("INTEGER32"))?;
    require(value.to_string() == text, "canonical decimal")?;
    Ok(value)
}

pub trait Words {
    fn words(&self) -> impl IntoIterator<Item = u64>;
}

impl Words for f64 {
    fn words(&self) -> impl IntoIterator<Item = u64> {
        [self.to_bits()]
    }
}

impl Words for u64 {
    fn words(&self) -> impl IntoIterator<Item = u64> {
        [*self]
    }
}

impl Words for [u64; 2] {
    fn words(&self) -> impl IntoIterator<Item = u64> {
        *self
    }
}

fn pair(value: Complex64) -> [u64; 2] {
    [value.re.to_bits(), value.im.to_bits()]
}

impl Words for Complex64 {
    fn words(&self) -> impl IntoIterator<Item = u64> {
        pair(*self)
    }
}

impl Words for Cell<Complex64> {
    fn words(&self) -> impl IntoIterator<Item = u64> {
        pair(self.get())
    }
}

pub fn emit(output: &mut impl Write, tag: &str, values: &[impl Words]) -> io::Result<()> {
    write!(output, "{tag}")?;
    for value in values {
        for word in value.words() {
            write!(output, " {word:016X}")?;
        }
    }
    writeln!(output)
}

pub fn emit_real(
    output: &mut impl Write,
    tag: &str,
    bank: &Bank<u64>,
    typed: &[f64],
) -> io::Result<()> {
    if typed.is_empty() {
        emit(output, tag, &bank.words)
    } else {
        emit(output, tag, &typed[..bank.words.len()])
    }
}

pub fn finish(result: Result<(), Box<dyn std::error::Error>>) {
    if let Err(error) = result {
        eprintln!("HARNESS_ERROR {error}");
        std::process::exit(2);
    }
}

const MAX_INPUT: u64 = 4 * 1024 * 1024;
const MAX_LINE: usize = 8192;
pub const MAX_STORAGE: usize = 128;

fn read_raw() -> io::Result<Vec<u8>> {
    let mut raw = Vec::new();
    io::stdin()
        .lock()
        .take(MAX_INPUT + 1)
        .read_to_end(&mut raw)?;
    Ok(raw)
}

fn frame<'a>(raw: &'a [u8], name: &str, message: &str) -> io::Result<(Vec<&'a str>, usize)> {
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
        message,
    )?;
    let header: Vec<_> = lines[0].split(' ').collect();
    require(
        header.len() == 2 && header[0] == format!("{name}_INPUT_V1"),
        "input header",
    )?;
    let count = decimal::<usize>(header[1])?;
    Ok((lines, count))
}

fn header<const N: usize>(line: &str, id: usize, message: &str) -> io::Result<(String, [i32; N])> {
    let fields: Vec<_> = line.split(' ').collect();
    require(
        fields.len() == N + 3 && fields[0] == "CASE" && decimal::<usize>(fields[1])? == id,
        message,
    )?;
    let mut controls = [0_i32; N];
    for (target, field) in controls.iter_mut().zip(&fields[3..]) {
        *target = decimal(field)?;
    }
    Ok((fields[2].to_owned(), controls))
}

fn coefficients<const N: usize>(line: &str, message: &str) -> io::Result<[u64; N]> {
    let fields: Vec<_> = line.split(' ').collect();
    require(
        fields.len() == N + 1 && fields[0] == "COEFFICIENTS",
        message,
    )?;
    let mut values = [0_u64; N];
    for (value, field) in values.iter_mut().zip(&fields[1..]) {
        *value = word(field)?;
    }
    Ok(values)
}

fn emit_header(
    output: &mut impl Write,
    id: usize,
    routine: &str,
    controls: &[i32],
    result: Option<Complex64>,
    coefficients: &[u64],
) -> io::Result<()> {
    write!(output, "CASE {id} {routine}")?;
    for value in controls {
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
    emit(output, "COEFFICIENTS", coefficients)
}

pub type ComplexBank = Bank<[u64; 2]>;

pub struct ComplexCase<const N: usize = 19> {
    pub id: usize,
    pub routine: String,
    // Eight dimension/stride controls and two or four character bytes,
    // followed by an offset, length and word count for each bank.
    pub controls: [i32; N],
    pub coefficients: [u64; 4],
    pub a: ComplexBank,
    pub b: ComplexBank,
    pub c: ComplexBank,
}

pub fn read_complex<const N: usize>(
    name: &str,
    expected: usize,
    max_cases: usize,
    max_storage: usize,
    domain: fn(&ComplexCase<N>) -> io::Result<()>,
) -> io::Result<Vec<ComplexCase<N>>> {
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
    let raw = read_raw()?;
    let (lines, count) = frame(&raw, name, "bounded canonical input records")?;
    require(
        count > 0 && count == expected && count <= max_cases,
        "fixed finite case count within bound",
    )?;
    require(
        lines.len() == 2 + 6 * count && lines[lines.len() - 1] == format!("END_INPUT {count}"),
        "complete six-line input frame",
    )?;
    let mut cases = Vec::with_capacity(count);
    for id in 0..count {
        let base = 1 + 6 * id;
        let (routine, controls) = header::<N>(lines[base], id, "CASE header and contiguous ID")?;
        let coefficients = coefficients(lines[base + 1], "four-word coefficient frame")?;
        let banks = &controls[N - 9..];
        let case = ComplexCase {
            id,
            routine,
            controls,
            coefficients,
            a: complex_bank(lines[base + 2], "AWORDS", &banks[0..3], max_storage)?,
            b: complex_bank(lines[base + 3], "BWORDS", &banks[3..6], max_storage)?,
            c: complex_bank(lines[base + 4], "CWORDS", &banks[6..9], max_storage)?,
        };
        domain(&case)?;
        require(
            lines[base + 5] == format!("END_CASE {id}"),
            "END_CASE ID and extent",
        )?;
        cases.push(case);
    }
    let mut errors = io::stderr().lock();
    writeln!(errors, "PROFILE {name}_V1 language=Rust")?;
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
    Ok(cases)
}

/// Shared operations for the complex matrix and vector protocols.
pub mod complex_frame {
    pub type Case = super::ComplexCase;
    pub use super::{
        complex, complex_storage as storage, flag, matrix_position, one_pair, packed_position,
        position, raw_matrix, raw_vector, require, source_i32, start, touch, zero_pair, zero_word,
    };
    pub use crate::probe_values::invalid;
    pub use std::io;
}

impl<T> Bank<T> {
    pub fn range(&self) -> std::ops::Range<usize> {
        self.offset..self.offset + self.length
    }
}

impl<const N: usize> ComplexCase<N> {
    pub fn scalars(&self) -> (Complex64, Complex64) {
        (
            complex(&self.coefficients),
            complex(&self.coefficients[2..]),
        )
    }
    pub fn dimensions(&self) -> (i64, i64, i64, i64, i64) {
        let [m, n, _, _, _, lda, ldb, ldc, ..] = &self.controls[..] else {
            unreachable!()
        };
        (
            (*m).into(),
            (*n).into(),
            (*lda).into(),
            (*ldb).into(),
            (*ldc).into(),
        )
    }
    pub fn ranges(&self) -> [std::ops::Range<usize>; 3] {
        [self.a.range(), self.b.range(), self.c.range()]
    }
    pub fn vector_controls(&self) -> (i64, i64, i64) {
        (
            self.controls[1].into(),
            self.controls[3].into(),
            self.controls[4].into(),
        )
    }
}

pub struct HermitianArgs {
    pub n: i32,
    pub k: i32,
    pub incx: i32,
    pub incy: i32,
    pub lda: i32,
    pub uplo: u8,
}

pub struct MatrixArgs {
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub lda: i32,
    pub ldb: i32,
    pub ldc: i32,
    pub first: u8,
    pub second: u8,
}

impl ComplexCase {
    /// HERK and SYRK have no B dummy. Leave its words untouched.
    pub fn matrix_b(&self) -> Option<Vec<Complex64>> {
        (!matches!(self.routine.as_str(), "ZHERK" | "ZSYRK")).then(|| complex_storage(&self.b))
    }

    pub fn uplo(&self) -> io::Result<u8> {
        u8::try_from(self.controls[8]).map_err(|_| invalid("UPLO byte"))
    }

    pub fn hermitian_args(&self) -> io::Result<HermitianArgs> {
        let [_, n, k, incx, incy, lda, ..] = self.controls;
        let uplo = self.uplo()?;
        Ok(HermitianArgs {
            n,
            k,
            incx,
            incy,
            lda,
            uplo,
        })
    }

    pub fn packed_controls(&self) -> io::Result<(i64, i64, i64, u8)> {
        let (n, incx, incy) = self.vector_controls();
        let uplo = self.uplo()?.to_ascii_uppercase();
        require(
            b"UL".contains(&uplo),
            &format!("source {} INFO1 UPLO", self.routine),
        )?;
        require(n >= 0, &format!("source {} INFO2 N", self.routine))?;
        Ok((n, incx, incy, uplo))
    }

    pub fn matrix_args(&self) -> io::Result<MatrixArgs> {
        let [m, n, k, _, _, lda, ldb, ldc, first, second, ..] = self.controls;
        let byte = |value| u8::try_from(value).map_err(|_| invalid("character-byte control"));
        Ok(MatrixArgs {
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            first: byte(first)?,
            second: byte(second)?,
        })
    }
}

/// The domain callback already checked the routine against its protocol.
pub fn process_matrix(
    case: ComplexCase,
    output: &mut crate::probe_values::Output,
) -> crate::probe_values::ProbeResult {
    use qe_rs::blas::{ZHEMM, ZHER2K, ZHERK, ZSYMM, ZSYR2K, ZSYRK};
    let a = complex_storage(&case.a);
    let b = case.matrix_b();
    let mut c = complex_storage(&case.c);
    let MatrixArgs {
        first,
        second,
        m,
        n,
        k,
        lda,
        ldb,
        ldc,
    } = case.matrix_args()?;
    let [ar, br, cr] = case.ranges();
    let mut coefficients = case.coefficients;
    let left = &a[ar];
    let right = || {
        b.as_deref()
            .map(|bank| &bank[br])
            .ok_or_else(|| invalid("missing live B bank"))
    };
    let dest = &mut c[cr];
    // Inactive scalar words remain integers, including imaginary parts for real coefficients.
    macro_rules! rank_two {
        ($kernel:ident, $alpha:expr, $beta:expr) => {
            $kernel(
                first,
                second,
                n,
                k,
                $alpha,
                left,
                lda,
                right()?,
                ldb,
                $beta,
                dest,
                ldc,
            )?
        };
    }
    match case.routine.as_str() {
        "ZHERK" => {
            let alpha = f64::from_bits(coefficients[0]);
            let beta = f64::from_bits(coefficients[2]);
            ZHERK(first, second, n, k, alpha, left, lda, beta, dest, ldc)?;
            coefficients[0] = alpha.to_bits();
            coefficients[2] = beta.to_bits();
        }
        "ZHER2K" => {
            let alpha = complex(&coefficients);
            let beta = f64::from_bits(coefficients[2]);
            rank_two!(ZHER2K, alpha, beta);
            store_alpha(&mut coefficients, alpha);
            coefficients[2] = beta.to_bits();
        }
        routine => {
            let (alpha, beta) = case.scalars();
            match routine {
                "ZSYRK" => ZSYRK(first, second, n, k, alpha, left, lda, beta, dest, ldc)?,
                "ZSYR2K" => rank_two!(ZSYR2K, alpha, beta),
                "ZSYMM" | "ZHEMM" => {
                    let kernel = if routine == "ZHEMM" { ZHEMM } else { ZSYMM };
                    kernel(
                        first,
                        second,
                        m,
                        n,
                        alpha,
                        left,
                        lda,
                        right()?,
                        ldb,
                        beta,
                        dest,
                        ldc,
                    )?;
                }
                _ => return Err(invalid("unreachable routine").into()),
            }
            coefficients = coefficient_words(alpha, beta);
        }
    }
    emit_complex(
        output,
        &case,
        None,
        coefficients,
        &a,
        b.as_deref(),
        Some(&c),
    )?;
    Ok(())
}

/// ZHEMM and ZSYMM access the same elements of A, B and C.
pub fn structured_mm_domain(case: &ComplexCase) -> io::Result<()> {
    let (m, n, lda, ldb, ldc) = case.dimensions();
    let (side, uplo) = (flag(case.controls[8])?, flag(case.controls[9])?);
    let nrowa = if side == b'L' { m } else { n };
    require(
        b"LR".contains(&side),
        &format!("{} INFO1 SIDE", case.routine),
    )?;
    require(
        b"UL".contains(&uplo),
        &format!("{} INFO2 UPLO", case.routine),
    )?;
    require(m >= 0, &format!("{} INFO3 M", case.routine))?;
    require(n >= 0, &format!("{} INFO4 N", case.routine))?;
    require(lda >= 1.max(nrowa), &format!("{} INFO7 LDA", case.routine))?;
    require(ldb >= 1.max(m), &format!("{} INFO9 LDB", case.routine))?;
    require(ldc >= 1.max(m), &format!("{} INFO12 LDC", case.routine))?;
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

pub fn store_alpha(coefficients: &mut [u64; 4], alpha: Complex64) {
    coefficients[..2].copy_from_slice(&pair(alpha));
}

pub fn coefficient_words(alpha: Complex64, beta: Complex64) -> [u64; 4] {
    let [ar, ai] = pair(alpha);
    let [br, bi] = pair(beta);
    [ar, ai, br, bi]
}

/// Validate the full input and EOF before exposing any frame to a caller.
pub fn run_complex<const N: usize>(
    name: &str,
    expected: usize,
    max_cases: usize,
    max_storage: usize,
    domain: fn(&ComplexCase<N>) -> io::Result<()>,
    mut process: impl FnMut(
        ComplexCase<N>,
        &mut crate::probe_values::Output,
    ) -> crate::probe_values::ProbeResult,
) {
    finish((|| {
        let cases = read_complex(name, expected, max_cases, max_storage, domain)?;
        let count = cases.len();
        let mut output = io::BufWriter::new(io::stdout().lock());
        writeln!(output, "{name}_RESULTS_V1 {count}")?;
        for case in cases {
            process(case, &mut output)?;
        }
        writeln!(output, "END_RESULTS {count}")?;
        output.flush()?;
        Ok(())
    })())
}

pub fn emit_complex<const N: usize>(
    output: &mut impl Write,
    case: &ComplexCase<N>,
    result: Option<Complex64>,
    coefficients: [u64; 4],
    a: &[Complex64],
    b: Option<&[Complex64]>,
    c: Option<&[Complex64]>,
) -> io::Result<()> {
    emit_header(
        output,
        case.id,
        &case.routine,
        &case.controls,
        result,
        &coefficients,
    )?;
    emit(output, "AWORDS", a)?;
    for (tag, typed, bank) in [("BWORDS", b, &case.b), ("CWORDS", c, &case.c)] {
        if let Some(values) = typed {
            emit(output, tag, values)?;
        } else {
            emit(output, tag, &bank.words)?;
        }
    }
    writeln!(output, "END_CASE {}", case.id)
}

pub struct RealCase {
    pub id: usize,
    pub routine: String,
    // M,N,K,INCX,INCY,LDA,LDB,LDC,TA,TB; ABC OFF,LEN,COUNT.
    pub controls: [i32; 19],
    pub coefficients: [u64; 2],
    pub banks: [Bank<u64>; 3],
}
pub struct Footprint {
    pub input: [[bool; MAX_STORAGE]; 3],
    pub written: [[bool; MAX_STORAGE]; 3],
}
impl Footprint {
    pub fn new() -> Self {
        Self {
            input: [[false; MAX_STORAGE]; 3],
            written: [[false; MAX_STORAGE]; 3],
        }
    }
}

pub fn read_real(
    name: &str,
    expected: usize,
    check_count_after_eof: bool,
    domain: fn(&RealCase) -> io::Result<Footprint>,
) -> io::Result<Vec<(RealCase, Footprint)>> {
    const MAX_CASES: usize = 4096;
    require(
        cfg!(all(
            target_os = "linux",
            target_env = "gnu",
            target_arch = "x86_64"
        )) && std::env::args_os().len() == 1,
        "Linux GNU x86_64 stdin-only",
    )?;
    require(
        std::mem::size_of::<i32>() == 4
            && std::mem::size_of::<f32>() == 4
            && std::mem::size_of::<f64>() == 8
            && std::mem::size_of::<i64>() == 8,
        "INTEGER32/defaultREAL32/REAL64/INTEGER64",
    )?;
    let raw = read_raw()?;
    let (lines, count) = frame(&raw, name, "canonical bounded input lines")?;
    if check_count_after_eof {
        require(
            count > 0 && count <= MAX_CASES,
            "bounded prospective case count",
        )?;
    } else {
        require(
            count == expected && count <= MAX_CASES,
            "fixed finite case count within bound",
        )?;
    }
    require(
        lines.len() == 2 + 6 * count && lines[lines.len() - 1] == format!("END_INPUT {count}"),
        "complete input and strict EOF",
    )?;
    if check_count_after_eof {
        require(count == expected, "fixed final case count")?;
    }
    let mut out = Vec::with_capacity(count);
    for id in 0..count {
        let at = 1 + 6 * id;
        let (routine, controls) = header::<19>(lines[at], id, "CASE22 identity")?;
        require(
            (0..=255).contains(&controls[8]) && (0..=255).contains(&controls[9]),
            "both wire character bytes",
        )?;
        let case = RealCase {
            id,
            routine,
            controls,
            coefficients: coefficients(lines[at + 1], "two raw real coefficients")?,
            banks: [
                real_bank(lines[at + 2], "AWORDS", &controls[10..13], MAX_STORAGE)?,
                real_bank(lines[at + 3], "BWORDS", &controls[13..16], MAX_STORAGE)?,
                real_bank(lines[at + 4], "CWORDS", &controls[16..19], MAX_STORAGE)?,
            ],
        };
        let fp = domain(&case)?;
        require(
            lines[at + 5] == format!("END_CASE {id}"),
            "END_CASE identity",
        )?;
        out.push((case, fp));
    }
    Ok(out)
}

pub fn real_storage(
    bank: &Bank<u64>,
    input: &[bool; MAX_STORAGE],
    written: &[bool; MAX_STORAGE],
) -> Vec<f64> {
    if !(0..bank.words.len()).any(|i| input[i] || written[i]) {
        return Vec::new();
    }
    bank.words.iter().copied().map(f64::from_bits).collect()
}
pub fn argument<'a>(values: &'a [f64], bank: &Bank<u64>) -> &'a [f64] {
    if values.is_empty() {
        values
    } else {
        &values[bank.range()]
    }
}
pub fn argument_mut<'a>(values: &'a mut [f64], bank: &Bank<u64>) -> &'a mut [f64] {
    if values.is_empty() {
        values
    } else {
        &mut values[bank.range()]
    }
}

pub struct TriangularCase {
    pub controls: [i32; 11],
    pub a: Vec<u64>,
    pub x: Vec<u64>,
}

pub fn read_triangular(
    name: &str,
    count: usize,
    max_input: u64,
    first_routine: i32,
    width: usize,
) -> io::Result<Vec<TriangularCase>> {
    require(std::env::args_os().count() == 1, "stdin only")?;
    let mut input = String::new();
    io::stdin().take(max_input + 1).read_to_string(&mut input)?;
    require(input.len() as u64 <= max_input, "finite wire byte bound")?;
    require(
        input.is_ascii() && !input.contains('\r') && input.ends_with('\n'),
        "complete ASCII/LF input",
    )?;
    let lines: Vec<_> = input.lines().collect();
    require(
        lines.len() == 3 * count + 2
            && lines[0] == format!("{name}_INPUT_V1 {count}")
            && lines[3 * count + 1] == format!("END_INPUT {count}"),
        &format!("fixed{count} complete framing and EOF"),
    )?;
    let mut cases = Vec::with_capacity(count);
    for id in 0..count {
        let fields: Vec<_> = lines[3 * id + 1].split(' ').collect();
        require(fields.len() == 12 && fields[0] == "CASE", "CASE controls")?;
        let mut controls = [0; 11];
        for (target, field) in controls.iter_mut().zip(&fields[1..]) {
            *target = integer(field)?;
        }
        let [index, routine, up, trans, diag, n, k, lda, incx, alen, xlen] = controls;
        require(
            index == id as i32 && (first_routine..=3).contains(&routine),
            "case identity",
        )?;
        for (flag, allowed) in [(up, &b"UL"[..]), (trans, &b"NTC"[..]), (diag, &b"UN"[..])] {
            require(
                u8::try_from(flag).is_ok_and(|b| allowed.contains(&b.to_ascii_uppercase())),
                "ASCII original flag domain",
            )?;
        }
        require(
            [0, 1, 3, 7].contains(&n) && [-3_i32, -1, 1, 2].contains(&incx),
            "finite corpus N/stride domain",
        )?;
        require(
            (5..=MAX_STORAGE as i32).contains(&alen)
                && (5..=MAX_STORAGE as i32).contains(&xlen)
                && xlen == 5 + (n - 1).max(0) * incx.abs(),
            "guarded physical storage counts",
        )?;
        let required = match routine {
            1 => {
                require(
                    k == 0 && lda >= n.max(1) && lda <= 16,
                    "dense source domain",
                )?;
                lda * n.max(1) + 4
            }
            2 => {
                require(k == 0 && lda == 0, "unused packed controls")?;
                (n * (n + 1) / 2).max(1) + 4
            }
            _ => {
                require(
                    (0..=8).contains(&k) && lda > k && lda <= 16,
                    "band source domain",
                )?;
                lda * n.max(1) + 4
            }
        };
        require(
            alen >= required && (routine == 2 || alen == required),
            "valid original matrix storage",
        )?;
        cases.push(TriangularCase {
            controls,
            a: triangular_bank(lines[3 * id + 2], "A", width * alen as usize)?,
            x: triangular_bank(lines[3 * id + 3], "X", width * xlen as usize)?,
        });
    }
    Ok(cases)
}

pub fn emit_symmetric(
    output: &mut impl Write,
    case: &RealCase,
    alpha: f64,
    beta: Option<f64>,
    values: [&[f64]; 3],
) -> io::Result<()> {
    let coefficients = [
        alpha.to_bits(),
        beta.map_or(case.coefficients[1], f64::to_bits),
    ];
    emit_header(
        output,
        case.id,
        &case.routine,
        &case.controls,
        None,
        &coefficients,
    )?;
    for ((tag, bank), typed) in ["AWORDS", "BWORDS", "CWORDS"]
        .into_iter()
        .zip(&case.banks)
        .zip(values)
    {
        emit_real(output, tag, bank, typed)?;
    }
    writeln!(output, "END_CASE {}", case.id)
}

pub fn zero_word(value: u64) -> bool {
    value & 0x7fff_ffff_ffff_ffff == 0
}

pub fn zero_pair(words: [u64; 2]) -> bool {
    zero_word(words[0]) && zero_word(words[1])
}

pub fn one_pair(words: [u64; 2]) -> bool {
    one_word(words[0]) && zero_word(words[1])
}

pub fn source_i32(value: i64) -> io::Result<i64> {
    require(
        i32::try_from(value).is_ok(),
        "reached original INTEGER32 arithmetic",
    )?;
    Ok(value)
}

pub fn position(index: i64, available: usize) -> io::Result<()> {
    require(
        index >= 1 && usize::try_from(index).is_ok_and(|p| p <= available),
        "reached logical argument storage",
    )
}

pub fn matrix_position(row: i64, column: i64, leading: i64, available: usize) -> io::Result<()> {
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

pub fn start(length: i64, increment: i64) -> io::Result<i64> {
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

pub fn raw_vector(bank: &ComplexBank, index: i64) -> io::Result<[u64; 2]> {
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

pub fn packed_position(case: &ComplexCase, index: i64) -> io::Result<()> {
    position(index, case.a.length)
}

pub fn touch(bank: &ComplexBank, row: i64, column: i64, leading: i64) -> io::Result<()> {
    matrix_position(row, column, leading, bank.length)
}

pub fn raw_matrix(bank: &ComplexBank, row: i64, column: i64, leading: i64) -> io::Result<[u64; 2]> {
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

pub fn flag(value: i32) -> io::Result<u8> {
    u8::try_from(value)
        .map(|v| v.to_ascii_uppercase())
        .map_err(|_| invalid("character-byte control"))
}

pub fn one_word(value: u64) -> bool {
    value == 0x3ff0_0000_0000_0000
}
