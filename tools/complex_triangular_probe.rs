//! Direct separate-process caller of unchanged ZTRMV/ZTRMM APIs.
//! Every raw frame, source INTEGER/storage domain and EOF is checked before
//! input FP construction or any canonical call. No answer model is supplied.

use qe_rs::blas::{ZTRMM, ZTRMV};
use qe_rs::fortran::Complex64;
use std::io::{self, Read, Write};

const MAX_INPUT: u64 = 4 * 1024 * 1024;
const MAX_CASES: usize = 2000;
const MAX_STORAGE: usize = 128;
const MAX_LINE: usize = 8192;
const EXPECTED_CASES: usize = 1746;

struct Bank {
    offset: usize,
    length: usize,
    words: Vec<[u64; 2]>,
}

struct Case {
    id: usize,
    routine: String,
    // M,N,K,INCX,INCY,LDA,LDB,LDC,SIDE,UPLO,TRANS,DIAG; A/B/C OFF,LEN,COUNT.
    controls: [i32; 21],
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

fn flag(value: i32) -> io::Result<u8> {
    u8::try_from(value)
        .map(|v| v.to_ascii_uppercase())
        .map_err(|_| invalid("character-byte control"))
}

// A limited bit certificate, not a general FP product model. A finite
// pure-real power-of-two pair with the same sign and exponent sum zero has
// four-product complex result ONE exactly; signed imaginary zeros compare zero.
fn real_power_exponent(word: u64) -> Option<i32> {
    let fraction = word & 0x000f_ffff_ffff_ffff;
    let exponent = (word >> 52) & 0x7ff;
    if exponent == 0 {
        if fraction.is_power_of_two() {
            Some(i32::try_from(fraction.trailing_zeros()).ok()? - 1074)
        } else {
            None
        }
    } else if exponent != 0x7ff && fraction == 0 {
        Some(i32::try_from(exponent).ok()? - 1023)
    } else {
        None
    }
}

fn certified_power_product_one(left: [u64; 2], right: [u64; 2]) -> bool {
    if !zero_word(left[1]) || !zero_word(right[1]) {
        return false;
    }
    let (Some(left_exponent), Some(right_exponent)) =
        (real_power_exponent(left[0]), real_power_exponent(right[0]))
    else {
        return false;
    };
    left[0] >> 63 == right[0] >> 63 && left_exponent + right_exponent == 0
}

// Additional source-domain checks only. These do not predict FP results or
// write masks. All calls execute only after every frame and EOF are validated.
fn source_loop(
    first: i64,
    last: i64,
    step: i64,
    mut body: impl FnMut(i64) -> io::Result<()>,
) -> io::Result<()> {
    let mut index = source_i32(first)?;
    let last = source_i32(last)?;
    while if step > 0 {
        index <= last
    } else {
        index >= last
    } {
        body(index)?;
        index = source_i32(index + step)?;
    }
    Ok(())
}

fn touch_matrix(bank: &Bank, row: i64, column: i64, leading: i64) -> io::Result<()> {
    matrix_position(row, column, leading, bank.length)
}

fn raw_matrix(bank: &Bank, row: i64, column: i64, leading: i64) -> io::Result<[u64; 2]> {
    touch_matrix(bank, row, column, leading)?;
    let index = (column - 1) * leading + row - 1;
    Ok(bank.words[bank.offset + usize::try_from(index).map_err(|_| invalid("matrix index"))?])
}

fn raw_vector(bank: &Bank, index: i64) -> io::Result<[u64; 2]> {
    position(index, bank.length)?;
    Ok(
        bank.words
            [bank.offset + usize::try_from(index - 1).map_err(|_| invalid("vector index"))?],
    )
}

fn mv_domain(case: &Case) -> io::Result<()> {
    let (n, incx, lda) = (
        i64::from(case.controls[1]),
        i64::from(case.controls[3]),
        i64::from(case.controls[5]),
    );
    let (uplo, trans, diag) = (
        flag(case.controls[9])?,
        flag(case.controls[10])?,
        flag(case.controls[11])?,
    );
    require(b"UL".contains(&uplo), "ZTRMV INFO1 UPLO")?;
    require(b"NTC".contains(&trans), "ZTRMV INFO2 TRANS")?;
    require(b"UN".contains(&diag), "ZTRMV INFO3 DIAG")?;
    require(n >= 0, "ZTRMV INFO4 N")?;
    require(lda >= 1.max(n), "ZTRMV INFO6 LDA")?;
    require(incx != 0, "ZTRMV INFO8 INCX")?;
    if n == 0 {
        return Ok(());
    }
    require(n <= 4, "frozen active N after source N0 return")?;
    let mut kx = if incx <= 0 {
        Some(source_i32(1 - source_i32(source_i32(n - 1)? * incx)?)?)
    } else if incx != 1 {
        Some(1)
    } else {
        None
    };
    let upper = uplo == b'U';
    let nounit = diag == b'N';
    if trans == b'N' {
        let (first, last, step) = if upper { (1, n, 1) } else { (n, 1, -1) };
        if incx == 1 {
            source_loop(first, last, step, |j| {
                if !zero_pair(raw_vector(&case.c, j)?) {
                    raw_vector(&case.c, j)?;
                    let (ifirst, ilast, istep) = if upper {
                        (1, source_i32(j - 1)?, 1)
                    } else {
                        (n, source_i32(j + 1)?, -1)
                    };
                    source_loop(ifirst, ilast, istep, |i| {
                        raw_vector(&case.c, i)?;
                        touch_matrix(&case.a, i, j, lda)?;
                        position(i, case.c.length)
                    })?;
                    if nounit {
                        raw_vector(&case.c, j)?;
                        touch_matrix(&case.a, j, j, lda)?;
                        position(j, case.c.length)?;
                    }
                }
                Ok(())
            })?;
        } else {
            if !upper {
                kx = Some(source_i32(
                    kx.ok_or_else(|| invalid("assigned KX"))?
                        + source_i32(source_i32(n - 1)? * incx)?,
                )?);
            }
            let kx = kx.ok_or_else(|| invalid("assigned KX"))?;
            let mut jx = kx;
            source_loop(first, last, step, |j| {
                if !zero_pair(raw_vector(&case.c, jx)?) {
                    raw_vector(&case.c, jx)?;
                    let mut ix = kx;
                    let (ifirst, ilast, istep) = if upper {
                        (1, source_i32(j - 1)?, 1)
                    } else {
                        (n, source_i32(j + 1)?, -1)
                    };
                    source_loop(ifirst, ilast, istep, |i| {
                        raw_vector(&case.c, ix)?;
                        touch_matrix(&case.a, i, j, lda)?;
                        position(ix, case.c.length)?;
                        ix = source_i32(if upper { ix + incx } else { ix - incx })?;
                        Ok(())
                    })?;
                    if nounit {
                        raw_vector(&case.c, jx)?;
                        touch_matrix(&case.a, j, j, lda)?;
                        position(jx, case.c.length)?;
                    }
                }
                jx = source_i32(if upper { jx + incx } else { jx - incx })?;
                Ok(())
            })?;
        }
    } else {
        let (first, last, step) = if upper { (n, 1, -1) } else { (1, n, 1) };
        if incx == 1 {
            source_loop(first, last, step, |j| {
                raw_vector(&case.c, j)?;
                if nounit {
                    touch_matrix(&case.a, j, j, lda)?;
                }
                let (ifirst, ilast, istep) = if upper {
                    (source_i32(j - 1)?, 1, -1)
                } else {
                    (source_i32(j + 1)?, n, 1)
                };
                source_loop(ifirst, ilast, istep, |i| {
                    touch_matrix(&case.a, i, j, lda)?;
                    raw_vector(&case.c, i)?;
                    Ok(())
                })?;
                position(j, case.c.length)
            })?;
        } else {
            let kx = kx.ok_or_else(|| invalid("assigned KX"))?;
            let mut jx = if upper {
                source_i32(kx + source_i32(source_i32(n - 1)? * incx)?)?
            } else {
                kx
            };
            source_loop(first, last, step, |j| {
                raw_vector(&case.c, jx)?;
                let mut ix = jx;
                if nounit {
                    touch_matrix(&case.a, j, j, lda)?;
                }
                let (ifirst, ilast, istep) = if upper {
                    (source_i32(j - 1)?, 1, -1)
                } else {
                    (source_i32(j + 1)?, n, 1)
                };
                source_loop(ifirst, ilast, istep, |i| {
                    ix = source_i32(if upper { ix - incx } else { ix + incx })?;
                    touch_matrix(&case.a, i, j, lda)?;
                    raw_vector(&case.c, ix)?;
                    Ok(())
                })?;
                position(jx, case.c.length)?;
                jx = source_i32(if upper { jx - incx } else { jx + incx })?;
                Ok(())
            })?;
        }
    }
    Ok(())
}

fn mm_domain(case: &Case) -> io::Result<()> {
    let (m, n, lda, ldb) = (
        i64::from(case.controls[0]),
        i64::from(case.controls[1]),
        i64::from(case.controls[5]),
        i64::from(case.controls[6]),
    );
    let (side, uplo, trans, diag) = (
        flag(case.controls[8])?,
        flag(case.controls[9])?,
        flag(case.controls[10])?,
        flag(case.controls[11])?,
    );
    let left = side == b'L';
    let upper = uplo == b'U';
    let nounit = diag == b'N';
    let nrowa = if left { m } else { n };
    require(b"LR".contains(&side), "ZTRMM INFO1 SIDE")?;
    require(b"UL".contains(&uplo), "ZTRMM INFO2 UPLO")?;
    require(b"NTC".contains(&trans), "ZTRMM INFO3 TRANSA")?;
    require(b"UN".contains(&diag), "ZTRMM INFO4 DIAG")?;
    require(m >= 0, "ZTRMM INFO5 M")?;
    require(n >= 0, "ZTRMM INFO6 N")?;
    require(lda >= 1.max(nrowa), "ZTRMM INFO9 LDA")?;
    require(ldb >= 1.max(m), "ZTRMM INFO11 LDB")?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    require(
        m <= 4 && n <= 4,
        "frozen active M/N after source global quick",
    )?;
    let alpha = [case.coefficients[0], case.coefficients[1]];
    if zero_pair(alpha) {
        return source_loop(1, n, 1, |j| {
            source_loop(1, m, 1, |i| touch_matrix(&case.c, i, j, ldb))
        });
    }
    if left {
        if trans == b'N' {
            source_loop(1, n, 1, |j| {
                let (first, last, step) = if upper { (1, m, 1) } else { (m, 1, -1) };
                source_loop(first, last, step, |k| {
                    // Each tested B(K,J) is still its original raw input:
                    // earlier K iterations only update already visited rows.
                    if !zero_pair(raw_matrix(&case.c, k, j, ldb)?) {
                        touch_matrix(&case.c, k, j, ldb)?;
                        if !upper {
                            touch_matrix(&case.c, k, j, ldb)?;
                            if nounit {
                                touch_matrix(&case.c, k, j, ldb)?;
                                touch_matrix(&case.a, k, k, lda)?;
                                touch_matrix(&case.c, k, j, ldb)?;
                            }
                        }
                        let (first, last) = if upper {
                            (1, source_i32(k - 1)?)
                        } else {
                            (source_i32(k + 1)?, m)
                        };
                        source_loop(first, last, 1, |i| {
                            touch_matrix(&case.c, i, j, ldb)?;
                            touch_matrix(&case.a, i, k, lda)?;
                            touch_matrix(&case.c, i, j, ldb)
                        })?;
                        if upper {
                            if nounit {
                                touch_matrix(&case.a, k, k, lda)?;
                            }
                            touch_matrix(&case.c, k, j, ldb)?;
                        }
                    }
                    Ok(())
                })
            })?;
        } else {
            source_loop(1, n, 1, |j| {
                let (first, last, step) = if upper { (m, 1, -1) } else { (1, m, 1) };
                source_loop(first, last, step, |i| {
                    touch_matrix(&case.c, i, j, ldb)?;
                    if nounit {
                        touch_matrix(&case.a, i, i, lda)?;
                    }
                    let (first, last) = if upper {
                        (1, source_i32(i - 1)?)
                    } else {
                        (source_i32(i + 1)?, m)
                    };
                    source_loop(first, last, 1, |k| {
                        touch_matrix(&case.a, k, i, lda)?;
                        touch_matrix(&case.c, k, j, ldb)
                    })?;
                    touch_matrix(&case.c, i, j, ldb)
                })
            })?;
        }
    } else if trans == b'N' {
        let (first, last, step) = if upper { (n, 1, -1) } else { (1, n, 1) };
        source_loop(first, last, step, |j| {
            if nounit {
                touch_matrix(&case.a, j, j, lda)?;
            }
            source_loop(1, m, 1, |i| {
                touch_matrix(&case.c, i, j, ldb)?;
                touch_matrix(&case.c, i, j, ldb)
            })?;
            let (first, last) = if upper {
                (1, source_i32(j - 1)?)
            } else {
                (source_i32(j + 1)?, n)
            };
            source_loop(first, last, 1, |k| {
                if !zero_pair(raw_matrix(&case.a, k, j, lda)?) {
                    touch_matrix(&case.a, k, j, lda)?;
                    source_loop(1, m, 1, |i| {
                        touch_matrix(&case.c, i, j, ldb)?;
                        touch_matrix(&case.c, i, k, ldb)?;
                        touch_matrix(&case.c, i, j, ldb)
                    })?;
                }
                Ok(())
            })
        })?;
    } else {
        let (first, last, step) = if upper { (1, n, 1) } else { (n, 1, -1) };
        source_loop(first, last, step, |k| {
            let (first, last) = if upper {
                (1, source_i32(k - 1)?)
            } else {
                (source_i32(k + 1)?, n)
            };
            source_loop(first, last, 1, |j| {
                if !zero_pair(raw_matrix(&case.a, j, k, lda)?) {
                    touch_matrix(&case.a, j, k, lda)?;
                    source_loop(1, m, 1, |i| {
                        touch_matrix(&case.c, i, j, ldb)?;
                        touch_matrix(&case.c, i, k, ldb)?;
                        touch_matrix(&case.c, i, j, ldb)
                    })?;
                }
                Ok(())
            })?;
            let skip_scaling = if nounit {
                // Conjugation only reverses the imaginary-zero sign in this
                // certificate. False does not assert TEMP!=ONE in general.
                certified_power_product_one(alpha, raw_matrix(&case.a, k, k, lda)?)
            } else {
                one_pair(alpha)
            };
            // Outside the limited certificate, require potential B storage
            // conservatively, without predicting the complex product.
            if !skip_scaling {
                source_loop(1, m, 1, |i| {
                    touch_matrix(&case.c, i, k, ldb)?;
                    touch_matrix(&case.c, i, k, ldb)
                })?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn domain(case: &Case) -> io::Result<()> {
    match case.routine.as_str() {
        "ZTRMV" => mv_domain(case),
        "ZTRMM" => mm_domain(case),
        _ => Err(invalid("original triangular routine name")),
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
        header.len() == 2 && header[0] == "COMPLEX_TRIANGULAR_INPUT_V1",
        "input header",
    )?;
    let count = decimal::<usize>(header[1])?;
    require(
        count > 0 && count == EXPECTED_CASES && count <= MAX_CASES,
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
            header.len() == 24 && header[0] == "CASE" && decimal::<usize>(header[1])? == id,
            "CASE header and contiguous ID",
        )?;
        let mut controls = [0_i32; 21];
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
            a: bank(lines[base + 2], "AWORDS", &controls[12..15])?,
            b: bank(lines[base + 3], "BWORDS", &controls[15..18])?,
            c: bank(lines[base + 4], "CWORDS", &controls[18..21])?,
        };
        for value in &case.controls[8..12] {
            require(u8::try_from(*value).is_ok(), "character-byte controls")?;
        }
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
    writeln!(errors, "PROFILE COMPLEX_TRIANGULAR_V1 language=Rust")?;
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
    writeln!(output, "COMPLEX_TRIANGULAR_RESULTS_V1 {count}")?;
    for case in cases {
        let a = storage(&case.a);
        // Neither original has a wire-B dummy. Never construct its FP values.
        let mut c = storage(&case.c);
        let [m, n, _, incx, _, lda, ldb, _, side, uplo, trans, diag, ..] = case.controls;
        let (uplo, trans, diag) = (
            u8::try_from(uplo)?,
            u8::try_from(trans)?,
            u8::try_from(diag)?,
        );
        let ar = case.a.offset..case.a.offset + case.a.length;
        let cr = case.c.offset..case.c.offset + case.c.length;
        let mut coefficients = case.coefficients;
        match case.routine.as_str() {
            "ZTRMV" => ZTRMV(uplo, trans, diag, n, &a[ar], lda, &mut c[cr], incx)?,
            "ZTRMM" => {
                let alpha = Complex64 {
                    re: f64::from_bits(coefficients[0]),
                    im: f64::from_bits(coefficients[1]),
                };
                ZTRMM(
                    u8::try_from(side)?,
                    uplo,
                    trans,
                    diag,
                    m,
                    n,
                    alpha,
                    &a[ar],
                    lda,
                    &mut c[cr],
                    ldb,
                )?;
                coefficients[0] = alpha.re.to_bits();
                coefficients[1] = alpha.im.to_bits();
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
        emit_raw_bank(&mut output, "BWORDS", &case.b)?;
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
