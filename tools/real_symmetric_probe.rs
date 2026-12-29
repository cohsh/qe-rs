//! Direct real DSYMM/DSYRK/DSYR2K/DSYMV separate-process validation caller.
//! Every integer/raw frame, source domain and EOF precedes input FP conversion.
//! Source masks select live banks. Every live bank word is bit-copied into
//! typed storage and observed from its actual post-call bits, including guards.
//! Entirely unused banks stay integer transport. No answer model is supplied.
//! Domains derive from unchanged Reference BLAS 3.7.0 sources at QE7.6's
//! LAPACK 12d825396fcef1e0a1b27be9f119f9e554621e55; see licenses/lapack-LICENSE.

use qe_rs::blas::{DSYMM, DSYMV, DSYR2K, DSYRK};
use std::io::{self, Read, Write};

const MAX_INPUT: u64 = 4 * 1024 * 1024;
const MAX_CASES: usize = 4096;
const EXPECTED_CASES: usize = 3970;
const MAX_STORAGE: usize = 128;
const MAX_LINE: usize = 8192;

struct Bank {
    offset: usize,
    length: usize,
    words: Vec<u64>,
}
struct Case {
    id: usize,
    routine: String,
    // M,N,K,INCX,INCY,LDA,LDB,LDC,TA,TB; ABC OFF,LEN,COUNT.
    controls: [i32; 19],
    coefficients: [u64; 2],
    banks: [Bank; 3],
}
struct Footprint {
    input: [[bool; MAX_STORAGE]; 3],
    written: [[bool; MAX_STORAGE]; 3],
}
impl Footprint {
    fn new() -> Self {
        Self {
            input: [[false; MAX_STORAGE]; 3],
            written: [[false; MAX_STORAGE]; 3],
        }
    }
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
        "guarded bounded bank",
    )?;
    let count = usize::try_from(*count).map_err(|_| invalid("bank count"))?;
    let fields: Vec<_> = line.split(' ').collect();
    require(
        fields.len() == count + 1 && fields[0] == tag,
        "flat raw bank",
    )?;
    let words = fields[1..]
        .iter()
        .map(|s| word(s))
        .collect::<io::Result<Vec<_>>>()?;
    Ok(Bank {
        offset: usize::try_from(*offset).map_err(|_| invalid("bank offset"))?,
        length: usize::try_from(*length).map_err(|_| invalid("bank length"))?,
        words,
    })
}

fn zero(value: u64) -> bool {
    value & 0x7fff_ffff_ffff_ffff == 0
}
fn one(value: u64) -> bool {
    value == 0x3ff0_0000_0000_0000
}
fn source_i32(value: i64) -> io::Result<i64> {
    require(
        i32::try_from(value).is_ok(),
        "reached source INTEGER32 expression",
    )?;
    Ok(value)
}
fn flag(value: i32) -> io::Result<u8> {
    u8::try_from(value)
        .map(|v| v.to_ascii_uppercase())
        .map_err(|_| invalid("character byte"))
}
fn physical(case: &Case, bank: usize, index: i64) -> io::Result<usize> {
    let bank = &case.banks[bank];
    require(
        index >= 1 && usize::try_from(index).is_ok_and(|n| n <= bank.length),
        "reached original storage",
    )?;
    let relative = usize::try_from(index - 1).map_err(|_| invalid("source position"))?;
    bank.offset
        .checked_add(relative)
        .filter(|p| *p < bank.words.len())
        .ok_or_else(|| invalid("physical source position"))
}
fn matrix_index(row: i64, col: i64, leading: i64) -> io::Result<i64> {
    require(
        row >= 1 && col >= 1 && leading >= 1,
        "column-major coordinates",
    )?;
    (col - 1)
        .checked_mul(leading)
        .and_then(|p| p.checked_add(row))
        .ok_or_else(|| invalid("native-size matrix address"))
}
fn read(case: &Case, fp: &mut Footprint, bank: usize, index: i64) -> io::Result<u64> {
    let p = physical(case, bank, index)?;
    if !fp.written[bank][p] {
        fp.input[bank][p] = true;
    }
    // Used only for original A/B raw zero predicates, never computed C state.
    Ok(case.banks[bank].words[p])
}
fn read_matrix(
    case: &Case,
    fp: &mut Footprint,
    bank: usize,
    row: i64,
    col: i64,
    ld: i64,
) -> io::Result<u64> {
    read(case, fp, bank, matrix_index(row, col, ld)?)
}
fn store(case: &Case, fp: &mut Footprint, index: i64) -> io::Result<()> {
    let p = physical(case, 2, index)?;
    fp.written[2][p] = true;
    Ok(())
}
fn store_matrix(case: &Case, fp: &mut Footprint, row: i64, col: i64, ld: i64) -> io::Result<()> {
    store(case, fp, matrix_index(row, col, ld)?)
}

fn symm_domain(case: &Case, fp: &mut Footprint) -> io::Result<()> {
    let [m, n, _, _, _, lda, ldb, ldc, ta, tb, ..] = case.controls;
    let (m, n, lda, ldb, ldc) = (
        i64::from(m),
        i64::from(n),
        i64::from(lda),
        i64::from(ldb),
        i64::from(ldc),
    );
    let (side, uplo) = (flag(ta)?, flag(tb)?);
    let rows = if side == b'L' { m } else { n };
    require(b"LR".contains(&side), "DSYMM INFO1")?;
    require(b"UL".contains(&uplo), "DSYMM INFO2")?;
    require(m >= 0, "DSYMM INFO3")?;
    require(n >= 0, "DSYMM INFO4")?;
    require(lda >= 1.max(rows), "DSYMM INFO7")?;
    require(ldb >= 1.max(m), "DSYMM INFO9")?;
    require(ldc >= 1.max(m), "DSYMM INFO12")?;
    let (az, bz, bo) = (
        zero(case.coefficients[0]),
        zero(case.coefficients[1]),
        one(case.coefficients[1]),
    );
    if m == 0 || n == 0 || az && bo {
        return Ok(());
    }
    require(m <= 4 && n <= 4, "active SYMM dimensions")?;
    if az {
        for j in 1..=n {
            for i in 1..=m {
                if !bz {
                    read_matrix(case, fp, 2, i, j, ldc)?;
                }
                store_matrix(case, fp, i, j, ldc)?;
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
                read_matrix(case, fp, 1, i, j, ldb)?;
                let (first, last) = if uplo == b'U' {
                    (1, source_i32(i - 1)?)
                } else {
                    (source_i32(i + 1)?, m)
                };
                for k in first..=last {
                    read_matrix(case, fp, 2, k, j, ldc)?;
                    read_matrix(case, fp, 0, k, i, lda)?;
                    store_matrix(case, fp, k, j, ldc)?;
                    read_matrix(case, fp, 1, k, j, ldb)?;
                    read_matrix(case, fp, 0, k, i, lda)?;
                    source_i32(k + 1)?;
                }
                if !bz {
                    read_matrix(case, fp, 2, i, j, ldc)?;
                }
                read_matrix(case, fp, 0, i, i, lda)?;
                store_matrix(case, fp, i, j, ldc)?;
                i = source_i32(if uplo == b'U' { i + 1 } else { i - 1 })?;
            }
            source_i32(j + 1)?;
        }
    } else {
        for j in 1..=n {
            read_matrix(case, fp, 0, j, j, lda)?;
            for i in 1..=m {
                if !bz {
                    read_matrix(case, fp, 2, i, j, ldc)?;
                }
                read_matrix(case, fp, 1, i, j, ldb)?;
                store_matrix(case, fp, i, j, ldc)?;
                source_i32(i + 1)?;
            }
            for k in 1..=source_i32(j - 1)? {
                let (row, col) = if uplo == b'U' { (k, j) } else { (j, k) };
                read_matrix(case, fp, 0, row, col, lda)?;
                for i in 1..=m {
                    read_matrix(case, fp, 2, i, j, ldc)?;
                    read_matrix(case, fp, 1, i, k, ldb)?;
                    store_matrix(case, fp, i, j, ldc)?;
                    source_i32(i + 1)?;
                }
                source_i32(k + 1)?;
            }
            for k in source_i32(j + 1)?..=n {
                let (row, col) = if uplo == b'U' { (j, k) } else { (k, j) };
                read_matrix(case, fp, 0, row, col, lda)?;
                for i in 1..=m {
                    read_matrix(case, fp, 2, i, j, ldc)?;
                    read_matrix(case, fp, 1, i, k, ldb)?;
                    store_matrix(case, fp, i, j, ldc)?;
                    source_i32(i + 1)?;
                }
                source_i32(k + 1)?;
            }
            source_i32(j + 1)?;
        }
    }
    Ok(())
}

fn rank_domain(case: &Case, fp: &mut Footprint) -> io::Result<()> {
    let [_, n, k, _, _, lda, ldb, ldc, ta, tb, ..] = case.controls;
    let (n, k, lda, ldb, ldc) = (
        i64::from(n),
        i64::from(k),
        i64::from(lda),
        i64::from(ldb),
        i64::from(ldc),
    );
    let (uplo, trans) = (flag(ta)?, flag(tb)?);
    let rows = if trans == b'N' { n } else { k };
    let rank2 = case.routine == "DSYR2K";
    require(b"UL".contains(&uplo), "rank INFO1")?;
    require(b"NTC".contains(&trans), "real rank INFO2 N/T/C")?;
    require(n >= 0, "rank INFO3")?;
    require(k >= 0, "rank INFO4")?;
    require(lda >= 1.max(rows), "rank INFO7")?;
    if rank2 {
        require(ldb >= 1.max(rows), "DSYR2K INFO9")?;
    }
    require(ldc >= 1.max(n), "rank final LDC INFO")?;
    let (az, bz, bo) = (
        zero(case.coefficients[0]),
        zero(case.coefficients[1]),
        one(case.coefficients[1]),
    );
    if n == 0 || (az || k == 0) && bo {
        return Ok(());
    }
    require(n <= 4, "active rank N after quick")?;
    if az {
        for j in 1..=n {
            let (first, last) = if uplo == b'U' { (1, j) } else { (j, n) };
            for i in first..=last {
                if !bz {
                    read_matrix(case, fp, 2, i, j, ldc)?;
                }
                store_matrix(case, fp, i, j, ldc)?;
                source_i32(i + 1)?;
            }
            source_i32(j + 1)?;
        }
        return Ok(());
    }
    require(k <= 4, "active K after ALPHA0 scaling return")?;
    for j in 1..=n {
        let (first, last) = if uplo == b'U' { (1, j) } else { (j, n) };
        if trans == b'N' {
            if bz || !bo {
                for i in first..=last {
                    if !bz {
                        read_matrix(case, fp, 2, i, j, ldc)?;
                    }
                    store_matrix(case, fp, i, j, ldc)?;
                    source_i32(i + 1)?;
                }
            }
            for l in 1..=k {
                let a = read_matrix(case, fp, 0, j, l, lda)?;
                let b = if rank2 {
                    read_matrix(case, fp, 1, j, l, ldb)?
                } else {
                    0
                };
                if !zero(a) || rank2 && !zero(b) {
                    if rank2 {
                        read_matrix(case, fp, 1, j, l, ldb)?;
                    }
                    read_matrix(case, fp, 0, j, l, lda)?;
                    for i in first..=last {
                        read_matrix(case, fp, 2, i, j, ldc)?;
                        read_matrix(case, fp, 0, i, l, lda)?;
                        if rank2 {
                            read_matrix(case, fp, 1, i, l, ldb)?;
                        }
                        store_matrix(case, fp, i, j, ldc)?;
                        source_i32(i + 1)?;
                    }
                }
                source_i32(l + 1)?;
            }
        } else {
            for i in first..=last {
                for l in 1..=k {
                    read_matrix(case, fp, 0, l, i, lda)?;
                    read_matrix(
                        case,
                        fp,
                        if rank2 { 1 } else { 0 },
                        l,
                        j,
                        if rank2 { ldb } else { lda },
                    )?;
                    if rank2 {
                        read_matrix(case, fp, 1, l, i, ldb)?;
                        read_matrix(case, fp, 0, l, j, lda)?;
                    }
                    source_i32(l + 1)?;
                }
                if !bz {
                    read_matrix(case, fp, 2, i, j, ldc)?;
                }
                store_matrix(case, fp, i, j, ldc)?;
                source_i32(i + 1)?;
            }
        }
        source_i32(j + 1)?;
    }
    Ok(())
}

fn start(n: i64, inc: i64) -> io::Result<i64> {
    if inc > 0 {
        Ok(1)
    } else {
        source_i32(1 - source_i32(source_i32(n - 1)? * inc)?)
    }
}
fn mv_domain(case: &Case, fp: &mut Footprint) -> io::Result<()> {
    let [_, n, _, incx, incy, lda, _, _, ta, _, ..] = case.controls;
    let (n, incx, incy, lda) = (
        i64::from(n),
        i64::from(incx),
        i64::from(incy),
        i64::from(lda),
    );
    let uplo = flag(ta)?;
    require(b"UL".contains(&uplo), "DSYMV INFO1")?;
    require(n >= 0, "DSYMV INFO2")?;
    require(lda >= 1.max(n), "DSYMV INFO5")?;
    require(incx != 0, "DSYMV INFO7")?;
    require(incy != 0, "DSYMV INFO10")?;
    let (az, bz, bo) = (
        zero(case.coefficients[0]),
        zero(case.coefficients[1]),
        one(case.coefficients[1]),
    );
    if n == 0 || az && bo {
        return Ok(());
    }
    require(n <= 4, "active MV N after quick")?;
    let (kx, ky) = (start(n, incx)?, start(n, incy)?);
    if !bo {
        let mut iy = ky;
        for i in 1..=n {
            let target = if incy == 1 { i } else { iy };
            if !bz {
                read(case, fp, 2, target)?;
            }
            store(case, fp, target)?;
            if incy != 1 {
                iy = source_i32(iy + incy)?;
            }
            source_i32(i + 1)?;
        }
    }
    if az {
        return Ok(());
    }
    let (mut jx, mut jy) = (kx, ky);
    for j in 1..=n {
        let (xp, yp) = if incx == 1 && incy == 1 {
            (j, j)
        } else {
            (jx, jy)
        };
        read(case, fp, 1, xp)?;
        if uplo == b'U' {
            let (mut ix, mut iy) = (kx, ky);
            for i in 1..=source_i32(j - 1)? {
                let (xi, yi) = if incx == 1 && incy == 1 {
                    (i, i)
                } else {
                    (ix, iy)
                };
                read(case, fp, 2, yi)?;
                read_matrix(case, fp, 0, i, j, lda)?;
                store(case, fp, yi)?;
                read_matrix(case, fp, 0, i, j, lda)?;
                read(case, fp, 1, xi)?;
                if incx != 1 || incy != 1 {
                    ix = source_i32(ix + incx)?;
                    iy = source_i32(iy + incy)?;
                }
                source_i32(i + 1)?;
            }
            read(case, fp, 2, yp)?;
            read_matrix(case, fp, 0, j, j, lda)?;
            store(case, fp, yp)?;
        } else {
            read(case, fp, 2, yp)?;
            read_matrix(case, fp, 0, j, j, lda)?;
            store(case, fp, yp)?;
            let (mut ix, mut iy) = (jx, jy);
            for i in source_i32(j + 1)?..=n {
                if incx != 1 || incy != 1 {
                    ix = source_i32(ix + incx)?;
                    iy = source_i32(iy + incy)?;
                }
                let (xi, yi) = if incx == 1 && incy == 1 {
                    (i, i)
                } else {
                    (ix, iy)
                };
                read(case, fp, 2, yi)?;
                read_matrix(case, fp, 0, i, j, lda)?;
                store(case, fp, yi)?;
                read_matrix(case, fp, 0, i, j, lda)?;
                read(case, fp, 1, xi)?;
                source_i32(i + 1)?;
            }
            read(case, fp, 2, yp)?;
            store(case, fp, yp)?;
        }
        if incx != 1 || incy != 1 {
            jx = source_i32(jx + incx)?;
            jy = source_i32(jy + incy)?;
        }
        source_i32(j + 1)?;
    }
    Ok(())
}

fn domain(case: &Case) -> io::Result<Footprint> {
    let mut fp = Footprint::new();
    match case.routine.as_str() {
        "DSYMM" => symm_domain(case, &mut fp)?,
        "DSYRK" | "DSYR2K" => rank_domain(case, &mut fp)?,
        "DSYMV" => mv_domain(case, &mut fp)?,
        _ => return Err(invalid("original real symmetric routine")),
    }
    Ok(fp)
}

fn parse(raw: &[u8]) -> io::Result<Vec<(Case, Footprint)>> {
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
        lines.iter().all(|s| {
            !s.is_empty()
                && s.len() < MAX_LINE
                && !s.starts_with(' ')
                && !s.ends_with(' ')
                && !s.contains("  ")
        }),
        "canonical bounded input lines",
    )?;
    let h: Vec<_> = lines[0].split(' ').collect();
    require(
        h.len() == 2 && h[0] == "REAL_SYMMETRIC_INPUT_V1",
        "input header",
    )?;
    let count = decimal::<usize>(h[1])?;
    require(
        count == EXPECTED_CASES && count <= MAX_CASES,
        "fixed finite case count within bound",
    )?;
    require(
        lines.len() == 2 + 6 * count && lines[lines.len() - 1] == format!("END_INPUT {count}"),
        "complete input and strict EOF",
    )?;
    let mut out = Vec::with_capacity(count);
    for id in 0..count {
        let at = 1 + 6 * id;
        let h: Vec<_> = lines[at].split(' ').collect();
        require(
            h.len() == 22 && h[0] == "CASE" && decimal::<usize>(h[1])? == id,
            "CASE22 identity",
        )?;
        let mut controls = [0_i32; 19];
        for (v, s) in controls.iter_mut().zip(&h[3..]) {
            *v = decimal(s)?;
        }
        require(
            (0..=255).contains(&controls[8]) && (0..=255).contains(&controls[9]),
            "both wire character bytes",
        )?;
        let co: Vec<_> = lines[at + 1].split(' ').collect();
        require(
            co.len() == 3 && co[0] == "COEFFICIENTS",
            "two raw real coefficients",
        )?;
        let case = Case {
            id,
            routine: h[2].to_owned(),
            controls,
            coefficients: [word(co[1])?, word(co[2])?],
            banks: [
                bank(lines[at + 2], "AWORDS", &controls[10..13])?,
                bank(lines[at + 3], "BWORDS", &controls[13..16])?,
                bank(lines[at + 4], "CWORDS", &controls[16..19])?,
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

fn storage(bank: &Bank, input: &[bool; MAX_STORAGE], written: &[bool; MAX_STORAGE]) -> Vec<f64> {
    if !(0..bank.words.len()).any(|i| input[i] || written[i]) {
        return Vec::new();
    }
    bank.words.iter().copied().map(f64::from_bits).collect()
}
fn argument<'a>(values: &'a [f64], bank: &Bank) -> &'a [f64] {
    if values.is_empty() {
        values
    } else {
        &values[bank.offset..bank.offset + bank.length]
    }
}
fn argument_mut<'a>(values: &'a mut [f64], bank: &Bank) -> &'a mut [f64] {
    if values.is_empty() {
        values
    } else {
        &mut values[bank.offset..bank.offset + bank.length]
    }
}
fn emit_bank(output: &mut impl Write, tag: &str, bank: &Bank, typed: &[f64]) -> io::Result<()> {
    write!(output, "{tag}")?;
    for (i, raw) in bank.words.iter().enumerate() {
        let raw = if typed.is_empty() {
            *raw
        } else {
            typed[i].to_bits()
        };
        write!(output, " {raw:016X}")?;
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
        "Linux GNU x86_64 stdin-only",
    )?;
    require(
        std::mem::size_of::<i32>() == 4
            && std::mem::size_of::<f32>() == 4
            && std::mem::size_of::<f64>() == 8
            && std::mem::size_of::<i64>() == 8,
        "INTEGER32/defaultREAL32/REAL64/INTEGER64",
    )?;
    let mut raw = Vec::new();
    io::stdin()
        .lock()
        .take(MAX_INPUT + 1)
        .read_to_end(&mut raw)?;
    let cases = parse(&raw)?;
    let mut err = io::stderr().lock();
    writeln!(err, "PROFILE REAL_SYMMETRIC_V1 language=Rust")?;
    writeln!(err, "KINDS 32 32 64 64")?;
    writeln!(
        err,
        "FP_CONTROLS unobserved fresh_default_startup_assumption=1"
    )?;
    err.flush()?;
    let count = cases.len();
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "REAL_SYMMETRIC_RESULTS_V1 {count}")?;
    for (case, fp) in cases {
        let a = storage(&case.banks[0], &fp.input[0], &fp.written[0]);
        let b = storage(&case.banks[1], &fp.input[1], &fp.written[1]);
        let mut c = storage(&case.banks[2], &fp.input[2], &fp.written[2]);
        let av = argument(&a, &case.banks[0]);
        let bv = argument(&b, &case.banks[1]);
        let cv = argument_mut(&mut c, &case.banks[2]);
        let [m, n, k, incx, incy, lda, ldb, ldc, ta, tb, ..] = case.controls;
        let ta = u8::try_from(ta)?;
        let tb = u8::try_from(tb)?;
        let alpha = f64::from_bits(case.coefficients[0]);
        let beta = f64::from_bits(case.coefficients[1]);
        match case.routine.as_str() {
            "DSYMM" => DSYMM(ta, tb, m, n, alpha, av, lda, bv, ldb, beta, cv, ldc)?,
            "DSYRK" => DSYRK(ta, tb, n, k, alpha, av, lda, beta, cv, ldc)?,
            "DSYR2K" => DSYR2K(ta, tb, n, k, alpha, av, lda, bv, ldb, beta, cv, ldc)?,
            "DSYMV" => DSYMV(ta, n, alpha, av, lda, bv, incx, beta, cv, incy)?,
            _ => return Err(invalid("unreachable routine").into()),
        }
        write!(out, "CASE {} {}", case.id, case.routine)?;
        for v in case.controls {
            write!(out, " {v}")?;
        }
        writeln!(out)?;
        writeln!(out, "RESULT VOID")?;
        writeln!(
            out,
            "COEFFICIENTS {:016X} {:016X}",
            alpha.to_bits(),
            beta.to_bits()
        )?;
        emit_bank(&mut out, "AWORDS", &case.banks[0], &a)?;
        emit_bank(&mut out, "BWORDS", &case.banks[1], &b)?;
        emit_bank(&mut out, "CWORDS", &case.banks[2], &c)?;
        writeln!(out, "END_CASE {}", case.id)?;
    }
    writeln!(out, "END_RESULTS {count}")?;
    out.flush()?;
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("HARNESS_ERROR {error}");
        std::process::exit(2);
    }
}
