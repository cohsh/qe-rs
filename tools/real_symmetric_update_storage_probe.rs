//! Direct DSYR/DSYR2/DSPR/DSPR2/DSPMV/DSBMV separate-process validation caller.
//! Every integer/raw frame, source domain and EOF precedes input FP conversion.
//! Source masks select live banks. Every live bank word is bit-copied into
//! typed storage and observed from its actual post-call bits, including guards.
//! Entirely unused banks stay integer transport. No answer model is supplied.
//! Domains derive from unchanged Reference BLAS 3.7.0 sources at QE7.6's
//! LAPACK 12d825396fcef1e0a1b27be9f119f9e554621e55; see licenses/lapack-LICENSE.

use qe_rs::blas::{DSBMV, DSPMV, DSPR, DSPR2, DSYR, DSYR2};
use std::io::{self, Read, Write};

const MAX_INPUT: u64 = 4 * 1024 * 1024;
const MAX_CASES: usize = 4096;
// Fixed source-only corpus identity; native/numerical validation is separate.
const EXPECTED_CASES: usize = 3690;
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
    // Only readonly-vector zero predicates use the returned raw word.
    // Writable bank reads are address metadata, never numerical feedback.
    Ok(case.banks[bank].words[p])
}
fn store(case: &Case, fp: &mut Footprint, bank: usize, index: i64) -> io::Result<()> {
    let p = physical(case, bank, index)?;
    fp.written[bank][p] = true;
    Ok(())
}
fn start(n: i64, inc: i64) -> io::Result<i64> {
    if inc > 0 {
        Ok(1)
    } else {
        source_i32(1 - source_i32(source_i32(n - 1)? * inc)?)
    }
}

fn rank_domain(case: &Case, fp: &mut Footprint) -> io::Result<()> {
    let [_, n, _, incx, incy, lda, _, _, ta, _, ..] = case.controls;
    let (n, incx, incy, lda) = (
        i64::from(n),
        i64::from(incx),
        i64::from(incy),
        i64::from(lda),
    );
    let uplo = flag(ta)?;
    let rank2 = matches!(case.routine.as_str(), "DSYR2" | "DSPR2");
    let packed = matches!(case.routine.as_str(), "DSPR" | "DSPR2");
    require(b"UL".contains(&uplo), "rank INFO1 UPLO")?;
    require(n >= 0, "rank INFO2 N")?;
    require(incx != 0, "rank INFO5 INCX")?;
    if rank2 {
        require(incy != 0, "rank2 INFO7 INCY")?;
    }
    if !packed {
        require(lda >= 1.max(n), "dense rank final LDA INFO")?;
    }
    if n == 0 || zero(case.coefficients[0]) {
        return Ok(());
    }
    require(n <= 4, "active rank N after source quick")?;
    let unit = incx == 1 && (!rank2 || incy == 1);
    let kx = if unit { 1 } else { start(n, incx)? };
    let ky = if !rank2 || unit { 1 } else { start(n, incy)? };
    let (mut jx, mut jy) = (kx, ky);
    let mut kk = 1_i64;
    for j in 1..=n {
        let (xp, yp) = if unit { (j, j) } else { (jx, jy) };
        let x = read(case, fp, 1, xp)?;
        let y = if rank2 { read(case, fp, 2, yp)? } else { 0 };
        if !zero(x) || rank2 && !zero(y) {
            if rank2 {
                read(case, fp, 2, yp)?;
            }
            read(case, fp, 1, xp)?;
            let (first, last) = if uplo == b'U' { (1, j) } else { (j, n) };
            let (mut ix, mut iy) = if uplo == b'U' { (kx, ky) } else { (jx, jy) };
            if packed && !unit {
                let end = if uplo == b'U' {
                    source_i32(source_i32(kk + j)? - 1)?
                } else {
                    source_i32(source_i32(kk + n)? - j)?
                };
                for k in kk..=end {
                    read(case, fp, 0, k)?;
                    read(case, fp, 1, ix)?;
                    if rank2 {
                        read(case, fp, 2, iy)?;
                    }
                    store(case, fp, 0, k)?;
                    ix = source_i32(ix + incx)?;
                    if rank2 {
                        iy = source_i32(iy + incy)?;
                    }
                    source_i32(k + 1)?;
                }
            } else {
                let mut k = kk;
                for i in first..=last {
                    let a = if packed { k } else { matrix_index(i, j, lda)? };
                    let (xi, yi) = if unit { (i, i) } else { (ix, iy) };
                    read(case, fp, 0, a)?;
                    read(case, fp, 1, xi)?;
                    if rank2 {
                        read(case, fp, 2, yi)?;
                    }
                    store(case, fp, 0, a)?;
                    if packed {
                        k = source_i32(k + 1)?;
                    }
                    if !unit {
                        ix = source_i32(ix + incx)?;
                        if rank2 {
                            iy = source_i32(iy + incy)?;
                        }
                    }
                    source_i32(i + 1)?;
                }
            }
        }
        if !unit {
            jx = source_i32(jx + incx)?;
            if rank2 {
                jy = source_i32(jy + incy)?;
            }
        }
        if packed {
            kk = if uplo == b'U' {
                source_i32(kk + j)?
            } else {
                source_i32(source_i32(source_i32(kk + n)? - j)? + 1)?
            };
        }
        source_i32(j + 1)?;
    }
    Ok(())
}

fn mv_domain(case: &Case, fp: &mut Footprint) -> io::Result<()> {
    let [_, n, k, incx, incy, lda, _, _, ta, _, ..] = case.controls;
    let (n, k, incx, incy, lda) = (
        i64::from(n),
        i64::from(k),
        i64::from(incx),
        i64::from(incy),
        i64::from(lda),
    );
    let band = case.routine == "DSBMV";
    let uplo = flag(ta)?;
    require(b"UL".contains(&uplo), "MV INFO1 UPLO")?;
    require(n >= 0, "MV INFO2 N")?;
    if band {
        require(k >= 0, "DSBMV INFO3 K")?;
        let kplus1 = source_i32(k + 1)?;
        require(lda >= kplus1, "DSBMV INFO6 LDA")?;
    }
    require(incx != 0, "MV source INCX INFO")?;
    require(incy != 0, "MV source INCY INFO")?;
    let (az, bz, bo) = (
        zero(case.coefficients[0]),
        zero(case.coefficients[1]),
        one(case.coefficients[1]),
    );
    if n == 0 || az && bo {
        return Ok(());
    }
    require(n <= 4, "active MV N after global quick")?;
    let (mut kx, mut ky) = (start(n, incx)?, start(n, incy)?);
    if !bo {
        let mut iy = ky;
        for i in 1..=n {
            let yp = if incy == 1 { i } else { iy };
            if !bz {
                read(case, fp, 2, yp)?;
            }
            store(case, fp, 2, yp)?;
            if incy != 1 {
                iy = source_i32(iy + incy)?;
            }
            source_i32(i + 1)?;
        }
    }
    if az {
        return Ok(());
    }
    if band {
        require(k <= 6, "band main K cap after starts/scaling/late ALPHA0")?;
    }
    let unit = incx == 1 && incy == 1;
    let (mut jx, mut jy) = (kx, ky);
    let mut kk = 1_i64;
    for j in 1..=n {
        let (xp, yp) = if unit { (j, j) } else { (jx, jy) };
        read(case, fp, 1, xp)?;
        if uplo == b'U' {
            let (first, last, l) = if band {
                let kp = source_i32(k + 1)?;
                (
                    1.max(source_i32(j - k)?),
                    source_i32(j - 1)?,
                    source_i32(kp - j)?,
                )
            } else {
                (1, source_i32(j - 1)?, 0)
            };
            let (mut ix, mut iy) = (kx, ky);
            let mut ap = kk;
            if !band && !unit {
                let end = source_i32(source_i32(kk + j)? - 2)?;
                for pos in kk..=end {
                    read(case, fp, 2, iy)?;
                    read(case, fp, 0, pos)?;
                    store(case, fp, 2, iy)?;
                    read(case, fp, 0, pos)?;
                    read(case, fp, 1, ix)?;
                    ix = source_i32(ix + incx)?;
                    iy = source_i32(iy + incy)?;
                    source_i32(pos + 1)?;
                }
            } else {
                for i in first..=last {
                    let yi = if unit { i } else { iy };
                    let xi = if unit { i } else { ix };
                    let a = if band {
                        matrix_index(source_i32(l + i)?, j, lda)?
                    } else {
                        ap
                    };
                    read(case, fp, 2, yi)?;
                    read(case, fp, 0, a)?;
                    store(case, fp, 2, yi)?;
                    read(case, fp, 0, a)?;
                    read(case, fp, 1, xi)?;
                    if !unit {
                        ix = source_i32(ix + incx)?;
                        iy = source_i32(iy + incy)?;
                    }
                    if !band {
                        ap = source_i32(ap + 1)?;
                    }
                    source_i32(i + 1)?;
                }
            }
            let diagonal = if band {
                matrix_index(source_i32(k + 1)?, j, lda)?
            } else {
                source_i32(source_i32(kk + j)? - 1)?
            };
            read(case, fp, 2, yp)?;
            read(case, fp, 0, diagonal)?;
            store(case, fp, 2, yp)?;
        } else {
            let diagonal = if band { matrix_index(1, j, lda)? } else { kk };
            read(case, fp, 2, yp)?;
            read(case, fp, 0, diagonal)?;
            store(case, fp, 2, yp)?;
            let (mut ix, mut iy) = (jx, jy);
            if !band && !unit {
                let begin = source_i32(kk + 1)?;
                let end = source_i32(source_i32(kk + n)? - j)?;
                for pos in begin..=end {
                    ix = source_i32(ix + incx)?;
                    iy = source_i32(iy + incy)?;
                    read(case, fp, 2, iy)?;
                    read(case, fp, 0, pos)?;
                    store(case, fp, 2, iy)?;
                    read(case, fp, 0, pos)?;
                    read(case, fp, 1, ix)?;
                    source_i32(pos + 1)?;
                }
            } else {
                let first = source_i32(j + 1)?;
                let last = if band { n.min(source_i32(j + k)?) } else { n };
                let l = if band { source_i32(1 - j)? } else { 0 };
                let mut ap = if band { 0 } else { source_i32(kk + 1)? };
                for i in first..=last {
                    if !unit {
                        ix = source_i32(ix + incx)?;
                        iy = source_i32(iy + incy)?;
                    }
                    let yi = if unit { i } else { iy };
                    let xi = if unit { i } else { ix };
                    let a = if band {
                        matrix_index(source_i32(l + i)?, j, lda)?
                    } else {
                        ap
                    };
                    read(case, fp, 2, yi)?;
                    read(case, fp, 0, a)?;
                    store(case, fp, 2, yi)?;
                    read(case, fp, 0, a)?;
                    read(case, fp, 1, xi)?;
                    if !band {
                        ap = source_i32(ap + 1)?;
                    }
                    source_i32(i + 1)?;
                }
            }
            read(case, fp, 2, yp)?;
            store(case, fp, 2, yp)?;
        }
        if !unit {
            jx = source_i32(jx + incx)?;
            jy = source_i32(jy + incy)?;
            if band && uplo == b'U' && j > k {
                kx = source_i32(kx + incx)?;
                ky = source_i32(ky + incy)?;
            }
        }
        if !band {
            kk = if uplo == b'U' {
                source_i32(kk + j)?
            } else {
                source_i32(kk + source_i32(source_i32(n - j)? + 1)?)?
            };
        }
        source_i32(j + 1)?;
    }
    Ok(())
}

fn domain(case: &Case) -> io::Result<Footprint> {
    let mut fp = Footprint::new();
    match case.routine.as_str() {
        "DSYR" | "DSYR2" | "DSPR" | "DSPR2" => rank_domain(case, &mut fp)?,
        "DSPMV" | "DSBMV" => mv_domain(case, &mut fp)?,
        _ => return Err(invalid("original real symmetric update/storage routine")),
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
        h.len() == 2 && h[0] == "REAL_SYMMETRIC_UPDATE_STORAGE_INPUT_V1",
        "input header",
    )?;
    let count = decimal::<usize>(h[1])?;
    require(
        count > 0 && count <= MAX_CASES,
        "bounded prospective case count",
    )?;
    require(
        lines.len() == 2 + 6 * count && lines[lines.len() - 1] == format!("END_INPUT {count}"),
        "complete input and strict EOF",
    )?;
    require(count == EXPECTED_CASES, "fixed final case count")?;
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
    writeln!(
        err,
        "PROFILE REAL_SYMMETRIC_UPDATE_STORAGE_V1 language=Rust"
    )?;
    writeln!(err, "KINDS 32 32 64 64")?;
    writeln!(
        err,
        "FP_CONTROLS unobserved fresh_default_startup_assumption=1"
    )?;
    err.flush()?;
    let count = cases.len();
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "REAL_SYMMETRIC_UPDATE_STORAGE_RESULTS_V1 {count}")?;
    for (case, fp) in cases {
        let mut a = storage(&case.banks[0], &fp.input[0], &fp.written[0]);
        let b = storage(&case.banks[1], &fp.input[1], &fp.written[1]);
        let mut c = storage(&case.banks[2], &fp.input[2], &fp.written[2]);
        let [_, n, k, incx, incy, lda, _, _, ta, _, ..] = case.controls;
        let ta = u8::try_from(ta)?;
        let alpha = f64::from_bits(case.coefficients[0]);
        let beta = if matches!(case.routine.as_str(), "DSPMV" | "DSBMV") {
            Some(f64::from_bits(case.coefficients[1]))
        } else {
            None
        };
        match case.routine.as_str() {
            "DSYR" => DSYR(
                ta,
                n,
                alpha,
                argument(&b, &case.banks[1]),
                incx,
                argument_mut(&mut a, &case.banks[0]),
                lda,
            )?,
            "DSYR2" => DSYR2(
                ta,
                n,
                alpha,
                argument(&b, &case.banks[1]),
                incx,
                argument(&c, &case.banks[2]),
                incy,
                argument_mut(&mut a, &case.banks[0]),
                lda,
            )?,
            "DSPR" => DSPR(
                ta,
                n,
                alpha,
                argument(&b, &case.banks[1]),
                incx,
                argument_mut(&mut a, &case.banks[0]),
            )?,
            "DSPR2" => DSPR2(
                ta,
                n,
                alpha,
                argument(&b, &case.banks[1]),
                incx,
                argument(&c, &case.banks[2]),
                incy,
                argument_mut(&mut a, &case.banks[0]),
            )?,
            "DSPMV" => DSPMV(
                ta,
                n,
                alpha,
                argument(&a, &case.banks[0]),
                argument(&b, &case.banks[1]),
                incx,
                beta.ok_or_else(|| invalid("live MV beta"))?,
                argument_mut(&mut c, &case.banks[2]),
                incy,
            )?,
            "DSBMV" => DSBMV(
                ta,
                n,
                k,
                alpha,
                argument(&a, &case.banks[0]),
                lda,
                argument(&b, &case.banks[1]),
                incx,
                beta.ok_or_else(|| invalid("live MV beta"))?,
                argument_mut(&mut c, &case.banks[2]),
                incy,
            )?,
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
            beta.map_or(case.coefficients[1], f64::to_bits)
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
